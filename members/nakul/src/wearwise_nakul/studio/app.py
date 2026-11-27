"""Local review studio: serves a processed batch (output of `pipeline run`) and records the user's decisions."""

from __future__ import annotations

import importlib
import importlib.util
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.studio.store import Conflict, Store, pair_id
from wearwise_nakul.studio.ui import INDEX_HTML

ALLOWED_DIRS = {"cutouts", "overlays", "redacted"}


def _dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def load_engine(spec: str):
    """module.path:function or path/to/file.py:function"""
    target, _, func = spec.rpartition(":")
    if not target or not func:
        raise ValueError("--outfit-engine must look like module.path:function or path/to/file.py:function")
    if target.endswith(".py"):
        s = importlib.util.spec_from_file_location("wearwise_outfit_engine", target)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, func)

SLOT_OF = {"tops": "top", "knitwear": "top", "outerwear": "outer", "trousers": "bottom", "shorts": "bottom",
           "skirts": "bottom", "dresses": "full", "jumpsuits": "full"}

def look_problems(classes: list[list[str]]) -> list[str]:
    """Structural rules for a look. classes: for each chosen garment, the list of its classes."""
    slots = []
    for cs in classes:
        slot = SLOT_OF.get(cs[0]) if cs else None
        if slot is None:
            return ["unknown garment class"]
        slots.append(slot)
    problems = [f"more than one {s}" for s in sorted(set(slots)) if slots.count(s) > 1]
    present = set(slots)
    if "full" in present and ({"top", "bottom"} & present):
        problems.append("a dress or jumpsuit cannot be combined with a separate top or bottom")
    if not ("full" in present or {"top", "bottom"} <= present):
        problems.append("a look needs a dress/jumpsuit or a top and a bottom")
    return problems

class StudioApp:
    def __init__(self, batch_dir, *, db_path=None, numbers_path=None, outfit_engine=None) -> None:
        self.batch = Path(batch_dir).resolve()
        items_file = self.batch / "items.json"
        if not items_file.is_file():
            raise FileNotFoundError(f"{items_file} not found; run `wearwise-nakul pipeline run` first")
        self.items_list = json.loads(items_file.read_text(encoding="utf-8"))
        log = self.batch / "pipeline_log.json"
        self.photos = json.loads(log.read_text(encoding="utf-8"))["photos"] if log.is_file() else []
        attrs = self.batch / "attributes.json"
        self.attributes = json.loads(attrs.read_text(encoding="utf-8")) if attrs.is_file() else {}
        self.classes = list(load_garment_taxonomy().keys())
        self.numbers_path = Path(numbers_path) if numbers_path else None
        self.outfit_engine = outfit_engine
        self.store = Store(db_path or self.batch / "studio.db", self.classes,
                           {i["item_id"]: i for i in self.items_list})

    def _items_view(self) -> list[dict]:
        reviews = self.store.reviews()
        out = []
        for it in self.items_list:
            r = reviews.get(it["item_id"])
            out.append({**it, "decision": r["decision"] if r else "pending",
                        "final_class": r["garment_class"] if r else it["garment_class"],
                        "ownership_confirmed": bool(r["ownership_confirmed"]) if r else False,
                        "attributes": self.attributes.get(it["item_id"], [])})
        return out

    def state(self) -> dict:
        items = self._items_view()
        by_id = {i["item_id"]: i for i in items}
        accepted = {i["item_id"] for i in items if i["decision"] in ("accepted", "relabeled")}
        dups = {r["pair_id"]: r["decision"] for r in self.store.duplicates()}
        suggestions, seen = [], set()
        for i in items:
            if i["item_id"] not in accepted:
                continue
            for s in i.get("suggestions", []):
                j = s["item_id"]
                if j not in accepted:
                    continue
                pid = pair_id(i["item_id"], j)
                if pid in seen:
                    continue
                seen.add(pid)
                suggestions.append({"pair_id": pid, "a": i["item_id"], "b": j, "similarity": s["similarity"],
                                    "status": dups.get(pid)})
        suggestions.sort(key=lambda s: -s["similarity"])
        wardrobe = self._wardrobe(by_id)
        by_group = {g["group_id"]: g for g in wardrobe}
        m2g = {m: g["group_id"] for g in wardrobe for m in g["members"]}
        looks = []
        for lk in self.store.looks():
            gids = [m2g.get(r) for r in lk["item_ids"]]
            ok = all(gids) and len(set(gids)) == len(gids)
            looks.append({"look_id": lk["look_id"], "title": lk["title"], "created_utc": lk["created_utc"],
                          "valid": bool(ok), "group_ids": [g for g in gids if g],
                          "cutouts": [by_group[g]["cutouts"][0] for g in gids if g]})
        stats = {
            "pending": sum(1 for i in items if i["decision"] == "pending"),
            "accepted": len(accepted),
            "relabeled": sum(1 for i in items if i["decision"] == "relabeled"),
            "rejected": sum(1 for i in items if i["decision"] == "rejected"),
            "garments_in_wardrobe": len(wardrobe),
            "duplicate_open": sum(1 for s in suggestions if not s["status"]),
            "duplicate_same": sum(1 for s in suggestions if s["status"] == "same"),
            "duplicate_different": sum(1 for s in suggestions if s["status"] == "different"),
            "photos": len(self.photos),
            "photos_failed": sum(1 for p in self.photos if p.get("status") != "ok"),
            "faces_blurred": sum(int(p.get("faces_redacted") or 0) for p in self.photos),
        }
        return {"batch": self.batch.name, "photos": self.photos, "items": items, "classes": self.classes,
                "suggestions": suggestions, "wardrobe": wardrobe, "stats": stats, "looks": looks, "plan": self.store.plan(), "worn": self.store.worn(200),
                "evidence": self.evidence(), "events": self.store.events(40)}

    def evidence(self) -> list[dict]:
        if not self.numbers_path or not self.numbers_path.is_file():
            return []
        d = json.loads(self.numbers_path.read_text(encoding="utf-8"))
        out: list[dict] = []
        try:
            s = _dig(d, "segmentation", "rfdetr_final_eval")
            if s:
                out.append({"title": "Garment segmentation, official validation (one-time final evaluation)",
                            "value": f"mask AP {s['mask_AP']:.3f} | AP50 {s['mask_AP50']:.3f}",
                            "note": f"{s['n_images']} images, {s['n_garments']} garments; RF-DETR-Seg Small"})
        except (KeyError, TypeError, ValueError):
            pass
        try:
            r = _dig(d, "operating_point_thr0.3", "final_eval_dedupe")
            if r:
                out.append({"title": "Garment proposals at the deployed threshold (0.3)",
                            "value": f"precision {r['precision']:.3f} | recall {r['recall']:.3f} | F1 {r['f1']:.3f}",
                            "note": "threshold fixed on a separate split before the final evaluation"})
        except (KeyError, TypeError, ValueError):
            pass
        try:
            c = _dig(d, "retrieval_controlled", "neutral_peruser")
            if c:
                out.append({"title": "Same-garment search, frozen DINOv2 on background-removed crops",
                            "value": f"recall@1 {c['methods']['frozen']['recall@1']:.3f} (adapter "
                                     f"{c['methods']['learned']['recall@1']:.3f})",
                            "note": f"{c['n_queries']} queries, per-user galleries, contributor-held-out adapter; "
                                    "controls are reported alongside"})
        except (KeyError, TypeError, ValueError):
            pass
        try:
            f = _dig(d, "face_audit_assisted_reference")
            row = next((x for x in f["rows"] if abs(x["threshold"] - 0.3) < 1e-9), None) if f else None
            if row:
                out.append({"title": "Face blurring (detector threshold 0.3)",
                            "value": f"{row['recall']:.3f} of faces found | {row['image_leak_rate']:.3f} of photos "
                                     f"leak a face | {row['false_redaction_image_rate']:.3f} get a false blur",
                            "note": f"{f['n_faces']} faces in {f['n_images']} public images; reference boxes were "
                                    "detector-assisted (an upper bound)"})
        except (KeyError, TypeError, ValueError, StopIteration):
            pass
        return out

    def outfits(self) -> dict:
        if self.outfit_engine is None:
            return {"status": "unavailable",
                    "reason": "no outfit engine connected (start with --outfit-engine module:function)"}
        wardrobe = [{"group_id": g["group_id"], "item_ids": g["members"],
                     "garment_class": g["classes"][0] if g["classes"] else None, "classes": g["classes"],
                     "cutout_paths": [str(self.batch / c) for c in g["cutouts"]]} for g in self.state()["wardrobe"]]
        try:
            raw = self.outfit_engine(wardrobe)
        except Exception as exc:
            return {"status": "error", "reason": repr(exc)[:300]}
        allowed = {g["group_id"] for g in wardrobe}
        valid, dropped = [], 0
        for o in raw or []:
            ids = list(o.get("group_ids", []))
            if ids and set(ids) <= allowed:
                valid.append({"title": str(o.get("title", "Outfit")), "group_ids": ids,
                              "rationale": str(o.get("rationale", ""))})
            else:
                dropped += 1
        return {"status": "available", "outfits": valid, "dropped_invalid": dropped, "wardrobe_size": len(wardrobe)}

    def _wardrobe(self, by_id: dict) -> list[dict]:
        return [{"group_id": members[0], "members": members,
                 "classes": sorted({by_id[m]["final_class"] for m in members}),
                 "cutouts": [by_id[m]["cutout"] for m in members]} for members in self.store.groups()]

    def save_look(self, title, item_ids) -> dict:
        items = self._items_view()
        wardrobe = self._wardrobe({i["item_id"]: i for i in items})
        member_to_group = {m: g for g in wardrobe for m in g["members"]}
        chosen: list[dict] = []
        for ref in item_ids or []:
            g = member_to_group.get(ref)
            if g is None:
                raise Conflict(f"{ref!r} is not a confirmed wardrobe garment")
            if all(g["group_id"] != c["group_id"] for c in chosen):
                chosen.append(g)
        problems = look_problems([g["classes"] for g in chosen])
        if problems:
            raise ValueError("; ".join(problems))
        name = (str(title or "").strip() or "Untitled look")[:60]
        return self.store.add_look(name, [g["group_id"] for g in chosen])


def make_handler(app: StudioApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "WearWiseStudio/0.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"))

        def _file(self, rel: str) -> None:
            target = (app.batch / unquote(rel)).resolve()
            try:
                inside = target.relative_to(app.batch)
            except ValueError:
                return self._json(404, {"error": "not found"})
            if not inside.parts or inside.parts[0] not in ALLOWED_DIRS or not target.is_file():
                return self._json(404, {"error": "not found"})
            self._send(200, target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            if path == "/api/health":
                return self._json(200, {"ok": True})
            if path == "/api/state":
                return self._json(200, app.state())
            if path == "/api/outfits":
                return self._json(200, app.outfits())
            if path == "/api/export":
                return self._json(200, app.store.export())
            if path.startswith("/files/"):
                return self._file(path[len("/files/"):])
            self._json(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(415, {"error": "content-type must be application/json"})
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > 65536:
                return self._json(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"error": "invalid json"})
            try:
                if path == "/api/review":
                    out = app.store.review(body.get("item_id"), body.get("action"), body.get("garment_class"),
                                           bool(body.get("ownership_confirmed")))
                elif path == "/api/duplicate":
                    out = app.store.duplicate(body.get("item_a"), body.get("item_b"), body.get("decision"))
                elif path == "/api/look":
                    if body.get("action") == "delete":
                        out = app.store.delete_look(int(body.get("look_id")))
                    else:
                        out = app.save_look(body.get("title"), body.get("item_ids"))
                elif path == "/api/plan":
                    out = app.store.set_plan(body.get("day"), body.get("look_id"), body.get("note", ""))
                elif path == "/api/worn":
                    out = app.store.log_worn(body.get("day"), body.get("look_id"))
                else:
                    return self._json(404, {"error": "not found"})
            except KeyError as exc:
                return self._json(404, {"error": str(exc.args[0])})
            except Conflict as exc:
                return self._json(409, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                return self._json(400, {"error": str(exc)})
            self._json(200, {"ok": True, "result": out})

    return Handler


def make_server(app: StudioApp, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))