"""Local review studio: serves a processed batch (output of `pipeline run`) and records the user's decisions."""

from __future__ import annotations

import importlib
import importlib.util
import json
import mimetypes
import re
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.studio.planner import daterange, look_problems, plan_days, to_ics
from wearwise_nakul.studio.store import Conflict, Store, pair_id
from wearwise_nakul.studio.ui import INDEX_HTML

ALLOWED_DIRS = {"cutouts", "overlays", "redacted"}
OCCASIONS = ["casual", "work", "formal", "party", "sport"]
TYPE_RANK = {"flat": 3, "hanger": 2, "worn": 1}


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


def _is_partial(members: list[str]) -> bool:
    """True when every known view of the garment is a worn photo (it may be cut off or occluded)."""
    types = {t.group(1) for t in (re.search(r"_(flat|hanger|worn)_", m) for m in members) if t}
    return bool(types) and not (types & {"flat", "hanger"})


def display_cutout(members: list[str], by_id: dict) -> str:
    """The most complete-looking view of a garment: flat-lay, then hanger, then worn; ties by detector score."""
    def key(m):
        t = re.search(r"_(flat|hanger|worn)_", m)
        return (TYPE_RANK.get(t.group(1), 0) if t else 0, by_id[m].get("score", 0.0), m)
    return by_id[max(members, key=key)]["cutout"]


class StudioApp:
    store_class = Store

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
        self.store = self.store_class(db_path or self.batch / "studio.db", self.classes,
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

    def _wardrobe(self, by_id: dict) -> list[dict]:
        return [{"group_id": members[0], "members": members,
                 "classes": sorted({by_id[m]["final_class"] for m in members}),
                 "cutouts": [by_id[m]["cutout"] for m in members],
                 "display": display_cutout(members, by_id), "partial": _is_partial(members)} for members in self.store.groups()]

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
            ok = bool(gids) and all(gids) and len(set(gids)) == len(gids)
            looks.append({"look_id": lk["look_id"], "title": lk["title"], "created_utc": lk["created_utc"],
                          "occasion": lk["occasion"], "source": lk["source"], "valid": ok,
                          "group_ids": [g for g in gids if g],
                          "cutouts": [by_group[g]["display"] for g in gids if g]})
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
                "suggestions": suggestions, "wardrobe": wardrobe, "looks": looks, "plan": self.store.plan(),
                "worn": self.store.worn(200), "occasions": OCCASIONS, "stats": stats,
                "evidence": self.evidence(), "events": self.store.events(40)}

    # looks ----------------------------------------------------------------------------------------
    def _resolve_look(self, item_ids) -> list[dict]:
        items = self._items_view()
        member_to_group = {m: g for g in self._wardrobe({i["item_id"]: i for i in items}) for m in g["members"]}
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
        return chosen

    @staticmethod
    def _clean(title, occasion) -> tuple[str, str]:
        occ = str(occasion or "")
        if occ and occ not in OCCASIONS:
            raise ValueError(f"unknown occasion {occ!r}")
        return (str(title or "").strip() or "Untitled look")[:60], occ

    def save_look(self, title, item_ids, occasion="") -> dict:
        chosen = self._resolve_look(item_ids)
        name, occ = self._clean(title, occasion)
        return self.store.add_look(name, [g["group_id"] for g in chosen], occ)

    def update_look(self, look_id, title, item_ids, occasion="") -> dict:
        chosen = self._resolve_look(item_ids)
        name, occ = self._clean(title, occasion)
        return self.store.update_look(int(look_id), name, [g["group_id"] for g in chosen], occ)

    # calendar autofill ----------------------------------------------------------------------------
    def autofill(self, body: dict) -> dict:
        days_all = daterange(body.get("start"), body.get("end"))
        mode, source = body.get("mode", "empty"), body.get("source", "generate")
        if mode not in ("empty", "replace") or source not in ("generate", "saved"):
            raise ValueError("mode must be empty or replace; source must be generate or saved")
        wd, we = body.get("weekday_occasion") or "", body.get("weekend_occasion") or ""
        for o in (wd, we):
            if o and o not in OCCASIONS:
                raise ValueError(f"unknown occasion {o!r}")

        def num(key, default, lo, hi):
            v = int(body.get(key, default))
            if not lo <= v <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
            return v

        rl, rg, oe = num("repeat_look_days", 4, 0, 30), num("repeat_garment_days", 2, 0, 14), num("outerwear_every", 0, 0, 14)
        seed = int(body.get("seed", 0))
        include_partial = bool(body.get("include_partial"))
        items = self._items_view()
        wardrobe = self._wardrobe({i["item_id"]: i for i in items})
        by_group = {g["group_id"]: g for g in wardrobe}
        m2g = {m: g["group_id"] for g in wardrobe for m in g["members"]}
        look_map = {lk["look_id"]: lk for lk in self.store.looks()}

        def groups_of(lk):
            gids = [m2g.get(r) for r in lk["item_ids"]]
            return gids if gids and all(gids) and len(set(gids)) == len(gids) else None

        plan, worn = self.store.plan(), self.store.worn(100000)
        worn_days = {w["day"] for w in worn}
        days = [d for d in days_all if d not in worn_days and (mode == "replace" or d not in plan)]
        day_set = set(days)
        uses: dict = {}
        look_uses: dict = {}
        history = [(w["day"], w["look_id"]) for w in worn] + [(d, p["look_id"]) for d, p in plan.items()if d not in day_set or mode == "replace"]
        for day, lid in history:
            gids = groups_of(look_map[lid]) if lid in look_map else None
            if gids:
                o = datetime.strptime(day, "%Y-%m-%d").date().toordinal()
                for g in gids:
                    uses.setdefault(g, []).append(o)
                look_uses.setdefault(tuple(sorted(gids)), []).append(o)
        pool_ids = body.get("pool")
        if pool_ids is None:
            chosen_ids = {g["group_id"] for g in wardrobe if include_partial or not g["partial"]}
        else:
            chosen_ids = {m2g.get(p, p) for p in pool_ids}
        pool = [{"group_id": g["group_id"], "classes": g["classes"]} for g in wardrobe if g["group_id"] in chosen_ids]
        saved = []
        for lk in look_map.values():
            gids = groups_of(lk)
            if gids and set(gids) <= chosen_ids:
                saved.append({"look_id": lk["look_id"], "title": lk["title"], "group_ids": gids,
                              "occasion": lk.get("occasion", "")})

        def occasion_for(day):
            return (we if datetime.strptime(day, "%Y-%m-%d").weekday() >= 5 else wd) or None

        proposals = plan_days(days, pool=pool, source=source, saved_looks=saved, uses=uses, look_uses=look_uses,
                              repeat_look_days=rl, repeat_garment_days=rg, outerwear_every=oe, seed=seed,
                              occasion_for=occasion_for)
        titles = {s["look_id"]: s["title"] for s in saved}
        out = []
        for p in proposals:
            gids = p.get("group_ids") or []
            out.append({**p, "title": titles.get(p.get("look_id"), "Auto look") if gids else "",
                        "cutouts": [by_group[g]["display"] for g in gids if g in by_group],
                        "classes": [by_group[g]["classes"][0] for g in gids if g in by_group]})
        filled = [p for p in out if p.get("group_ids")]
        applied = bool(body.get("apply"))
        if applied and filled:
            entries = []
            for p in filled:
                if p.get("look_id") is not None:
                    entries.append({"day": p["day"], "look_id": p["look_id"]})
                else:
                    entries.append({"day": p["day"], "new_look": {"title": " + ".join(p["classes"]) or f"Auto {p['day']}",
                                                                  "item_ids": p["group_ids"],
                                                                  "occasion": p.get("occasion", "")}})
            self.store.apply_plan(entries)
        return {"proposals": out, "applied": applied, "filled": len(filled), "skipped": len(out) - len(filled),
                "days_in_range": len(days_all), "days_considered": len(days)}

    def clear_range(self, start, end) -> dict:
        return self.store.clear_plan(daterange(start, end))

    def ics(self) -> str:
        st = self.state()
        by_group = {g["group_id"]: g for g in st["wardrobe"]}
        looks = {lk["look_id"]: {"title": lk["title"],
                                 "description": " + ".join(by_group[g]["classes"][0] for g in lk["group_ids"] if g in by_group)}
                 for lk in st["looks"] if lk["valid"]}
        return to_ics(st["plan"], looks)

    # evidence and outfit-engine plug-in -------------------------------------------------------------

    def evidence(self) -> list[dict]:
        if not self.numbers_path or not self.numbers_path.is_file():
            return []

        d = json.loads(self.numbers_path.read_text(encoding="utf-8"))
        out: list[dict] = []

        # RF-DETR-Seg v2: Fashionpedia v2 final evaluation
        try:
            s = _dig(d, "fashionpedia_v2_segmentation", "final_eval")
            if s:
                out.append({
                    "title": "Garment segmentation, RF-DETR-Seg v2 (Fashionpedia v2 final evaluation)",
                    "value": f"mask AP {s['mask_AP']:.3f} | AP50 {s['mask_AP50']:.3f}",
                    "note": f"{s['n_images']} images, {s['n_garments']} garments; RF-DETR-Seg v2",
                })
        except (KeyError, TypeError, ValueError):
            pass

        # YOLO26n-seg: Fashionpedia v2 final evaluation
        try:
            s = _dig(
                d,
                "malhar_scores_found",
                "docs/experiments/malhar/yolo26n_seg_640_fulldata_multipart_e20_s0/scores_final_eval.json",
            )
            if s:
                out.append({
                    "title": "Garment segmentation, YOLO26n-seg (Fashionpedia v2 final evaluation)",
                    "value": f"mask AP {s['mask_AP']:.3f} | AP50 {s['mask_AP50']:.3f}",
                    "note": f"{s['n_images']} images, {s['n_garments']} garments; YOLO26n-seg",
                })
        except (KeyError, TypeError, ValueError):
            pass

        # Fashionpedia v2: final evaluation at calibration-selected threshold
        try:
            r = _dig(
                d,
                "fashionpedia_v2_operating_points",
                "final_eval_at_calibration_threshold",
            )
            if r:
                out.append({
                    "title": f"Garment proposals at the deployed threshold ({r['threshold']:.1f})",
                    "value": f"precision {r['precision']:.3f} | recall {r['recall']:.3f} | F1 {r['f1']:.3f}",
                    "note": "threshold selected on calibration data; metrics reported on final evaluation",
                })
        except (KeyError, TypeError, ValueError):
            pass

        # Same-garment retrieval
        try:
            c = _dig(d, "retrieval_controlled", "neutral_peruser")
            if c:
                out.append({
                    "title": "Same-garment search, frozen DINOv2 on background-removed crops",
                    "value": f"recall@1 {c['methods']['frozen']['recall@1']:.3f} (adapter "
                             f"{c['methods']['learned']['recall@1']:.3f})",
                    "note": f"{c['n_queries']} queries, per-user galleries, contributor-held-out adapter; "
                            "controls are reported alongside",
                })
        except (KeyError, TypeError, ValueError):
            pass

        # Face-blurring audit
        try:
            f = _dig(d, "face_audit_adjudicated_reference") or _dig(
                d, "face_audit_assisted_reference"
            )
            row = next(
                (x for x in f["rows"] if abs(x["threshold"] - 0.5) < 1e-9),
                None,
            ) if f else None

            if row:
                out.append({
                    "title": "Face blurring (detector threshold 0.5)",
                    "value": f"{row['recall']:.3f} of faces found | "
                             f"{row['image_leak_rate']:.3f} of photos leak a face | "
                             f"{row['false_redaction_image_rate']:.3f} get a false blur",
                    "note": f"{f['n_faces']} faces in {f['n_images']} public images; "
                            "reference boxes were adjudicated by two raters "
                            "(uncertain boxes excluded)",
                })
        except (KeyError, TypeError, ValueError, StopIteration):
            pass

        return out
    def _wear_stats(self) -> dict:
        """group_id -> last_worn_days (None = never) and times_worn, from the worn log."""
        by_id = {i["item_id"]: i for i in self._items_view()}
        m2g = {m: g["group_id"] for g in self._wardrobe(by_id) for m in g["members"]}
        look_groups = {}
        for lk in self.store.looks():
            gids = [m2g.get(r) for r in lk["item_ids"]]
            if gids and all(gids):
                look_groups[lk["look_id"]] = gids
        last: dict = {}
        count: dict = {}
        for w in self.store.worn(100000):
            for g in look_groups.get(w["look_id"], []):
                count[g] = count.get(g, 0) + 1
                if g not in last or w["day"] > last[g]:
                    last[g] = w["day"]
        today = datetime.now().date()
        return {g: {"last_worn_days": (today - datetime.strptime(d, "%Y-%m-%d").date()).days,
                    "times_worn": count[g]} for g, d in last.items()}

    def outfits(self) -> dict:
        if self.outfit_engine is None:
            return {"status": "unavailable",
                    "reason": "no outfit engine connected (start with --outfit-engine module:function)"}
        wear = self._wear_stats()
        wardrobe = [{"group_id": g["group_id"], "item_ids": g["members"],
                     "garment_class": g["classes"][0] if g["classes"] else None, "classes": g["classes"],
                     "cutout_paths": [str(self.batch / c) for c in g["cutouts"]],
                     "display_cutout": str(self.batch / g["display"]), "partial": g["partial"],
                     **wear.get(g["group_id"], {"last_worn_days": None, "times_worn": 0})}
                    for g in self.state()["wardrobe"]]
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


def make_handler(app: StudioApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "WearWiseStudio/0.2"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json", filename: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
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
            if path == "/api/calendar.ics":
                return self._send(200, app.ics().encode("utf-8"), "text/calendar; charset=utf-8", "wearwise_plan.ics")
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
                    verb = body.get("action")
                    if verb == "delete":
                        out = app.store.delete_look(int(body.get("look_id")))
                    elif verb == "update":
                        out = app.update_look(body.get("look_id"), body.get("title"), body.get("item_ids"),
                                              body.get("occasion", ""))
                    else:
                        out = app.save_look(body.get("title"), body.get("item_ids"), body.get("occasion", ""))
                elif path == "/api/plan":
                    out = app.store.set_plan(body.get("day"), body.get("look_id"), body.get("note", ""))
                elif path == "/api/worn":
                    out = app.store.log_worn(body.get("day"), body.get("look_id"))
                elif path == "/api/autofill":
                    out = app.autofill(body)
                elif path == "/api/plan_clear":
                    out = app.clear_range(body.get("start"), body.get("end"))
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