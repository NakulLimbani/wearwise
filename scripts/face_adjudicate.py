"""Adjudicate disagreements between two face-box references (e.g. detector-assisted vs blind) without bias.
Boxes are shown WITHOUT their source and without detector scores.
  python scripts/face_adjudicate.py sheets --assisted A.coco.json --blind B.coco.json --images DIR --out OUT [--per-sheet 20]
      -> OUT/sheet_01.jpg ..., OUT/decisions_template.csv (box_id,decision), OUT/key.json (do not open while deciding)
  fill 'decision' with face | not_face | unsure (look at the sheets only; 'unsure' boxes are dropped)
  python scripts/face_adjudicate.py apply --blind B.coco.json --key OUT/key.json --decisions filled.csv --out adjudicated.coco.json
Agreed boxes (IoU >= 0.5) are kept using the blind box; disputed boxes are kept only if decided 'face'; overlapping kept
boxes (IoU >= 0.3) count once. Both files must use the same image ids (see scripts/rekey_coco.py)."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

TILE, COLS = 200, 5
DECISIONS = ("face", "not_face", "unsure")


def iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(a_boxes, b_boxes, thr: float = 0.5):
    """Greedy one-to-one matching by IoU. Returns (pairs [(i, j)], unmatched a indices, unmatched b indices)."""
    cands = sorted(((iou(a, b), i, j) for i, a in enumerate(a_boxes) for j, b in enumerate(b_boxes)), reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs = []
    for v, i, j in cands:
        if v < thr:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j))
    return (sorted(pairs), [i for i in range(len(a_boxes)) if i not in used_a],
            [j for j in range(len(b_boxes)) if j not in used_b])


def _tile(img: Image.Image, box, label: str) -> Image.Image:
    x, y, w, h = box
    side = int(max(max(w, h) * 2.2, 96))
    x0, y0 = int(x + w / 2 - side / 2), int(y + h / 2 - side / 2)
    tile = img.crop((x0, y0, x0 + side, y0 + side)).resize((TILE, TILE))
    s = TILE / side
    d = ImageDraw.Draw(tile)
    d.rectangle([(x - x0) * s, (y - y0) * s, (x + w - x0) * s, (y + h - y0) * s], outline=(255, 60, 60), width=2)
    d.rectangle([0, 0, 44, 14], fill=(0, 0, 0))
    d.text((3, 1), label, fill=(255, 255, 255))
    return tile


def build(assisted: Path, blind: Path, images_dir: Path, out_dir: Path, per_sheet: int = 20, seed: int = 0) -> dict:
    a = json.loads(Path(assisted).read_text(encoding="utf-8"))
    b = json.loads(Path(blind).read_text(encoding="utf-8"))
    files = {im["id"]: im["file_name"] for im in b["images"]}
    boxes_a: dict = defaultdict(list)
    boxes_b: dict = defaultdict(list)
    for x in a["annotations"]:
        boxes_a[x["image_id"]].append([float(v) for v in x["bbox"]])
    for x in b["annotations"]:
        boxes_b[x["image_id"]].append([float(v) for v in x["bbox"]])
    agreed, items = [], []
    for iid in sorted(files):
        pairs, only_a, only_b = match(boxes_a[iid], boxes_b[iid])
        agreed += [{"image_id": iid, "bbox": boxes_b[iid][j]} for _, j in pairs]
        items += [{"source": "assisted", "image_id": iid, "bbox": boxes_a[iid][i]} for i in only_a]
        items += [{"source": "blind", "image_id": iid, "bbox": boxes_b[iid][j]} for j in only_b]
    random.Random(seed).shuffle(items)
    for n, it in enumerate(items, 1):
        it["box_id"] = f"F{n:03d}"
        it["file_name"] = files[it["image_id"]]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    sheets = 0
    for s0 in range(0, len(items), per_sheet):
        chunk = items[s0:s0 + per_sheet]
        canvas = Image.new("RGB", (COLS * TILE, ((len(chunk) + COLS - 1) // COLS) * TILE), (30, 30, 30))
        for k, it in enumerate(chunk):
            iid = it["image_id"]
            if iid not in cache:
                with Image.open(Path(images_dir) / Path(it["file_name"]).name) as im:
                    cache[iid] = ImageOps.exif_transpose(im).convert("RGB")
            canvas.paste(_tile(cache[iid], it["bbox"], it["box_id"]), ((k % COLS) * TILE, (k // COLS) * TILE))
        sheets += 1
        canvas.save(out_dir / f"sheet_{sheets:02d}.jpg", quality=90)
    with open(out_dir / "decisions_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["box_id", "decision"])
        for it in items:
            w.writerow([it["box_id"], ""])
    (out_dir / "key.json").write_text(json.dumps({"agreed": agreed, "items": items}), encoding="utf-8")
    return {"agreed": len(agreed), "to_adjudicate": len(items), "sheets": sheets}


def apply(blind: Path, key: Path, decisions: Path, out: Path) -> dict:
    k = json.loads(Path(key).read_text(encoding="utf-8"))
    with open(decisions, newline="", encoding="utf-8") as f:
        dec = {r["box_id"].strip(): (r["decision"] or "").strip().lower() for r in csv.DictReader(f)}
    ids = [it["box_id"] for it in k["items"]]
    bad = sorted(i for i in ids if dec.get(i) not in DECISIONS)
    if bad:
        raise ValueError(f"{len(bad)} boxes have no valid decision (face / not_face / unsure), e.g. {bad[:5]}")
    order = {"blind": 0, "assisted": 1}
    disputed = sorted((it for it in k["items"] if dec[it["box_id"]] == "face"), key=lambda it: order[it["source"]])
    kept: list[dict] = [{"image_id": a["image_id"], "bbox": a["bbox"]} for a in k["agreed"]]
    for it in disputed:
        if all(c["image_id"] != it["image_id"] or iou(c["bbox"], it["bbox"]) < 0.3 for c in kept):
            kept.append({"image_id": it["image_id"], "bbox": it["bbox"]})
    coco = json.loads(Path(blind).read_text(encoding="utf-8"))
    coco["annotations"] = [{"id": n, "image_id": a["image_id"], "category_id": 1, "bbox": a["bbox"],
                            "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0} for n, a in enumerate(kept, 1)]
    coco["categories"] = [{"id": 1, "name": "face"}]
    Path(out).write_text(json.dumps(coco), encoding="utf-8")
    return {"agreed": len(k["agreed"]), **{s: sum(1 for i in ids if dec[i] == s) for s in DECISIONS},
            "total_faces": len(kept)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sheets")
    p.add_argument("--assisted", type=Path, required=True)
    p.add_argument("--blind", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-sheet", type=int, default=20)
    p = sub.add_parser("apply")
    p.add_argument("--blind", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = (build(a.assisted, a.blind, a.images, a.out, a.per_sheet) if a.cmd == "sheets"
           else apply(a.blind, a.key, a.decisions, a.out))
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())