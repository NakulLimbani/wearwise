"""Compare two face detectors by file name on the contributor photos.
No face ground truth exists for these photos, so this measures COSTS and AGREEMENT, not accuracy:
  garment-only photos (flat + hanger; assumes no person is in them): photos with a detection = false blurs,
  regions, mean blurred-area share (padded boxes);
  worn photos: photos with >= 1 detection (NOT recall: a worn photo may legitimately show no face) and which fired.
Results files: JSON list of {"file_name", "width", "height", "bbox": [x, y, w, h], "score"}; spec = path@min_score.
usage: python scripts/face_by_name.py --images DIR --a yunet.json@0.5 --b mediapipe.json@0.5 [--pad 0.4] [--out o.json]"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PAT = re.compile(r"^C\d+_G\d+_(worn|flat|hanger)_s\d+_\d+\.(jpg|jpeg|png)$", re.IGNORECASE)


def kind(name: str):
    m = PAT.match(name)
    if not m:
        return None
    return "worn" if m.group(1).lower() == "worn" else "garment"


def iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def share(boxes, w: int, h: int, pad: float) -> float:
    m = np.zeros((h, w), bool)
    for x, y, bw, bh in boxes:
        x1, y1 = max(int(np.floor(x - bw * pad)), 0), max(int(np.floor(y - bh * pad)), 0)
        x2, y2 = min(int(np.ceil(x + bw * (1 + pad))), w), min(int(np.ceil(y + bh * (1 + pad))), h)
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = True
    return float(m.mean())


def load(spec: str):
    path, _, thr = spec.rpartition("@")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    boxes: dict = defaultdict(list)
    dims: dict = {}
    for r in rows:
        dims[r["file_name"]] = (int(r["width"]), int(r["height"]))
        if float(r["score"]) >= float(thr):
            boxes[r["file_name"]].append([float(v) for v in r["bbox"]])
    return boxes, dims


def merge(*sets) -> dict:
    out: dict = defaultdict(list)
    for s in sets:
        for name, bl in s.items():
            for b in bl:
                if all(iou(b, k) < 0.5 for k in out[name]):
                    out[name].append(b)
    return out


def compare(images: Path, a_spec: str, b_spec: str, pad: float = 0.4) -> dict:
    names = sorted(p.name for p in Path(images).iterdir() if p.is_file() and kind(p.name))
    (ba, da), (bb, db) = load(a_spec), load(b_spec)
    dims = {**da, **db}
    sets = {"A": ba, "B": bb, "union": merge(ba, bb)}
    g = [n for n in names if kind(n) == "garment"]
    w = [n for n in names if kind(n) == "worn"]
    out: dict = {"n_garment_photos": len(g), "n_worn_photos": len(w), "pad": pad, "sources": {}}
    for key, boxes in sets.items():
        hit = [n for n in g if boxes.get(n)]
        out["sources"][key] = {
            "garment_photos_with_detection": len(hit),
            "garment_photo_share": len(hit) / len(g) if g else None,
            "garment_regions": sum(len(boxes[n]) for n in hit),
            "garment_mean_blurred_area": (sum(share(boxes[n], *dims[n], pad) for n in hit) / len(g)) if g else None,
            "worn_photos_with_detection": sum(1 for n in w if boxes.get(n)),
        }
    a_hit, b_hit = {n for n in w if ba.get(n)}, {n for n in w if bb.get(n)}
    out["worn_overlap"] = {"both": len(a_hit & b_hit), "only_a": len(a_hit - b_hit), "only_b": len(b_hit - a_hit),
                           "neither": len(set(w) - a_hit - b_hit)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pad", type=float, default=0.5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    r = compare(a.images, a.a, a.b, a.pad)
    print(f"{r['n_garment_photos']} garment-only photos, {r['n_worn_photos']} worn photos, pad {r['pad']}")
    print("source  garment-only photos with a detection   regions   mean blurred area   worn photos with a detection")
    for k, s in r["sources"].items():
        print(f"{k:<7} {s['garment_photos_with_detection']:>4} ({s['garment_photo_share']:.3f}){s['garment_regions']:>20}"
              f"{s['garment_mean_blurred_area']:>18.4f}{s['worn_photos_with_detection']:>22}")
    print("worn photos: ", r["worn_overlap"])
    if a.out:
        a.out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())