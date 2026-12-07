"""Write a faces-free, background-free copy of an instance set for GPU experiments: for every instance only the
garment pixels (cropped to the mask box + 5 %, neutral grey elsewhere) and its mask are written.
usage: python scripts/make_garment_only_set.py --instances instances_candidate.csv --root personal_photos --out garment_only_set"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

NEUTRAL = (124, 116, 104)
COLUMNS = ["instance_id", "photo_path", "contributor_id", "garment_id", "photo_type", "photo_id", "mask_path", "group"]


def main(argv=None) -> int:
    from wearwise_nakul.retrieval.crops import bbox_from_mask
    from wearwise_nakul.retrieval.dataset import load_instances_csv, load_mask, load_rgb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    (a.out / "mask").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    for r in load_instances_csv(a.instances):
        if not r.mask_path:
            skipped += 1
            continue
        img = load_rgb(a.root, r.photo_path)
        mask = load_mask(a.root, r.mask_path, img.shape[:2])
        box = bbox_from_mask(mask)
        if box is None:
            skipped += 1
            continue
        x1, y1, x2, y2 = box
        pw, ph = int(round((x2 - x1) * 0.05)), int(round((y2 - y1) * 0.05))
        x1, y1, x2, y2 = max(x1 - pw, 0), max(y1 - ph, 0), min(x2 + pw, img.shape[1]), min(y2 + ph, img.shape[0])
        crop, m = img[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2]
        crop[~m] = NEUTRAL
        Image.fromarray(crop).save(a.out / "img" / f"{r.instance_id}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(a.out / "mask" / f"{r.instance_id}.png")
        rows.append({"instance_id": r.instance_id, "photo_path": f"img/{r.instance_id}.png",
                     "contributor_id": r.contributor_id, "garment_id": r.garment_id, "photo_type": r.photo_type,
                     "photo_id": r.photo_id, "mask_path": f"mask/{r.instance_id}.png", "group": r.group or ""})
    with open(a.out / "instances.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} garment crops written to {a.out} ({skipped} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())