"""Rasterise YOLO-seg polygon label files into a COCO-results JSON (score 1.0) for the label-ceiling diagnostic.

For every image of a canonical GT JSON, reads <labels_dir>/<image stem>.txt (lines: class x1 y1 x2 y2 ...,
normalised coordinates, one polygon per instance), fills each polygon at the ORIGINAL image resolution with
cv2.fillPoly (integer pixel coordinates, no anti-aliasing) and writes a results file for scripts/score_results.py.
Both students use this single rasteriser, so ceilings are comparable.
usage: python scripts/polygons_to_results.py --gt calibration.coco.json --labels labels_dir --out results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils


def polygon_to_mask(coords_norm, height: int, width: int) -> np.ndarray:
    pts = np.asarray(coords_norm, dtype=np.float64).reshape(-1, 2)
    pts[:, 0] *= width
    pts[:, 1] *= height
    pts = np.rint(pts).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
    return mask


def labels_to_results(gt_path, labels_dir, category_id_base: int = 0):
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    results: list[dict] = []
    missing: list[str] = []
    skipped = 0
    for im in gt["images"]:
        f = Path(labels_dir) / f"{Path(im['file_name']).stem}.txt"
        if not f.is_file():
            missing.append(im["file_name"])
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            tok = line.split()
            if not tok:
                continue
            if len(tok) < 7 or (len(tok) - 1) % 2:
                skipped += 1
                continue
            mask = polygon_to_mask([float(v) for v in tok[1:]], im["height"], im["width"])
            if not mask.any():
                skipped += 1
                continue
            rle = mask_utils.encode(np.asfortranarray(mask))
            results.append({
                "image_id": im["id"], "category_id": int(tok[0]) + category_id_base, "score": 1.0,
                "segmentation": {"size": [int(rle["size"][0]), int(rle["size"][1])],
                                 "counts": rle["counts"].decode("ascii")},
            })
    stats = {"images": len(gt["images"]), "images_without_label_file": len(missing),
             "missing_examples": missing[:5], "instances": len(results), "lines_skipped": skipped}
    return results, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--category-id-base", type=int, default=0)
    a = ap.parse_args(argv)
    results, stats = labels_to_results(a.gt, a.labels, a.category_id_base)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results), encoding="utf-8")
    print(stats)
    if stats["images_without_label_file"]:
        print("WARNING: images without a label file contribute no predictions (their garments count as missed)")
    print(f"now score it: python scripts/score_results.py --gt {a.gt} --results {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())