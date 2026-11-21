"""Label-ceiling diagnostic: score the YOLO polygon labels themselves against the canonical masks.

For every ground-truth garment we build the polygon the YOLO export trains on (largest connected component,
same simplification), render it back to a full-resolution mask and write it as a perfect-confidence prediction.
Scoring that file with scripts/score_results.py gives an UPPER BOUND on the mask AP of any model trained on
those labels (the model would still have to reproduce them perfectly; real training adds resampling loss)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from wearwise_nakul.data.masks import decode_segmentation, encode_mask, mask_to_polygon


def build_label_ceiling(gt_json: Path, epsilon: float = 0.5) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    images = {i["id"]: i for i in data["images"]}
    names = {c["id"]: c["name"] for c in data["categories"]}
    results: list[dict[str, Any]] = []
    all_iou: list[float] = []
    per_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"iou": [], "multi": []})
    skipped = 0
    for a in data["annotations"]:
        if a.get("iscrowd", 0):
            continue
        rec = images[a["image_id"]]
        h, w = rec["height"], rec["width"]
        mask = decode_segmentation(a["segmentation"], h, w)
        poly = mask_to_polygon(mask, epsilon)
        if poly.points is None or len(poly.points) < 3:
            skipped += 1  # the YOLO export would skip this garment too
            continue
        fill = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fill, [poly.points.astype(np.int32).reshape(-1, 1, 2)], 1)
        results.append({"image_id": a["image_id"], "category_id": a["category_id"], "score": 1.0,
                        "segmentation": encode_mask(fill)})
        name = names[a["category_id"]]
        per_cat[name]["iou"].append(poly.iou)
        per_cat[name]["multi"].append(float(poly.n_components > 1))
        all_iou.append(poly.iou)
    arr = np.array(all_iou) if all_iou else np.array([0.0])
    summary = {
        "gt": str(gt_json),
        "n_instances": len(results),
        "n_skipped_no_polygon": skipped,
        "n_multi_component": int(sum(sum(v["multi"]) for v in per_cat.values())),
        "polygon_epsilon": epsilon,
        "polygon_vs_mask_iou": {"mean": float(arr.mean()), "p05": float(np.percentile(arr, 5)),
                                "min": float(arr.min())},
        "by_category": {
            k: {"n": len(v["iou"]), "multi_component_share": float(np.mean(v["multi"])),
                "mean_polygon_iou": float(np.mean(v["iou"]))}
            for k, v in sorted(per_cat.items())
        },
    }
    return results, summary