"""Model-agnostic COCO evaluation (box + mask AP) against the canonical references."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from wearwise_nakul.data.masks import encode_mask
from wearwise_nakul.seg.types import RawPrediction

logger = logging.getLogger(__name__)
STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def _coco_eval(coco_gt: COCO, results: list[dict], iou_type: str, img_ids: list[int], use_cats: bool = True):
    if not results:
        return {n: 0.0 for n in STAT_NAMES}, {}
    dt = coco_gt.loadRes([dict(r) for r in results])
    ev = COCOeval(coco_gt, dt, iou_type)
    ev.params.imgIds = img_ids
    ev.params.useCats = 1 if use_cats else 0
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stats = {n: float(v) for n, v in zip(STAT_NAMES, ev.stats, strict=True)}
    per_cat: dict[str, float | None] = {}
    if use_cats:
        prec = ev.eval["precision"]
        for k, cid in enumerate(ev.params.catIds):
            p = prec[:, :, k, 0, 2]
            p = p[p > -1]
            per_cat[coco_gt.cats[cid]["name"]] = float(p.mean()) if p.size else None
    return stats, per_cat


def infer_class_offset(confusion: dict[int, dict[int, int]]) -> dict[str, Any]:
    """Which offset d makes (pred_class - d) == gt_class best? Diagnoses 0/1-based label handling."""
    total = sum(sum(r.values()) for r in confusion.values())
    if total == 0:
        return {"best_offset": None, "accuracy_by_offset": {}, "matched_gt": 0}
    acc = {}
    for d in (-1, 0, 1):
        correct = sum(c for g, row in confusion.items() for p, c in row.items() if int(p) - d == int(g))
        acc[d] = correct / total
    return {"best_offset": max(acc, key=acc.get), "accuracy_by_offset": acc, "matched_gt": total}


def evaluate_coco(
    gt_json: Path,
    image_ids: list[int] | None,
    load_image: Callable[[dict], np.ndarray],
    predict: Callable[[np.ndarray], list[RawPrediction]],
    *,
    category_id_base: int,
    operating_threshold: float = 0.3,
    results_out: Path | None = None,
) -> dict[str, Any]:
    coco = COCO(str(gt_json))
    ids = sorted(image_ids) if image_ids is not None else sorted(coco.getImgIds())
    segm_res: list[dict] = []
    bbox_res: list[dict] = []
    per_image: dict[int, list[tuple[int, float, dict]]] = {}
    latencies: list[float] = []
    evaluated: list[int] = []
    size_mismatch = 0
    for iid in tqdm(ids, desc="predict"):
        rec = coco.imgs[iid]
        img = load_image(rec)
        if img.shape[:2] != (rec["height"], rec["width"]):
            size_mismatch += 1
            continue
        t0 = time.perf_counter()
        preds = predict(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        evaluated.append(iid)
        per_image[iid] = []
        for p in preds:
            rle = encode_mask(p.mask)
            x1, y1, x2, y2 = p.box_xyxy
            cid = int(p.class_index) + category_id_base
            # separate lists: loadRes would overwrite 'segmentation' if 'bbox' were present
            segm_res.append({"image_id": iid, "category_id": cid, "score": float(p.score), "segmentation": rle})
            bbox_res.append({"image_id": iid, "category_id": cid, "score": float(p.score),
                             "bbox": [x1, y1, x2 - x1, y2 - y1]})
            per_image[iid].append((int(p.class_index), float(p.score), rle))

    if results_out is not None:
        merged = [{**s, "bbox": b["bbox"]} for s, b in zip(segm_res, bbox_res, strict=True)]
        Path(results_out).write_text(json.dumps(merged), encoding="utf-8")
    
    bbox_stats, _ = _coco_eval(coco, bbox_res, "bbox", evaluated)
    segm_stats, segm_per_cat = _coco_eval(coco, segm_res, "segm", evaluated)
    agn_stats, _ = _coco_eval(coco, segm_res, "segm", evaluated, use_cats=False)

    n_gt = missed = missed_agn = 0
    confusion: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for iid in evaluated:
        gts = [a for a in coco.imgToAnns[iid] if not a.get("iscrowd", 0)]
        if not gts:
            continue
        n_gt += len(gts)
        dts = [d for d in per_image[iid] if d[1] >= operating_threshold]
        if not dts:
            missed += len(gts)
            missed_agn += len(gts)
            continue
        ious = np.asarray(mask_utils.iou([d[2] for d in dts], [coco.annToRLE(a) for a in gts], [0] * len(gts)))
        for j, a in enumerate(gts):
            g_cls = a["category_id"] - category_id_base
            ok = ious[:, j] >= 0.5
            if not ok.any():
                missed += 1
                missed_agn += 1
                continue
            best = int(np.argmax(np.where(ok, ious[:, j], -1.0)))
            confusion[g_cls][dts[best][0]] += 1
            if not any(ok[k] and dts[k][0] == g_cls for k in range(len(dts))):
                missed += 1
    confusion_plain = {int(g): {int(p): int(c) for p, c in row.items()} for g, row in confusion.items()}
    lat = np.array(latencies) if latencies else np.array([0.0])
    return {
        "images_requested": len(ids),
        "images_evaluated": len(evaluated),
        "size_mismatch_skipped": size_mismatch,
        "n_gt_instances": n_gt,
        "n_predictions": len(segm_res),
        "operating_threshold": operating_threshold,
        "bbox": bbox_stats,
        "segm": segm_stats,
        "segm_per_category_AP": segm_per_cat,
        "segm_class_agnostic": agn_stats,
        "missed_garment_rate": (missed / n_gt) if n_gt else None,
        "missed_garment_rate_class_agnostic": (missed_agn / n_gt) if n_gt else None,
        "confusion_gt_to_pred": confusion_plain,
        "inferred_class_offset": infer_class_offset(confusion_plain),
        "predict_latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                               "n": len(latencies), "note": "includes first-call warmup; use gate CPU benchmark for deployment"},
    }