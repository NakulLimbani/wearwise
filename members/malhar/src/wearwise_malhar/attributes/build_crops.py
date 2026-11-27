"""Build M3 crops and label tables, following the frozen policy (configs/attribute_policy_v1.json).

gt   : one crop per ground-truth garment (cut with its GT mask) -> train / dev / calibration
pred : one crop per GT garment, cut with the PREDICTED mask of its best match (score >= 0.3, mask IoU >= 0.5)
Output: <out>/crops/<ann_id>.png and <out>/labels.csv (y_*, known_oracle_*, known_pred_* per attribute).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from wearwise_malhar.attributes.data import CLASSES, attribute_targets, load_policy, mask_crop
from wearwise_malhar.yolo_seg.multipart_labels import gt_mask


def read_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def header(policy):
    ids = [row["id"] for row in policy["attributes"]]
    return (["ann_id", "image_id", "file_name", "gt_class", "pred_class", "score", "iou"]
            + [f"y_{i}" for i in ids] + [f"known_oracle_{i}" for i in ids] + [f"known_pred_{i}" for i in ids])


def row_for(ann, image, gt_class, pred_class, score, iou, policy):
    y, known_gt = attribute_targets(ann["attribute_ids"], CLASSES[gt_class], policy)
    _, known_pred = attribute_targets([], CLASSES[pred_class], policy)
    return ([ann["id"], image["id"], image["file_name"], CLASSES[gt_class], CLASSES[pred_class], score, iou]
            + y.astype(int).tolist() + known_gt.astype(int).tolist() + known_pred.astype(int).tolist())


def build_gt(canonical, images_dir, out, policy, limit=None):
    data = json.loads(Path(canonical).read_text(encoding="utf-8"))
    index = {p.name: p for p in Path(images_dir).rglob("*.jpg")}
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    (Path(out) / "crops").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    for image in data["images"][:limit]:
        rgb = read_rgb(index[image["file_name"]])
        for ann in anns[image["id"]]:
            mask = gt_mask(ann, image["height"], image["width"])
            if not mask.any():
                skipped += 1
                continue
            Image.fromarray(mask_crop(rgb, mask)).save(Path(out) / "crops" / f"{ann['id']}.png")
            rows.append(row_for(ann, image, ann["category_id"], ann["category_id"], 1.0, 1.0, policy))
    return rows, skipped


def match_one_per_gt(pred_rles, pred_scores, gt_rles, iou_thr):
    """For each GT garment return (pred index, IoU) of its best match with IoU >= iou_thr, else None."""
    if not pred_rles or not gt_rles:
        return {}
    iou = mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles))
    best = {}
    for p in range(len(pred_rles)):
        g = int(np.argmax(iou[p]))
        if iou[p, g] >= iou_thr and (g not in best or (iou[p, g], pred_scores[p]) > (best[g][1], best[g][2])):
            best[g] = (p, float(iou[p, g]), pred_scores[p])
    return {g: (p, v) for g, (p, v, _) in best.items()}


def build_pred(canonical, results, images_dir, out, policy, score_thr=0.3, iou_thr=0.5, limit=None):
    data = json.loads(Path(canonical).read_text(encoding="utf-8"))
    preds = defaultdict(list)
    for r in json.loads(Path(results).read_text(encoding="utf-8")):
        if r["score"] >= score_thr and 0 <= r["category_id"] < len(CLASSES):
            preds[r["image_id"]].append(r)
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    index = {p.name: p for p in Path(images_dir).rglob("*.jpg")}
    (Path(out) / "crops").mkdir(parents=True, exist_ok=True)
    rows = []
    for image in data["images"][:limit]:
        h, w = image["height"], image["width"]
        gts = anns[image["id"]]
        gt_rles = [mask_utils.encode(np.asfortranarray(gt_mask(a, h, w).astype(np.uint8))) for a in gts]
        cand = preds[image["id"]]
        pred_rles = [{"size": r["segmentation"]["size"], "counts": r["segmentation"]["counts"].encode("ascii")}
                     for r in cand]
        matches = match_one_per_gt(pred_rles, [r["score"] for r in cand], gt_rles, iou_thr)
        if not matches:
            continue
        rgb = read_rgb(index[image["file_name"]])
        for g, (p, iou) in matches.items():
            mask = mask_utils.decode(pred_rles[p]).astype(bool)
            if not mask.any():
                continue
            Image.fromarray(mask_crop(rgb, mask)).save(Path(out) / "crops" / f"{gts[g]['id']}.png")
            rows.append(row_for(gts[g], image, gts[g]["category_id"], cand[p]["category_id"], cand[p]["score"], iou, policy))
    return rows


def write_csv(rows, out, policy):
    with open(Path(out) / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header(policy))
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["gt", "pred"])
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--results", help="pred mode: COCO results JSON with RLE masks (YOLO or RF-DETR)")
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (for a quick test)")
    args = ap.parse_args()
    policy = load_policy(args.policy) if args.policy else load_policy()
    if args.mode == "gt":
        rows, skipped = build_gt(args.canonical, args.images, args.out, policy, args.limit)
        print(f"crops: {len(rows)} | empty masks skipped: {skipped}")
    else:
        rows = build_pred(args.canonical, args.results, args.images, args.out, policy,
                          args.score_thr, args.iou_thr, args.limit)
        print(f"crops (one per matched GT garment): {len(rows)}")
    write_csv(rows, args.out, policy)


if __name__ == "__main__":
    main()
