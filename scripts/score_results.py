"""Score COCO-style instance-segmentation results against a canonical WearWise split.

Standalone (pycocotools only) so Nakul and Malhar use the SAME metric code.

Results file = JSON list of
  {"image_id": int, "category_id": int, "score": float,
   "segmentation": {"size": [h, w], "counts": "<compressed COCO RLE string>"},
   "bbox": [x, y, w, h]  (optional; derived from the mask when absent)}
image_id = the "id" of the image in the canonical JSON; category_id = class index (0..7 in fashionpedia-v1).
Masks must be at ORIGINAL image resolution (size == [height, width] of the canonical image record).

usage: python scripts/score_results.py --gt <split>.coco.json --results results.json [--out scores.json]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

STATS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
         "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def _eval(gt: COCO, results: list[dict], iou_type: str, img_ids: list[int], use_cats: bool = True):
    if not results:
        return {n: 0.0 for n in STATS}, {}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes([dict(r) for r in results])
        ev = COCOeval(gt, dt, iou_type)
        ev.params.imgIds = img_ids
        ev.params.useCats = 1 if use_cats else 0
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    stats = {n: float(v) for n, v in zip(STATS, ev.stats, strict=True)}
    per_cat: dict[str, float | None] = {}
    if use_cats:
        prec = ev.eval["precision"]
        for k, cid in enumerate(ev.params.catIds):
            p = prec[:, :, k, 0, 2]
            p = p[p > -1]
            per_cat[gt.cats[cid]["name"]] = float(p.mean()) if p.size else None
    return stats, per_cat


def score(gt_path: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    img_ids = sorted(gt.getImgIds())
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    segm_res: list[dict] = []
    bbox_res: list[dict] = []
    unknown_image = size_mismatch = unknown_category = 0
    for r in results:
        img = gt.imgs.get(r["image_id"])
        if img is None:
            unknown_image += 1
            continue
        seg = r["segmentation"]
        size = [int(seg["size"][0]), int(seg["size"][1])]
        if size != [img["height"], img["width"]]:
            size_mismatch += 1
            continue
        cid = int(r["category_id"])
        if cid not in names:
            unknown_category += 1  # typically a 0/1-based class-id off-by-one
        rle = {"size": size, "counts": seg["counts"]}
        bbox = r.get("bbox") or [float(v) for v in mask_utils.toBbox(rle)]
        sc = float(r["score"])
        # separate lists: loadRes overwrites 'segmentation' when 'bbox' is present
        segm_res.append({"image_id": r["image_id"], "category_id": cid, "score": sc, "segmentation": rle})
        bbox_res.append({"image_id": r["image_id"], "category_id": cid, "score": sc,
                         "bbox": [float(v) for v in bbox]})
    bbox_stats, _ = _eval(gt, bbox_res, "bbox", img_ids)
    segm_stats, per_cat = _eval(gt, segm_res, "segm", img_ids)
    agnostic, _ = _eval(gt, segm_res, "segm", img_ids, use_cats=False)
    counts = Counter(names[a["category_id"]] for a in gt.dataset["annotations"] if not a.get("iscrowd", 0))
    return {
        "gt": str(gt_path),
        "images_in_gt": len(img_ids),
        "n_gt_instances": sum(counts.values()),
        "gt_instances_per_class": dict(counts),
        "n_predictions": len(segm_res),
        "unknown_category_results": unknown_category,
        "size_mismatch_results": size_mismatch,
        "unknown_image_results": unknown_image,
        "bbox": bbox_stats,
        "segm": segm_stats,
        "segm_per_category_AP": per_cat,
        "segm_class_agnostic": agnostic,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--confirm-final", action="store_true")
    args = ap.parse_args(argv)
    if "final_eval" in args.gt.name and not args.confirm_final:
        print("REFUSED: final_eval is for the single final evaluation after models/thresholds are frozen. "
              "Re-run with --confirm-final only then.", file=sys.stderr)
        return 2
    results = json.loads(args.results.read_text(encoding="utf-8"))
    out = score(args.gt, results)
    print(f"images {out['images_in_gt']} | GT garments {out['n_gt_instances']} | predictions scored {out['n_predictions']}")
    for key in ("unknown_category_results", "size_mismatch_results", "unknown_image_results"):
        if out[key]:
            print(f"WARNING: {key} = {out[key]} (these results were ignored or can never match)")
    print(f"mask AP {out['segm']['AP']:.4f}  AP50 {out['segm']['AP50']:.4f}  AP75 {out['segm']['AP75']:.4f}"
          f" | box AP {out['bbox']['AP']:.4f} | class-agnostic mask AP {out['segm_class_agnostic']['AP']:.4f}")
    for k, v in out["segm_per_category_AP"].items():
        print(f"  {k:10s} AP={'n/a' if v is None else round(v, 4)}  garments={out['gt_instances_per_class'].get(k, 0)}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())