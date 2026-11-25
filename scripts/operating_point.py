"""Detection operating point from a COCO-style results file (mask IoU >= 0.5, class-aware greedy matching).

Per score threshold: TP/FP/FN, precision, recall, F1, class-agnostic recall, proposals per image, and a breakdown of
false positives into duplicate (same-class GT already matched), wrong class (another class matches that GT) and
spurious. --dedupe-iou X drops a lower-scoring mask whose mask IoU with a kept higher-scoring mask is >= X
(across classes), which removes the same garment proposed under two labels.
usage: python scripts/operating_point.py --gt calibration.coco.json --results results.json [--dedupe-iou 0.9]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

DEFAULT_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def analyse(gt_path, results, thresholds=DEFAULT_THRESHOLDS, dedupe_iou=None, iou_thr: float = 0.5) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(gt_path))
    tmin = min(thresholds)
    by_img: dict[int, list] = defaultdict(list)
    for r in results:
        if r["image_id"] in coco.imgs and float(r["score"]) >= tmin:
            by_img[r["image_id"]].append(r)
    totals = {t: Counter() for t in thresholds}
    n_gt = 0
    img_ids = sorted(coco.getImgIds())
    for iid in img_ids:
        gts = [a for a in coco.imgToAnns[iid] if not a.get("iscrowd", 0)]
        n_gt += len(gts)
        preds = sorted(by_img.get(iid, []), key=lambda r: -float(r["score"]))
        if dedupe_iou is not None and len(preds) > 1:
            rles = [p["segmentation"] for p in preds]
            m = np.asarray(mask_utils.iou(rles, rles, [0] * len(rles)))
            keep: list[int] = []
            for i in range(len(preds)):
                if all(m[i, j] < dedupe_iou for j in keep):
                    keep.append(i)
            preds = [preds[i] for i in keep]
        g_cls = [a["category_id"] for a in gts]
        if gts and preds:
            iou = np.asarray(mask_utils.iou([p["segmentation"] for p in preds],
                                            [coco.annToRLE(a) for a in gts], [0] * len(gts)))
        else:
            iou = np.zeros((len(preds), len(gts)))
        scores = np.array([float(p["score"]) for p in preds])
        cats = [int(p["category_id"]) for p in preds]
        for t in thresholds:
            c = totals[t]
            matched = [False] * len(gts)
            covered = [False] * len(gts)
            n_sel = 0
            for i in np.nonzero(scores >= t)[0]:
                n_sel += 1
                best, bj = 0.0, -1
                for j in range(len(gts)):
                    v = float(iou[i, j])
                    if v >= iou_thr:
                        covered[j] = True
                        if not matched[j] and g_cls[j] == cats[i] and v > best:
                            best, bj = v, j
                if bj >= 0:
                    matched[bj] = True
                    c["tp"] += 1
                else:
                    c["fp"] += 1
                    same = any(g_cls[j] == cats[i] and iou[i, j] >= iou_thr for j in range(len(gts)))
                    other = any(g_cls[j] != cats[i] and iou[i, j] >= iou_thr for j in range(len(gts)))
                    c["fp_duplicate" if same else ("fp_wrong_class" if other else "fp_spurious")] += 1
            c["fn"] += matched.count(False)
            c["n_pred"] += n_sel
            c["covered"] += sum(covered)
    rows = []
    for t in thresholds:
        c = totals[t]
        tp, fp = c["tp"], c["fp"]
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / n_gt if n_gt else None
        rows.append({
            "threshold": t, "tp": tp, "fp": fp, "fn": c["fn"], "precision": prec, "recall": rec,
            "f1": (2 * prec * rec / (prec + rec)) if prec and rec else None,
            "class_agnostic_recall": c["covered"] / n_gt if n_gt else None,
            "proposals_per_image": c["n_pred"] / len(img_ids) if img_ids else None,
            "fp_duplicate": c["fp_duplicate"], "fp_wrong_class": c["fp_wrong_class"],
            "fp_spurious": c["fp_spurious"],
        })
    return {"gt": str(gt_path), "n_images": len(img_ids), "n_gt": n_gt, "iou_threshold": iou_thr,
            "dedupe_iou": dedupe_iou, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    ap.add_argument("--dedupe-iou", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args(argv)
    if "final_eval" in a.gt.name and not a.confirm_final:
        print("REFUSED: final_eval is for one final run after the threshold is frozen (add --confirm-final).")
        return 2
    res = analyse(a.gt, json.loads(a.results.read_text(encoding="utf-8")),
                  tuple(float(x) for x in a.thresholds.split(",")), a.dedupe_iou)
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    print(f"images {res['n_images']} | GT garments {res['n_gt']} | dedupe IoU {res['dedupe_iou']}")
    print("thr   prec  recall    F1  agn-recall  props/img   TP    FP    FN  (dup/wrongcls/spurious)")
    for r in res["rows"]:
        print(f"{r['threshold']:<5} {f(r['precision']):>5} {f(r['recall']):>7} {f(r['f1']):>6} "
              f"{f(r['class_agnostic_recall']):>11} {f(r['proposals_per_image']):>10} {r['tp']:>5} {r['fp']:>5} "
              f"{r['fn']:>5}  ({r['fp_duplicate']}/{r['fp_wrong_class']}/{r['fp_spurious']})")
    best = max((r for r in res["rows"] if r["f1"] is not None), key=lambda r: r["f1"], default=None)
    if best:
        print(f"max-F1 threshold: {best['threshold']} (F1 {best['f1']:.3f})")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())