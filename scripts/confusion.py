"""Class confusion at an operating point. For each GT garment: the class of the highest-scoring prediction
(score >= thr) whose mask IoU with it is >= 0.5; 'none' when nothing overlaps. Descriptive only: never tune on it.
usage: python scripts/confusion.py --gt calibration.coco.json --results results.json [--thr 0.3] [--out confusion.json]"""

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


def confusion(gt_path, results, thr: float = 0.3, iou_thr: float = 0.5) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(gt_path))
    names = {c["id"]: c["name"] for c in coco.dataset["categories"]}
    by_img: dict[int, list] = defaultdict(list)
    for r in results:
        if r["image_id"] in coco.imgs and float(r["score"]) >= thr and int(r["category_id"]) in names:
            by_img[r["image_id"]].append(r)
    table = {n: Counter() for n in names.values()}
    for iid in coco.getImgIds():
        gts = [a for a in coco.imgToAnns[iid] if not a.get("iscrowd", 0)]
        preds = by_img.get(iid, [])
        if not gts:
            continue
        iou = None
        if preds:
            iou = np.asarray(mask_utils.iou([p["segmentation"] for p in preds],
                                            [coco.annToRLE(a) for a in gts], [0] * len(gts)))
        for j, a in enumerate(gts):
            best, label = -1.0, "none"
            for i, p in enumerate(preds):
                if iou[i, j] >= iou_thr and float(p["score"]) > best:
                    best, label = float(p["score"]), names[int(p["category_id"])]
            table[names[a["category_id"]]][label] += 1
    return {k: dict(v) for k, v in table.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args(argv)
    if "final_eval" in a.gt.name and not a.confirm_final:
        print("REFUSED: final_eval is for the single final run; this analysis is descriptive only (--confirm-final).")
        return 2
    table = confusion(a.gt, json.loads(a.results.read_text(encoding="utf-8")), a.thr)
    cols = sorted({c for row in table.values() for c in row} | set(table))
    print(f"GT class -> predicted class at score >= {a.thr} (mask IoU >= 0.5); counts, then share of that GT class")
    print(f"{'GT class':<11}{'n':>5}  " + " ".join(f"{c[:9]:>9}" for c in cols))
    for k, row in table.items():
        n = sum(row.values())
        print(f"{k:<11}{n:>5}  " + " ".join(f"{row.get(c, 0) / n:9.2f}" if n else f"{'-':>9}" for c in cols))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(table, indent=1), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())