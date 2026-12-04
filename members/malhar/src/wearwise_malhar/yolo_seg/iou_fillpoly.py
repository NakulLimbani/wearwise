"""Polygon-vs-mask IoU of the current and the joined (multi-part) labels with Nakul's rasteriser (cv2.fillPoly, integer pixels).

Needs OpenCV (cv2). python -m wearwise_malhar.yolo_seg.iou_fillpoly --canonical-dir CANONICAL --export-dir EXPORT_FULL --out report.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from wearwise_malhar.attributes.data import CLASSES
from wearwise_malhar.yolo_seg.multipart_labels import (
    gt_mask,
    iou,
    join_rings,
    rings_from_segmentation,
)


def fill(points, h, w):
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32).reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def records(canonical_json, labels_dir):
    data = json.loads(Path(canonical_json).read_text(encoding="utf-8"))
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    out = []
    for im in data["images"]:
        h, w = im["height"], im["width"]
        lines = (Path(labels_dir) / (Path(im["file_name"]).stem + ".txt")).read_text(encoding="utf-8").splitlines()
        for line, ann in zip([ln for ln in lines if ln.strip()], anns[im["id"]]):
            truth = gt_mask(ann, h, w)
            old = fill(np.asarray(line.split()[1:], float).reshape(-1, 2) * np.array([w, h]), h, w)
            rings = rings_from_segmentation(ann["segmentation"])
            new = fill(join_rings(rings), h, w) if len(rings) > 1 else old
            out.append({"class": ann["category_id"], "multipart": len(rings) > 1,
                        "old": iou(old, truth), "new": iou(new, truth)})
    return out


def summarize(recs):
    def stats(rows, key):
        v = np.array([r[key] for r in rows])
        return {"n": len(v), "mean": round(float(v.mean()), 4), "p05": round(float(np.percentile(v, 5)), 4),
                "min": round(float(v.min()), 4)}
    multi = [r for r in recs if r["multipart"]]
    return {"all": {"old": stats(recs, "old"), "joined": stats(recs, "new")},
            "multipart_only": {"old": stats(multi, "old"), "joined": stats(multi, "new")},
            "per_class": {CLASSES[c]: {"n": sum(r["class"] == c for r in recs),
                                       "old_mean": round(float(np.mean([r["old"] for r in recs if r["class"] == c])), 4),
                                       "joined_mean": round(float(np.mean([r["new"] for r in recs if r["class"] == c])), 4)}
                          for c in range(len(CLASSES))}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canonical-dir", required=True, type=Path)
    ap.add_argument("--export-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    recs = (records(a.canonical_dir / "train.coco.json", a.export_dir / "labels" / "train")
            + records(a.canonical_dir / "dev.coco.json", a.export_dir / "labels" / "val"))
    report = {"rasteriser": "cv2.fillPoly, integer pixel coordinates, original resolution", "split": "train+dev",
              **summarize(recs)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("all", "multipart_only")}, indent=1))


if __name__ == "__main__":
    main()
