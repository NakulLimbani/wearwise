"""Score face-detector results against annotated face boxes. Standalone (numpy only); used for BOTH detectors.

GT: COCO JSON (images with id/width/height, annotations with bbox [x, y, w, h]; every annotation is a face).
Results: JSON list of {"image_id": int, "bbox": [x, y, w, h], "score": float}.
At each score threshold:
  precision/recall at IoU >= 0.5 (greedy, highest score first), F1;
  image_miss_rate = share of images WITH faces where at least one face is unmatched;
  false_redaction_image_rate = share of ALL images with at least one unmatched detection;
  coverage_recall = share of faces whose area is covered >= 90% by the union of PADDED detections (the
  redaction boxes actually drawn); image_leak_rate = share of images with faces where any face is not covered;
  recall by face size (sqrt of area: small < 32 px, medium 32-96, large >= 96).
usage: python scripts/score_faces.py --gt faces.coco.json --results results.json [--pad 0.2] [--out scores.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEFAULT_THRESHOLDS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
BUCKETS = (("small", 0.0, 32.0), ("medium", 32.0, 96.0), ("large", 96.0, float("inf")))


def iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def pad_box(b, pad: float, w: float, h: float):
    px, py = b[2] * pad, b[3] * pad
    x1, y1 = max(b[0] - px, 0.0), max(b[1] - py, 0.0)
    x2, y2 = min(b[0] + b[2] + px, float(w)), min(b[1] + b[3] + py, float(h))
    return [x1, y1, x2 - x1, y2 - y1]


def coverage(gt, boxes) -> float:
    x0, y0 = int(np.floor(gt[0])), int(np.floor(gt[1]))
    x1, y1 = int(np.ceil(gt[0] + gt[2])), int(np.ceil(gt[1] + gt[3]))
    if x1 <= x0 or y1 <= y0:
        return 1.0
    arr = np.zeros((y1 - y0, x1 - x0), bool)
    for p in boxes:
        ax1, ay1 = max(int(np.floor(p[0])), x0), max(int(np.floor(p[1])), y0)
        ax2, ay2 = min(int(np.ceil(p[0] + p[2])), x1), min(int(np.ceil(p[1] + p[3])), y1)
        if ax2 > ax1 and ay2 > ay1:
            arr[ay1 - y0 : ay2 - y0, ax1 - x0 : ax2 - x0] = True
    return float(arr.mean())


def _bucket(box) -> str:
    size = float(np.sqrt(box[2] * box[3]))
    return next(n for n, lo, hi in BUCKETS if lo <= size < hi)


def score(gt_path, results, thresholds=DEFAULT_THRESHOLDS, iou_thr: float = 0.5, pad: float = 0.2,
          dump_at: float | None = None) -> dict:
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    imgs = {i["id"]: i for i in gt["images"]}
    gts: dict[int, list] = defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in imgs:
            gts[a["image_id"]].append([float(v) for v in a["bbox"]])
    dets: dict[int, list] = defaultdict(list)
    unknown = 0
    for r in results:
        if r["image_id"] not in imgs:
            unknown += 1
            continue
        dets[r["image_id"]].append(([float(v) for v in r["bbox"]], float(r["score"])))
    n_faces = sum(len(v) for v in gts.values())
    n_img_faces = sum(1 for v in gts.values() if v)
    totals = defaultdict(int)
    for v in gts.values():
        for b in v:
            totals[_bucket(b)] += 1
    rows = []
    misses: list[dict] = []
    if dump_at is not None and dump_at not in thresholds:
        raise ValueError("dump_at must be one of the thresholds")
    for t in thresholds:
        tp = fp = missed_imgs = fp_imgs = leak_imgs = covered = 0
        bucket_tp: dict[str, int] = defaultdict(int)
        for iid, info in imgs.items():
            g = gts.get(iid, [])
            d = sorted((x for x in dets.get(iid, []) if x[1] >= t), key=lambda x: -x[1])
            matched = [False] * len(g)
            n_fp = 0
            for box, _ in d:
                best, bj = 0.0, -1
                for j, gb in enumerate(g):
                    if matched[j]:
                        continue
                    v = iou(box, gb)
                    if v > best:
                        best, bj = v, j
                if bj >= 0 and best >= iou_thr:
                    matched[bj] = True
                else:
                    n_fp += 1
            tp += sum(matched)
            if dump_at is not None and t == dump_at:
                for j, ok in enumerate(matched):
                    if not ok:
                        misses.append({"image_id": iid, "file_name": info.get("file_name"), "bbox": g[j],
                                       "size": _bucket(g[j])})
            fp += n_fp
            fp_imgs += int(n_fp > 0)
            if g and not all(matched):
                missed_imgs += 1
            for j, ok in enumerate(matched):
                if ok:
                    bucket_tp[_bucket(g[j])] += 1
            padded = [pad_box(b, pad, info["width"], info["height"]) for b, _ in d]
            leak = False
            for gb in g:
                if coverage(gb, padded) >= 0.9:
                    covered += 1
                else:
                    leak = True
            leak_imgs += int(leak)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / n_faces if n_faces else None
        rows.append({
            "threshold": t, "tp": tp, "fp": fp, "fn": n_faces - tp,
            "precision": prec, "recall": rec,
            "f1": (2 * prec * rec / (prec + rec)) if prec and rec else None,
            "image_miss_rate": missed_imgs / n_img_faces if n_img_faces else None,
            "false_redaction_image_rate": fp_imgs / len(imgs) if imgs else None,
            "coverage_recall": covered / n_faces if n_faces else None,
            "image_leak_rate": leak_imgs / n_img_faces if n_img_faces else None,
            "recall_by_size": {n: (bucket_tp[n] / totals[n] if totals[n] else None) for n, _, _ in BUCKETS},
        })
    return {"gt": str(gt_path), "n_images": len(imgs), "n_images_with_faces": n_img_faces, "n_faces": n_faces,
            "faces_by_size": dict(totals), "unknown_image_results": unknown, "iou_threshold": iou_thr,
            "pad": pad, "rows": rows, "misses": misses}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--pad", type=float, default=0.2)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    ap.add_argument("--dump-at", type=float, default=None)
    a = ap.parse_args(argv)
    res = score(a.gt, json.loads(a.results.read_text(encoding="utf-8")),
                tuple(float(x) for x in a.thresholds.split(",")), a.iou, a.pad, dump_at=a.dump_at)
    print(f"images {res['n_images']} ({res['n_images_with_faces']} with faces) | faces {res['n_faces']} "
          f"{res['faces_by_size']} | pad {res['pad']}")
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    print("thr    prec   recall  img-miss  false-redact-img  cover-recall  img-leak")
    for r in res["rows"]:
        print(f"{r['threshold']:<5} {f(r['precision']):>6} {f(r['recall']):>7} {f(r['image_miss_rate']):>9} "
              f"{f(r['false_redaction_image_rate']):>17} {f(r['coverage_recall']):>13} {f(r['image_leak_rate']):>9}")
    for m in res["misses"]:
        print("MISSED", m)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())