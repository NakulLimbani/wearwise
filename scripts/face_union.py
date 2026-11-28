"""Union of two face detectors ("blur if either fires"): keep detections of A with score >= thr-a and of B with
score >= thr-b, drop duplicates (IoU >= nms), write all with score 1.0 so scripts/score_faces.py can score them
with --thresholds 0.5.
usage: python scripts/face_union.py --a yunet.json --thr-a 0.5 --b mediapipe.json --thr-b 0.5 --out union.json"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def union(a, b, thr_a: float, thr_b: float, nms: float = 0.5) -> list[dict]:
    boxes = [(r["image_id"], [float(v) for v in r["bbox"]], float(r["score"])) for r in a if float(r["score"]) >= thr_a]
    boxes += [(r["image_id"], [float(v) for v in r["bbox"]], float(r["score"])) for r in b if float(r["score"]) >= thr_b]
    boxes.sort(key=lambda t: -t[2])
    kept: list = []
    for iid, bb, sc in boxes:
        if all(k[0] != iid or iou(k[1], bb) < nms for k in kept):
            kept.append((iid, bb, sc))
    return [{"image_id": i, "bbox": bb, "score": 1.0} for i, bb, _ in kept]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--thr-a", type=float, required=True)
    ap.add_argument("--thr-b", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = union(json.loads(a.a.read_text(encoding="utf-8")), json.loads(a.b.read_text(encoding="utf-8")),
                a.thr_a, a.thr_b)
    a.out.write_text(json.dumps(res), encoding="utf-8")
    print(f"{len(res)} union detections -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())