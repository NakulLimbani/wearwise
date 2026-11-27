"""Draw YuNet detections with scores on one image (failure-analysis figure for the report).
usage: python scripts/face_debug.py --image X.jpg --model yunet.onnx --min-score 0.3 --out debug.jpg"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from PIL import Image


def main(argv=None) -> int:
    from wearwise_nakul.privacy.yunet import YuNetDetector
    from wearwise_nakul.retrieval.dataset import load_rgb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    det = YuNetDetector(a.model, score_threshold=a.min_score)
    av = det.availability()
    if av.status.value != "available":
        print(f"UNAVAILABLE: {av.reason}")
        return 2
    img = load_rgb(a.image.parent, a.image.name)
    out = img.copy()
    scale = max(1, img.shape[1] // 400)
    faces = det.detect(img)
    for f in faces:
        x1, y1, x2, y2 = (int(v) for v in (f.box.x1, f.box.y1, f.box.x2, f.box.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 60, 60), 2 * scale)
        cv2.putText(out, f"{f.score:.2f}", (x1, max(y1 - 6, 14 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * scale, (255, 60, 60), 2)
    Image.fromarray(out).save(a.out, quality=92)
    print(f"{len(faces)} detection(s) at score >= {a.min_score}: {[round(f.score, 2) for f in faces]} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())