"""Run YuNet over a folder and write results keyed by file name (same schema as Malhar's MediaPipe contributor file).
usage: python scripts/yunet_contributors.py --images DIR --model yunet.onnx --out results.json [--min-score 0.05]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    from wearwise_nakul.privacy.yunet import YuNetDetector
    from wearwise_nakul.retrieval.dataset import load_rgb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-score", type=float, default=0.05)
    a = ap.parse_args(argv)
    det = YuNetDetector(a.model, score_threshold=a.min_score)
    av = det.availability()
    if av.status.value != "available":
        print(f"UNAVAILABLE: {av.reason}")
        return 2
    files = sorted(p for p in a.images.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows = []
    for p in files:
        img = load_rgb(a.images, p.name)  # EXIF-corrected frame
        h, w = img.shape[:2]
        for f in det.detect(img):
            b = f.box.to_xywh()
            rows.append({"file_name": p.name, "width": w, "height": h, "bbox": [b.x, b.y, b.w, b.h], "score": f.score})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} detections in {len(files)} photos -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())