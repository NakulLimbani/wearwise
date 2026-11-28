"""False-blur rate on garment-only photos (flat / hanger): any face detection there is a false redaction,
ASSUMING no person appears in those photos (check a few by eye). Photos must follow C##_G##_<type>_s#_###.jpg.
usage: python scripts/garment_only_blur.py --images D:\\...\\personal_photos --model <yunet.onnx> [--out result.json]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from wearwise_nakul.privacy.redact import DEFAULT_PAD, pad_xyxy

THRESHOLDS = (0.3, 0.5, 0.6, 0.8, 0.9)


def summarize(rows, thresholds=THRESHOLDS, pad: float = DEFAULT_PAD) -> list[dict]:
    """rows: [(width, height, [(x1, y1, x2, y2, score), ...]), ...] for garment-only photos."""
    out = []
    for t in thresholds:
        with_det = n_det = 0
        area = []
        for w, h, dets in rows:
            keep = [d for d in dets if d[4] >= t]
            mask = np.zeros((h, w), bool)
            for x1, y1, x2, y2, _ in keep:
                a, b, c, d = pad_xyxy((x1, y1, x2, y2), pad, w, h)
                mask[b:d, a:c] = True
            with_det += int(bool(keep))
            n_det += len(keep)
            area.append(float(mask.mean()))
        n = len(rows)
        out.append({"threshold": t, "photos": n, "photos_with_false_blur": with_det,
                    "share_of_photos": with_det / n if n else None, "blurred_regions": n_det,
                    "mean_blurred_area_share": float(np.mean(area)) if area else None})
    return out


def main(argv=None) -> int:
    from wearwise_nakul.privacy.yunet import YuNetDetector
    from wearwise_nakul.retrieval.dataset import load_rgb
    from wearwise_nakul.retrieval.prepare import parse_photo_name

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list-thr", type=float, default=None)
    ap.add_argument("--pad", type=float, default=DEFAULT_PAD)
    a = ap.parse_args(argv)
    det = YuNetDetector(a.model, score_threshold=min(THRESHOLDS))
    av = det.availability()
    if av.status.value != "available":
        print(f"UNAVAILABLE: {av.reason}")
        return 2
    rows, names = [], []
    for p in sorted(a.images.iterdir()):
        info = parse_photo_name(p.name) if p.is_file() else None
        if not info or info["photo_type"] not in ("flat", "hanger"):
            continue
        img = load_rgb(a.images, p.name)
        h, w = img.shape[:2]
        dets = [(f.box.x1, f.box.y1, f.box.x2, f.box.y2, f.score) for f in det.detect(img)]
        rows.append((w, h, dets))
        names.append(p.name)
    res = summarize(rows, pad=a.pad)
    if a.list_thr is not None:
        for n, (_, _, dets) in zip(names, rows, strict=True):
            hits = [d[4] for d in dets if d[4] >= a.list_thr]
            if hits:
                print(f"  {n}: {len(hits)} detection(s), max score {max(hits):.2f}")
    print(f"{len(rows)} garment-only photos (flat + hanger)")
    print("thr   photos with a false blur   blurred regions   mean blurred area")
    for r in res:
        print(f"{r['threshold']:<5} {r['photos_with_false_blur']:>5} ({r['share_of_photos']:.3f})"
              f"{r['blurred_regions']:>16}{r['mean_blurred_area_share']:>18.4f}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())