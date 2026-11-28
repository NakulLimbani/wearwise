"""Configurable face redaction (Gaussian blur or pixelation) with padded boxes. Redaction does not guarantee anonymity."""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_PAD = 0.4  # keep identical to scripts/score_faces.py --pad


def pad_xyxy(box, pad_frac: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    return (max(int(np.floor(x1 - px)), 0), max(int(np.floor(y1 - py)), 0),
            min(int(np.ceil(x2 + px)), w), min(int(np.ceil(y2 + py)), h))


def redact(image_rgb: np.ndarray, boxes_xyxy, *, pad_frac: float = DEFAULT_PAD, mode: str = "blur"):
    """Return (redacted copy, list of padded boxes actually redacted)."""
    if mode not in ("blur", "pixelate"):
        raise ValueError("mode must be 'blur' or 'pixelate'")
    out = image_rgb.copy()
    h, w = out.shape[:2]
    applied = []
    for b in boxes_xyxy:
        x1, y1, x2, y2 = pad_xyxy(b, pad_frac, w, h)
        if x2 <= x1 or y2 <= y1:
            continue
        region = out[y1:y2, x1:x2]
        if mode == "blur":
            k = (max(x2 - x1, y2 - y1) // 2) | 1
            region[:] = cv2.GaussianBlur(region, (max(k, 3), max(k, 3)), 0)
        else:
            bs = max(4, min(x2 - x1, y2 - y1) // 8)
            small = cv2.resize(region, (max((x2 - x1) // bs, 1), max((y2 - y1) // bs, 1)),
                               interpolation=cv2.INTER_LINEAR)
            region[:] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        applied.append((x1, y1, x2, y2))
    return out, applied