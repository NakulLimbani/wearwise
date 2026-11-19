"""Deterministic garment crops for retrieval: raw box crop, masked neutral fill, masked mean fill."""

from __future__ import annotations

import numpy as np
from PIL import Image
from wearwise_core.embeddings import EmbeddingInputMode

NEUTRAL = (124, 116, 104)
PREPROCESSING_VERSION = "crop-v1-pad0.05-letterbox224"


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _letterbox(crop: np.ndarray, size: int, fill: tuple[int, int, int]) -> np.ndarray:
    ch, cw = crop.shape[:2]
    scale = size / max(ch, cw)
    nh, nw = max(int(round(ch * scale)), 1), max(int(round(cw * scale)), 1)
    resized = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.Resampling.BICUBIC))
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = fill
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def make_crop(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    mode: str | EmbeddingInputMode = "raw_crop",
    *,
    bbox: tuple[float, float, float, float] | None = None,
    pad_frac: float = 0.05,
    size: int = 224,
) -> np.ndarray:
    """(size, size, 3) uint8. raw_crop keeps the background; masked modes replace it by a fill colour."""
    mode = EmbeddingInputMode(mode)
    h, w = image_rgb.shape[:2]
    if mode != EmbeddingInputMode.RAW_CROP and mask is None:
        raise ValueError(f"mode {mode.value} needs a mask")
    if mask is not None:
        mask = np.asarray(mask).astype(bool)
        if mask.shape != (h, w):
            raise ValueError(f"mask shape {mask.shape} != image shape {(h, w)}")
        box = bbox_from_mask(mask)
        if box is None:
            raise ValueError("empty mask")
    elif bbox is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        box = (max(x1, 0), max(y1, 0), min(x2, w), min(y2, h))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("empty bbox")
    else:
        box = (0, 0, w, h)
    x1, y1, x2, y2 = box
    pw, ph = int(round((x2 - x1) * pad_frac)), int(round((y2 - y1) * pad_frac))
    x1, y1, x2, y2 = max(x1 - pw, 0), max(y1 - ph, 0), min(x2 + pw, w), min(y2 + ph, h)
    crop = image_rgb[y1:y2, x1:x2].copy()
    fill = NEUTRAL
    if mode != EmbeddingInputMode.RAW_CROP:
        m = mask[y1:y2, x1:x2]
        if mode == EmbeddingInputMode.MASKED_MEAN_FILL:
            fill = tuple(int(round(v)) for v in crop[m].reshape(-1, 3).mean(axis=0))
        crop[~m] = fill
    return _letterbox(crop, size, fill)