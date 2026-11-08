"""Mask decoding (polygons, compressed RLE, uncompressed RLE) and mask->polygon conversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_utils


class MaskError(ValueError):
    pass


def segmentation_kind(seg: Any) -> str:
    if isinstance(seg, list):
        return "polygon"
    if isinstance(seg, dict) and "counts" in seg and "size" in seg:
        return "rle_uncompressed" if isinstance(seg["counts"], list) else "rle_compressed"
    return "invalid"


def decode_segmentation(seg: Any, height: int, width: int) -> np.ndarray:
    """Return a contiguous (H, W) uint8 binary mask."""
    kind = segmentation_kind(seg)
    if kind == "polygon":
        polys = [
            [float(v) for v in p]
            for p in seg
            if isinstance(p, (list, tuple)) and len(p) >= 6 and len(p) % 2 == 0
        ]
        if not polys:
            raise MaskError("no valid polygon (need >= 3 points)")
        rle = mask_utils.merge(mask_utils.frPyObjects(polys, height, width))
    elif kind in ("rle_uncompressed", "rle_compressed"):
        size = seg["size"]
        if (int(size[0]), int(size[1])) != (height, width):
            raise MaskError(f"RLE size {size} != image size {[height, width]}")
        if kind == "rle_uncompressed":
            rle = mask_utils.frPyObjects({"size": [height, width], "counts": seg["counts"]}, height, width)
        else:
            counts = seg["counts"]
            if isinstance(counts, str):
                counts = counts.encode("utf-8")
            rle = {"size": [height, width], "counts": counts}
    else:
        raise MaskError(f"unsupported segmentation type: {type(seg).__name__}")
    try:
        mask = mask_utils.decode(rle)
    except Exception as exc:  # pycocotools raises varied low-level errors
        raise MaskError(f"RLE decode failed: {exc}") from exc
    return np.ascontiguousarray(mask.astype(np.uint8))


def encode_mask(mask: np.ndarray) -> dict[str, Any]:
    """Compressed COCO RLE with JSON-safe string counts."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"].decode("ascii")}


@dataclass(frozen=True)
class PolygonResult:
    points: np.ndarray | None  # (N, 2) float64 pixel coords
    n_components: int
    iou: float  # filled polygon vs source mask


def mask_to_polygon(mask: np.ndarray, epsilon: float = 0.5) -> PolygonResult:
    """Largest external contour only (holes and extra components are dropped; fidelity measured)."""
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if len(c) >= 3]
    if not contours:
        return PolygonResult(None, 0, 0.0)
    best = max(contours, key=cv2.contourArea)
    if epsilon > 0:
        approx = cv2.approxPolyDP(best, epsilon, True)
        if len(approx) >= 3:
            best = approx
    pts = best.reshape(-1, 2).astype(np.float64)
    fill = np.zeros_like(m)
    cv2.fillPoly(fill, [pts.astype(np.int32).reshape(-1, 1, 2)], 1)
    inter = int(np.logical_and(fill, m).sum())
    union = int(np.logical_or(fill, m).sum())
    return PolygonResult(pts, len(contours), inter / union if union else 0.0)