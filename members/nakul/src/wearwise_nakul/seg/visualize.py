"""Overlays and transparent cutouts. Cutouts contain only visible pixels (occluded parts are NOT reconstructed)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
           (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230)]


def draw_overlay(image_rgb: np.ndarray, instances: list[dict[str, Any]]) -> np.ndarray:
    """instances: dicts with mask (HxW bool), box (x1,y1,x2,y2), class_index, label, score."""
    out = image_rgb.copy()
    for ins in instances:
        color = np.array(PALETTE[ins["class_index"] % len(PALETTE)], dtype=np.float32)
        m = ins["mask"].astype(bool)
        out[m] = (0.55 * out[m].astype(np.float32) + 0.45 * color).astype(np.uint8)
    for ins in instances:
        color = PALETTE[ins["class_index"] % len(PALETTE)]
        x1, y1, x2, y2 = (int(round(v)) for v in ins["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{ins['label']} {ins['score']:.2f}", (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def make_cutout(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """RGBA crop to the mask's bounding box; alpha = mask."""
    m = mask.astype(bool)
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        raise ValueError("empty mask")
    rgba = np.dstack([image_rgb, (m * 255).astype(np.uint8)])
    return np.ascontiguousarray(rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])