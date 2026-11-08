from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RawPrediction:
    """One predicted instance in the ORIGINAL image frame (model-agnostic)."""

    box_xyxy: tuple[float, float, float, float]
    mask: np.ndarray  # (H, W) bool
    score: float
    class_index: int  # canonical taxonomy index after the adapter's class offset