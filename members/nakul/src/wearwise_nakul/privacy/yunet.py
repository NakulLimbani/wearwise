"""YuNet face detector through OpenCV's FaceDetectorYN (pretrained; no training). The model file is not in Git."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from wearwise_core.common import BoxXYXY, ModelInfo
from wearwise_core.errors import ErrorCode
from wearwise_core.image import FaceDetection
from wearwise_core.interfaces import (
    ComponentAvailability,
    UnavailableComponent,
    available,
    unavailable,
)

MIN_MODEL_BYTES = 10_000  # a Git-LFS pointer file is only ~130 bytes


class YuNetDetector:
    def __init__(self, model_path, *, score_threshold: float = 0.6, nms_threshold: float = 0.3,
                 top_k: int = 5000) -> None:
        self.model_path = Path(model_path)
        self.score_threshold, self.nms_threshold, self.top_k = score_threshold, nms_threshold, top_k
        self._det = None
        self._sha: str | None = None

    def availability(self) -> ComponentAvailability:
        if not self.model_path.is_file():
            return unavailable(f"model file not found: {self.model_path}", ErrorCode.MISSING_CHECKPOINT)
        if self.model_path.stat().st_size < MIN_MODEL_BYTES:
            return unavailable("model file is tiny: probably a Git-LFS pointer; download the real .onnx",
                               ErrorCode.MISSING_CHECKPOINT)
        try:
            import cv2
        except ImportError:
            return unavailable("opencv is not installed", ErrorCode.MISSING_DEPENDENCY)
        if not hasattr(cv2, "FaceDetectorYN"):
            return unavailable("this OpenCV build has no FaceDetectorYN", ErrorCode.MISSING_DEPENDENCY)
        return available()

    def info(self) -> ModelInfo:
        if self._sha is None and self.model_path.is_file():
            self._sha = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        return ModelInfo(name="yunet", version=self.model_path.stem, framework="opencv-dnn",
                         checkpoint_sha256=self._sha,
                         license_note="OpenCV Zoo YuNet; verify the model licence before any product use")

    def _create(self):
        import cv2

        self._det = cv2.FaceDetectorYN.create(str(self.model_path), "", (320, 320), self.score_threshold,
                                              self.nms_threshold, self.top_k)

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        av = self.availability()
        if av.status.value != "available":
            raise UnavailableComponent("yunet", av.reason or "unavailable")
        import cv2

        if self._det is None:
            self._create()
        h, w = image_rgb.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        out: list[FaceDetection] = []
        if faces is None:
            return out
        for f in faces:
            x, y, bw, bh = (float(v) for v in f[:4])
            x1, y1, x2, y2 = max(x, 0.0), max(y, 0.0), min(x + bw, float(w)), min(y + bh, float(h))
            if x2 > x1 and y2 > y1:
                out.append(FaceDetection(box=BoxXYXY(x1=x1, y1=y1, x2=x2, y2=y2),
                                         score=float(min(max(f[-1], 0.0), 1.0))))
        return out