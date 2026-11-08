"""RF-DETR-Seg inference adapter (raw predictions). Lazy imports keep the base env light."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from wearwise_core.errors import ErrorCode, PipelineError, make_error

from wearwise_nakul.seg.types import RawPrediction

COMPONENT = "rfdetr-seg"


class RFDETRSegPredictor:
    CLASS_BY_SIZE = {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall", "medium": "RFDETRSegMedium"}

    def __init__(
        self,
        checkpoint: Path | None,
        *,
        size: str = "small",
        num_classes: int | None = None,
        device: str | None = None,
        threshold: float = 0.05,
        class_offset: int = 0,
        n_classes: int = 8,
        drop_out_of_range: bool = False,
    ) -> None:
        if size not in self.CLASS_BY_SIZE:
            raise ValueError(f"size must be one of {sorted(self.CLASS_BY_SIZE)}")
        self.checkpoint, self.size, self.num_classes, self.device = checkpoint, size, num_classes, device
        self.threshold, self.class_offset, self.n_classes = threshold, class_offset, n_classes
        self.drop_out_of_range = drop_out_of_range
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            import rfdetr
        except ImportError as exc:
            raise PipelineError(make_error(ErrorCode.MISSING_DEPENDENCY, "rfdetr is not installed in this environment",
                                           component=COMPONENT)) from exc
        if self.checkpoint is not None and not Path(self.checkpoint).is_file():
            raise PipelineError(make_error(ErrorCode.MISSING_CHECKPOINT, f"checkpoint not found: {self.checkpoint}",
                                           component=COMPONENT))
        cls = getattr(rfdetr, self.CLASS_BY_SIZE[self.size], None)
        if cls is None:
            raise PipelineError(make_error(ErrorCode.MISSING_DEPENDENCY,
                                           f"installed rfdetr has no {self.CLASS_BY_SIZE[self.size]}", component=COMPONENT))
        kwargs: dict = {}
        if self.checkpoint is not None:
            kwargs["pretrain_weights"] = str(self.checkpoint)
        if self.num_classes is not None:
            kwargs["num_classes"] = self.num_classes
        if self.device is not None:
            kwargs["device"] = self.device
        self._model = cls(**kwargs)
        return self._model

    def optimize(self) -> dict:
        """Best-effort inference optimisation (irreversible for this instance). Reports what happened."""
        model = self._load()
        try:
            model.optimize_for_inference(compile=False, inplace=True)
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": repr(exc)}

    def predict(self, image_rgb: np.ndarray) -> list[RawPrediction]:
        model = self._load()
        det = model.predict(image_rgb, threshold=self.threshold)
        if isinstance(det, list):
            det = det[0]
        if getattr(det, "mask", None) is None:
            if len(det) == 0:
                return []
            raise PipelineError(make_error(ErrorCode.MODEL_FAILURE, "predictions carry no masks (not a seg model?)",
                                           component=COMPONENT))
        h, w = image_rgb.shape[:2]
        out: list[RawPrediction] = []
        for i in range(len(det)):
            m = det.mask[i]
            if m.shape != (h, w):
                raise PipelineError(make_error(ErrorCode.MODEL_FAILURE, f"mask shape {m.shape} != image {(h, w)}",
                                               component=COMPONENT))
            ci = int(det.class_id[i]) - self.class_offset
            if self.drop_out_of_range and not 0 <= ci < self.n_classes:
                continue
            x1, y1, x2, y2 = (float(v) for v in det.xyxy[i])
            out.append(RawPrediction((x1, y1, x2, y2), m.astype(bool), float(det.confidence[i]), ci))
        return out