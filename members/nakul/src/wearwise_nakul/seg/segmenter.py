"""RF-DETR-Seg behind the shared GarmentSegmenter protocol (returns wearwise_core contract objects)."""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np
from wearwise_core.common import BoxXYXY, MaskEncoding, MaskRef, ModelInfo
from wearwise_core.errors import ErrorCode, PipelineError, make_error
from wearwise_core.garment import GarmentProposal, SegmentationResult
from wearwise_core.interfaces import (
    AvailabilityStatus,
    ComponentAvailability,
    UnavailableComponent,
    available,
    unavailable,
)
from wearwise_core.taxonomy import GarmentClass, load_garment_taxonomy

from wearwise_nakul.data.hashing import sha256_file
from wearwise_nakul.data.masks import encode_mask
from wearwise_nakul.seg.rfdetr_adapter import RFDETRSegPredictor

COMPONENT = "rfdetr-seg-garment-segmenter"


class RFDETRGarmentSegmenter:
    FLOOR = 0.05  # model-side score floor; the caller's score_threshold is applied afterwards

    def __init__(self, checkpoint: Path | None, *, size: str = "small", taxonomy_version: str = "garment-v1",
                 device: str | None = None, raw_predictor: Any = None) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.size = size
        self.tax = load_garment_taxonomy(taxonomy_version)
        self._device = device
        self._raw = raw_predictor  # test double or pre-built predictor; never used to fake success
        self._sha: str | None = None

    def info(self) -> ModelInfo:
        if self._sha is None and self.checkpoint is not None and self.checkpoint.is_file():
            self._sha = sha256_file(self.checkpoint)
        try:
            version = md.version("rfdetr")
        except md.PackageNotFoundError:
            version = "unknown"
        return ModelInfo(name=f"rfdetr-seg-{self.size}", version=version, framework="pytorch",
                         checkpoint_sha256=self._sha, taxonomy_version=self.tax.version,
                         license_note="RF-DETR code and Seg checkpoints listed as Apache-2.0 in the docs; "
                                      "verify the exact checkpoint licence before commercial use")

    def availability(self) -> ComponentAvailability:
        if self._raw is not None:
            return available()
        if importlib.util.find_spec("rfdetr") is None:
            return unavailable("rfdetr is not installed in this environment", ErrorCode.MISSING_DEPENDENCY)
        if self.checkpoint is None or not self.checkpoint.is_file():
            return unavailable(f"checkpoint not found: {self.checkpoint}", ErrorCode.MISSING_CHECKPOINT)
        return available()

    def _predictor(self):
        if self._raw is None:
            k = len(self.tax.classes)
            self._raw = RFDETRSegPredictor(self.checkpoint, size=self.size, num_classes=k, device=self._device,
                                           threshold=self.FLOOR, n_classes=k, drop_out_of_range=True)
        return self._raw

    def predict(self, image: np.ndarray, *, image_id: str, score_threshold: float = 0.3) -> list[GarmentProposal]:
        av = self.availability()
        if av.status != AvailabilityStatus.AVAILABLE:
            raise UnavailableComponent(COMPONENT, av.reason or "unavailable")
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise PipelineError(make_error(ErrorCode.INVALID_IMAGE, "expected an HxWx3 uint8 RGB array",
                                           component=COMPONENT))
        h, w = image.shape[:2]
        info = self.info()
        out: list[GarmentProposal] = []
        for rp in sorted(self._predictor().predict(image), key=lambda r: -r.score):
            if rp.score < score_threshold or not 0 <= rp.class_index < len(self.tax.classes):
                continue
            if rp.mask.shape != (h, w) or not rp.mask.any():
                continue
            x1, y1, x2, y2 = rp.box_xyxy
            x1, x2 = min(max(x1, 0.0), float(w)), min(max(x2, 0.0), float(w))
            y1, y2 = min(max(y1, 0.0), float(h)), min(max(y2, 0.0), float(h))
            if x2 <= x1 or y2 <= y1:
                continue
            cls = self.tax.classes[rp.class_index]
            out.append(GarmentProposal(
                proposal_id=f"{image_id}-p{len(out):03d}", image_id=image_id,
                garment_class=GarmentClass(cls.key), source_label=cls.key, taxonomy_version=self.tax.version,
                box=BoxXYXY(x1=x1, y1=y1, x2=x2, y2=y2),
                mask=MaskRef(encoding=MaskEncoding.COCO_RLE, height=h, width=w,
                             counts=encode_mask(rp.mask)["counts"]),
                score=float(min(max(rp.score, 0.0), 1.0)), model=info))
        return out

    def segment(self, image: np.ndarray, *, image_id: str, score_threshold: float = 0.3) -> SegmentationResult:
        t0 = time.perf_counter()
        proposals = self.predict(image, image_id=image_id, score_threshold=score_threshold)
        h, w = image.shape[:2]
        return SegmentationResult(image_id=image_id, image_width=w, image_height=h, proposals=proposals,
                                  model=self.info(), latency_ms=(time.perf_counter() - t0) * 1000.0)