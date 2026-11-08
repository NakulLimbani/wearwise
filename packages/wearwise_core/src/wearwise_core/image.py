"""Image intake and the privacy stage. Image bytes never appear in these payloads."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from wearwise_core.common import (
    BoxXYXY,
    ContractModel,
    Id,
    ModelInfo,
    Score,
    Sha256Hex,
    StrEnum,
    VersionedContract,
)
from wearwise_core.errors import PipelineErrorInfo


class ImageInput(VersionedContract):
    image_id: Id
    request_id: Id
    width: int = Field(gt=0)  # after EXIF orientation
    height: int = Field(gt=0)
    object_ref: str = Field(min_length=1)  # private storage key, never a public URL
    content_sha256: Sha256Hex | None = None
    orientation_applied: Literal[True] = True
    metadata_stripped: Literal[True] = True


class FaceDetection(ContractModel):
    box: BoxXYXY
    score: Score


class FaceDetectionResult(VersionedContract):
    image_id: Id
    detections: list[FaceDetection]
    detector: ModelInfo
    latency_ms: float = Field(ge=0)


class PrivacyStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"


class PrivacyStageResult(VersionedContract):
    """Downstream stages MUST check ``allows_downstream`` before touching the image."""

    image_id: Id
    status: PrivacyStatus
    faces_redacted: int = Field(ge=0, default=0)
    redacted_object_ref: str | None = None
    detector: ModelInfo | None = None
    error: PipelineErrorInfo | None = None

    @model_validator(mode="after")
    def _consistent(self) -> PrivacyStageResult:
        if self.status == PrivacyStatus.OK:
            if not self.redacted_object_ref or self.error is not None:
                raise ValueError("ok requires redacted_object_ref and no error")
        else:
            if self.error is None or self.redacted_object_ref is not None:
                raise ValueError("failed requires error and forbids redacted_object_ref")
        return self

    def allows_downstream(self) -> bool:
        return self.status == PrivacyStatus.OK