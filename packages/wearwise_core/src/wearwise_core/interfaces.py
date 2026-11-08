"""Component protocols. Implementations live in member packages; core never imports them.

Image arguments are HxWx3 uint8 RGB arrays (numpy) in the oriented-image frame.
A component that cannot run must report UNAVAILABLE explicitly; it must never return fake output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import model_validator

from wearwise_core.attributes import AttributePrediction
from wearwise_core.common import ContractModel, ModelInfo, StrEnum
from wearwise_core.embeddings import EmbeddingProvenance, EmbeddingRecord
from wearwise_core.errors import ErrorCode, PipelineError, make_error
from wearwise_core.garment import GarmentProposal
from wearwise_core.image import FaceDetection

if TYPE_CHECKING:  # numpy is only a type here; core has no numpy dependency
    import numpy as np


class AvailabilityStatus(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class ComponentAvailability(ContractModel):
    status: AvailabilityStatus
    reason: str | None = None
    error_code: ErrorCode | None = None

    @model_validator(mode="after")
    def _reason(self) -> ComponentAvailability:
        if self.status == AvailabilityStatus.UNAVAILABLE and not self.reason:
            raise ValueError("unavailable components must state a reason")
        return self


def available() -> ComponentAvailability:
    return ComponentAvailability(status=AvailabilityStatus.AVAILABLE)


def unavailable(reason: str, code: ErrorCode = ErrorCode.COMPONENT_UNAVAILABLE) -> ComponentAvailability:
    return ComponentAvailability(status=AvailabilityStatus.UNAVAILABLE, reason=reason, error_code=code)


class UnavailableComponent(PipelineError):
    def __init__(self, component: str, reason: str) -> None:
        super().__init__(make_error(ErrorCode.COMPONENT_UNAVAILABLE, f"{component}: {reason}", component=component))


@runtime_checkable
class Component(Protocol):
    def info(self) -> ModelInfo: ...
    def availability(self) -> ComponentAvailability: ...


@runtime_checkable
class FaceDetector(Component, Protocol):
    def detect(self, image: np.ndarray) -> list[FaceDetection]: ...


@runtime_checkable
class GarmentSegmenter(Component, Protocol):
    def predict(self, image: np.ndarray, *, image_id: str, score_threshold: float) -> list[GarmentProposal]:
        """Return proposals in ORIGINAL image coordinates with COCO-RLE masks."""
        ...


@runtime_checkable
class AttributePredictor(Component, Protocol):
    def predict(self, image: np.ndarray, proposal: GarmentProposal) -> AttributePrediction: ...


@runtime_checkable
class EmbeddingExtractor(Component, Protocol):
    def provenance(self) -> EmbeddingProvenance: ...

    def embed(self, image: np.ndarray, proposal: GarmentProposal, *, embedding_id: str) -> EmbeddingRecord: ...