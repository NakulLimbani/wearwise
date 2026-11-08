"""Garment proposals produced by any segmenter (RF-DETR-Seg, YOLO26-seg, Mask R-CNN, ...)."""

from __future__ import annotations

from pydantic import Field, model_validator

from wearwise_core.common import (
    BoxXYXY,
    ContractModel,
    Id,
    MaskRef,
    ModelInfo,
    Score,
    VersionedContract,
)
from wearwise_core.taxonomy import GarmentClass


class GarmentProposal(ContractModel):
    proposal_id: Id
    image_id: Id
    garment_class: GarmentClass
    source_label: str | None = None  # raw model label before mapping
    taxonomy_version: str
    box: BoxXYXY
    mask: MaskRef
    score: Score  # detection confidence; NOT a mask-quality estimate
    model: ModelInfo


class SegmentationResult(VersionedContract):
    """An empty ``proposals`` list is a valid result (no garments detected)."""

    image_id: Id
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    proposals: list[GarmentProposal]
    model: ModelInfo
    latency_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def _geometry(self) -> SegmentationResult:
        ids = [p.proposal_id for p in self.proposals]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate proposal_id")
        for p in self.proposals:
            if p.image_id != self.image_id:
                raise ValueError("proposal.image_id must equal result.image_id")
            if (p.mask.height, p.mask.width) != (self.image_height, self.image_width):
                raise ValueError("mask size must equal original oriented image size")
            if p.box.x2 > self.image_width + 1e-3 or p.box.y2 > self.image_height + 1e-3:
                raise ValueError("box exceeds image bounds")
        return self