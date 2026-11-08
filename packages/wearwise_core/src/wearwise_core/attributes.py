"""Attribute predictions. UNKNOWN is a distinct state from ABSENT."""

from __future__ import annotations

from pydantic import Field, model_validator

from wearwise_core.common import ContractModel, Id, ModelInfo, Score, StrEnum, VersionedContract


class AttributeState(StrEnum):
    PRESENT = "present"
    ABSENT = "absent"
    UNKNOWN = "unknown"


class AttributeScore(ContractModel):
    attribute_id: int = Field(ge=0)  # Fashionpedia attribute id (sparse)
    name: str
    state: AttributeState
    score: Score | None = None

    @model_validator(mode="after")
    def _unknown_has_no_score(self) -> AttributeScore:
        if self.state == AttributeState.UNKNOWN and self.score is not None:
            raise ValueError("unknown attributes must not carry a score")
        return self


class ColorEstimate(ContractModel):
    name: str
    rgb: tuple[int, int, int]
    fraction: Score
    method: str  # e.g. "kmeans_lab_k3_v1"


class AttributePrediction(VersionedContract):
    proposal_id: Id
    attribute_set_version: str
    attributes: list[AttributeScore]
    dominant_colors: list[ColorEstimate] = Field(default_factory=list, max_length=5)
    predictor: ModelInfo
    calibration_version: str | None = None