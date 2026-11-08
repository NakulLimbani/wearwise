"""Duplicate suggestions. Similarity never merges items; the user always decides."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from wearwise_core.common import ContractModel, Id, Score, VersionedContract


class DuplicateCandidate(ContractModel):
    query_item_id: Id
    candidate_item_id: Id
    similarity: float = Field(ge=-1.0, le=1.0)  # raw cosine, NOT a probability
    rank: int = Field(ge=1)
    embedding_space_id: str
    confidence: Score | None = None  # only with a validated calibration
    confidence_calibration_version: str | None = None
    requires_user_confirmation: Literal[True] = True

    @model_validator(mode="after")
    def _checks(self) -> DuplicateCandidate:
        if self.query_item_id == self.candidate_item_id:
            raise ValueError("an item cannot be its own duplicate candidate")
        if self.confidence is not None and not self.confidence_calibration_version:
            raise ValueError("confidence requires confidence_calibration_version")
        return self


class DuplicateCandidateSet(VersionedContract):
    query_item_id: Id
    candidates: list[DuplicateCandidate]

    @model_validator(mode="after")
    def _ranked(self) -> DuplicateCandidateSet:
        if [c.rank for c in self.candidates] != list(range(1, len(self.candidates) + 1)):
            raise ValueError("ranks must be 1..n in order")
        if any(c.query_item_id != self.query_item_id for c in self.candidates):
            raise ValueError("all candidates must share query_item_id")
        if len({c.candidate_item_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate candidate ids")
        if len({c.embedding_space_id for c in self.candidates}) > 1:
            raise ValueError("candidates must come from one embedding space")
        return self