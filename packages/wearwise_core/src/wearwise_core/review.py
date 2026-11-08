"""User review decisions. The acting user comes from the API session, never from these payloads."""

from __future__ import annotations

from pydantic import Field, model_validator

from wearwise_core.common import ContractModel, Id, IdempotencyKey, StrEnum, VersionedContract
from wearwise_core.taxonomy import GarmentClass


class ReviewAction(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    CORRECT = "correct"


class AttributeCorrection(ContractModel):
    attribute_id: int = Field(ge=0)
    present: bool


class ProposalReviewDecision(VersionedContract):
    proposal_id: Id
    action: ReviewAction
    ownership_confirmed: bool = False
    corrected_class: GarmentClass | None = None
    attribute_corrections: list[AttributeCorrection] = Field(default_factory=list)
    corrected_color_name: str | None = None
    base_revision: int = Field(ge=0)
    idempotency_key: IdempotencyKey

    @model_validator(mode="after")
    def _rules(self) -> ProposalReviewDecision:
        has_correction = bool(
            self.corrected_class or self.attribute_corrections or self.corrected_color_name
        )
        if self.action == ReviewAction.ACCEPT:
            if not self.ownership_confirmed:
                raise ValueError("accepting an item requires explicit ownership confirmation")
            if has_correction:
                raise ValueError("use action=correct when changing predictions")
        elif self.action == ReviewAction.REJECT:
            if self.ownership_confirmed or has_correction:
                raise ValueError("reject carries no ownership confirmation or corrections")
        else:
            if not has_correction:
                raise ValueError("correct requires at least one correction")
            if not self.ownership_confirmed:
                raise ValueError("a corrected item must also be confirmed as owned")
        return self


class DuplicateVerdict(StrEnum):
    SAME_ITEM = "same_item"
    DISTINCT_ITEM = "distinct_item"


class DuplicateDecision(VersionedContract):
    query_item_id: Id
    candidate_item_id: Id
    verdict: DuplicateVerdict
    embedding_space_id: str
    base_revision: int = Field(ge=0)
    idempotency_key: IdempotencyKey

    @model_validator(mode="after")
    def _distinct_ids(self) -> DuplicateDecision:
        if self.query_item_id == self.candidate_item_id:
            raise ValueError("query and candidate must differ")
        return self