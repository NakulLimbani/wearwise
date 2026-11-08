import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from wearwise_core.attributes import AttributeScore
from wearwise_core.common import BoxXYWH, BoxXYXY, MaskRef, is_schema_compatible
from wearwise_core.duplicates import DuplicateCandidate
from wearwise_core.embeddings import (
    EmbeddingInputMode,
    EmbeddingProvenance,
    EmbeddingRecord,
    require_compatible,
)
from wearwise_core.errors import ErrorCode, PipelineError
from wearwise_core.image import PrivacyStageResult
from wearwise_core.interfaces import AvailabilityStatus, ComponentAvailability, unavailable
from wearwise_core.outfits import Outfit, WearEvent
from wearwise_core.review import ProposalReviewDecision

REPO = Path(__file__).resolve().parents[3]


def prov(**kw):
    base = dict(
        encoder_name="e", encoder_checkpoint_id="c", preprocessing_version="p",
        input_mode=EmbeddingInputMode.RAW_CROP, dimension=2,
    )
    base.update(kw)
    return EmbeddingProvenance(**base)


def test_box_conversions_roundtrip():
    b = BoxXYXY(x1=10, y1=20, x2=40, y2=60)
    assert b.to_xywh() == BoxXYWH(x=10, y=20, w=30, h=40)
    assert b.to_xywh().to_xyxy() == b


def test_box_rejects_inverted():
    with pytest.raises(ValidationError):
        BoxXYXY(x1=5, y1=5, x2=5, y2=9)


def test_mask_ref_rules():
    MaskRef(encoding="coco_rle", height=2, width=2, counts=[0, 4])
    with pytest.raises(ValidationError):
        MaskRef(encoding="coco_rle", height=2, width=2, counts=[0, 3])
    with pytest.raises(ValidationError):
        MaskRef(encoding="artifact_ref", height=2, width=2, counts="abc")


def test_embedding_space_id_changes_with_projection_and_mode():
    assert prov().space_id == prov().space_id
    assert prov().space_id != prov(projection_version="proj-v1").space_id
    assert prov().space_id != prov(input_mode=EmbeddingInputMode.MASKED_MEAN_FILL).space_id


def test_incompatible_embeddings_rejected():
    a = EmbeddingRecord(embedding_id="a", item_id="x", provenance=prov(), vector=[1.0, 0.0])
    b = EmbeddingRecord(embedding_id="b", item_id="y", provenance=prov(projection_version="v2"), vector=[1.0, 0.0])
    with pytest.raises(PipelineError) as e:
        require_compatible(a, b)
    assert e.value.info.code == ErrorCode.INCOMPATIBLE_EMBEDDING


def test_embedding_must_be_unit_norm_and_right_length():
    with pytest.raises(ValidationError):
        EmbeddingRecord(embedding_id="a", item_id="x", provenance=prov(), vector=[1.0, 1.0])
    with pytest.raises(ValidationError):
        EmbeddingRecord(embedding_id="a", item_id="x", provenance=prov(), vector=[1.0])


def test_duplicate_candidate_requires_calibration_for_confidence_and_user_confirmation():
    with pytest.raises(ValidationError):
        DuplicateCandidate(query_item_id="a", candidate_item_id="b", similarity=0.9, rank=1,
                           embedding_space_id="s", confidence=0.8)
    with pytest.raises(ValidationError):
        DuplicateCandidate(query_item_id="a", candidate_item_id="b", similarity=0.9, rank=1,
                           embedding_space_id="s", requires_user_confirmation=False)


def test_unknown_attribute_has_no_score():
    with pytest.raises(ValidationError):
        AttributeScore(attribute_id=1, name="x", state="unknown", score=0.5)


def test_review_rules():
    ok = dict(proposal_id="p", base_revision=0, idempotency_key="key-12345678")
    with pytest.raises(ValidationError):  # accept without ownership
        ProposalReviewDecision(action="accept", **ok)
    with pytest.raises(ValidationError):  # reject cannot confirm ownership
        ProposalReviewDecision(action="reject", ownership_confirmed=True, **ok)
    with pytest.raises(ValidationError):  # correct without a correction
        ProposalReviewDecision(action="correct", ownership_confirmed=True, **ok)
    ProposalReviewDecision(action="correct", ownership_confirmed=True, corrected_class="tops", **ok)


def test_planned_outfit_has_no_worn_fields_and_wear_event_needs_tz():
    assert "worn_at" not in Outfit.model_fields
    with pytest.raises(ValidationError):
        WearEvent(event_id="e", item_ids=["a"], worn_at="2026-12-01T08:00:00",
                  timezone="America/New_York", idempotency_key="idem-12345678")
    with pytest.raises(ValidationError):
        Outfit(outfit_id="o", item_ids=["a", "a"])


def test_privacy_failure_blocks_downstream():
    with pytest.raises(ValidationError):
        PrivacyStageResult(image_id="i", status="ok")
    r = PrivacyStageResult(
        image_id="i", status="failed",
        error={"code": "privacy_stage_failed", "message": "detector crashed", "retryable": True},
    )
    assert not r.allows_downstream()


def test_unavailable_requires_reason():
    with pytest.raises(ValidationError):
        ComponentAvailability(status=AvailabilityStatus.UNAVAILABLE)
    assert unavailable("no checkpoint").status == AvailabilityStatus.UNAVAILABLE


def test_schema_compat():
    assert is_schema_compatible("1.4.2")
    assert not is_schema_compatible("2.0.0")


def test_example_fixtures_validate():
    from wearwise_core.schema_export import MODEL_BY_NAME

    files = sorted((REPO / "contracts" / "examples").glob("*.example.json"))
    assert files, "no example fixtures found"
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        assert doc["fixture_notice"].startswith("FIXTURE")
        MODEL_BY_NAME[doc["model"]].model_validate(doc["payload"])