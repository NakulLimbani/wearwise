"""Embeddings carry full provenance; vectors from different spaces must never be compared."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import Field, model_validator

from wearwise_core.common import ContractModel, Id, Sha256Hex, StrEnum, VersionedContract
from wearwise_core.errors import ErrorCode, PipelineError, make_error


class EmbeddingInputMode(StrEnum):
    RAW_CROP = "raw_crop"
    MASKED_NEUTRAL_FILL = "masked_neutral_fill"
    MASKED_MEAN_FILL = "masked_mean_fill"


class EmbeddingProvenance(ContractModel):
    encoder_name: str
    encoder_checkpoint_id: str
    encoder_checkpoint_sha256: Sha256Hex | None = None
    preprocessing_version: str
    input_mode: EmbeddingInputMode
    projection_version: str | None = None
    projection_checkpoint_sha256: Sha256Hex | None = None
    dimension: int = Field(gt=0)
    normalization: Literal["l2", "none"] = "l2"
    similarity_metric: Literal["cosine"] = "cosine"

    @property
    def space_id(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return "emb-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class EmbeddingRecord(VersionedContract):
    embedding_id: Id
    item_id: Id  # proposal id or wardrobe item id
    provenance: EmbeddingProvenance
    vector: list[float]

    @model_validator(mode="after")
    def _vector_ok(self) -> EmbeddingRecord:
        if len(self.vector) != self.provenance.dimension:
            raise ValueError("vector length must equal provenance.dimension")
        if not all(math.isfinite(v) for v in self.vector):
            raise ValueError("vector contains non-finite values")
        if self.provenance.normalization == "l2":
            norm = math.sqrt(math.fsum(v * v for v in self.vector))
            if abs(norm - 1.0) > 1e-3:
                raise ValueError(f"l2-normalised vector must have unit norm, got {norm:.5f}")
        return self


def embeddings_compatible(a: EmbeddingRecord, b: EmbeddingRecord) -> bool:
    return a.provenance.space_id == b.provenance.space_id


def require_compatible(a: EmbeddingRecord, b: EmbeddingRecord) -> None:
    if not embeddings_compatible(a, b):
        raise PipelineError(
            make_error(
                ErrorCode.INCOMPATIBLE_EMBEDDING,
                f"embedding spaces differ: {a.provenance.space_id} vs {b.provenance.space_id}; re-embed first",
                stage="duplicate_retrieval",
            )
        )