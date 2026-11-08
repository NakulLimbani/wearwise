"""Typed pipeline errors. Components raise PipelineError; workers decide retry from ``retryable``."""

from __future__ import annotations

from pydantic import Field

from wearwise_core.common import ContractModel, StrEnum


class ErrorCode(StrEnum):
    MISSING_DEPENDENCY = "missing_dependency"
    MISSING_CHECKPOINT = "missing_checkpoint"
    INVALID_IMAGE = "invalid_image"
    UNSUPPORTED_CATEGORY = "unsupported_category"
    INCOMPATIBLE_ARTIFACT = "incompatible_artifact"
    INCOMPATIBLE_EMBEDDING = "incompatible_embedding"
    TIMEOUT = "timeout"
    MODEL_FAILURE = "model_failure"
    COMPONENT_UNAVAILABLE = "component_unavailable"
    PRIVACY_STAGE_FAILED = "privacy_stage_failed"


RETRYABLE_BY_DEFAULT = {ErrorCode.TIMEOUT, ErrorCode.MODEL_FAILURE}


class PipelineErrorInfo(ContractModel):
    code: ErrorCode
    message: str = Field(min_length=1, max_length=2000)
    retryable: bool
    stage: str | None = None
    component: str | None = None


def make_error(
    code: ErrorCode,
    message: str,
    *,
    retryable: bool | None = None,
    stage: str | None = None,
    component: str | None = None,
) -> PipelineErrorInfo:
    return PipelineErrorInfo(
        code=code,
        message=message[:2000],
        retryable=(code in RETRYABLE_BY_DEFAULT) if retryable is None else retryable,
        stage=stage,
        component=component,
    )


class PipelineError(Exception):
    def __init__(self, info: PipelineErrorInfo) -> None:
        super().__init__(f"[{info.code}] {info.message}")
        self.info = info