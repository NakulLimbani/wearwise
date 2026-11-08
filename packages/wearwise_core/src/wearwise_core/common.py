"""Base types shared by every contract.

Coordinate conventions (binding for all adapters):
  * Pixel coordinates in the ORIGINAL ORIENTED image (EXIF orientation already applied).
  * ``BoxXYXY`` = (x1, y1, x2, y2) with x2 > x1, y2 > y1.  ``BoxXYWH`` = COCO (x, y, w, h).
  * Masks are row-major HxW; COCO RLE is column-major internally (pycocotools handles this).
  * Resize/padding done inside a model must be inverted before a contract object is produced.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"


class StrEnum(str, Enum):
    """String enum with a stable ``str()`` (py3.10 compatible)."""

    def __str__(self) -> str:
        return str(self.value)


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


def schema_major(version: str) -> int:
    try:
        return int(version.split(".")[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"invalid schema version: {version!r}") from exc


def is_schema_compatible(version: str, expected: str = SCHEMA_VERSION) -> bool:
    """Same major version == compatible (additive changes only within a major)."""
    return schema_major(version) == schema_major(expected)


class VersionedContract(ContractModel):
    schema_version: str = SCHEMA_VERSION

    @field_validator("schema_version")
    @classmethod
    def _compatible(cls, value: str) -> str:
        if not is_schema_compatible(value):
            raise ValueError(f"incompatible schema_version {value!r}; expected major of {SCHEMA_VERSION}")
        return value


Id = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:\-]+$")]
IdempotencyKey = Annotated[str, Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:\-]+$")]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Score = Annotated[float, Field(ge=0.0, le=1.0)]


class BoxXYXY(ContractModel):
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float
    y2: float

    @model_validator(mode="after")
    def _ordered(self) -> BoxXYXY:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("box must satisfy x2 > x1 and y2 > y1")
        return self

    def to_xywh(self) -> BoxXYWH:
        return BoxXYWH(x=self.x1, y=self.y1, w=self.x2 - self.x1, h=self.y2 - self.y1)


class BoxXYWH(ContractModel):
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    w: float = Field(gt=0)
    h: float = Field(gt=0)

    def to_xyxy(self) -> BoxXYXY:
        return BoxXYXY(x1=self.x, y1=self.y, x2=self.x + self.w, y2=self.y + self.h)


class MaskEncoding(StrEnum):
    COCO_RLE = "coco_rle"
    ARTIFACT_REF = "artifact_ref"


class MaskRef(ContractModel):
    """Serializable mask. Raw arrays never appear in JSON."""

    encoding: MaskEncoding
    height: int = Field(gt=0)
    width: int = Field(gt=0)
    counts: str | list[int] | None = None  # COCO RLE (compressed str or uncompressed ints)
    uri: str | None = None  # private object-storage key for ARTIFACT_REF

    @model_validator(mode="after")
    def _consistent(self) -> MaskRef:
        if self.encoding == MaskEncoding.COCO_RLE:
            if self.counts is None or self.uri is not None:
                raise ValueError("coco_rle requires counts and forbids uri")
            if isinstance(self.counts, list):
                if any(c < 0 for c in self.counts):
                    raise ValueError("RLE counts must be non-negative")
                if sum(self.counts) != self.height * self.width:
                    raise ValueError("uncompressed RLE counts must sum to height*width")
        else:
            if not self.uri or self.counts is not None:
                raise ValueError("artifact_ref requires uri and forbids counts")
        return self


class ModelInfo(ContractModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    framework: str | None = None
    checkpoint_sha256: Sha256Hex | None = None
    taxonomy_version: str | None = None
    license_note: str | None = None