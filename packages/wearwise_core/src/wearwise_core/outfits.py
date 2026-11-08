"""Planned outfits and worn events are different types on purpose; only WearEvent updates history."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field, field_validator, model_validator

from wearwise_core.common import Id, IdempotencyKey, VersionedContract


def _unique(ids: list[str]) -> list[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("item_ids must be unique")
    return ids


class Outfit(VersionedContract):
    """Saved or assigned to a date == PLANNED. Contains no worn timestamp."""

    outfit_id: Id
    item_ids: list[Id] = Field(min_length=1)  # confirmed, available items of ONE user
    status: Literal["planned"] = "planned"
    planned_for: date | None = None
    occasion: str | None = None

    _u = field_validator("item_ids")(_unique)


class WearEvent(VersionedContract):
    """Explicit user confirmation that items were worn."""

    event_id: Id
    outfit_id: Id | None = None
    item_ids: list[Id] = Field(min_length=1)
    worn_at: datetime
    timezone: str = Field(min_length=1)  # IANA name, e.g. America/New_York
    confirmed_by_user: Literal[True] = True
    idempotency_key: IdempotencyKey

    _u = field_validator("item_ids")(_unique)

    @model_validator(mode="after")
    def _tz_aware(self) -> WearEvent:
        if self.worn_at.tzinfo is None:
            raise ValueError("worn_at must be timezone-aware")
        return self