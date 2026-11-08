"""Versioned garment taxonomy (canonical consumer classes <- Fashionpedia source categories)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from wearwise_core.common import StrEnum


class GarmentClass(StrEnum):
    TOPS = "tops"
    KNITWEAR = "knitwear"
    OUTERWEAR = "outerwear"
    TROUSERS = "trousers"
    SHORTS = "shorts"
    SKIRTS = "skirts"
    DRESSES = "dresses"
    JUMPSUITS = "jumpsuits"


def normalize_source_name(name: str) -> str:
    return " ".join(name.lower().split())


@dataclass(frozen=True)
class ClassDef:
    key: str
    index: int
    display_name: str
    source_categories: tuple[str, ...]


@dataclass(frozen=True)
class GarmentTaxonomy:
    version: str
    classes: tuple[ClassDef, ...]

    def keys(self) -> list[str]:
        return [c.key for c in self.classes]

    def index_of(self, key: str) -> int:
        for c in self.classes:
            if c.key == key:
                return c.index
        raise KeyError(key)

    def class_for_source_name(self, name: str) -> ClassDef | None:
        target = normalize_source_name(name)
        for c in self.classes:
            if target in {normalize_source_name(s) for s in c.source_categories}:
                return c
        return None

    def all_source_names(self) -> list[str]:
        return [s for c in self.classes for s in c.source_categories]


@lru_cache(maxsize=None)
def load_garment_taxonomy(version: str = "garment-v1") -> GarmentTaxonomy:
    filename = {"garment-v1": "garment_v1.json"}.get(version)
    if filename is None:
        raise ValueError(f"unknown taxonomy version: {version!r}")
    raw = json.loads(resources.files(__package__).joinpath(filename).read_text(encoding="utf-8"))
    classes = tuple(
        ClassDef(
            key=c["key"],
            index=i,
            display_name=c["display_name"],
            source_categories=tuple(c["source_categories"]),
        )
        for i, c in enumerate(raw["classes"])
    )
    if [c.key for c in classes] != [g.value for g in GarmentClass]:
        raise ValueError("taxonomy JSON keys/order must match GarmentClass enum")
    seen: set[str] = set()
    for c in classes:
        for s in c.source_categories:
            n = normalize_source_name(s)
            if n in seen:
                raise ValueError(f"source category mapped twice: {s!r}")
            seen.add(n)
    if raw["taxonomy_version"] != version:
        raise ValueError("taxonomy_version field does not match requested version")
    return GarmentTaxonomy(version=raw["taxonomy_version"], classes=classes)