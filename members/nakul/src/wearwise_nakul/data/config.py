"""Strictly validated data-preparation configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def _build(cls: type, data: dict[str, Any] | None, name: str):
    data = dict(data or {})
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"unknown keys in '{name}': {sorted(unknown)}")
    return cls(**data)


@dataclass(frozen=True)
class FilterConfig:
    min_area_px: float = 400.0
    drop_crowd: bool = True


@dataclass(frozen=True)
class SelectionConfig:
    num_images: int = 4000
    oversample: float = 1.15
    smoke_images: int = 128
    smoke_dev_images: int = 32
    overfit_images: int = 16
    exclude_val_near_duplicates: bool = True
    available_only: bool = False


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.8
    dev: float = 0.1
    calibration: float = 0.1
    near_duplicate_hamming: int = 4

    @property
    def fractions(self) -> dict[str, float]:
        return {"train": self.train, "dev": self.dev, "calibration": self.calibration}


@dataclass(frozen=True)
class ExportConfig:
    coco_category_id_base: int = 1
    yolo_polygon_strategy: str = "largest_component"
    yolo_simplify_epsilon: float = 0.5
    link_mode: str = "copy"
    final_eval_include_empty: bool = True


@dataclass(frozen=True)
class DataConfig:
    dataset_version: str = "fashionpedia-v1"
    taxonomy_version: str = "garment-v1"
    seed: int = 20261106
    paths: dict[str, str | None] = field(default_factory=dict)
    filter: FilterConfig = field(default_factory=FilterConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DataConfig:
        raw = dict(raw)
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError(f"unknown top-level keys: {sorted(unknown)}")
        cfg = cls(
            dataset_version=raw.get("dataset_version", "fashionpedia-v1"),
            taxonomy_version=raw.get("taxonomy_version", "garment-v1"),
            seed=int(raw.get("seed", 20261106)),
            paths=dict(raw.get("paths") or {}),
            filter=_build(FilterConfig, raw.get("filter"), "filter"),
            selection=_build(SelectionConfig, raw.get("selection"), "selection"),
            split=_build(SplitConfig, raw.get("split"), "split"),
            export=_build(ExportConfig, raw.get("export"), "export"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        fr = self.split.fractions
        if any(v <= 0 for v in fr.values()) or abs(sum(fr.values()) - 1.0) > 1e-6:
            raise ConfigError("split fractions must be > 0 and sum to 1")
        if not 0 <= self.split.near_duplicate_hamming <= 16:
            raise ConfigError("near_duplicate_hamming must be in [0, 16]")
        s = self.selection
        if min(s.num_images, s.smoke_images, s.smoke_dev_images, s.overfit_images) <= 0:
            raise ConfigError("selection counts must be positive")
        if s.oversample < 1.0:
            raise ConfigError("oversample must be >= 1.0")
        if self.filter.min_area_px < 0:
            raise ConfigError("min_area_px must be >= 0")
        e = self.export
        if e.link_mode not in {"copy", "hardlink", "symlink"}:
            raise ConfigError("link_mode must be copy|hardlink|symlink")
        if e.yolo_polygon_strategy != "largest_component":
            raise ConfigError("only yolo_polygon_strategy=largest_component is implemented")
        if e.coco_category_id_base not in (0, 1):
            raise ConfigError("coco_category_id_base must be 0 or 1")

    def to_manifest_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("paths")  # machine-specific; never written to the committed manifest
        return d


def load_config(path: Path) -> DataConfig:
    with open(path, encoding="utf-8") as f:
        return DataConfig.from_dict(yaml.safe_load(f) or {})