"""Loader for official Fashionpedia instance/attribute JSON (COCO-style)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wearwise_nakul.data.hashing import sha256_file

logger = logging.getLogger(__name__)


@dataclass
class Annotations:
    path: Path
    sha256: str
    size_bytes: int
    info: dict[str, Any]
    images: dict[int, dict[str, Any]]
    categories: dict[int, dict[str, Any]]
    attributes: dict[int, dict[str, Any]]
    annotations: list[dict[str, Any]]
    duplicate_image_ids: list[int] = field(default_factory=list)
    duplicate_annotation_ids: list[int] = field(default_factory=list)


def load_annotations(path: Path) -> Annotations:
    logger.info("loading %s (large file; needs several GB RAM)", path)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in raw:
            raise ValueError(f"{path.name}: missing top-level key '{key}'")
    images: dict[int, dict] = {}
    dup_images: list[int] = []
    for rec in raw["images"]:
        if rec["id"] in images:
            dup_images.append(rec["id"])
        images[rec["id"]] = rec
    seen: set[int] = set()
    dup_ann: list[int] = []
    for a in raw["annotations"]:
        if a["id"] in seen:
            dup_ann.append(a["id"])
        seen.add(a["id"])
    return Annotations(
        path=path,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        info=raw.get("info", {}),
        images=images,
        categories={c["id"]: c for c in raw["categories"]},
        attributes={a["id"]: a for a in raw.get("attributes", [])},
        annotations=raw["annotations"],
        duplicate_image_ids=dup_images,
        duplicate_annotation_ids=dup_ann,
    )