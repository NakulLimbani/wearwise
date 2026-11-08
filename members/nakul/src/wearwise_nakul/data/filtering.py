"""Deterministic instance filtering with an explicit exclusion ledger."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from wearwise_core.taxonomy import ClassDef

from wearwise_nakul.data.annotations import Annotations
from wearwise_nakul.data.config import FilterConfig

UNKNOWN_IMAGE = "unknown_image"
UNMAPPED = "unmapped_category"  # shoes, accessories, apparel parts: out of scope by design
MISSING_SEG = "missing_segmentation"
ZERO_AREA = "zero_area"
INVALID_BBOX = "invalid_bbox"
CROWD = "crowd"
BELOW_MIN = "below_min_area"
DEFECT_REASONS = (UNKNOWN_IMAGE, MISSING_SEG, ZERO_AREA, INVALID_BBOX)


@dataclass(eq=False)
class Instance:
    annotation_id: int
    image_id: int
    source_category_id: int
    source_category_name: str
    class_key: str
    class_index: int
    bbox: tuple[float, float, float, float]  # COCO xywh
    area: float
    iscrowd: int
    attribute_ids: tuple[int, ...]
    segmentation: Any


@dataclass
class FilterResult:
    by_image: dict[int, list[Instance]] = field(default_factory=dict)
    excluded: Counter = field(default_factory=Counter)
    unmapped_by_name: Counter = field(default_factory=Counter)
    defect_examples: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    kept_per_class: Counter = field(default_factory=Counter)

    def ledger(self) -> dict[str, Any]:
        return {
            "kept_instances": sum(self.kept_per_class.values()),
            "kept_images": len(self.by_image),
            "kept_per_class": dict(self.kept_per_class),
            "excluded": dict(self.excluded),
            "unmapped_by_category_name": dict(self.unmapped_by_name),
            "defect_examples_annotation_ids": {k: v for k, v in self.defect_examples.items()},
        }


def _valid_bbox(bbox: Any) -> bool:
    try:
        return len(bbox) == 4 and float(bbox[2]) > 0 and float(bbox[3]) > 0
    except (TypeError, ValueError):
        return False


def filter_instances(
    ann: Annotations,
    lookup: dict[int, ClassDef],
    cfg: FilterConfig,
) -> FilterResult:
    res = FilterResult()

    def drop(reason: str, ann_id: int) -> None:
        res.excluded[reason] += 1
        if reason in DEFECT_REASONS and len(res.defect_examples[reason]) < 20:
            res.defect_examples[reason].append(ann_id)

    for a in ann.annotations:
        if a["image_id"] not in ann.images:
            drop(UNKNOWN_IMAGE, a["id"])
            continue
        cls = lookup.get(a["category_id"])
        if cls is None:
            res.excluded[UNMAPPED] += 1
            res.unmapped_by_name[ann.categories.get(a["category_id"], {}).get("name", "?")] += 1
            continue
        seg = a.get("segmentation")
        if seg in (None, [], {}):
            drop(MISSING_SEG, a["id"])
            continue
        area = float(a.get("area", 0) or 0)
        if area <= 0:
            drop(ZERO_AREA, a["id"])
            continue
        if not _valid_bbox(a.get("bbox")):
            drop(INVALID_BBOX, a["id"])
            continue
        if cfg.drop_crowd and int(a.get("iscrowd", 0)) == 1:
            res.excluded[CROWD] += 1
            continue
        if area < cfg.min_area_px:
            res.excluded[BELOW_MIN] += 1
            continue
        res.by_image.setdefault(a["image_id"], []).append(
            Instance(
                annotation_id=a["id"],
                image_id=a["image_id"],
                source_category_id=a["category_id"],
                source_category_name=ann.categories[a["category_id"]]["name"],
                class_key=cls.key,
                class_index=cls.index,
                bbox=tuple(float(v) for v in a["bbox"]),
                area=area,
                iscrowd=int(a.get("iscrowd", 0)),
                attribute_ids=tuple(a.get("attribute_ids") or ()),
                segmentation=seg,
            )
        )
        res.kept_per_class[cls.key] += 1
    return res