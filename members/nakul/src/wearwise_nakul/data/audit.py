"""Annotation audit: structure, defects, mask decodability, taxonomy match, cross-release checks."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from wearwise_core.taxonomy import GarmentTaxonomy

from wearwise_nakul.data.annotations import Annotations
from wearwise_nakul.data.mapping import missing_source_names
from wearwise_nakul.data.masks import MaskError, decode_segmentation, segmentation_kind
from wearwise_nakul.data.paths import ImageIndex

logger = logging.getLogger(__name__)


def audit_annotations(
    ann: Annotations,
    tax: GarmentTaxonomy,
    *,
    image_index: ImageIndex | None,
    mask_sample: int,
    image_size_sample: int,
    seed: int,
    allow_missing: bool = False,
) -> dict[str, Any]:
    blocking: list[str] = []
    seg_kinds: Counter = Counter()
    unknown_img, unknown_cat, unknown_attr = [], [], []
    zero_area, bad_bbox, oob_bbox, empty_attr, crowd = [], [], [], 0, 0
    per_cat: Counter = Counter()
    attr_ids_seen: set[int] = set()
    for a in ann.annotations:
        per_cat[a["category_id"]] += 1
        img = ann.images.get(a["image_id"])
        if img is None:
            unknown_img.append(a["id"])
        if a["category_id"] not in ann.categories:
            unknown_cat.append(a["id"])
        seg_kinds[segmentation_kind(a.get("segmentation"))] += 1
        if float(a.get("area", 0) or 0) <= 0:
            zero_area.append(a["id"])
        bb = a.get("bbox")
        if not (isinstance(bb, list) and len(bb) == 4 and bb[2] > 0 and bb[3] > 0):
            bad_bbox.append(a["id"])
        elif img is not None and (
            bb[0] < -1 or bb[1] < -1 or bb[0] + bb[2] > img["width"] + 1 or bb[1] + bb[3] > img["height"] + 1
        ):
            oob_bbox.append(a["id"])
        ids = a.get("attribute_ids") or []
        if not ids:
            empty_attr += 1
        for x in ids:
            attr_ids_seen.add(x)
            if x not in ann.attributes:
                unknown_attr.append(a["id"])
        crowd += int(a.get("iscrowd", 0) == 1)

    for name, lst in (("annotations with unknown image_id", unknown_img),
                      ("annotations with unknown category_id", unknown_cat),
                      ("annotations with undefined attribute ids", unknown_attr)):
        if lst:
            blocking.append(f"{len(lst)} {name}")
    if ann.duplicate_image_ids:
        blocking.append(f"{len(ann.duplicate_image_ids)} duplicate image ids")
    if ann.duplicate_annotation_ids:
        blocking.append(f"{len(ann.duplicate_annotation_ids)} duplicate annotation ids")
    missing = missing_source_names(ann, tax)
    if missing:
        blocking.append(f"taxonomy source names missing from release: {missing}")

    # pixel-mask decodability + area agreement on a seeded sample
    rng = np.random.default_rng(seed)
    n = len(ann.annotations)
    idxs = rng.choice(n, size=min(mask_sample, n), replace=False) if n else []
    failures, rel = [], []
    for i in idxs:
        a = ann.annotations[int(i)]
        img = ann.images.get(a["image_id"])
        if img is None:
            continue
        try:
            m = decode_segmentation(a.get("segmentation"), img["height"], img["width"])
            area = float(a.get("area", 0) or 0)
            if area > 0:
                rel.append(abs(float(m.sum()) - area) / area)
        except MaskError as exc:
            failures.append({"annotation_id": a["id"], "error": str(exc)})
    if failures:
        blocking.append(f"{len(failures)} mask decode failures in sample of {len(idxs)}")

    warnings: list[str] = []
    size_report: dict[str, Any] = {"checked": 0}
    availability: dict[str, Any] | None = None
    if image_index is not None:
        all_ids = sorted(ann.images)
        on_disk = [i for i in all_ids if image_index.resolve(ann.images[i]["file_name"]) is not None]
        availability = {
            "images_in_json": len(all_ids),
            "found_on_disk": len(on_disk),
            "missing": len(all_ids) - len(on_disk),
        }
        if availability["missing"]:
            msg = f"{availability['missing']} of {len(all_ids)} images missing on disk"
            (warnings if allow_missing else blocking).append(msg)
        if image_size_sample > 0 and on_disk:
            pick = rng.choice(len(on_disk), size=min(image_size_sample, len(on_disk)), replace=False)
            mism = swapped = 0
            for j in pick:
                rec = ann.images[on_disk[int(j)]]
                with Image.open(image_index.resolve(rec["file_name"])) as im:
                    w, h = im.size  # raw size; EXIF orientation NOT applied
                size_report["checked"] += 1
                if (w, h) != (rec["width"], rec["height"]):
                    mism += 1
                    swapped += int((h, w) == (rec["width"], rec["height"]))
            size_report.update(size_mismatch=mism, mismatch_is_swapped_wh=swapped)
        """
        if missing_files:
            blocking.append(f"{len(missing_files)} sampled images missing on disk")
        """

    return {
        "file": ann.path.name,
        "sha256": ann.sha256,
        "images": len(ann.images),
        "instances": len(ann.annotations),
        "category_definitions": len(ann.categories),
        "attribute_definitions": len(ann.attributes),
        "attribute_id_range": [min(ann.attributes, default=None), max(ann.attributes, default=None)],
        "segmentation_kinds": dict(seg_kinds),
        "zero_area_annotations": {"count": len(zero_area), "ids": zero_area[:20]},
        "invalid_bbox": {"count": len(bad_bbox), "ids": bad_bbox[:20]},
        "bbox_out_of_bounds": {"count": len(oob_bbox), "ids": oob_bbox[:20]},
        "crowd_annotations": crowd,
        "empty_attribute_lists": empty_attr,
        "per_category": {ann.categories[c]["name"]: v for c, v in sorted(per_cat.items()) if c in ann.categories},
        "mask_decode": {
            "sampled": len(idxs), "failures": failures[:20],
            "area_rel_diff_median": float(np.median(rel)) if rel else None,
            "area_rel_diff_p95": float(np.percentile(rel, 95)) if rel else None,
            "note": "area field vs decoded pixel count; informational, not a pass/fail criterion",
        },
        "image_size_check": size_report,
        "image_availability": availability,
        "warnings": warnings,
        "blocking_errors": blocking,
    }


def compare_releases(train: Annotations, val: Annotations) -> dict[str, Any]:
    cat_t = {c: v["name"] for c, v in train.categories.items()}
    cat_v = {c: v["name"] for c, v in val.categories.items()}
    att_t = {c: v["name"] for c, v in train.attributes.items()}
    att_v = {c: v["name"] for c, v in val.attributes.items()}
    names_t = {r["file_name"] for r in train.images.values()}
    names_v = {r["file_name"] for r in val.images.values()}
    blocking = []
    if cat_t != cat_v:
        blocking.append("category taxonomies differ between train and val")
    if att_t != att_v:
        blocking.append("attribute taxonomies differ between train and val")
    if names_t & names_v:
        blocking.append(f"{len(names_t & names_v)} overlapping file names between train and val")
    if set(train.images) & set(val.images):
        blocking.append("overlapping image ids between train and val (informational: ids are per-file)")
    return {
        "category_taxonomy_equal": cat_t == cat_v,
        "attribute_taxonomy_equal": att_t == att_v,
        "overlapping_file_names": len(names_t & names_v),
        "overlapping_image_ids": len(set(train.images) & set(val.images)),
        "note": "Name/id equality does not prove absence of visually near-duplicate images; "
                "prepare runs a perceptual-hash check against official val.",
        "blocking_errors": blocking,
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")


def summarize(label: str, rep: dict[str, Any]) -> str:
    lines = [f"== {label} =="]
    for k in ("images", "instances", "category_definitions", "attribute_definitions"):
        if k in rep:
            lines.append(f"  {k}: {rep[k]}")
    if "zero_area_annotations" in rep:
        lines.append(f"  zero-area annotations: {rep['zero_area_annotations']['count']}")
        lines.append(f"  segmentation kinds: {rep['segmentation_kinds']}")
        lines.append(f"  mask decode failures (sample): {len(rep['mask_decode']['failures'])}/{rep['mask_decode']['sampled']}")
    if rep.get("image_availability"):
        lines.append(f"  images on disk: {rep['image_availability']}")
    for w in rep.get("warnings", []):
        lines.append(f"  WARNING: {w}")
    for b in rep["blocking_errors"]:
        lines.append(f"  BLOCKING: {b}")
    return "\n".join(lines)