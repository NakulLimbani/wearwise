"""Canonical COCO references plus model-specific RF-DETR and YOLO exports."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from wearwise_core.taxonomy import GarmentTaxonomy

from wearwise_nakul.data.annotations import Annotations
from wearwise_nakul.data.config import ExportConfig
from wearwise_nakul.data.filtering import FilterResult, Instance
from wearwise_nakul.data.masks import MaskError, decode_segmentation, mask_to_polygon
from wearwise_nakul.data.paths import SOURCE_TRAIN, SOURCE_VAL, ImageResolver

logger = logging.getLogger(__name__)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def place_image(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    elif mode == "symlink":
        try:
            os.symlink(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def categories_block(tax: GarmentTaxonomy, base: int) -> list[dict[str, Any]]:
    return [
        {
            "id": c.index + base,
            "name": c.key,
            "supercategory": "garment",
            "source_categories": list(c.source_categories),
        }
        for c in tax.classes
    ]


def _coco_annotation(inst: Instance, base: int) -> dict[str, Any]:
    return {
        "id": inst.annotation_id,
        "image_id": inst.image_id,
        "category_id": inst.class_index + base,
        "bbox": list(inst.bbox),
        "area": inst.area,
        "iscrowd": inst.iscrowd,
        "segmentation": inst.segmentation,  # original polygons/RLE preserved
        "attribute_ids": list(inst.attribute_ids),
        "source_category_id": inst.source_category_id,
        "source_category_name": inst.source_category_name,
    }


def build_coco(
    image_ids: list[int],
    ann: Annotations,
    by_image: dict[int, list[Instance]],
    tax: GarmentTaxonomy,
    base: int,
    *,
    source_split: str,
    basename_only: bool,
    info_extra: dict[str, Any],
    skip_empty: bool = False,
) -> dict[str, Any]:
    images, annotations = [], []
    names: set[str] = set()
    for iid in sorted(image_ids):
        insts = by_image.get(iid, [])
        if skip_empty and not insts:
            continue
        rec = ann.images[iid]
        fn = Path(rec["file_name"]).name if basename_only else rec["file_name"]
        if basename_only:
            if fn in names:
                raise ValueError(f"duplicate base file name in export: {fn}")
            names.add(fn)
        images.append({
            "id": iid, "file_name": fn, "width": rec["width"], "height": rec["height"],
            "source_split": source_split,
        })
        annotations.extend(_coco_annotation(i, base) for i in insts)
    return {
        "info": {"description": "WearWise export", **info_extra},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories_block(tax, base),
    }


def export_canonical(
    manifest: dict[str, Any],
    train: Annotations,
    val: Annotations,
    f_train: FilterResult,
    f_val: FilterResult,
    tax: GarmentTaxonomy,
    out_dir: Path,
    cfg: ExportConfig,
    *,
    evaluation_reference_dir: Path | None = None,
) -> dict[str, Path]:
    """One canonical reference JSON per partition; every model is evaluated against these."""
    info = {
        "dataset_version": manifest["dataset_version"],
        "taxonomy_version": manifest["taxonomy_version"],
        "manifest_content_sha256": manifest["content_sha256"],
    }
    out: dict[str, Path] = {}
    for part, ids in manifest["partitions"].items():
        doc = build_coco(ids, train, f_train.by_image, tax, cfg.coco_category_id_base,
                         source_split=SOURCE_TRAIN, basename_only=False, info_extra=info)
        out[part] = out_dir / f"{part}.coco.json"
        write_json(out[part], doc)
    val_ids = [r["image_id"] for r in manifest["official_val"]["images"]]
    doc = build_coco(val_ids, val, f_val.by_image, tax, cfg.coco_category_id_base,
                     source_split=SOURCE_VAL, basename_only=False, info_extra=info,
                     skip_empty=not cfg.final_eval_include_empty)
    out["final_eval"] = out_dir / "final_eval.coco.json"
    write_json(out["final_eval"], doc)
    if evaluation_reference_dir is not None:
        for part in ("dev", "calibration", "final_eval"):
            source = evaluation_reference_dir / f"{part}.coco.json"
            if not source.is_file():
                raise FileNotFoundError(f"missing frozen evaluation reference: {source}")
            shutil.copyfile(source, out[part])
    write_json(out_dir / "class_map.json", class_map(tax, cfg, manifest))
    return out


def class_map(tax: GarmentTaxonomy, cfg: ExportConfig, manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "taxonomy_version": tax.version,
        "manifest_content_sha256": manifest["content_sha256"],
        "coco_category_id_base": cfg.coco_category_id_base,
        "classes": [
            {"key": c.key, "canonical_index": c.index,
             "coco_category_id": c.index + cfg.coco_category_id_base, "yolo_class_id": c.index}
            for c in tax.classes
        ],
    }


def plan_splits(manifest: dict[str, Any], subset: str) -> dict[str, list[int]]:
    parts, sub = manifest["partitions"], manifest["subsets"]
    if subset == "full":
        return {"train": list(parts["train"]), "valid": list(parts["dev"])}
    if subset == "smoke":
        return {"train": list(sub["smoke_train"]), "valid": list(sub["smoke_dev"])}
    if subset == "overfit":
        return {"train": list(sub["overfit"]), "valid": list(sub["overfit"])}
    raise ValueError(f"unknown subset {subset!r}")


def export_rfdetr(
    manifest: dict[str, Any],
    train: Annotations,
    f_train: FilterResult,
    tax: GarmentTaxonomy,
    resolver: ImageResolver,
    out_dir: Path,
    subset: str,
    cfg: ExportConfig,
) -> Path:
    """RF-DETR COCO layout: train/ and valid/ each with images + _annotations.coco.json.
    Calibration and official-val are deliberately NOT written here."""
    plan = plan_splits(manifest, subset)
    info = {"manifest_content_sha256": manifest["content_sha256"], "subset": subset}
    for split, ids in plan.items():
        for iid in ids:
            fn = train.images[iid]["file_name"]
            place_image(resolver.require(SOURCE_TRAIN, fn), out_dir / split / Path(fn).name, cfg.link_mode)
        doc = build_coco(ids, train, f_train.by_image, tax, cfg.coco_category_id_base,
                         source_split=SOURCE_TRAIN, basename_only=True, info_extra=info)
        write_json(out_dir / split / "_annotations.coco.json", doc)
    write_json(out_dir / "class_map.json", class_map(tax, cfg, manifest))
    return out_dir


def export_yolo(
    manifest: dict[str, Any],
    train: Annotations,
    f_train: FilterResult,
    tax: GarmentTaxonomy,
    resolver: ImageResolver,
    out_dir: Path,
    subset: str,
    cfg: ExportConfig,
) -> Path:
    """Ultralytics segmentation layout (one largest-component polygon per instance; fidelity reported)."""
    plan = plan_splits(manifest, subset)
    split_dir = {"train": "train", "valid": "val"}
    ious: list[float] = []
    stats = {"instances_written": 0, "skipped_no_polygon": 0, "skipped_mask_error": 0, "multi_component": 0}
    for split, ids in plan.items():
        sd = split_dir[split]
        (out_dir / "labels" / sd).mkdir(parents=True, exist_ok=True)
        for iid in ids:
            rec = train.images[iid]
            h, w = rec["height"], rec["width"]
            fn = rec["file_name"]
            place_image(resolver.require(SOURCE_TRAIN, fn), out_dir / "images" / sd / Path(fn).name, cfg.link_mode)
            lines = []
            for inst in f_train.by_image.get(iid, []):
                try:
                    mask = decode_segmentation(inst.segmentation, h, w)
                except MaskError:
                    stats["skipped_mask_error"] += 1
                    continue
                res = mask_to_polygon(mask, cfg.yolo_simplify_epsilon)
                if res.points is None or len(res.points) < 3:
                    stats["skipped_no_polygon"] += 1
                    continue
                if res.n_components > 1:
                    stats["multi_component"] += 1
                xs = np.clip(res.points[:, 0] / w, 0.0, 1.0)
                ys = np.clip(res.points[:, 1] / h, 0.0, 1.0)
                coords = " ".join(f"{v:.6f}" for pair in zip(xs, ys, strict=True) for v in pair)
                lines.append(f"{inst.class_index} {coords}")
                ious.append(res.iou)
                stats["instances_written"] += 1
            (out_dir / "labels" / sd / f"{Path(fn).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n"
            )
    names = "\n".join(f"  {c.index}: {c.key}" for c in tax.classes)
    (out_dir / "data.yaml").write_text(
        f"path: {json.dumps(out_dir.resolve().as_posix())}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
        encoding="utf-8", newline="\n",
    )
    arr = np.array(ious) if ious else np.array([0.0])
    report = {
        **stats,
        "polygon_strategy": cfg.yolo_polygon_strategy,
        "simplify_epsilon": cfg.yolo_simplify_epsilon,
        "polygon_vs_mask_iou": {
            "mean": float(arr.mean()), "min": float(arr.min()), "p05": float(np.percentile(arr, 5)),
        },
        "note": "Holes and extra connected components are dropped by YOLO polygon targets; "
                "evaluate both models against the canonical original masks.",
    }
    write_json(out_dir / "conversion_report.json", report)
    write_json(out_dir / "class_map.json", class_map(tax, cfg, manifest))
    return out_dir