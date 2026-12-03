"""Build the shared split manifest from official Fashionpedia files."""

from __future__ import annotations

import json
import logging
import math
import platform
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from wearwise_core.taxonomy import ClassDef, GarmentTaxonomy, load_garment_taxonomy

from wearwise_nakul.data.annotations import Annotations, load_annotations
from wearwise_nakul.data.config import DataConfig
from wearwise_nakul.data.filtering import FilterResult, filter_instances
from wearwise_nakul.data.hashing import (
    HashCache,
    ImageHash,
    hash_images,
    nearest_hamming,
    to_uint64,
)
from wearwise_nakul.data.manifest import (
    MANIFEST_FORMAT,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from wearwise_nakul.data.mapping import build_category_lookup
from wearwise_nakul.data.paths import SOURCE_TRAIN, SOURCE_VAL, DataPaths, ImageResolver
from wearwise_nakul.data.selection import rank_images
from wearwise_nakul.data.splits import assign_partitions, build_groups

logger = logging.getLogger(__name__)


@dataclass
class LoadedData:
    taxonomy: GarmentTaxonomy
    train: Annotations
    val: Annotations
    lookup_train: dict[int, ClassDef]
    lookup_val: dict[int, ClassDef]
    f_train: FilterResult
    f_val: FilterResult


def load_data(cfg: DataConfig, paths: DataPaths) -> LoadedData:
    paths.require("train_json", "val_json")
    taxonomy = load_garment_taxonomy(cfg.taxonomy_version)
    train = load_annotations(paths.train_json)
    val = load_annotations(paths.val_json)
    lt = build_category_lookup(train, taxonomy)
    lv = build_category_lookup(val, taxonomy)
    if {c: k.key for c, k in lt.items()} != {c: k.key for c, k in lv.items()}:
        raise ValueError("train and val category IDs map to different classes; releases are inconsistent")
    return LoadedData(
        taxonomy, train, val, lt, lv,
        filter_instances(train, lt, cfg.filter),
        filter_instances(val, lv, cfg.filter),
    )


def _class_vector(insts, k: int) -> np.ndarray:
    v = np.zeros(k)
    for i in insts:
        v[i.class_index] += 1
    return v


def prepare(cfg: DataConfig, paths: DataPaths) -> Path:
    cfg.validate()
    paths.require("train_json", "val_json", "train_images")
    if cfg.selection.exclude_val_near_duplicates:
        paths.require("val_images")
    data = load_data(cfg, paths)
    tax = data.taxonomy
    k = len(tax.classes)
    art = paths.artifact_dir(cfg.dataset_version)
    art.mkdir(parents=True, exist_ok=True)
    (art / "filter_ledger_train.json").write_text(json.dumps(data.f_train.ledger(), indent=1))
    (art / "filter_ledger_val.json").write_text(json.dumps(data.f_val.ledger(), indent=1))

    resolver = ImageResolver(paths.train_images, paths.val_images)
    cache = HashCache(art / "hash_cache.json")

    eligible_total = len(data.f_train.by_image)
    if cfg.selection.available_only:
        data.f_train.by_image = {
            i: v
            for i, v in data.f_train.by_image.items()
            if resolver.resolve(SOURCE_TRAIN, data.train.images[i]["file_name"]) is not None
        }
        if not data.f_train.by_image:
            raise ValueError("available_only: no eligible train images found on disk")
        logger.warning(
            "available_only: %d of %d eligible train images are on disk; manifest will be PROVISIONAL",
            len(data.f_train.by_image), eligible_total,
        )
    availability: dict[str, Any] = {
        "mode": "available_only" if cfg.selection.available_only else "full_required",
        "train_eligible_in_json": eligible_total,
        "train_eligible_on_disk": len(data.f_train.by_image),
        "val_images_in_json": len(data.val.images),
    }

    ranked = rank_images(data.f_train.by_image, cfg.seed, k)
    pool_n = min(len(ranked), math.ceil(cfg.selection.num_images * cfg.selection.oversample))
    pool = ranked[:pool_n]
    pool_hash = hash_images(pool, data.train, SOURCE_TRAIN, resolver, cache, "hash train pool")

    excluded_val: list[dict[str, Any]] = []
    val_check = "skipped"
    if cfg.selection.exclude_val_near_duplicates:
        val_all = sorted(data.val.images)
        if cfg.selection.available_only:
            val_ids = [
                i for i in val_all
                if resolver.resolve(SOURCE_VAL, data.val.images[i]["file_name"]) is not None
            ]
        else:
            val_ids = val_all
        if not val_ids:
            raise ValueError("no official-val images found on disk for the near-duplicate check")
        availability["val_images_checked"] = len(val_ids)
        val_hash = hash_images(val_ids, data.val, SOURCE_VAL, resolver, cache, "hash official val")
        val_d = to_uint64([val_hash[i].dhash for i in val_ids])
        pool_d = to_uint64([pool_hash[i].dhash for i in pool])
        dist, idx = nearest_hamming(pool_d, val_d)
        val_sha = {val_hash[i].sha256 for i in val_ids}
        for n, iid in enumerate(pool):
            same_bytes = pool_hash[iid].sha256 in val_sha
            if same_bytes or dist[n] <= cfg.split.near_duplicate_hamming:
                nearest = val_ids[int(idx[n])]
                excluded_val.append({
                    "image_id": iid,
                    "file_name": data.train.images[iid]["file_name"],
                    "nearest_val_file": data.val.images[nearest]["file_name"],
                    "hamming": int(dist[n]),
                    "identical_bytes": bool(same_bytes),
                })
        val_check = "performed" if len(val_ids) == len(val_all) else f"partial:{len(val_ids)}/{len(val_all)}"
    excluded_ids = {e["image_id"] for e in excluded_val}
    selected = [i for i in pool if i not in excluded_ids][: cfg.selection.num_images]
    if len(selected) < cfg.selection.num_images:
        logger.warning("selected %d < requested %d images", len(selected), cfg.selection.num_images)

    groups = build_groups(
        selected,
        {i: pool_hash[i].sha256 for i in selected},
        {i: pool_hash[i].dhash for i in selected},
        cfg.split.near_duplicate_hamming,
    )
    counts = {i: _class_vector(data.f_train.by_image[i], k) for i in selected}
    assignment = assign_partitions(groups, counts, cfg.split.fractions, cfg.seed)
    group_of = {iid: g[0] for g in groups for iid in g}

    rank_pos = {iid: n for n, iid in enumerate(ranked)}
    by_part: dict[str, list[int]] = {p: [] for p in cfg.split.fractions}
    for iid in selected:
        by_part[assignment[iid]].append(iid)
    for p in by_part:
        by_part[p].sort()

    def ranked_in(part: str) -> list[int]:
        return sorted(by_part[part], key=lambda i: rank_pos[i])

    subsets = {
        "smoke_train": ranked_in("train")[: cfg.selection.smoke_images],
        "smoke_dev": ranked_in("dev")[: cfg.selection.smoke_dev_images],
        "overfit": ranked_in("train")[: cfg.selection.overfit_images],
    }

    classes = [
        {
            "key": c.key,
            "index": c.index,
            "source_categories": list(c.source_categories),
            "source_category_ids": sorted(cid for cid, cd in data.lookup_train.items() if cd.key == c.key),
        }
        for c in tax.classes
    ]
    image_records = []
    for iid in sorted(selected):
        insts = data.f_train.by_image[iid]
        cc = {c.key: 0 for c in tax.classes}
        for i in insts:
            cc[i.class_key] += 1
        image_records.append({
            "image_id": iid,
            "file_name": data.train.images[iid]["file_name"],
            "partition": assignment[iid],
            "group_id": group_of[iid],
            "sha256": pool_hash[iid].sha256,
            "dhash": f"{pool_hash[iid].dhash:016x}",
            "n_instances": len(insts),
            "class_counts": cc,
        })
    summary = {
        p: {
            "images": len(ids),
            "instances_per_class": {
                c.key: sum(1 for iid in ids for i in data.f_train.by_image[iid] if i.class_key == c.key)
                for c in tax.classes
            },
        }
        for p, ids in by_part.items()
    }
    manifest = {
        "manifest_format": MANIFEST_FORMAT,
        "dataset_version": cfg.dataset_version,
        "taxonomy_version": tax.version,
        "seed": cfg.seed,
        "provisional": bool(cfg.selection.available_only),
        "image_availability": availability,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool_versions": {"python": platform.python_version(), "numpy": np.__version__},
        "config": cfg.to_manifest_dict(),
        "source_files": {
            "train_json": {"name": data.train.path.name, "sha256": data.train.sha256, "size_bytes": data.train.size_bytes},
            "val_json": {"name": data.val.path.name, "sha256": data.val.sha256, "size_bytes": data.val.size_bytes},
        },
        "classes": classes,
        "partitions": by_part,
        "images": image_records,
        "official_val": {
            "role": "final_public_evaluation_only",
            "images": [
                {"image_id": i, "file_name": data.val.images[i]["file_name"]} for i in sorted(data.val.images)
            ],
        },
        "subsets": subsets,
        "near_duplicate_groups": [g for g in groups if len(g) > 1],
        "val_near_duplicate_check": val_check,
        "excluded_val_near_duplicates": excluded_val,
        "summary": summary,
    }
    path = write_manifest(manifest, paths.manifest_dir)
    problems = verify_manifest(load_manifest_raw(path))
    if problems:
        raise RuntimeError(f"freshly written manifest failed verification: {problems}")
    logger.info("manifest written: %s", path)
    return path


def prepare_full(base_manifest: dict[str, Any], cfg: DataConfig, paths: DataPaths) -> tuple[Path, Path]:
    """Derive a full eligible-train manifest while preserving v1's dev/calibration split."""
    base_version = base_manifest["dataset_version"]
    if cfg.dataset_version == base_version:
        raise ValueError("full-train dataset_version must differ from base_version")
    if base_manifest.get("provisional"):
        raise ValueError("cannot derive a full-train manifest from a provisional base manifest")

    base_cfg = config_from_manifest(base_manifest, cfg)
    cfg = DataConfig(
        dataset_version=cfg.dataset_version,
        taxonomy_version=base_cfg.taxonomy_version,
        seed=base_cfg.seed,
        paths=cfg.paths,
        filter=base_cfg.filter,
        selection=replace(base_cfg.selection, available_only=False),
        split=base_cfg.split,
        export=cfg.export,
    )
    cfg.validate()
    paths.require("train_json", "val_json", "train_images", "val_images")
    data = load_data(cfg, paths)
    if data.train.sha256 != base_manifest["source_files"]["train_json"]["sha256"]:
        raise ValueError("train_json differs from the source used to build the base manifest")
    if data.val.sha256 != base_manifest["source_files"]["val_json"]["sha256"]:
        raise ValueError("val_json differs from the source used to build the base manifest")

    base_parts = base_manifest["partitions"]
    if set(base_parts) != {"train", "dev", "calibration"}:
        raise ValueError("base manifest must contain train, dev, and calibration partitions")
    v1_train = set(base_parts["train"])
    eval_train_ids = set(base_parts["dev"]) | set(base_parts["calibration"])
    candidates = sorted(data.f_train.by_image)
    if not candidates or not v1_train.issubset(candidates):
        raise ValueError("base train partition contains images not eligible under the base filter")
    if not eval_train_ids.issubset(candidates):
        raise ValueError("base dev/calibration contains images not eligible under the base filter")

    resolver = ImageResolver(paths.train_images, paths.val_images)
    cache = HashCache(paths.artifact_dir(base_version) / "hash_cache.json")
    candidate_hashes = hash_images(candidates, data.train, SOURCE_TRAIN, resolver, cache, "hash full train candidates")
    eval_train_order = sorted(eval_train_ids)
    official_val_ids = sorted(r["image_id"] for r in base_manifest["official_val"]["images"])
    if not set(official_val_ids).issubset(data.val.images):
        raise ValueError("base manifest official_val contains image ids missing from val_json")
    train_eval_hashes = hash_images(
        eval_train_order, data.train, SOURCE_TRAIN, resolver, cache, "hash frozen train evaluation"
    )
    val_eval_hashes = hash_images(
        official_val_ids, data.val, SOURCE_VAL, resolver, cache, "hash official val"
    )
    eval_hashes: list[tuple[str, int, str, ImageHash]] = [
        ("dev/calibration", iid, data.train.images[iid]["file_name"], train_eval_hashes[iid])
        for iid in eval_train_order
    ]
    eval_hashes.extend(
        ("official_val", iid, data.val.images[iid]["file_name"], val_eval_hashes[iid])
        for iid in official_val_ids
    )
    eval_hashes.sort(key=lambda r: (r[0], r[1], r[2]))
    eval_dhash = to_uint64([r[3].dhash for r in eval_hashes])
    candidate_dhash = to_uint64([candidate_hashes[i].dhash for i in candidates])
    distances, nearest = nearest_hamming(candidate_dhash, eval_dhash)
    eval_sha = {r[3].sha256 for r in eval_hashes}
    records_by_id = {r["image_id"]: r for r in base_manifest["images"]}
    excluded: list[dict[str, Any]] = []
    for pos, iid in enumerate(candidates):
        dist = int(distances[pos])
        ref = eval_hashes[int(nearest[pos])]
        identical = candidate_hashes[iid].sha256 in eval_sha
        is_eval_id = iid in eval_train_ids
        if identical or dist <= cfg.split.near_duplicate_hamming or is_eval_id:
            excluded.append({
                "image_id": iid,
                "file_name": data.train.images[iid]["file_name"],
                "nearest_eval_source": ref[0],
                "nearest_eval_file": ref[2],
                "hamming": dist,
                "identical_bytes": identical,
                "already_in_eval_partition": is_eval_id,
                "retained_v1_train": iid in v1_train,
            })

    excluded_ids = {r["image_id"] for r in excluded}
    train_ids = sorted((set(candidates) - excluded_ids) | v1_train)
    partitions = {
        "train": train_ids,
        "dev": list(base_parts["dev"]),
        "calibration": list(base_parts["calibration"]),
    }

    image_records: list[dict[str, Any]] = []
    used_groups = {int(r["group_id"]) for r in base_manifest["images"]}
    next_group = max(used_groups | set(candidates) | eval_train_ids, default=-1) + 1
    for part, ids in partitions.items():
        for iid in sorted(ids):
            old = records_by_id.get(iid)
            group_id = int(old["group_id"]) if old else next_group
            if old is None:
                next_group += 1
            insts = data.f_train.by_image[iid]
            class_counts = {c.key: 0 for c in data.taxonomy.classes}
            for inst in insts:
                class_counts[inst.class_key] += 1
            h = candidate_hashes[iid]
            image_records.append({
                "image_id": iid,
                "file_name": data.train.images[iid]["file_name"],
                "partition": part,
                "group_id": group_id,
                "sha256": h.sha256,
                "dhash": f"{h.dhash:016x}",
                "n_instances": len(insts),
                "class_counts": class_counts,
            })
    image_records.sort(key=lambda r: r["image_id"])
    summary = {
        part: {
            "images": len(ids),
            "instances_per_class": {
                c.key: sum(
                    1 for iid in ids for inst in data.f_train.by_image[iid] if inst.class_key == c.key
                )
                for c in data.taxonomy.classes
            },
        }
        for part, ids in partitions.items()
    }
    v1_class_counts = {
        c.key: sum(1 for iid in v1_train for inst in data.f_train.by_image[iid] if inst.class_key == c.key)
        for c in data.taxonomy.classes
    }
    v2_class_counts = summary["train"]["instances_per_class"]
    removed = [r for r in excluded if not r["retained_v1_train"]]
    removed_near_duplicates = [
        r for r in removed
        if not r["already_in_eval_partition"] and (r["identical_bytes"] or r["hamming"] <= cfg.split.near_duplicate_hamming)
    ]
    removed_near_duplicates.sort(
        key=lambda r: (not r["identical_bytes"], r["hamming"], r["image_id"])
    )
    forced = [r for r in excluded if r["retained_v1_train"]]
    report = {
        "base_version": base_version,
        "dataset_version": cfg.dataset_version,
        "candidate_images": len(candidates),
        "removed_eval_images": sum(1 for r in removed if r["already_in_eval_partition"]),
        "removed_near_duplicates": len(removed_near_duplicates),
        "removed_examples": removed_near_duplicates[:20],
        "v1_train_near_eval_retained": len(forced),
        "v1_train_near_eval_examples": forced[:20],
        "v1_train_images": len(v1_train),
        "v2_train_images": len(train_ids),
        "instances_per_class": {"v1_train": v1_class_counts, "v2_train": v2_class_counts},
    }

    manifest = deepcopy(base_manifest)
    manifest.update({
        "dataset_version": cfg.dataset_version,
        "config": cfg.to_manifest_dict(),
        "provisional": False,
        "image_availability": {
            "mode": "full_required",
            "train_eligible_in_json": len(candidates),
            "train_eligible_on_disk": len(candidates),
            "val_images_in_json": len(data.val.images),
            "val_images_checked": len(official_val_ids),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool_versions": {"python": platform.python_version(), "numpy": np.__version__},
        "partitions": partitions,
        "images": image_records,
        "near_duplicate_groups": [
            group for group in base_manifest.get("near_duplicate_groups", [])
            if set(group).issubset(set(iid for ids in partitions.values() for iid in ids))
        ],
        "val_near_duplicate_check": "performed against v1 dev/calibration and official_val",
        "excluded_eval_near_duplicates": excluded,
        "summary": summary,
        "derived_from": base_manifest["content_sha256"],
        "derived_from_dataset_version": base_version,
    })
    manifest["subsets"] = deepcopy(base_manifest["subsets"])
    out_manifest = write_manifest(manifest, paths.manifest_dir)
    problems = verify_manifest(load_manifest_raw(out_manifest))
    if problems:
        raise RuntimeError(f"freshly written full-train manifest failed verification: {problems}")
    report_path = paths.manifest_dir / "prepare_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return out_manifest, report_path


def load_manifest_raw(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def config_from_manifest(manifest: dict[str, Any], current: DataConfig) -> DataConfig:
    """Data-defining settings come from the manifest; export settings from the current YAML."""
    base = DataConfig.from_dict({**manifest["config"], "paths": {}})
    return DataConfig(
        dataset_version=base.dataset_version,
        taxonomy_version=base.taxonomy_version,
        seed=base.seed,
        paths=current.paths,
        filter=base.filter,
        selection=base.selection,
        split=base.split,
        export=current.export,
    )


__all__ = ["prepare", "prepare_full", "load_data", "load_manifest", "load_manifest_raw", "config_from_manifest", "LoadedData"]