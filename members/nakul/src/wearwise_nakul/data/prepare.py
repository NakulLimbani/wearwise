"""Build the shared split manifest from official Fashionpedia files."""

from __future__ import annotations

import json
import logging
import math
import platform
from dataclasses import dataclass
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


__all__ = ["prepare", "load_data", "load_manifest", "load_manifest_raw", "config_from_manifest", "LoadedData"]