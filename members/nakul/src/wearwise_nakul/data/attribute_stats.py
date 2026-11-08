"""Attribute frequency tables from TRAIN/DEV partitions only, to support (not make) the attribute selection."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wearwise_core.taxonomy import GarmentTaxonomy

from wearwise_nakul.data.annotations import Annotations
from wearwise_nakul.data.filtering import FilterResult


def compute_attribute_stats(
    manifest: dict[str, Any],
    train: Annotations,
    f_train: FilterResult,
    tax: GarmentTaxonomy,
    min_support: int,
) -> dict[str, Any]:
    part_of = {r["image_id"]: r["partition"] for r in manifest["images"]}
    count: dict[int, Counter] = defaultdict(Counter)
    per_class: dict[int, Counter] = defaultdict(Counter)
    class_totals: dict[str, Counter] = defaultdict(Counter)
    empty: dict[str, Counter] = defaultdict(Counter)
    for iid, insts in f_train.by_image.items():
        part = part_of.get(iid)
        if part not in ("train", "dev"):
            continue
        for inst in insts:
            class_totals[inst.class_key][part] += 1
            if not inst.attribute_ids:
                empty[inst.class_key][part] += 1
            for a in set(inst.attribute_ids):
                count[a][part] += 1
                if part == "train":
                    per_class[a][inst.class_key] += 1
    rows = []
    for aid, c in count.items():
        meta = train.attributes.get(aid, {})
        rows.append({
            "attribute_id": aid,
            "name": meta.get("name", "?"),
            "supercategory": meta.get("supercategory", "?"),
            "train_count": c["train"],
            "dev_count": c["dev"],
            "candidate": c["train"] >= min_support,
            **{f"train_{k}": per_class[aid][k] for k in tax.keys()},
        })
    rows.sort(key=lambda r: -r["train_count"])
    return {
        "manifest_content_sha256": manifest["content_sha256"],
        "min_support_for_candidate": min_support,
        "note": "Candidates are NOT the frozen attribute set. Inspect visibility/applicability, decide "
                "known-label masking for absent annotations, then freeze 8-15 ids in a versioned file.",
        "empty_attribute_rate": {
            k: {p: (empty[k][p] / class_totals[k][p] if class_totals[k][p] else None) for p in ("train", "dev")}
            for k in tax.keys()
        },
        "rows": rows,
    }


def write_attribute_stats(stats: dict[str, Any], out_dir: Path, keys: list[str]) -> tuple[Path, Path]:
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    jp, cp = out_dir / "attribute_stats.json", out_dir / "attribute_stats.csv"
    jp.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    fields = ["attribute_id", "name", "supercategory", "train_count", "dev_count", "candidate",
              *[f"train_{k}" for k in keys]]
    with open(cp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(stats["rows"])
    return jp, cp