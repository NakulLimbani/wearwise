"""Personal-photo instance table (CSV) and validation.

Columns: instance_id, photo_path (relative to --root), contributor_id, garment_id, photo_type (worn|flat|hanger)
Optional: photo_id (default = photo_path), mask_path (PNG, white = garment), group (adapt|dev|test, per contributor)
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PHOTO_TYPES = {"worn", "flat", "hanger"}
REQUIRED = ["instance_id", "photo_path", "contributor_id", "garment_id", "photo_type"]


@dataclass(frozen=True)
class Instance:
    instance_id: str
    photo_path: str
    contributor_id: str
    garment_id: str
    photo_type: str
    photo_id: str
    mask_path: str | None = None
    group: str | None = None


def load_instances_csv(path: Path) -> list[Instance]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"instances CSV is missing columns: {missing}")
        rows = []
        for line in reader:
            rows.append(Instance(
                instance_id=line["instance_id"].strip(),
                photo_path=line["photo_path"].strip(),
                contributor_id=line["contributor_id"].strip(),
                garment_id=line["garment_id"].strip(),
                photo_type=line["photo_type"].strip().lower(),
                photo_id=(line.get("photo_id") or line["photo_path"]).strip(),
                mask_path=(line.get("mask_path") or "").strip() or None,
                group=(line.get("group") or "").strip() or None,
            ))
    return rows


def validate_instances(rows: list[Instance]) -> list[str]:
    problems: list[str] = []
    for k, v in Counter(r.instance_id for r in rows).items():
        if v > 1:
            problems.append(f"duplicate instance_id {k}")
    for r in rows:
        if r.photo_type not in PHOTO_TYPES:
            problems.append(f"{r.instance_id}: photo_type {r.photo_type!r} not in {sorted(PHOTO_TYPES)}")
    owners: dict[str, set[str]] = defaultdict(set)
    groups: dict[str, set[str | None]] = defaultdict(set)
    for r in rows:
        owners[r.garment_id].add(r.contributor_id)
        groups[r.contributor_id].add(r.group)
    for g, c in owners.items():
        if len(c) > 1:
            problems.append(f"garment {g} appears under several contributors {sorted(c)}")
    for c, gs in groups.items():
        if len(gs) > 1:
            problems.append(f"contributor {c} has inconsistent group values {sorted(map(str, gs))}")
    return problems


def summarize_instances(rows: list[Instance]) -> dict:
    per_garment = Counter(r.garment_id for r in rows)
    photos_per_garment: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        photos_per_garment[r.garment_id].add(r.photo_id)
    return {
        "n_instances": len(rows),
        "n_contributors": len({r.contributor_id for r in rows}),
        "n_garments": len(per_garment),
        "garments_with_2plus_photos": sum(1 for s in photos_per_garment.values() if len(s) >= 2),
        "by_photo_type": dict(Counter(r.photo_type for r in rows)),
        "by_group": dict(Counter(r.group for r in rows)),
    }


def load_rgb(root: Path, rel: str) -> np.ndarray:
    with Image.open(root / rel) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def load_mask(root: Path, rel: str, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(root / rel) as im:
        m = np.asarray(im.convert("L")) > 127
    if m.shape != shape:
        raise ValueError(f"mask {rel} has shape {m.shape}, image has {shape} (annotate the EXIF-oriented image)")
    return m