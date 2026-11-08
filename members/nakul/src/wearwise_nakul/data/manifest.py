"""Split manifest: the shared, committed source of truth for which images belong to which partition."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

MANIFEST_FORMAT = 1
MANIFEST_NAME = "split_manifest.json"
_VOLATILE = ("created_utc", "tool_versions", "content_sha256")


class ManifestError(ValueError):
    pass


def content_hash(manifest: dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k not in _VOLATILE}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_manifest(manifest: dict[str, Any], directory: Path) -> Path:
    manifest = dict(manifest)
    manifest["content_sha256"] = content_hash(manifest)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST_NAME
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def verify_manifest(manifest: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if manifest.get("manifest_format") != MANIFEST_FORMAT:
        problems.append(f"unsupported manifest_format {manifest.get('manifest_format')!r}")
    if manifest.get("content_sha256") != content_hash(manifest):
        problems.append("content_sha256 mismatch (file edited or corrupted)")
    parts = manifest.get("partitions", {})
    seen: dict[int, str] = {}
    for name, ids in parts.items():
        for i in ids:
            if i in seen:
                problems.append(f"image {i} in both '{seen[i]}' and '{name}'")
            seen[i] = name
    recs = manifest.get("images", [])
    if {r["image_id"] for r in recs} != set(seen):
        problems.append("images list and partitions disagree")
    group_part: dict[int, set[str]] = {}
    for r in recs:
        group_part.setdefault(r["group_id"], set()).add(r["partition"])
        if seen.get(r["image_id"]) != r["partition"]:
            problems.append(f"image {r['image_id']} partition mismatch")
    for g, ps in group_part.items():
        if len(ps) > 1:
            problems.append(f"duplicate group {g} spans partitions {sorted(ps)}")
    val = manifest.get("official_val", {})
    val_ids = {r["image_id"] for r in val.get("images", [])}
    val_names = {r["file_name"] for r in val.get("images", [])}
    if val.get("role") != "final_public_evaluation_only":
        problems.append("official_val role must be final_public_evaluation_only")
    train_names = {r["file_name"] for r in recs}
    if train_names & val_names:
        problems.append("train-source and official-val file names overlap")
    if val_ids and not val_ids.isdisjoint(set()):  # ids live in different files; names are the check
        pass
    sub = manifest.get("subsets", {})
    for key, part in (("smoke_train", "train"), ("overfit", "train"), ("smoke_dev", "dev")):
        for i in sub.get(key, []):
            if seen.get(i) != part:
                problems.append(f"subset {key}: image {i} not in '{part}'")
    return problems


def load_manifest(path: Path) -> dict[str, Any]:
    if path.is_dir():
        path = path / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems = verify_manifest(manifest)
    if problems:
        raise ManifestError("; ".join(problems))
    return manifest