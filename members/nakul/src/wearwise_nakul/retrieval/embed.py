"""Crop + embed instances with a (frozen) encoder; results are cached on disk."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from wearwise_core.embeddings import EmbeddingInputMode

from wearwise_nakul.retrieval.crops import PREPROCESSING_VERSION, make_crop
from wearwise_nakul.retrieval.dataset import Instance, load_mask, load_rgb


def build_crops(rows: list[Instance], root: Path, mode: str, size: int = 224) -> list[np.ndarray]:
    crops, last_path, image = [], None, None
    for r in rows:
        if r.photo_path != last_path:
            image, last_path = load_rgb(root, r.photo_path), r.photo_path
        mask = load_mask(root, r.mask_path, image.shape[:2]) if r.mask_path else None
        crops.append(make_crop(image, mask, mode, size=size))
    return crops

def _file_sig(root: Path, rel: str | None) -> list:
    if not rel:
        return []
    st = (root / rel).stat()
    return [rel, st.st_size, st.st_mtime_ns]

def embed_instances(rows, root, encoder, mode, *, batch_size=32, size=224, cache_dir=None) -> np.ndarray:
    mode = EmbeddingInputMode(mode)
    cache_path = None
    if cache_dir is not None:
        """key = hashlib.sha256(json.dumps(
            [encoder.cache_id, mode.value, PREPROCESSING_VERSION, [r.instance_id for r in rows]]
        ).encode("utf-8")).hexdigest()[:16]"""
        key = hashlib.sha256(json.dumps([
            encoder.cache_id, mode.value, PREPROCESSING_VERSION, str(Path(root).resolve()),
            [[r.instance_id, _file_sig(Path(root), r.photo_path), _file_sig(Path(root), r.mask_path)] for r in rows],
        ]).encode("utf-8")).hexdigest()[:16]
        cache_path = Path(cache_dir) / f"emb_{encoder.cache_id}_{mode.value}_{key}.npy"
        if cache_path.is_file():
            return np.load(cache_path)
    feats = encoder.encode(build_crops(rows, Path(root), mode.value, size), batch_size=batch_size)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, feats)
    return feats