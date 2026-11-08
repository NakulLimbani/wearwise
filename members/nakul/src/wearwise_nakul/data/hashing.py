"""File hashes: SHA-256 (exact duplicates) and 64-bit dHash (near duplicates), with a disk cache."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

if TYPE_CHECKING:
    from wearwise_nakul.data.annotations import Annotations
    from wearwise_nakul.data.paths import ImageResolver

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def dhash64(path: Path) -> int:
    """Difference hash on the EXIF-oriented image (9x8 grayscale, horizontal gradient bits)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        gray = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


@dataclass(frozen=True)
class ImageHash:
    sha256: str
    dhash: int


class HashCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict] = {}
        self._dirty = 0
        if path.is_file():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    def get(self, key: str, file_path: Path) -> ImageHash | None:
        e = self._data.get(key)
        st = file_path.stat()
        if e and e["size"] == st.st_size and e["mtime_ns"] == st.st_mtime_ns:
            return ImageHash(e["sha256"], int(e["dhash"], 16))
        return None

    def put(self, key: str, file_path: Path, h: ImageHash) -> None:
        st = file_path.stat()
        self._data[key] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": h.sha256,
            "dhash": f"{h.dhash:016x}",
        }
        self._dirty += 1
        if self._dirty >= 2000:
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data), encoding="utf-8")
        os.replace(tmp, self.path)
        self._dirty = 0


def hash_images(
    image_ids: list[int],
    ann: Annotations,
    source_split: str,
    resolver: ImageResolver,
    cache: HashCache,
    desc: str = "hashing",
) -> dict[int, ImageHash]:
    missing: list[str] = []
    out: dict[int, ImageHash] = {}
    for image_id in tqdm(image_ids, desc=desc):
        fn = ann.images[image_id]["file_name"]
        p = resolver.resolve(source_split, fn)
        if p is None:
            missing.append(fn)
            continue
        key = f"{source_split}/{fn}"
        h = cache.get(key, p)
        if h is None:
            h = ImageHash(sha256_file(p), dhash64(p))
            cache.put(key, p, h)
        out[image_id] = h
    cache.save()
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} {source_split} images not found on disk (first 10): {missing[:10]}. "
            "Check the image folder paths."
        )
    return out


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between uint64 arrays -> (len(a), len(b)) int32."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.int32)
    x = np.bitwise_xor(a[:, None], b[None, :])
    return _POPCOUNT[x.view(np.uint8).reshape(m, n, 8)].sum(axis=2, dtype=np.int32)


def close_pairs(hashes: np.ndarray, threshold: int, chunk: int = 512) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for s in range(0, len(hashes), chunk):
        d = hamming_matrix(hashes[s : s + chunk], hashes)
        rows, cols = np.nonzero(d <= threshold)
        for r, c in zip(rows, cols, strict=True):
            i, j = s + int(r), int(c)
            if i < j:
                pairs.append((i, j))
    return pairs


def nearest_hamming(query: np.ndarray, ref: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Per query: (min distance, index of nearest ref). Distance 65 / index -1 if ref is empty."""
    dist = np.full(len(query), 65, dtype=np.int32)
    idx = np.full(len(query), -1, dtype=np.int64)
    if len(ref) == 0:
        return dist, idx
    for s in range(0, len(query), chunk):
        d = hamming_matrix(query[s : s + chunk], ref)
        idx[s : s + chunk] = d.argmin(axis=1)
        dist[s : s + chunk] = d.min(axis=1)
    return dist, idx


def to_uint64(hashes: list[int]) -> np.ndarray:
    return np.array(hashes, dtype=np.uint64)