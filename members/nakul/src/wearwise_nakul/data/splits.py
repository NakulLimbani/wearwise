"""Duplicate-aware grouping and group-level, class-balanced partition assignment."""

from __future__ import annotations

import numpy as np

from wearwise_nakul.data.hashing import close_pairs

PARTITIONS = ("train", "dev", "calibration")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def build_groups(
    image_ids: list[int],
    sha256: dict[int, str],
    dhash: dict[int, int],
    hamming_threshold: int,
) -> list[list[int]]:
    """Group images with identical bytes or dHash distance <= threshold (transitively)."""
    n = len(image_ids)
    uf = _UnionFind(n)
    first_by_sha: dict[str, int] = {}
    for idx, iid in enumerate(image_ids):
        s = sha256[iid]
        if s in first_by_sha:
            uf.union(first_by_sha[s], idx)
        else:
            first_by_sha[s] = idx
    arr = np.array([dhash[i] for i in image_ids], dtype=np.uint64)
    for i, j in close_pairs(arr, hamming_threshold):
        uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for idx, iid in enumerate(image_ids):
        groups.setdefault(uf.find(idx), []).append(iid)
    out = [sorted(g) for g in groups.values()]
    out.sort(key=lambda g: g[0])
    return out


def assign_partitions(
    groups: list[list[int]],
    class_counts: dict[int, np.ndarray],
    fractions: dict[str, float],
    seed: int,
) -> dict[int, str]:
    """Greedy group assignment minimising squared relative deficit of per-class instance counts
    (plus image count) against the target fractions. Whole groups never straddle partitions."""
    names = [p for p in PARTITIONS if p in fractions]
    k = len(next(iter(class_counts.values()))) + 1
    vec = {}
    for g in groups:
        v = np.zeros(k)
        for iid in g:
            v[:-1] += class_counts[iid]
            v[-1] += 1
        vec[g[0]] = v
    total = sum(vec.values())
    target = {p: fractions[p] * total for p in names}
    current = {p: np.zeros(k) for p in names}

    rng = np.random.default_rng(seed)
    tiebreak = {g[0]: rng.random() for g in groups}
    rarity = {g[0]: float(np.max(vec[g[0]][:-1] / np.maximum(total[:-1], 1.0))) for g in groups}
    ordered = sorted(groups, key=lambda g: (-rarity[g[0]], tiebreak[g[0]]))

    assignment: dict[int, str] = {}
    for g in ordered:
        v = vec[g[0]]
        best, best_cost = None, None
        for p in names:
            scale = target[p] + 1.0
            after = ((current[p] + v - target[p]) / scale) ** 2
            before = ((current[p] - target[p]) / scale) ** 2
            cost = float(after.sum() - before.sum())
            if best_cost is None or cost < best_cost:
                best, best_cost = p, cost
        current[best] += v
        for iid in g:
            assignment[iid] = best
    return assignment