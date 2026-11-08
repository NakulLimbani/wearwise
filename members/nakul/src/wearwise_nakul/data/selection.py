"""Rare-class-aware, seeded image ranking (Efraimidis-Spirakis weighted sampling without replacement)."""

from __future__ import annotations

import numpy as np

from wearwise_nakul.data.filtering import Instance


def rank_images(by_image: dict[int, list[Instance]], seed: int, num_classes: int) -> list[int]:
    """Return ALL eligible image ids ranked by random priority; rare classes rank earlier.

    Image weight = max over classes present of 1/sqrt(instance frequency of that class).
    Taking a prefix of the ranking yields a rare-class-enriched random subset. Deterministic given seed.
    """
    image_ids = sorted(by_image)
    if not image_ids:
        return []
    freq = np.zeros(num_classes, dtype=np.float64)
    for insts in by_image.values():
        for i in insts:
            freq[i.class_index] += 1
    inv_sqrt = 1.0 / np.sqrt(np.maximum(freq, 1.0))
    weights = np.array(
        [max(inv_sqrt[i.class_index] for i in by_image[iid]) for iid in image_ids], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    u = np.maximum(rng.random(len(image_ids)), 1e-300)
    keys = np.log(u) / weights
    order = np.argsort(-keys, kind="stable")
    return [image_ids[int(i)] for i in order]