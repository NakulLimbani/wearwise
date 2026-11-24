"""Per-query retrieval metrics and paired cluster-bootstrap intervals (numpy only)."""

from __future__ import annotations

import numpy as np


def per_query_metrics(sim, q_label, g_label, q_photo, g_photo, ks=(1, 3, 5)) -> dict[str, np.ndarray]:
    """Same definitions as metrics.retrieval_metrics, but one value per ELIGIBLE query (>= 1 positive)."""
    sim = np.asarray(sim, dtype=np.float64)
    q_label, g_label = np.asarray(q_label), np.asarray(g_label)
    q_photo, g_photo = np.asarray(q_photo), np.asarray(g_photo)
    idx: list[int] = []
    aps: list[float] = []
    hits: dict[int, list[float]] = {k: [] for k in ks}
    for i in range(sim.shape[0]):
        valid = g_photo != q_photo[i]
        pos = valid & (g_label == q_label[i])
        n_pos = int(pos.sum())
        if n_pos == 0:
            continue
        order = np.argsort(-sim[i][valid], kind="stable")
        ranked = pos[valid][order]
        idx.append(i)
        for k in ks:
            hits[k].append(float(ranked[:k].any()))
        cum = np.cumsum(ranked)
        aps.append(float((cum[ranked] / (np.nonzero(ranked)[0] + 1)).sum() / n_pos))
    out = {"query_index": np.array(idx, dtype=int), "ap": np.array(aps)}
    for k in ks:
        out[f"hit@{k}"] = np.array(hits[k])
    return out


def cluster_bootstrap_diff(a, b, clusters, n_resamples: int = 10000, confidence: float = 0.95, seed: int = 0) -> dict:
    """Percentile bootstrap CI of mean(a) - mean(b) for PAIRED per-query values; whole clusters are resampled
    (e.g. contributors or garments). Pass b = zeros for a plain interval of mean(a)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    clusters = np.asarray(clusters)
    if not (a.shape == b.shape == clusters.shape):
        raise ValueError("a, b and clusters must have the same shape")
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = len(uniq)
    sum_d = np.bincount(inv, weights=a - b, minlength=k)
    cnt = np.bincount(inv, minlength=k).astype(float)
    draws = np.random.default_rng(seed).integers(0, k, size=(n_resamples, k))
    diffs = sum_d[draws].sum(axis=1) / cnt[draws].sum(axis=1)
    lo, hi = np.percentile(diffs, [(1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100])
    return {"estimate": float((a - b).mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_clusters": int(k), "n_resamples": int(n_resamples)}