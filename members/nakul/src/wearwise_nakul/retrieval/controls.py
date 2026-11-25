"""Controlled comparison: learned adapter vs frozen, label-free post-processing and a shuffled-label control."""

from __future__ import annotations

import numpy as np

from wearwise_nakul.retrieval.metrics import l2_normalize
from wearwise_nakul.retrieval.projection import KEYS, assign_folds, train_adapter
from wearwise_nakul.retrieval.stats import cluster_bootstrap_diff, per_query_metrics

METHODS = ("frozen", "centered", "abtt", "learned", "shuffled")
COMPARISONS = (("learned", "frozen"), ("centered", "frozen"), ("abtt", "frozen"), ("shuffled", "frozen"),
               ("learned", "centered"), ("learned", "abtt"), ("learned", "shuffled"))
METRICS = (("recall@1", "hit@1"), ("recall@3", "hit@3"), ("recall@5", "hit@5"), ("mAP", "ap"))


def fit_abtt(train_feats, n_components: int):
    """'All-but-the-top': subtract the TRAINING mean, remove the top principal directions, re-normalise."""
    x = np.asarray(train_feats, np.float64)
    mu = x.mean(axis=0)
    comps = None
    if n_components > 0:
        _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
        comps = vt[:n_components]

    def apply(f):
        f = np.asarray(f, np.float64) - mu
        if comps is not None:
            f = f - (f @ comps.T) @ comps
        return l2_normalize(f.astype(np.float32))

    return apply


def run_controlled_study(rows, feats, *, n_folds: int = 5, fold_seed: int = 7, seeds=(0, 1, 2),
                         scope: str = "contributor", abtt_components: int = 5, n_resamples: int = 10000,
                         boot_seed: int = 20261124, **train_kw) -> dict:
    if scope not in ("fold", "contributor"):
        raise ValueError("scope must be 'fold' or 'contributor'")
    feats = l2_normalize(np.asarray(feats, np.float32))
    contrib = np.array([r.contributor_id for r in rows])
    garments = np.array([r.garment_id for r in rows])
    photos = np.array([r.photo_id for r in rows])
    fold_of = assign_folds(contrib.tolist(), n_folds, fold_seed)
    fold_idx = np.array([fold_of[c] for c in contrib])
    per = {m: {k: [] for k in KEYS} for m in METHODS}
    q_contrib: list = []
    for f in range(n_folds):
        test, train = np.nonzero(fold_idx == f)[0], np.nonzero(fold_idx != f)[0]
        center, abtt = fit_abtt(feats[train], 0), fit_abtt(feats[train], abtt_components)
        lab = garments[train]
        learned = [train_adapter(feats[train], lab, seed=s, **train_kw) for s in seeds]
        shuffled = [train_adapter(feats[train], np.random.default_rng(1000 + s).permutation(lab), seed=s,
                                  **train_kw) for s in seeds]
        if scope == "fold":
            blocks = [test]
        else:
            blocks = [test[contrib[test] == c] for c in sorted(set(contrib[test].tolist()))]
        for blk in blocks:
            g_b, p_b, fb = garments[blk], photos[blk], feats[blk]
            spaces = {"frozen": [fb], "centered": [center(fb)], "abtt": [abtt(fb)],
                      "learned": [a.apply(fb) for a in learned], "shuffled": [a.apply(fb) for a in shuffled]}
            qi = None
            for m in METHODS:
                acc = None
                for z in spaces[m]:
                    pq = per_query_metrics(z @ z.T, g_b, g_b, p_b, p_b)
                    qi = pq["query_index"] if qi is None else qi
                    acc = {k: pq[k].copy() for k in KEYS} if acc is None else {k: acc[k] + pq[k] for k in KEYS}
                for k in KEYS:
                    per[m][k].append(acc[k] / len(spaces[m]))
            q_contrib.append(contrib[blk[qi]])
    arr = {m: {k: np.concatenate(v) for k, v in per[m].items()} for m in METHODS}
    by_c = np.concatenate(q_contrib)
    return {
        "n_queries": int(len(by_c)), "scope": scope, "n_folds": n_folds, "fold_seed": fold_seed,
        "seeds": list(seeds), "abtt_components": abtt_components, "train": dict(train_kw),
        "methods": {m: {name: float(arr[m][key].mean()) for name, key in METRICS} for m in METHODS},
        "comparisons": {
            f"{a}_vs_{b}": {name: cluster_bootstrap_diff(arr[a][key], arr[b][key], by_c, n_resamples, 0.95, boot_seed)
                            for name, key in METRICS}
            for a, b in COMPARISONS},
    }