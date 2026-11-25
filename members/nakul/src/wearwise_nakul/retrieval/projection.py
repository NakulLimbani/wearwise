"""Learned residual low-rank adapter on frozen embeddings, evaluated with contributor-held-out folds.

Protocol (fixed before any result is seen): contributors are split into folds by a seeded permutation. For each
fold the adapter is trained on the OTHER contributors' photos (garment ids as classes); the gallery is the
held-out fold only and queries are its eligible photos. The frozen baseline is scored on the identical galleries,
so the difference is paired per query. Hyper-parameters are fixed defaults; nothing is tuned on held-out data.
The adapter is z = normalize(x + (x U) V) with V = 0 at the start, so step 0 equals the frozen space exactly."""

from __future__ import annotations

import numpy as np

from wearwise_nakul.retrieval.metrics import l2_normalize
from wearwise_nakul.retrieval.stats import cluster_bootstrap_diff, per_query_metrics

KEYS = ("hit@1", "hit@3", "hit@5", "ap")


def assign_folds(contributor_ids, n_folds: int, seed: int) -> dict[str, int]:
    ids = sorted(set(contributor_ids))
    if not 2 <= n_folds <= len(ids):
        raise ValueError(f"n_folds must be in [2, {len(ids)}]")
    perm = np.random.default_rng(seed).permutation(len(ids))
    return {ids[int(j)]: pos % n_folds for pos, j in enumerate(perm)}


class Adapter:
    def __init__(self, U: np.ndarray, V: np.ndarray) -> None:
        self.U, self.V = np.asarray(U, np.float32), np.asarray(V, np.float32)

    def apply(self, x) -> np.ndarray:
        x = np.asarray(x, np.float32)
        return l2_normalize(x + (x @ self.U) @ self.V)


def train_adapter(feats, labels, *, rank: int = 32, steps: int = 200, lr: float = 1e-3,
                  weight_decay: float = 1e-2, margin: float = 0.2, p: int = 16, k: int = 4, seed: int = 0) -> Adapter:
    """Batch-hard triplet loss (cosine distance) with P garments x K photos per step."""
    feats, labels = np.asarray(feats, np.float32), np.asarray(labels)
    if k < 2:
        raise ValueError("k must be >= 2")
    d = feats.shape[1]
    groups = {g: np.nonzero(labels == g)[0] for g in np.unique(labels)}
    usable = [g for g, idx in groups.items() if len(idx) >= 2]
    if len(usable) < 2:
        raise ValueError("need at least 2 garments with >= 2 photos in the training fold")
    if steps == 0:  # exact frozen baseline; also lets the harness run without torch
        return Adapter(np.zeros((d, rank), np.float32), np.zeros((rank, d), np.float32))
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_all = torch.from_numpy(feats)
    U = torch.nn.Parameter(torch.randn(d, rank) / float(np.sqrt(d)))
    V = torch.nn.Parameter(torch.zeros(rank, d))
    opt = torch.optim.AdamW([U, V], lr=lr, weight_decay=weight_decay)
    n_p = min(p, len(usable))
    for _ in range(steps):
        chosen = rng.choice(len(usable), size=n_p, replace=False)
        idx = np.concatenate([rng.choice(groups[usable[c]], size=k, replace=len(groups[usable[c]]) < k)
                              for c in chosen])
        lab = torch.from_numpy(np.repeat(np.arange(n_p), k))
        x = x_all[idx]
        z = torch.nn.functional.normalize(x + (x @ U) @ V, dim=1)
        dist = 1.0 - z @ z.T
        same = lab[:, None] == lab[None, :]
        eye = torch.eye(len(idx), dtype=torch.bool)
        hardest_pos = dist.masked_fill(~same | eye, float("-inf")).max(dim=1).values
        hardest_neg = dist.masked_fill(same, float("inf")).min(dim=1).values
        loss = torch.relu(hardest_pos - hardest_neg + margin).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return Adapter(U.detach().numpy(), V.detach().numpy())


def run_study(rows, feats, *, n_folds: int = 5, fold_seed: int = 7, seeds=(0, 1, 2), n_resamples: int = 10000,
              boot_seed: int = 20261124, scope: str = "fold", shuffle_train_labels: bool = False, **train_kw) -> dict:
    """scope='fold': the gallery is all held-out contributors together. scope='contributor': each held-out
    contributor is searched on their own (the product's per-user wardrobe).
    shuffle_train_labels=True is a NEGATIVE CONTROL: training garment labels are randomly permuted, so any gain
    it shows indicates a bug or leakage."""
    if scope not in ("fold", "contributor"):
        raise ValueError("scope must be 'fold' or 'contributor'")
    feats = l2_normalize(np.asarray(feats, np.float32))
    contrib = np.array([r.contributor_id for r in rows])
    garments = np.array([r.garment_id for r in rows])
    photos = np.array([r.photo_id for r in rows])
    fold_of = assign_folds(contrib.tolist(), n_folds, fold_seed)
    fold_idx = np.array([fold_of[c] for c in contrib])
    frozen: dict[str, list] = {k: [] for k in KEYS}
    learned: dict[str, list] = {k: [] for k in KEYS}
    q_contrib: list = []
    q_garment: list = []
    folds_info = []
    for f in range(n_folds):
        test, train = np.nonzero(fold_idx == f)[0], np.nonzero(fold_idx != f)[0]
        lab_train = garments[train]
        adapters = []
        for s in seeds:
            lab = np.random.default_rng(1000 + s).permutation(lab_train) if shuffle_train_labels else lab_train
            adapters.append(train_adapter(feats[train], lab, seed=s, **train_kw))
        if scope == "fold":
            blocks = [test]
        else:
            blocks = [test[contrib[test] == c] for c in sorted(set(contrib[test].tolist()))]
        n_eligible = 0
        for blk in blocks:
            g_b, p_b = garments[blk], photos[blk]
            pq0 = per_query_metrics(feats[blk] @ feats[blk].T, g_b, g_b, p_b, p_b)
            acc = None
            for ad in adapters:
                z = ad.apply(feats[blk])
                pq = per_query_metrics(z @ z.T, g_b, g_b, p_b, p_b)
                acc = {k: pq[k].copy() for k in KEYS} if acc is None else {k: acc[k] + pq[k] for k in KEYS}
            for k in KEYS:
                frozen[k].append(pq0[k])
                learned[k].append(acc[k] / len(adapters))
            gi = blk[pq0["query_index"]]
            q_contrib.append(contrib[gi])
            q_garment.append(garments[gi])
            n_eligible += len(gi)
        folds_info.append({"fold": f, "test_contributors": sorted(set(contrib[test].tolist())),
                           "gallery_size": int(len(test)), "galleries": [int(len(b)) for b in blocks],
                           "eligible_queries": int(n_eligible),
                           "train_garments": int(len(set(garments[train].tolist())))})
    F = {k: np.concatenate(v) for k, v in frozen.items()}
    L = {k: np.concatenate(v) for k, v in learned.items()}
    by_c, by_g = np.concatenate(q_contrib), np.concatenate(q_garment)
    results = {}
    for name, key in (("recall@1", "hit@1"), ("recall@3", "hit@3"), ("recall@5", "hit@5"), ("mAP", "ap")):
        results[name] = {
            "frozen": float(F[key].mean()), "learned": float(L[key].mean()),
            "diff_by_contributor": cluster_bootstrap_diff(L[key], F[key], by_c, n_resamples, 0.95, boot_seed),
            "diff_by_garment": cluster_bootstrap_diff(L[key], F[key], by_g, n_resamples, 0.95, boot_seed),
        }
    return {"n_queries": int(len(by_c)), "n_folds": n_folds, "fold_seed": fold_seed, "seeds": list(seeds),
            "scope": scope, "shuffle_train_labels": shuffle_train_labels,
            "train": {k: v for k, v in train_kw.items()}, "folds": folds_info, "results": results}