"""Duplicate-proposal simulation inside ONE wardrobe (= one contributor), with nested contributor-level protocol."""

from __future__ import annotations

import numpy as np

from wearwise_nakul.retrieval.metrics import l2_normalize
from wearwise_nakul.retrieval.projection import assign_folds, train_adapter


def proposal_scores(feats, garments, photos):
    """Per query photo of one wardrobe: top-1 candidate score when a match is present (and whether that
    candidate is the right garment), and the best score when every photo of the query's garment is removed."""
    feats = np.asarray(feats, np.float32)
    garments, photos = np.asarray(garments), np.asarray(photos)
    sim = feats @ feats.T
    p_s: list[float] = []
    p_ok: list[bool] = []
    a_s: list[float] = []
    for i in range(len(feats)):
        same_garment = garments == garments[i]
        idx = np.nonzero(photos != photos[i])[0]
        if (same_garment[idx]).any():
            j = int(idx[int(np.argmax(sim[i][idx]))])
            p_s.append(float(sim[i][j]))
            p_ok.append(bool(same_garment[j]))
        idx2 = np.nonzero(~same_garment)[0]
        if idx2.size:
            a_s.append(float(sim[i][idx2].max()))
    return np.array(p_s), np.array(p_ok, dtype=bool), np.array(a_s)


def curve_row(thr: float, p_s, p_ok, a_s) -> dict:
    sent = p_s >= thr
    tp = int((sent & p_ok).sum())
    fp_wrong = int((sent & ~p_ok).sum())
    fp_new = int((a_s >= thr).sum())
    n_p, n_a = len(p_s), len(a_s)
    tot = tp + fp_wrong + fp_new
    return {"threshold": float(thr), "tp": tp, "fp_wrong_match": fp_wrong, "fp_new_item": fp_new,
            "n_present": n_p, "n_absent": n_a,
            "precision": tp / tot if tot else None, "recall": tp / n_p if n_p else None,
            "new_item_false_proposal_rate": fp_new / n_a if n_a else None}


def fit_threshold(p_s, p_ok, a_s, min_precision: float) -> float | None:
    """Lowest threshold whose precision on the fitting data is >= min_precision (None if unreachable)."""
    cands = np.unique(np.concatenate([p_s, a_s]))[::-1]
    best = None
    for t in cands:
        r = curve_row(float(t), p_s, p_ok, a_s)
        if r["tp"] > 0 and r["precision"] is not None and r["precision"] >= min_precision:
            best = float(t)
    return best


def _blocks(idx, contrib, feats_t, garments, photos, ids):
    out = []
    for c in ids:
        b = idx[contrib[idx] == c]
        out.append(proposal_scores(feats_t[np.searchsorted(idx, b)], garments[b], photos[b]))
    return out


def _cat(blocks):
    return (np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks]),
            np.concatenate([b[2] for b in blocks]))


def _finalize(counts: dict) -> dict:
    tot = counts["tp"] + counts["fp_wrong_match"] + counts["fp_new_item"]
    return {**counts, "precision": counts["tp"] / tot if tot else None,
            "recall": counts["tp"] / counts["n_present"] if counts["n_present"] else None,
            "new_item_false_proposal_rate": (counts["fp_new_item"] / counts["n_absent"]
                                             if counts["n_absent"] else None)}


def run_duplicate_study(rows, feats, *, n_folds: int = 5, fold_seed: int = 7, seeds=(0, 1, 2),
                        min_precision: float = 0.9, val_fraction: float = 0.25, **train_kw) -> dict:
    feats = l2_normalize(np.asarray(feats, np.float32))
    contrib = np.array([r.contributor_id for r in rows])
    garments = np.array([r.garment_id for r in rows])
    photos = np.array([r.photo_id for r in rows])
    fold_of = assign_folds(contrib.tolist(), n_folds, fold_seed)
    zero = {"tp": 0, "fp_wrong_match": 0, "fp_new_item": 0, "n_present": 0, "n_absent": 0}
    frozen = dict(zero)
    learned = {s: dict(zero) for s in seeds}
    thr_frozen: list = []
    thr_learned: dict = {s: [] for s in seeds}
    all_idx = np.arange(len(rows))

    def add(acc, thr, blocks):
        for p_s, p_ok, a_s in blocks:
            if thr is None:
                acc["n_present"] += len(p_s)
                acc["n_absent"] += len(a_s)
                continue
            r = curve_row(thr, p_s, p_ok, a_s)
            for k in zero:
                acc[k] += r[k]

    for f in range(n_folds):
        test_c = sorted(c for c in set(contrib.tolist()) if fold_of[c] == f)
        rest = sorted(set(contrib.tolist()) - set(test_c))
        perm = np.random.default_rng(fold_seed + f).permutation(len(rest))
        n_val = max(1, int(round(len(rest) * val_fraction)))
        val_c = [rest[int(i)] for i in perm[:n_val]]
        adapt_c = [c for c in rest if c not in val_c]
        val_idx = all_idx[np.isin(contrib, val_c)]
        test_idx = all_idx[np.isin(contrib, test_c)]
        adapt_idx = all_idx[np.isin(contrib, adapt_c)]

        v_blocks = _blocks(val_idx, contrib, feats[val_idx], garments, photos, val_c)
        t_blocks = _blocks(test_idx, contrib, feats[test_idx], garments, photos, test_c)
        thr = fit_threshold(*_cat(v_blocks), min_precision)
        thr_frozen.append(thr)
        add(frozen, thr, t_blocks)

        for s in seeds:
            ad = train_adapter(feats[adapt_idx], garments[adapt_idx], seed=s, **train_kw)
            fv, ft = ad.apply(feats[val_idx]), ad.apply(feats[test_idx])
            v_l = _blocks(val_idx, contrib, fv, garments, photos, val_c)
            t_l = _blocks(test_idx, contrib, ft, garments, photos, test_c)
            thr_s = fit_threshold(*_cat(v_l), min_precision)
            thr_learned[s].append(thr_s)
            add(learned[s], thr_s, t_l)

    per_seed = [{"seed": s, **_finalize(learned[s]), "thresholds": thr_learned[s]} for s in seeds]
    mean = {}
    for k in ("precision", "recall", "new_item_false_proposal_rate"):
        vals = [x[k] for x in per_seed if x[k] is not None]
        mean[k] = float(np.mean(vals)) if vals else None
    return {"min_precision_target": min_precision, "n_folds": n_folds, "seeds": list(seeds),
            "frozen": {**_finalize(frozen), "thresholds": thr_frozen},
            "learned": {"per_seed": per_seed, "mean": mean},
            "note": "threshold fit on validation contributors only; adapter trained on a disjoint third group"}