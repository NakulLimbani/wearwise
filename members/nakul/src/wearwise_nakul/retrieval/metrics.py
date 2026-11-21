"""Retrieval and duplicate-detection metrics (numpy only).

Definitions (fixed before any result is seen):
* A gallery item from the SAME PHOTO as the query is excluded (neither positive nor negative).
* A positive is a gallery item with the same garment id from a DIFFERENT photo.
* Eligible query = has >= 1 positive. Recall@k = share of eligible queries with a positive in the top k.
* AP per eligible query over its positives; mAP = mean AP.
* No-match queries (no positive in the gallery) are scored separately by false_match_rate.
"""

from __future__ import annotations

import numpy as np

DOMAINS = {
    "all->all": (None, None),
    "worn->static": ({"worn"}, {"flat", "hanger"}),
    "static->worn": ({"flat", "hanger"}, {"worn"}),
    "worn->worn": ({"worn"}, {"worn"}),
}


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def retrieval_metrics(sim, q_label, g_label, q_photo, g_photo, ks=(1, 3, 5)) -> dict:
    sim = np.asarray(sim, dtype=np.float64)
    q_label, g_label = np.asarray(q_label), np.asarray(g_label)
    q_photo, g_photo = np.asarray(q_photo), np.asarray(g_photo)
    hits = {k: 0 for k in ks}
    aps: list[float] = []
    eligible = 0
    for i in range(sim.shape[0]):
        valid = g_photo != q_photo[i]
        pos = valid & (g_label == q_label[i])
        n_pos = int(pos.sum())
        if n_pos == 0:
            continue
        eligible += 1
        order = np.argsort(-sim[i][valid], kind="stable")
        ranked = pos[valid][order]
        for k in ks:
            if ranked[:k].any():
                hits[k] += 1
        cum = np.cumsum(ranked)
        ap = (cum[ranked] / (np.nonzero(ranked)[0] + 1)).sum() / n_pos
        aps.append(float(ap))
    out = {"n_queries": int(sim.shape[0]), "n_gallery": int(sim.shape[1]), "n_eligible_queries": eligible}
    for k in ks:
        out[f"recall@{k}"] = hits[k] / eligible if eligible else None
    out["mAP"] = float(np.mean(aps)) if aps else None
    return out


def cross_domain_report(feats, labels, photos, types, ks=(1, 3, 5)) -> dict:
    feats, labels, photos, types = (np.asarray(a) for a in (feats, labels, photos, types))
    sim = feats @ feats.T
    out: dict = {}
    for name, (qt, gt) in DOMAINS.items():
        qi = np.arange(len(types)) if qt is None else np.nonzero(np.isin(types, list(qt)))[0]
        gi = np.arange(len(types)) if gt is None else np.nonzero(np.isin(types, list(gt)))[0]
        if qi.size == 0 or gi.size == 0:
            out[name] = None
            continue
        out[name] = retrieval_metrics(sim[np.ix_(qi, gi)], labels[qi], labels[gi], photos[qi], photos[gi], ks)
    return out


def pair_scores(feats, labels, photos) -> tuple[np.ndarray, np.ndarray]:
    """Cosine scores and same-garment flags for all unordered pairs from different photos."""
    feats, labels, photos = np.asarray(feats), np.asarray(labels), np.asarray(photos)
    sim = feats @ feats.T
    iu, ju = np.triu_indices(len(feats), k=1)
    keep = photos[iu] != photos[ju]
    iu, ju = iu[keep], ju[keep]
    return sim[iu, ju], labels[iu] == labels[ju]


def precision_recall_at(scores, positives, thresholds) -> list[dict]:
    scores, positives = np.asarray(scores), np.asarray(positives, dtype=bool)
    total_pos = int(positives.sum())
    rows = []
    for t in thresholds:
        pred = scores >= t
        tp, fp = int((pred & positives).sum()), int((pred & ~positives).sum())
        rows.append({"threshold": float(t), "tp": tp, "fp": fp,
                     "precision": tp / (tp + fp) if tp + fp else None,
                     "recall": tp / total_pos if total_pos else None})
    return rows


def threshold_for_precision(scores, positives, min_precision: float) -> float | None:
    """Lowest score threshold (max recall) whose precision >= min_precision; None if unreachable.
    With tied scores the realised precision can differ slightly."""
    scores, positives = np.asarray(scores), np.asarray(positives, dtype=bool)
    if scores.size == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    s, p = scores[order], positives[order]
    tp, fp = np.cumsum(p), np.cumsum(~p)
    prec = tp / np.maximum(tp + fp, 1)
    ok = np.nonzero(prec >= min_precision)[0]
    return float(s[ok.max()]) if ok.size else None


def false_match_rate(sim, q_label, g_label, q_photo, g_photo, threshold: float) -> dict:
    sim = np.asarray(sim)
    q_label, g_label = np.asarray(q_label), np.asarray(g_label)
    q_photo, g_photo = np.asarray(q_photo), np.asarray(g_photo)
    n = fm = 0
    for i in range(sim.shape[0]):
        valid = g_photo != q_photo[i]
        if not valid.any() or (valid & (g_label == q_label[i])).any():
            continue
        n += 1
        fm += int(sim[i][valid].max() >= threshold)
    return {"n_no_match_queries": n, "false_match_rate": fm / n if n else None}