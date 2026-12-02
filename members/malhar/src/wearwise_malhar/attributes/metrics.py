"""M3 metrics following configs/attribute_policy_v1.json (numpy only).

y, known: (N, A) arrays, one row per distinct garment; known = the attribute applies to the garment's class (else UNKNOWN).
Rules: UNKNOWN pairs are excluded from every metric and reported as coverage; an (attribute, class) cell or a pooled
attribute row is reported only with >= 20 positives AND >= 20 negatives, else "insufficient support".
Calibration: one global temperature, cross-fitted by image (fit on 4 folds, apply to the 5th).
"""
import numpy as np

MIN_SUPPORT = 20


def average_precision(y, p):
    y = np.asarray(y, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(p), kind="stable")
    y = y[order]
    precision = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def precision_recall_f1(y, p, thr=0.5):
    pred = np.asarray(p) >= thr
    y = np.asarray(y).astype(bool)
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else (0.0 if tp + fp + fn else float("nan"))
    return float(precision), float(recall), float(f1)


def _row(y, p, thr, min_support):
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    row = {"n_pos": n_pos, "n_neg": n_neg}
    if n_pos >= min_support and n_neg >= min_support:
        precision, recall, f1 = precision_recall_f1(y, p, thr)
        row.update(status="reported", ap=average_precision(y, p), precision=precision, recall=recall, f1=f1)
    else:
        row.update(status="insufficient support")
    return row


def evaluate(y, p, known, classes, attribute_names, class_names, min_support=MIN_SUPPORT, thr=0.5):
    y, p, known, classes = (np.asarray(a) for a in (y, p, known, classes))
    pooled, cells = [], {}
    for a, name in enumerate(attribute_names):
        sel = known[:, a] == 1
        pooled.append({"attribute": name, **_row(y[sel, a], p[sel, a], thr, min_support)})
        cells[name] = {}
        for c, cname in enumerate(class_names):
            m = sel & (classes == c)
            if m.any():
                cells[name][cname] = _row(y[m, a], p[m, a], thr, min_support)
    reported = [r for r in pooled if r["status"] == "reported"]
    return {"pooled": pooled, "cells": cells,
            "macro_f1": float(np.mean([r["f1"] for r in reported])) if reported else None,
            "macro_ap": float(np.mean([r["ap"] for r in reported])) if reported else None,
            "n_reported_attributes": len(reported), "n_attributes": len(pooled),
            "coverage": float((known == 1).mean())}


def coverage_report(known_oracle, known_pred):
    ko, kp = np.asarray(known_oracle) == 1, np.asarray(known_pred) == 1
    return {"coverage_oracle": float(ko.mean()), "coverage_predicted": float(kp.mean()),
            "applicable_pairs_lost_to_wrong_class": int((ko & ~kp).sum()),
            "non_applicable_pairs_shown_because_of_wrong_class": int((~ko & kp).sum())}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def masked_bce(logits, y, known, temperature=1.0):
    p = np.clip(_sigmoid(np.asarray(logits) / temperature), 1e-7, 1 - 1e-7)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    k = np.asarray(known) == 1
    return float(loss[k].mean()) if k.any() else float("nan")


def fit_temperature(logits, y, known, lo=0.25, hi=8.0, iterations=60):
    """Golden-section search on log T for the lowest masked BCE."""
    a, b, phi = np.log(lo), np.log(hi), (np.sqrt(5) - 1) / 2
    f = lambda t: masked_bce(logits, y, known, float(np.exp(t)))  # noqa: E731
    c, d = b - phi * (b - a), a + phi * (b - a)
    for _ in range(iterations):
        if f(c) < f(d):
            b = d
        else:
            a = c
        c, d = b - phi * (b - a), a + phi * (b - a)
    return float(np.exp((a + b) / 2))


def assign_folds(groups, n_folds=5, seed=0):
    """Fold index per row; all rows of one group (image) share a fold."""
    unique = np.array(sorted(set(groups)))
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {g: int(rank % n_folds) for g, rank in zip(unique[order], range(len(unique)))}
    return np.array([fold_of[g] for g in groups])


def crossfit_probabilities(logits, y, known, groups, n_folds=5, seed=0):
    logits = np.asarray(logits)
    folds = assign_folds(groups, n_folds, seed)
    probs, temps = np.zeros_like(logits, dtype=float), []
    for k in range(n_folds):
        train, test = folds != k, folds == k
        t = fit_temperature(logits[train], np.asarray(y)[train], np.asarray(known)[train])
        temps.append(t)
        probs[test] = _sigmoid(logits[test] / t)
    return probs, temps, folds


def reliability(p, y, known, bins=10):
    k = np.asarray(known) == 1
    p, y = np.asarray(p)[k], np.asarray(y)[k]
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            table.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                          "mean_probability": float(p[m].mean()), "fraction_positive": float(y[m].mean())})
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"table": table, "ece": float(ece)}


def precision_coverage(p, y, known, thresholds=(0.3, 0.5, 0.7, 0.8, 0.9, 0.95)):
    k = np.asarray(known) == 1
    p, y = np.asarray(p)[k], np.asarray(y)[k].astype(bool)
    rows = []
    for t in thresholds:
        sel = p >= t
        rows.append({"threshold": t, "tags_shown_share": float(sel.mean()),
                     "precision": float(y[sel].mean()) if sel.any() else None,
                     "recall": float((y & sel).sum() / y.sum()) if y.any() else None})
    return rows
