"""Run the retrieval/duplicate evaluation protocol on embedded instances."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wearwise_nakul.retrieval.dataset import (
    Instance,
    load_instances_csv,
    summarize_instances,
    validate_instances,
)
from wearwise_nakul.retrieval.metrics import (
    cross_domain_report,
    false_match_rate,
    pair_scores,
    precision_recall_at,
    threshold_for_precision,
)


def _arrays(rows: list[Instance]):
    return (np.array([r.garment_id for r in rows]), np.array([r.photo_id for r in rows]),
            np.array([r.photo_type for r in rows]))


def evaluate_features(rows: list[Instance], feats, ks=(1, 3, 5), target_precisions=(0.9, 0.95)) -> dict:
    feats = np.asarray(feats, dtype=np.float32)
    labels, photos, types = _arrays(rows)
    scores, positives = pair_scores(feats, labels, photos)
    return {
        "n_instances": len(rows),
        "n_garments": int(len(set(labels.tolist()))),
        "retrieval": cross_domain_report(feats, labels, photos, types, ks),
        "pairs": {
            "n_pairs": int(scores.size),
            "n_positive_pairs": int(positives.sum()),
            "in_sample_threshold_for_precision": {
                str(p): threshold_for_precision(scores, positives, p) for p in target_precisions},
            "note": "in-sample thresholds are for inspection only; report threshold_transfer instead",
        },
    }


def threshold_transfer(rows, feats, fit_groups, apply_groups, min_precision: float) -> dict | None:
    """Choose the duplicate threshold on the fit groups, apply it unchanged to the other groups."""
    feats = np.asarray(feats, dtype=np.float32)
    fit_i = [i for i, r in enumerate(rows) if r.group in set(fit_groups)]
    app_i = [i for i, r in enumerate(rows) if r.group in set(apply_groups)]
    if not fit_i or not app_i:
        return None
    fl, fp, _ = _arrays([rows[i] for i in fit_i])
    s, p = pair_scores(feats[fit_i], fl, fp)
    thr = threshold_for_precision(s, p, min_precision)
    if thr is None:
        return {"min_precision_target": min_precision, "fit_threshold": None}
    al, ap, _ = _arrays([rows[i] for i in app_i])
    s2, p2 = pair_scores(feats[app_i], al, ap)
    sim = feats[app_i] @ feats[app_i].T
    return {"min_precision_target": min_precision, "fit_threshold": thr,
            "apply": precision_recall_at(s2, p2, [thr])[0],
            **false_match_rate(sim, al, al, ap, ap, thr)}


def run_eval_cli(*, instances: Path, root: Path, encoder_name: str, pool: str, modes: list[str],
                 device: str | None, out: Path, cache_dir: Path | None, batch_size: int) -> int:
    from wearwise_nakul.retrieval.embed import embed_instances
    from wearwise_nakul.retrieval.encoders import FrozenEncoder

    rows = load_instances_csv(instances)
    problems = validate_instances(rows)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 2
    enc = FrozenEncoder(encoder_name, device=device, pool=pool)
    report = {"instances_file": str(instances), "summary": summarize_instances(rows),
              "encoder": encoder_name, "pool": pool, "modes": {}}
    for mode in modes:
        feats = embed_instances(rows, root, enc, mode, batch_size=batch_size, cache_dir=cache_dir)
        prov = enc.provenance(mode)
        entry = {"provenance": prov.model_dump(mode="json"), "space_id": prov.space_id,
                 **evaluate_features(rows, feats)}
        if any(r.group for r in rows):
            entry["threshold_transfer_dev_to_test_p90"] = threshold_transfer(rows, feats, {"dev"}, {"test"}, 0.9)
        report["modes"][mode] = entry
        for dom, m in entry["retrieval"].items():
            if m:
                print(f"[{mode}] {dom}: eligible={m['n_eligible_queries']} R@1={m['recall@1']} "
                      f"R@5={m['recall@5']} mAP={m['mAP']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0