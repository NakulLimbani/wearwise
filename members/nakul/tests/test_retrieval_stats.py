import numpy as np
import pytest
from wearwise_core.embeddings import EmbeddingInputMode  # noqa: F401  (ensures core is importable)

from wearwise_nakul.retrieval.dataset import Instance
from wearwise_nakul.retrieval.metrics import l2_normalize, retrieval_metrics
from wearwise_nakul.retrieval.projection import Adapter, assign_folds, run_study, train_adapter
from wearwise_nakul.retrieval.stats import cluster_bootstrap_diff, per_query_metrics


def _toy():
    sim = np.array([[1.0, 0.1, 0.5, 0.1], [0.9, 1.0, 0.3, 0.2], [0.2, 0.3, 1.0, 0.8], [0.1, 0.2, 0.8, 1.0]])
    return sim, np.array(list("AABB")), np.array(["p1", "p2", "p3", "p4"])


def test_per_query_matches_aggregate():
    sim, labels, photos = _toy()
    agg = retrieval_metrics(sim, labels, labels, photos, photos)
    pq = per_query_metrics(sim, labels, labels, photos, photos)
    assert pq["hit@1"].mean() == agg["recall@1"] == 0.75
    assert abs(pq["ap"].mean() - agg["mAP"]) < 1e-12 and list(pq["query_index"]) == [0, 1, 2, 3]


def test_cluster_bootstrap_known_cases():
    r = cluster_bootstrap_diff(np.ones(10), np.zeros(10), np.repeat(np.arange(5), 2), n_resamples=500, seed=1)
    assert r["estimate"] == 1.0 and r["ci_low"] == 1.0 and r["ci_high"] == 1.0
    r = cluster_bootstrap_diff(np.array([1.0, 1, 0, 0]), np.zeros(4), np.array([0, 0, 1, 1]), n_resamples=2000, seed=2)
    assert r["estimate"] == 0.5 and r["ci_low"] == 0.0 and r["ci_high"] == 1.0


def test_assign_folds_deterministic_and_complete():
    ids = [f"C{i:02d}" for i in range(1, 11)]
    a, b = assign_folds(ids, 5, 7), assign_folds(ids, 5, 7)
    assert a == b and set(a) == set(ids) and set(a.values()) == set(range(5))
    with pytest.raises(ValueError):
        assign_folds(ids, 11, 7)


def test_adapter_starts_at_the_frozen_space():
    x = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)
    ad = Adapter(np.ones((8, 3)), np.zeros((3, 8)))
    assert np.allclose(ad.apply(x), l2_normalize(x), atol=1e-6)


def _rows():
    rng, rows, feats = np.random.default_rng(0), [], []
    for c in range(6):
        for g in range(3):
            center = rng.normal(size=8)
            for p in range(3):
                gid = f"C{c}-G{g}"
                rows.append(Instance(f"{gid}-{p}", "x", f"C{c}", gid, "worn", f"{gid}-{p}"))
                feats.append(center + 0.05 * rng.normal(size=8))
    return rows, np.array(feats, np.float32)


def test_study_harness_with_zero_steps_equals_frozen():
    rows, feats = _rows()
    res = run_study(rows, feats, n_folds=3, seeds=(0,), n_resamples=200, steps=0)
    r1 = res["results"]["recall@1"]
    assert res["n_queries"] == 54 and r1["frozen"] == r1["learned"] >= 0.9
    assert r1["diff_by_contributor"]["estimate"] == 0.0 and r1["diff_by_garment"]["ci_high"] == 0.0


def test_train_adapter_updates_weights():
    pytest.importorskip("torch")
    rows, feats = _rows()
    ad = train_adapter(feats, [r.garment_id for r in rows], rank=4, steps=5, p=4, k=2,
                       margin=2.0, seed=0)
    assert ad.U.shape == (8, 4) and ad.V.shape == (4, 8) and np.abs(ad.V).sum() > 0