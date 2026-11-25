import numpy as np
import pytest
from test_retrieval_stats import _rows

from wearwise_nakul.retrieval.duplicates import (
    curve_row,
    fit_threshold,
    proposal_scores,
    run_duplicate_study,
)
from wearwise_nakul.retrieval.metrics import l2_normalize
from wearwise_nakul.retrieval.projection import run_study


def _toy():
    f = l2_normalize(np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], np.float32))
    return f, np.array(list("AABB")), np.array(["p1", "p2", "p3", "p4"])


def test_proposal_scores_and_curve():
    p_s, p_ok, a_s = proposal_scores(*_toy())
    assert p_ok.all() and p_s.min() > 0.9 and a_s.max() < 0.3 and len(a_s) == 4
    hi = curve_row(0.5, p_s, p_ok, a_s)
    assert hi["precision"] == 1.0 and hi["recall"] == 1.0 and hi["new_item_false_proposal_rate"] == 0.0
    lo = curve_row(0.05, p_s, p_ok, a_s)
    assert lo["precision"] == 0.5 and lo["new_item_false_proposal_rate"] == 1.0
    assert fit_threshold(p_s, p_ok, a_s, 0.9) == pytest.approx(p_s.min())


def test_fit_threshold_unreachable():
    assert fit_threshold(np.array([0.5]), np.array([False]), np.array([0.2]), 0.9) is None


def test_duplicate_study_zero_steps_learned_equals_frozen():
    rows, feats = _rows()
    res = run_duplicate_study(rows, feats, n_folds=3, seeds=(0,), min_precision=0.9, steps=0)
    assert res["frozen"]["n_present"] == 54 and res["frozen"]["n_absent"] == 54
    assert res["learned"]["per_seed"][0]["tp"] == res["frozen"]["tp"]


def test_scope_contributor_gives_per_user_galleries():
    rows, feats = _rows()
    a = run_study(rows, feats, n_folds=3, seeds=(0,), n_resamples=100, steps=0, scope="contributor")
    assert a["n_queries"] == 54 and a["scope"] == "contributor"
    assert a["results"]["recall@1"]["frozen"] == a["results"]["recall@1"]["learned"]
    assert all(g == 9 for fold in a["folds"] for g in fold["galleries"])


def test_shuffle_control_runs_and_is_flagged():
    pytest.importorskip("torch")
    rows, feats = _rows()
    a = run_study(rows, feats, n_folds=3, seeds=(0,), n_resamples=100, steps=5, p=4, k=2, shuffle_train_labels=True)
    assert a["shuffle_train_labels"] is True and a["n_queries"] == 54