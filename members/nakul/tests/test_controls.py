import numpy as np
from test_retrieval_stats import _rows

from wearwise_nakul.retrieval.controls import METHODS, fit_abtt, run_controlled_study
from wearwise_nakul.retrieval.metrics import l2_normalize


def _offdiag_mean(m):
    return (m @ m.T)[~np.eye(len(m), dtype=bool)].mean()


def test_centering_removes_the_shared_direction():
    rng = np.random.default_rng(0)
    x = l2_normalize((np.ones(16) + 0.1 * rng.normal(size=(50, 16))).astype(np.float32))
    assert _offdiag_mean(x) > 0.7
    c = fit_abtt(x, 0)(x)
    assert abs(_offdiag_mean(c)) < 0.1 and np.allclose(np.linalg.norm(c, axis=1), 1.0, atol=1e-5)
    assert np.isfinite(fit_abtt(x, 3)(x)).all()


def test_controlled_study_structure_and_zero_step_equalities():
    rows, feats = _rows()
    res = run_controlled_study(rows, feats, n_folds=3, seeds=(0,), n_resamples=100, steps=0, scope="contributor")
    assert res["n_queries"] == 54 and set(res["methods"]) == set(METHODS)
    cmp_ = res["comparisons"]
    assert cmp_["learned_vs_frozen"]["recall@1"]["estimate"] == 0.0
    assert abs(cmp_["shuffled_vs_frozen"]["mAP"]["estimate"]) < 1e-9
    assert "learned_vs_shuffled" in cmp_ and "learned_vs_abtt" in cmp_