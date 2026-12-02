import numpy as np

from wearwise_malhar.attributes import metrics as m


def test_average_precision_perfect_and_worst():
    y = np.array([1, 1, 0, 0])
    assert m.average_precision(y, np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert m.average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) < 0.5


def test_min_support_and_unknown_exclusion():
    rng = np.random.default_rng(0)
    n = 80
    y = np.zeros((n, 2))
    y[:30, 0] = 1                                          # attribute 0: 30 positives, 50 negatives
    y[:5, 1] = 1                                           # attribute 1: only 5 positives
    known = np.ones((n, 2))
    known[40:, 0] = 0                                      # half the pairs of attribute 0 are UNKNOWN
    p = np.clip(y * 0.8 + rng.uniform(0, 0.15, (n, 2)), 0, 1)
    res = m.evaluate(y, p, known, classes=np.zeros(n, int), attribute_names=["a", "b"], class_names=["tops"])
    row = {r["attribute"]: r for r in res["pooled"]}
    assert row["a"]["n_pos"] + row["a"]["n_neg"] == 40     # UNKNOWN pairs are excluded from the counts
    assert row["a"]["n_neg"] == 10 and row["a"]["status"] == "insufficient support"   # only 10 negatives left
    assert row["b"]["status"] == "insufficient support"
    assert res["coverage"] == (known == 1).mean()


def test_reported_when_supported():
    n = 100
    y = np.zeros((n, 1)); y[:50, 0] = 1
    p = np.where(y == 1, 0.9, 0.1)
    res = m.evaluate(y, p, np.ones((n, 1)), np.zeros(n, int), ["a"], ["tops"])
    assert res["pooled"][0]["status"] == "reported" and res["pooled"][0]["f1"] == 1.0
    assert res["cells"]["a"]["tops"]["status"] == "reported"


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, (4000, 1))
    y = (rng.uniform(size=z.shape) < 1 / (1 + np.exp(-z / 2.0))).astype(float)   # true temperature 2
    t = m.fit_temperature(z, y, np.ones_like(y))
    assert 1.7 < t < 2.3


def test_crossfit_keeps_an_image_in_one_fold_and_never_fits_on_the_test_fold():
    groups = np.repeat(np.arange(50), 3)
    folds = m.assign_folds(groups)
    for g in range(50):
        assert len(set(folds[groups == g])) == 1
    assert set(folds) == set(range(5))
    rng = np.random.default_rng(2)
    z = rng.normal(0, 2, (150, 2)); y = (rng.uniform(size=z.shape) < 0.5).astype(float)
    probs, temps, _ = m.crossfit_probabilities(z, y, np.ones_like(y), groups)
    assert probs.shape == z.shape and len(temps) == 5


def test_coverage_report_counts_pairs_lost_to_class_errors():
    ko = np.array([[1, 1], [1, 0]]); kp = np.array([[1, 0], [0, 0]])
    rep = m.coverage_report(ko, kp)
    assert rep["applicable_pairs_lost_to_wrong_class"] == 2 and rep["non_applicable_pairs_shown_because_of_wrong_class"] == 0
