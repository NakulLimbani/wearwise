import numpy as np

from wearwise_malhar.attributes.support_table import support_from_rows


def test_counts_use_only_applicable_pairs_and_the_20_20_rule():
    policy = {"attributes": [{"name": "a"}, {"name": "b"}]}
    n = 60
    y = np.zeros((n, 2)); y[:25, 0] = 1                    # attribute a: 25 positives
    known = np.ones((n, 2)); known[:10, 0] = 0             # 10 garments (positives) are not applicable
    classes = np.zeros(n, int)
    t = support_from_rows(y, known, classes, policy)
    a = {r["attribute"]: r for r in t["pooled"]}["a"]
    assert (a["n_pos"], a["n_neg"]) == (15, 35) and not a["reportable"]     # 15 positives < 20
    b = {r["attribute"]: r for r in t["pooled"]}["b"]
    assert (b["n_pos"], b["n_neg"]) == (0, 60) and not b["reportable"]
    y[:40, 1] = 1
    assert {r["attribute"]: r for r in support_from_rows(y, known, classes, policy)["pooled"]}["b"]["reportable"]
