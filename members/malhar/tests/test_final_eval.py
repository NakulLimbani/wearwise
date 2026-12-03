import json
from pathlib import Path

import numpy as np
import pytest

from wearwise_malhar.attributes import final_eval

POLICY = json.loads((Path(__file__).resolve().parents[3] / "members" / "malhar" / "configs"
                     / "attribute_policy_v1.json").read_text(encoding="utf-8"))


def test_evaluate_set_uses_the_fixed_temperature_and_reports_both_class_rows():
    rng = np.random.default_rng(0)
    n, a = 120, len(POLICY["attributes"])
    y = (rng.uniform(size=(n, a)) < 0.4).astype(float)
    data = {"y": y, "known_oracle": np.ones((n, a)), "known_pred": np.ones((n, a)),
            "image_id": np.arange(n), "gt_class": np.zeros(n, int), "pred_class": np.zeros(n, int)}
    logits = (y * 2 - 1) * 2.0 + rng.normal(0, 1, (n, a))
    out = final_eval.evaluate_set(logits, data, POLICY, temperature=1.3)
    assert set(out) == {"oracle_class", "predicted_class"}
    assert out["oracle_class"]["temperature"] == 1.3 and out["oracle_class"]["macro_ap"] > 0.7


def test_final_eval_sets_are_refused_without_confirmation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "--model", "m.pt", "--crops-root", "c", "--sets", "final_eval_gt",
                                     "--temperature", "1.3", "--out", "o.json"])
    with pytest.raises(SystemExit) as exc:
        final_eval.main()
    assert "confirm-final" in str(exc.value)
