import json
from pathlib import Path

import numpy as np

from wearwise_malhar.attributes.attribute_output import attribute_entries

POLICY = Path(__file__).resolve().parents[3] / "members" / "malhar" / "configs" / "attribute_policy_v1.json"


def test_inapplicable_attributes_are_unknown_without_probability():
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    out = attribute_entries(np.zeros(14), "trousers", policy, temperature=1.3)
    by = {e["name"]: e for e in out}
    assert len(out) == 14
    assert by["fly (opening)"]["status"] == "predicted" and by["fly (opening)"]["probability"] == 0.5
    assert by["mini (length)"] == {"name": "mini (length)", "status": "unknown"}
    assert all("probability" not in e for e in out if e["status"] == "unknown")


def test_temperature_pulls_probabilities_towards_one_half():
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    z = np.full(14, 3.0)
    hot = attribute_entries(z, "tops", policy, temperature=1.0)[0]["probability"]
    cool = attribute_entries(z, "tops", policy, temperature=2.0)[0]["probability"]
    assert 0.5 < cool < hot
