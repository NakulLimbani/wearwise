import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / "members" / "malhar" / "configs"
CLASSES = ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"]


def test_policy_matches_attributes_and_threshold():
    policy = json.loads((CONFIGS / "attribute_policy_v1.json").read_text(encoding="utf-8"))
    attrs = json.loads((CONFIGS / "attributes_v1.json").read_text(encoding="utf-8"))["attributes"]
    assert policy["applicability_threshold"] == 0.05
    assert [a["id"] for a in policy["attributes"]] == [a["id"] for a in attrs]
    for row in policy["attributes"]:
        for c in CLASSES:
            assert (c in row["applicable_classes"]) == (row["share_of_class_train"][c] >= 0.05 - 1e-4)
        assert row["applicable_classes"], f"{row['name']} applies to no class"


def test_policy_has_evaluation_rules_and_freeze_commit():
    policy = json.loads((CONFIGS / "attribute_policy_v1.json").read_text(encoding="utf-8"))
    ev = policy["evaluation"]
    assert ev["min_support"]["n"] == 20
    assert {"train", "dev", "calibration", "final_eval"} == set(ev["data_roles"])
    assert "coverage" in ev["unknown_scoring"]["rule"]
    assert len(policy["freeze"]["policy_commit"]) >= 7
