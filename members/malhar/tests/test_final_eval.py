import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wearwise_malhar.attributes import final_eval

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "members" / "malhar" / "configs"
POLICY = json.loads((CONFIG_DIR / "attribute_policy_v1.json").read_text(encoding="utf-8"))
DEPLOY = json.loads((CONFIG_DIR / "attribute_deploy_v1.json").read_text(encoding="utf-8"))


def make_data(n=120, n_attributes=None):
    n_attributes = n_attributes or len(POLICY["attributes"])
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=(n, n_attributes)) < 0.4).astype(float)
    return {
        "y": y,
        "known_oracle": np.ones((n, n_attributes)),
        "known_pred": np.ones((n, n_attributes)),
        "image_id": np.arange(n),
        "gt_class": np.zeros(n, dtype=int),
        "pred_class": np.zeros(n, dtype=int),
    }


def test_deployment_config_contains_frozen_temperature_and_hash():
    assert DEPLOY["temperature"] == 1.31
    assert len(DEPLOY["sha256"]) == 64
    assert final_eval.FIXED_TEMPERATURE == 1.31


def test_evaluate_set_uses_fixed_temperature_and_reports_both_rows_and_baseline():
    rng = np.random.default_rng(0)
    data = make_data()
    logits = (data["y"] * 2 - 1) * 2.0 + rng.normal(0, 1, data["y"].shape)

    output = final_eval.evaluate_set(logits, data, POLICY, temperature=1.31)

    assert set(output) == {"oracle_class", "predicted_class"}
    for class_row in output.values():
        assert class_row["temperature"] == 1.31
        assert class_row["macro_ap"] > 0.7
        assert class_row["macro_ap_prevalence_baseline"] is not None
        assert len(class_row["pooled"]) == len(POLICY["attributes"])
        assert all("prevalence_baseline_ap" in row for row in class_row["pooled"])


def test_evaluate_set_rejects_non_frozen_temperature():
    data = make_data()
    with pytest.raises(ValueError, match="exactly 1.31"):
        final_eval.evaluate_set(np.zeros_like(data["y"]), data, POLICY, temperature=1.30)


def test_unknown_pairs_are_excluded_and_coverage_is_reported():
    data = make_data(n=120)
    data["known_oracle"][:20, 0] = 0
    data["known_pred"][:30, 0] = 0
    output = final_eval.evaluate_set(np.zeros_like(data["y"]), data, POLICY)

    oracle = output["oracle_class"]
    assert oracle["pooled"][0]["n_pos"] + oracle["pooled"][0]["n_neg"] == 100
    assert oracle["coverage_report"]["coverage_oracle"] < 1.0
    assert oracle["coverage_report"]["coverage_predicted"] < 1.0


def test_final_eval_sets_require_confirmation():
    with pytest.raises(SystemExit, match="confirm-final"):
        final_eval.validate_final_request(
            ["final_eval_gt"], False, None, 1.31, DEPLOY
        )


def test_final_eval_requires_exact_three_sets():
    with pytest.raises(SystemExit, match="exactly"):
        final_eval.validate_final_request(
            ["final_eval_gt", "final_eval_yolo"], True, None, 1.31, DEPLOY
        )


def test_final_eval_rejects_limit():
    with pytest.raises(SystemExit, match="--limit"):
        final_eval.validate_final_request(
            list(final_eval.FINAL_SET_NAMES), True, 10, 1.31, DEPLOY
        )


def test_final_eval_rejects_changed_temperature():
    with pytest.raises(SystemExit, match="frozen at 1.31"):
        final_eval.validate_final_request(
            list(final_eval.FINAL_SET_NAMES), True, None, 1.30, DEPLOY
        )


def test_checkpoint_hash_must_match_deployment_config(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test checkpoint bytes")
    config = {"sha256": hashlib.sha256(b"different bytes").hexdigest()}

    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        final_eval.verify_checkpoint(checkpoint, config)


def test_checkpoint_hash_accepts_matching_file(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test checkpoint bytes")
    expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    assert final_eval.verify_checkpoint(checkpoint, {"sha256": expected}) == expected


def test_existing_output_is_not_overwritten(tmp_path):
    output = tmp_path / "metrics.json"
    output.write_text("keep this", encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        final_eval.open_output_exclusive(output)

    assert output.read_text(encoding="utf-8") == "keep this"


def test_final_eval_sets_are_refused_without_confirmation_through_cli(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--model", "m.pt", "--crops-root", "c", "--sets", "final_eval_gt",
         "--temperature", "1.31", "--out", "o.json"],
    )
    # The CLI checks confirmation before attempting to open the deployment config.
    with pytest.raises(SystemExit, match="confirm-final"):
        final_eval.main()
