"""Guarded attribute evaluation with the frozen deployment temperature.

Final evaluation is a one-time operation. It requires Nakul's approval,
--confirm-final, all three final_eval sets, the frozen checkpoint hash, and
an unused output path. Do not retry a run automatically after it starts.
"""

import argparse
import csv
import hashlib
import json
import shlex
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from wearwise_malhar.attributes import metrics as M
from wearwise_malhar.attributes.data import CLASSES, load_policy

FIXED_TEMPERATURE = 1.31
FINAL_SET_NAMES = ("final_eval_gt", "final_eval_yolo", "final_eval_rfdetr")
DEFAULT_DEPLOY_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs" / "attribute_deploy_v1.json"
)
ROWS = (
    ("oracle_class", "known_oracle", "gt_class"),
    ("predicted_class", "known_pred", "pred_class"),
)


def sha256_file(path):
    """Return a file's SHA-256 without loading the entire checkpoint into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_deploy_config(path=DEFAULT_DEPLOY_CONFIG):
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    expected_temperature = config.get("temperature")
    if expected_temperature != FIXED_TEMPERATURE:
        raise SystemExit(
            f"STOP: deployment config temperature must be {FIXED_TEMPERATURE}; "
            f"found {expected_temperature!r}"
        )
    expected_hash = config.get("sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise SystemExit("STOP: deployment config has no valid 64-character SHA-256")
    return config


def validate_final_request(sets, confirm_final, limit, temperature, deploy_config):
    """Validate frozen settings before loading the model or reading crops."""
    if temperature != FIXED_TEMPERATURE:
        raise SystemExit(
            f"STOP: temperature is frozen at {FIXED_TEMPERATURE}; "
            f"refusing --temperature {temperature}"
        )
    if deploy_config.get("temperature") != FIXED_TEMPERATURE:
        raise SystemExit("STOP: deployment config does not specify temperature 1.31")

    is_final = any(name.startswith("final_eval") for name in sets)
    if is_final:
        if not confirm_final:
            raise SystemExit(
                "STOP: final_eval sets need --confirm-final "
                "(one run, after the freeze and Nakul's approval)"
            )
        if set(sets) != set(FINAL_SET_NAMES) or len(sets) != len(FINAL_SET_NAMES):
            raise SystemExit(
                "STOP: final evaluation must include exactly: "
                + ", ".join(FINAL_SET_NAMES)
            )
        if limit is not None:
            raise SystemExit("STOP: --limit is not allowed for the one-time final evaluation")


def open_output_exclusive(path):
    """Create a new output file, refusing to replace an existing result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise SystemExit(f"STOP: output already exists; refusing to overwrite: {path}") from exc


def verify_checkpoint(model_path, deploy_config):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise SystemExit(f"STOP: checkpoint does not exist: {model_path}")
    actual = sha256_file(model_path)
    expected = deploy_config["sha256"].lower()
    if actual.lower() != expected:
        raise SystemExit(
            "STOP: checkpoint SHA-256 mismatch. "
            f"Expected {expected}; found {actual}"
        )
    return actual


def read_set(folder, policy):
    """Read labels and applicability masks for one crop set."""
    labels_path = Path(folder) / "labels.csv"
    with labels_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    ids = [attribute["id"] for attribute in policy["attributes"]]

    def read_matrix(prefix):
        if not rows:
            return np.empty((0, len(ids)), dtype=float)
        return np.asarray(
            [[float(row[f"{prefix}{attribute_id}"]) for attribute_id in ids]
             for row in rows],
            dtype=float,
        )

    return {
        "rows": rows,
        "y": read_matrix("y_"),
        "known_oracle": read_matrix("known_oracle_"),
        "known_pred": read_matrix("known_pred_"),
        "image_id": np.asarray([int(row["image_id"]) for row in rows], dtype=int),
        "gt_class": np.asarray([CLASSES.index(row["gt_class"]) for row in rows], dtype=int),
        "pred_class": np.asarray([CLASSES.index(row["pred_class"]) for row in rows], dtype=int),
    }


def add_prevalence_baseline(evaluation):
    """Add constant-score AP baseline (prevalence) to pooled and class rows.

    For a constant scorer, expected AP under tied scores is positive prevalence.
    This is calculated directly rather than relying on stable-sort tie ordering.
    """
    def add_to_rows(rows):
        baseline_values = []
        for row in rows:
            if row.get("status") == "reported":
                total = row["n_pos"] + row["n_neg"]
                baseline = row["n_pos"] / total if total else None
                row["prevalence_baseline_ap"] = float(baseline) if baseline is not None else None
                if baseline is not None:
                    baseline_values.append(baseline)
            else:
                row["prevalence_baseline_ap"] = None
        return baseline_values

    pooled_baselines = add_to_rows(evaluation["pooled"])
    for class_rows in evaluation["cells"].values():
        add_to_rows(list(class_rows.values()))

    evaluation["macro_ap_prevalence_baseline"] = (
        float(np.mean(pooled_baselines)) if pooled_baselines else None
    )
    return evaluation


def evaluate_set(logits, data, policy, temperature=FIXED_TEMPERATURE):
    if temperature != FIXED_TEMPERATURE:
        raise ValueError(f"final_eval temperature must be exactly {FIXED_TEMPERATURE}")

    names = [attribute["name"] for attribute in policy["attributes"]]
    probabilities = M._sigmoid(np.asarray(logits) / FIXED_TEMPERATURE)
    output = {}
    coverage = M.coverage_report(data["known_oracle"], data["known_pred"])

    for row_name, known_key, class_key in ROWS:
        known = data[known_key]
        result = M.evaluate(
            data["y"], probabilities, known, data[class_key], names, CLASSES
        )
        result.update(
            coverage_report=coverage,
            reliability=M.reliability(probabilities, data["y"], known),
            precision_coverage=M.precision_coverage(probabilities, data["y"], known),
            temperature=FIXED_TEMPERATURE,
        )
        output[row_name] = add_prevalence_baseline(result)
    return output


def _format_metric(value):
    return "n/a" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--crops-root", required=True, type=Path)
    parser.add_argument("--sets", nargs="+", required=True)
    parser.add_argument(
        "--temperature", required=True, type=float,
        help="must be exactly 1.31, from attribute_deploy_v1.json",
    )
    parser.add_argument("--deploy-config", type=Path, default=DEFAULT_DEPLOY_CONFIG)
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None,
                         help="smoke-test limit; prohibited for final_eval sets")
    parser.add_argument("--confirm-final", action="store_true")
    args = parser.parse_args()

    # Fail on a missing final-run confirmation before touching any files.
    if any(name.startswith("final_eval") for name in args.sets) and not args.confirm_final:
        raise SystemExit(
            "STOP: final_eval sets need --confirm-final "
            "(one run, after the freeze and Nakul's approval)"
        )

    deploy_config = load_deploy_config(args.deploy_config)
    validate_final_request(
        args.sets, args.confirm_final, args.limit, args.temperature, deploy_config
    )
    actual_model_hash = verify_checkpoint(args.model, deploy_config)

    policy = load_policy(args.policy) if args.policy else load_policy()
    # Exclusive creation prevents overwriting and reserves the one-time output
    # path before inference begins. If this run fails, investigate before retrying.
    output_handle = open_output_exclusive(args.out)

    from wearwise_malhar.attributes.infer import load_model, logits_for_crops

    with output_handle:
        model = load_model(args.model, n_out=len(policy["attributes"]), device="cpu")
        report = {
            "meta": {
                "model": deploy_config.get("model"),
                "model_sha256": actual_model_hash,
                "temperature_fixed": FIXED_TEMPERATURE,
                "temperature_source": deploy_config.get("temperature_source"),
                "deployment_config": str(args.deploy_config),
                "policy": str(args.policy) if args.policy else "default load_policy()",
                "sets": args.sets,
                "command_argv": sys.argv[1:],
                "command": "python -m wearwise_malhar.attributes.final_eval "
                           + shlex.join(sys.argv[1:]),
            }
        }

        for name in args.sets:
            set_folder = args.crops_root / name
            data = read_set(set_folder, policy)
            n = len(data["rows"]) if args.limit is None else min(args.limit, len(data["rows"]))
            crops = [
                np.asarray(
                    Image.open(set_folder / "crops" / f"{row['ann_id']}.png").convert("RGB")
                )
                for row in data["rows"][:n]
            ]
            logits = logits_for_crops(model, crops, device="cpu")
            data = {
                key: (value[:n] if isinstance(value, np.ndarray) else value[:n])
                for key, value in data.items()
            }
            report[name] = evaluate_set(logits, data, policy, FIXED_TEMPERATURE)

            oracle = report[name]["oracle_class"]
            predicted = report[name]["predicted_class"]
            print(
                f"{name:<22} n={n:<5} "
                f"oracle: macro-AP {_format_metric(oracle['macro_ap'])} "
                f"baseline {_format_metric(oracle['macro_ap_prevalence_baseline'])} "
                f"macro-F1 {_format_metric(oracle['macro_f1'])} "
                f"reported {oracle['n_reported_attributes']}/{oracle['n_attributes']}"
                f" | predicted class: macro-AP {_format_metric(predicted['macro_ap'])} "
                f"baseline {_format_metric(predicted['macro_ap_prevalence_baseline'])} "
                f"macro-F1 {_format_metric(predicted['macro_f1'])} "
                f"reported {predicted['n_reported_attributes']}/{predicted['n_attributes']}"
            )

        json.dump(report, output_handle, indent=2, default=float)
        output_handle.write("\n")
        output_handle.flush()


if __name__ == "__main__":
    main()
