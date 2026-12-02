"""Attribute evaluation with a FIXED temperature (no refitting): for the frozen calibration constants applied to a new split.

python -m wearwise_malhar.attributes.final_eval --model attribute_model_v1.pt --crops-root CROPS --sets final_eval_gt ... --out metrics.json
Sets whose name starts with "final_eval" need --confirm-final and must be run ONCE (after the freeze, with Nakul's go).
Each set is a folder under --crops-root written by attributes.build_crops (crops/*.png + labels.csv).
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from wearwise_malhar.attributes import metrics as M
from wearwise_malhar.attributes.data import CLASSES, load_policy

ROWS = (("oracle_class", "known_oracle_", "gt_class"), ("predicted_class", "known_pred_", "pred_class"))


def read_set(folder, policy):
    rows = list(csv.DictReader(open(Path(folder) / "labels.csv", newline="", encoding="utf-8")))
    ids = [a["id"] for a in policy["attributes"]]
    arr = lambda prefix: np.array([[float(r[f"{prefix}{i}"]) for i in ids] for r in rows])  # noqa: E731
    return {"rows": rows, "y": arr("y_"), "known_oracle": arr("known_oracle_"), "known_pred": arr("known_pred_"),
            "image_id": np.array([int(r["image_id"]) for r in rows]),
            "gt_class": np.array([CLASSES.index(r["gt_class"]) for r in rows]),
            "pred_class": np.array([CLASSES.index(r["pred_class"]) for r in rows])}


def evaluate_set(logits, data, policy, temperature):
    names = [a["name"] for a in policy["attributes"]]
    probs = M._sigmoid(np.asarray(logits) / temperature)
    out = {}
    for row, prefix, class_key in ROWS:
        known = data["known_oracle"] if prefix == "known_oracle_" else data["known_pred"]
        ev = M.evaluate(data["y"], probs, known, data[class_key], names, CLASSES)
        ev.update(coverage_report=M.coverage_report(data["known_oracle"], data["known_pred"]),
                  reliability=M.reliability(probs, data["y"], known),
                  precision_coverage=M.precision_coverage(probs, data["y"], known), temperature=temperature)
        out[row] = ev
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--crops-root", required=True, type=Path)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--temperature", type=float, required=True, help="fixed, from the calibration split (attribute_deploy_v1.json)")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="only the first N crops per set (smoke test)")
    ap.add_argument("--confirm-final", action="store_true")
    args = ap.parse_args()
    if any(s.startswith("final_eval") for s in args.sets) and not args.confirm_final:
        raise SystemExit("STOP: final_eval sets need --confirm-final (one run, after the freeze and Nakul's go)")
    policy = load_policy(args.policy) if args.policy else load_policy()
    from wearwise_malhar.attributes.infer import load_model, logits_for_crops

    model = load_model(args.model, n_out=len(policy["attributes"]))
    report = {"meta": {"model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
                       "temperature_fixed": args.temperature, "sets": args.sets}}
    for name in args.sets:
        data = read_set(args.crops_root / name, policy)
        n = len(data["rows"]) if args.limit is None else min(args.limit, len(data["rows"]))
        crops = [np.asarray(Image.open(args.crops_root / name / "crops" / f"{r['ann_id']}.png").convert("RGB"))
                 for r in data["rows"][:n]]
        logits = logits_for_crops(model, crops)
        data = {k: (v[:n] if isinstance(v, np.ndarray) else v[:n]) for k, v in data.items()}
        report[name] = evaluate_set(logits, data, policy, args.temperature)
        o = report[name]["oracle_class"]; p = report[name]["predicted_class"]
        print(f"{name:<22} n={n:<5} oracle: macro-AP {o['macro_ap']:.3f} macro-F1 {o['macro_f1']:.3f} reported {o['n_reported_attributes']}/14"
              f" | predicted class: macro-AP {p['macro_ap']:.3f} macro-F1 {p['macro_f1']:.3f} reported {p['n_reported_attributes']}/14")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
