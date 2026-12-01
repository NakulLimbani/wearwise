"""Studio attributes.json entries from model logits (numpy only; the torch inference lives in the batch script).

Studio format per item: [{"name": "floral", "probability": 0.82, "status": "predicted"}, ...];
status "unknown" = the attribute does not apply to the item's class under policy v1 (no probability is given).
"""
import numpy as np

REVIEW_NOTE = "probability = sigmoid(logit / T) with the global temperature fitted on the calibration split"


def attribute_entries(logits, class_name, policy, temperature):
    entries = []
    for row, z in zip(policy["attributes"], np.asarray(logits, dtype=float)):
        if class_name not in row["applicable_classes"]:
            entries.append({"name": row["name"], "status": "unknown"})
            continue
        p = 1.0 / (1.0 + np.exp(-np.clip(z / temperature, -30, 30)))
        entries.append({"name": row["name"], "probability": round(float(p), 4), "status": "predicted"})
    return entries
