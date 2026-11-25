"""Freeze the M3 attribute policy BEFORE any model is trained or any dev/calibration result is looked at.

The applicability matrix uses TRAIN statistics only (train.coco.json); all other choices are fixed text.
"""
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
CANONICAL = REPO / "data_manifests" / "fashionpedia-v1" / "canonical"
CONFIG = REPO / "members" / "malhar" / "configs"
OUT = CONFIG / "attribute_policy_v1.json"
CLASSES = ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"]
THRESHOLD = 0.05      # an attribute applies to a class if >= 5% of that class's TRAIN garments carry it


def build():
    attributes = json.loads((CONFIG / "attributes_v1.json").read_text(encoding="utf-8"))["attributes"]
    train = json.loads((CANONICAL / "train.coco.json").read_text(encoding="utf-8"))
    class_total = Counter(CLASSES[a["category_id"]] for a in train["annotations"])
    rows = []
    for attr in attributes:
        share = {c: attr["train_count_by_class"][c] / class_total[c] for c in CLASSES}
        rows.append({
            "id": attr["id"], "name": attr["name"], "output_index": attr["output_index"],
            "share_of_class_train": {c: round(share[c], 4) for c in CLASSES},
            "applicable_classes": [c for c in CLASSES if share[c] >= THRESHOLD],
        })
    return {
        "version": "attribute_policy_v1",
        "frozen_before": "any attribute model training and any dev/calibration attribute metric",
        "statistics": "train split only (data_manifests/fashionpedia-v1/canonical/train.coco.json)",
        "applicability_threshold": THRESHOLD,
        "train_garments_per_class": dict(class_total),
        "label_rule": {
            "applicable_present": "positive (1)",
            "applicable_absent": "negative (0), but Fashionpedia labels are not exhaustive: some negatives are missing labels",
            "not_applicable": "masked out of the loss; predicted as UNKNOWN (never ABSENT)",
        },
        "crop_spec": {
            "source": "garment mask (ground truth for training; predicted mask for deployment crops)",
            "box": "tight bounding box of the mask",
            "outside_mask": "neutral grey (128, 128, 128)",
            "padding": "pad to a square, centred, with the same grey",
            "size": "224 x 224, bilinear resize",
        },
        "predicted_crops": {
            "filter": "score >= 0.3",
            "match": "mask IoU >= 0.5 to a GT garment; ONE crop per GT garment (highest IoU)",
            "labels": "attribute labels of the matched GT garment",
            "support": "reported as distinct garments",
            "rows_with_equal_prominence": ["oracle class applicability (GT class)", "predicted class applicability (deployment)"],
        },
        "calibration": "cross-fitting inside the calibration split, 5 folds by image; no calibrated metric on the images used to fit",
        "final_eval": "used once, after the Dec 3 freeze",
        "attributes": rows,
    }


if __name__ == "__main__":
    policy = build()
    OUT.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(policy['attributes'])} attributes")
