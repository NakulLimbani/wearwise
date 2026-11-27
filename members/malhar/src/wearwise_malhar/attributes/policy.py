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
FREEZE_COMMIT = "a0f7097"   # first commit of attribute_policy_v1.json; the amendments below came before any metric
MIN_SUPPORT = 20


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
        "evaluation": {
            "data_roles": {
                "train": "model fitting",
                "dev": "hyper-parameters only (learning rate, epochs, fine-tuning depth)",
                "calibration": "headline metrics, cross-fitted: calibrate on 4 folds, evaluate on the held-out fold (5 folds by image)",
                "final_eval": "one run after the freeze",
            },
            "min_support": {
                "n": MIN_SUPPORT,
                "rule": "an (attribute, class) cell is reported only if it has at least 20 distinct test garments with the "
                        "attribute present AND at least 20 with it absent (applicable cells only); the pooled per-attribute row "
                        "follows the same rule; otherwise the cell is labelled 'insufficient support' and only its counts are printed",
            },
            "unknown_scoring": {
                "rule": "UNKNOWN pairs are excluded from precision, recall, F1 and AP and reported as a separate coverage number "
                        "(share of garment-attribute pairs with a non-UNKNOWN output); in the predicted-class row also report how many "
                        "pairs that are applicable under the GT class became UNKNOWN because the predicted class was wrong",
            },
            "headline_threshold": "5% (sensitivity checks at 2% and 10% are reported separately and never replace the headline)",
        },
        "freeze": {
            "policy_commit": FREEZE_COMMIT,
            "amendments": [{
                "added": ["evaluation.data_roles", "evaluation.min_support", "evaluation.unknown_scoring"],
                "reason": "review comments on the pull request, made before any attribute model was trained or any attribute metric computed",
            }],
        },
        "attributes": rows,
    }


if __name__ == "__main__":
    policy = build()
    OUT.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(policy['attributes'])} attributes")
