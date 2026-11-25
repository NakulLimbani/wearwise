"""Build configs/attributes_v1.json from attribute_stats.csv (train and dev counts only)."""
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
STATS_CSV = REPO / "data_manifests" / "fashionpedia-v1" / "attribute_stats.csv"
STATS_JSON = REPO / "data_manifests" / "fashionpedia-v1" / "attribute_stats.json"
OUT = REPO / "members" / "malhar" / "configs" / "attributes_v1.json"

# EDIT HERE: the frozen attribute ids; the order defines the output index of the classifier head.
SELECTED_IDS = [146, 147, 149, 225, 230, 136, 135, 128, 301, 317, 325, 328, 141, 143]

SELECTION_RULE = (
    "Visual families only (fit/silhouette, length, waistline, opening type, pattern); train_count >= 200 "
    "(the 'candidate' flag) and dev_count >= 30; at most 3 per family by train count; counts come from "
    "train and dev only (never calibration). Manually dropped after the rule: 229 zip-up (mostly back "
    "zips on dresses, hard to see) and 142 normal waist (default-like label)."
)
EXCLUDED = {
    115: "catch-all silhouette", 295: "'no ...' default", 316: "'no ...' default",
    145: "'no ...' absence", 234: "'no ...' absence", 311: "not visible (lining)",
    298: "process, not visible (washed)", 305: "ambiguous (gathering)",
    0: "garment type, overlaps class", 108: "garment type, overlaps class",
    36: "garment type, overlaps class",
}
CLASSES = ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"]


def build(selected_ids=SELECTED_IDS):
    with open(STATS_CSV, newline="", encoding="utf-8") as f:
        rows = {int(r["attribute_id"]): r for r in csv.DictReader(f)}
    assert 8 <= len(selected_ids) <= 15, f"need 8-15 attributes, got {len(selected_ids)}"
    assert len(set(selected_ids)) == len(selected_ids), "duplicate attribute id"
    attributes = []
    for index, attr_id in enumerate(selected_ids):
        row = rows[attr_id]
        assert row["candidate"] == "True", f"attribute {attr_id} is not a candidate"
        attributes.append({
            "id": attr_id,
            "name": row["name"],
            "supercategory": row["supercategory"],
            "output_index": index,
            "train_count": int(row["train_count"]),
            "dev_count": int(row["dev_count"]),
            "train_count_by_class": {c: int(row["train_" + c]) for c in CLASSES},
        })
    manifest_hash = json.load(open(STATS_JSON, encoding="utf-8"))["manifest_content_sha256"]
    return {
        "version": "attributes_v1",
        "source": "data_manifests/fashionpedia-v1/attribute_stats.csv",
        "manifest_content_sha256": manifest_hash,
        "selection_rule": SELECTION_RULE,
        "excluded_by_rule": {str(k): v for k, v in EXCLUDED.items()},
        "attributes": attributes,
    }


if __name__ == "__main__":
    config = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} with {len(config['attributes'])} attributes")
