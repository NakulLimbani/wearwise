import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "members" / "malhar" / "configs" / "attributes_v1.json"
STATS = REPO / "data_manifests" / "fashionpedia-v1" / "attribute_stats.csv"


def test_attributes_v1_matches_stats():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    with open(STATS, newline="", encoding="utf-8") as f:
        rows = {int(r["attribute_id"]): r for r in csv.DictReader(f)}
    attrs = config["attributes"]
    assert 8 <= len(attrs) <= 15
    assert len({a["id"] for a in attrs}) == len(attrs)
    assert [a["output_index"] for a in attrs] == list(range(len(attrs)))
    for a in attrs:
        row = rows[a["id"]]
        assert a["name"] == row["name"]
        assert a["train_count"] == int(row["train_count"]) >= 200
        assert a["dev_count"] == int(row["dev_count"]) >= 30
