import json
from pathlib import Path

import pytest
from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.data.annotations import load_annotations
from wearwise_nakul.data.config import ConfigError, DataConfig, load_config
from wearwise_nakul.data.filtering import filter_instances
from wearwise_nakul.data.mapping import build_category_lookup

CFG = Path(__file__).resolve().parents[1] / "configs" / "data" / "fashionpedia_v1.yaml"


def test_shipped_config_loads():
    cfg = load_config(CFG)
    assert cfg.dataset_version == "fashionpedia-v1" and cfg.split.fractions["train"] == 0.8


def test_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        DataConfig.from_dict({"split": {"train": 0.9, "dev": 0.2, "calibration": 0.1}})
    with pytest.raises(ConfigError):
        DataConfig.from_dict({"bogus": 1})
    with pytest.raises(ConfigError):
        DataConfig.from_dict({"export": {"link_mode": "teleport"}})


def test_filter_ledger_matches_injected_defects(mini):
    cfg, paths = mini["cfg"], mini["paths"]
    tax = load_garment_taxonomy()
    ann = load_annotations(paths.train_json)
    res = filter_instances(ann, build_category_lookup(ann, tax), cfg.filter)
    assert res.excluded["zero_area"] == 1
    assert res.excluded["crowd"] == 1
    assert res.excluded["unmapped_category"] == 2  # shoe + sleeve
    assert res.unmapped_by_name["shoe"] == 1 and res.unmapped_by_name["sleeve"] == 1
    assert res.ledger()["kept_images"] == 30


def test_mapping_fails_loudly_on_missing_category(mini, tmp_path):
    raw = json.loads(mini["paths"].train_json.read_text())
    raw["categories"] = [c for c in raw["categories"] if c["name"] != "pants"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="pants"):
        build_category_lookup(load_annotations(bad), load_garment_taxonomy())