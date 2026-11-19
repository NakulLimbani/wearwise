import importlib.util
from pathlib import Path

from test_coco_eval import MASK, _gt

from wearwise_nakul.data.masks import encode_mask

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "score_results.py"


def _load():
    spec = importlib.util.spec_from_file_location("score_results", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _results(shift=0):
    rle = encode_mask(MASK)
    return [{"image_id": i, "category_id": i % 2 + shift, "score": 0.9, "segmentation": rle} for i in (1, 2, 3)]


def test_oracle_results_score_perfectly(tmp_path):
    r = _load().score(_gt(tmp_path), _results())
    assert r["segm"]["AP"] > 0.99 and r["bbox"]["AP"] > 0.99
    assert r["unknown_category_results"] == 0 and r["size_mismatch_results"] == 0


def test_off_by_one_class_ids_are_flagged(tmp_path):
    r = _load().score(_gt(tmp_path), _results(shift=8))  # ids 8/9 do not exist; GT has 0..7
    assert r["unknown_category_results"] == 3 and r["segm"]["AP"] < 0.01


def test_wrong_mask_size_is_skipped(tmp_path):
    bad = encode_mask(MASK[:32, :32])
    res = [{"image_id": 1, "category_id": 1, "score": 0.9, "segmentation": bad}]
    r = _load().score(_gt(tmp_path), res)
    assert r["size_mismatch_results"] == 1 and r["n_predictions"] == 0