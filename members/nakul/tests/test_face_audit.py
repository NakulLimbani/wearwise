import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from wearwise_nakul.privacy.redact import redact
from wearwise_nakul.privacy.yunet import YuNetDetector

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "score_faces.py"


def _mod():
    spec = importlib.util.spec_from_file_location("score_faces", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gt(tmp_path):
    gt = {"images": [{"id": 1, "width": 200, "height": 100}, {"id": 2, "width": 200, "height": 100}],
          "annotations": [{"id": 1, "image_id": 1, "bbox": [10, 10, 40, 40]},
                          {"id": 2, "image_id": 1, "bbox": [100, 10, 20, 20]}]}
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(gt))
    return p


def test_scorer_counts_and_thresholds(tmp_path):
    res = [{"image_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9},
           {"image_id": 2, "bbox": [50, 50, 20, 20], "score": 0.8}]
    out = _mod().score(_gt(tmp_path), res, thresholds=(0.5, 0.95))
    r = out["rows"][0]
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1) and r["precision"] == 0.5 and r["recall"] == 0.5
    assert r["image_miss_rate"] == 1.0 and r["false_redaction_image_rate"] == 0.5
    assert r["coverage_recall"] == 0.5 and r["recall_by_size"]["medium"] == 1.0 and r["recall_by_size"]["small"] == 0.0
    r2 = out["rows"][1]
    assert r2["tp"] == 0 and r2["precision"] is None and r2["recall"] == 0.0


def test_scorer_dumps_misses_at_selected_threshold(tmp_path):
    mod = _mod()
    res = [{"image_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9}]
    out = mod.score(_gt(tmp_path), res, thresholds=(0.5, 0.95), dump_at=0.5)
    assert out["misses"] == [
        {"image_id": 1, "file_name": None, "bbox": [100.0, 10.0, 20.0, 20.0], "size": "small"}
    ]
    with pytest.raises(ValueError, match="dump_at must be one of the thresholds"):
        mod.score(_gt(tmp_path), res, thresholds=(0.5,), dump_at=0.95)


def test_loose_box_fails_iou_but_still_covers_the_face(tmp_path):
    res = [{"image_id": 1, "bbox": [5, 5, 60, 60], "score": 0.9}]  # IoU 0.44 with the 40x40 face
    r = _mod().score(_gt(tmp_path), res, thresholds=(0.5,))["rows"][0]
    assert r["tp"] == 0 and r["fp"] == 1
    assert r["coverage_recall"] == 0.5  # the big face is covered, the small one is not


def test_redact_blurs_only_the_padded_region():
    img = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    out, applied = redact(img, [(20, 20, 60, 60)], pad_frac=0.2, mode="blur")
    assert applied == [(12, 12, 68, 68)]
    assert np.array_equal(out[:12], img[:12]) and np.array_equal(out[:, 68:], img[:, 68:])
    assert out[12:68, 12:68].std() < 0.5 * img[12:68, 12:68].std()
    out2, _ = redact(img, [(20, 20, 60, 60)], mode="pixelate")
    assert not np.array_equal(out2[12:68, 12:68], img[12:68, 12:68])
    assert redact(img, [(0, 0, 10, 10)])[1] == [(0, 0, 15, 15)]  # clipped at the image border


def test_missing_model_is_an_explicit_unavailable_state(tmp_path):
    av = YuNetDetector(tmp_path / "missing.onnx").availability()
    assert av.status.value == "unavailable" and "not found" in av.reason