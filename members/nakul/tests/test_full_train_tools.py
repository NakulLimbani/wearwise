import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "verify_full_train.py"
CATS = [{"id": i, "name": n} for i, n in enumerate(
    ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"])]


def _mod():
    spec = importlib.util.spec_from_file_location("verify_full_train", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _coco(ids, split="train2020"):
    return {"images": [{"id": i, "file_name": f"img{i}.jpg", "width": 10, "height": 10, "source_split": split}
                       for i in ids],
            "annotations": [{"id": i, "image_id": i, "category_id": 0, "area": 20.0, "iscrowd": 0, "bbox": [0, 0, 5, 5],
                             "segmentation": {"size": [10, 10], "counts": "x"}} for i in ids],
            "categories": CATS}


def _write(d: Path, name: str, obj) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.coco.json").write_text(json.dumps(obj), encoding="utf-8")


def _v1(tmp_path):
    v1 = tmp_path / "v1"
    for name, ids, split in (("train", [1, 2], "train2020"), ("dev", [10], "train2020"),
                             ("calibration", [11], "train2020"), ("final_eval", [12], "val2020")):
        _write(v1, name, _coco(ids, split))
    return v1


def test_verify_passes_when_eval_identical_and_train_is_a_superset(tmp_path):
    v1, v2 = _v1(tmp_path), tmp_path / "v2"
    for n in ("dev", "calibration", "final_eval"):
        v2.mkdir(exist_ok=True)
        (v2 / f"{n}.coco.json").write_bytes((v1 / f"{n}.coco.json").read_bytes())
    _write(v2, "train", _coco([1, 2, 3, 4]))
    problems, info = _mod().check(v1, v2)
    assert problems == [] and info["train_images"] == 4 and info["v1_train_images"] == 2


def test_verify_flags_changed_eval_overlap_and_lost_images(tmp_path):
    v1, v2 = _v1(tmp_path), tmp_path / "v2"
    v2.mkdir()
    (v2 / "calibration.coco.json").write_bytes((v1 / "calibration.coco.json").read_bytes())
    (v2 / "final_eval.coco.json").write_bytes((v1 / "final_eval.coco.json").read_bytes())
    _write(v2, "dev", _coco([10, 99]))              # changed
    _write(v2, "train", _coco([2, 3, 11]))          # lost image 1, contains calibration image 11
    text = " | ".join(_mod().check(v1, v2)[0])
    assert "dev.coco.json differs" in text and "also dev/calibration" in text and "missing from v2 train" in text