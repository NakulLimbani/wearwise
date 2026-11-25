import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "rekey_coco.py"


def _mod():
    spec = importlib.util.spec_from_file_location("rekey_coco", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rekey_matches_by_basename_and_keeps_all_reference_images():
    ref = {"images": [{"id": 7, "file_name": "a.jpg", "width": 10, "height": 10},
                      {"id": 9, "file_name": "b.jpg", "width": 10, "height": 10}]}
    tgt = {"images": [{"id": 1, "file_name": "images/b.jpg"}, {"id": 2, "file_name": "zzz.jpg"}],
           "annotations": [{"id": 5, "image_id": 1, "bbox": [1, 2, 3, 4]}, {"id": 6, "image_id": 2, "bbox": [1, 1, 2, 2]}]}
    out, missing = _mod().rekey(ref, tgt)
    assert [i["id"] for i in out["images"]] == [7, 9]
    assert [(a["id"], a["image_id"]) for a in out["annotations"]] == [(1, 9)] and missing == ["a.jpg"]