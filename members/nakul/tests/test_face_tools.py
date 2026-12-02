import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_match_is_one_to_one_by_iou():
    mod = _load("face_adjudicate")
    pairs, only_a, only_b = mod.match([[0, 0, 10, 10], [50, 50, 10, 10]], [[1, 1, 10, 10], [90, 90, 10, 10]], 0.5)
    assert pairs == [(0, 0)] and only_a == [1] and only_b == [1]


def test_sheets_hide_the_source_and_write_a_template(tmp_path):
    mod = _load("face_adjudicate")
    Image.new("RGB", (300, 300), (120, 120, 120)).save(tmp_path / "a.jpg")
    imgs = [{"id": 1, "file_name": "a.jpg", "width": 300, "height": 300}]
    ass = {"images": imgs, "annotations": [{"id": 1, "image_id": 1, "bbox": [10, 10, 40, 40]},
                                           {"id": 2, "image_id": 1, "bbox": [200, 200, 30, 30]}]}
    bl = {"images": imgs, "annotations": [{"id": 1, "image_id": 1, "bbox": [12, 12, 40, 40]},
                                          {"id": 2, "image_id": 1, "bbox": [100, 100, 50, 50]}]}
    (tmp_path / "ass.json").write_text(json.dumps(ass))
    (tmp_path / "bl.json").write_text(json.dumps(bl))
    res = mod.build(tmp_path / "ass.json", tmp_path / "bl.json", tmp_path, tmp_path / "out")
    assert res == {"agreed": 1, "to_adjudicate": 2, "sheets": 1}
    assert (tmp_path / "out" / "sheet_01.jpg").is_file()
    rows = (tmp_path / "out" / "decisions_template.csv").read_text().strip().splitlines()
    assert rows[0] == "box_id,decision" and len(rows) == 3 and "assisted" not in "".join(rows)


def _key():
    return {"agreed": [{"image_id": 1, "bbox": [10, 10, 40, 40]}],
            "items": [{"box_id": "F001", "source": "assisted", "image_id": 1, "bbox": [100, 100, 50, 50]},
                      {"box_id": "F002", "source": "blind", "image_id": 1, "bbox": [105, 105, 50, 50]},
                      {"box_id": "F003", "source": "blind", "image_id": 1, "bbox": [200, 200, 20, 20]},
                      {"box_id": "F004", "source": "assisted", "image_id": 1, "bbox": [250, 250, 20, 20]}]}


def test_apply_keeps_agreed_and_decided_faces_and_counts_overlaps_once(tmp_path):
    mod = _load("face_adjudicate")
    blind = {"images": [{"id": 1, "file_name": "a.jpg", "width": 300, "height": 300}], "annotations": [],
             "categories": []}
    (tmp_path / "blind.json").write_text(json.dumps(blind))
    (tmp_path / "key.json").write_text(json.dumps(_key()))
    (tmp_path / "d.csv").write_text("box_id,decision\nF001,face\nF002,face\nF003,not_face\nF004,unsure\n")
    r = mod.apply(tmp_path / "blind.json", tmp_path / "key.json", tmp_path / "d.csv", tmp_path / "out.json")
    assert r == {"agreed": 1, "face": 2, "not_face": 1, "unsure": 1, "total_faces": 2}
    assert len(json.loads((tmp_path / "out.json").read_text())["annotations"]) == 2


def test_apply_rejects_missing_or_invalid_decisions(tmp_path):
    mod = _load("face_adjudicate")
    (tmp_path / "blind.json").write_text(json.dumps({"images": [], "annotations": []}))
    (tmp_path / "key.json").write_text(json.dumps(_key()))
    (tmp_path / "d.csv").write_text("box_id,decision\nF001,face\nF002,maybe\n")
    with pytest.raises(ValueError):
        mod.apply(tmp_path / "blind.json", tmp_path / "key.json", tmp_path / "d.csv", tmp_path / "out.json")


def test_union_applies_thresholds_and_removes_duplicates():
    mod = _load("face_union")
    a = [{"image_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9}, {"image_id": 1, "bbox": [200, 200, 30, 30], "score": 0.4}]
    b = [{"image_id": 1, "bbox": [12, 12, 40, 40], "score": 0.8}, {"image_id": 2, "bbox": [5, 5, 20, 20], "score": 0.7}]
    out = mod.union(a, b, thr_a=0.5, thr_b=0.5)
    assert len(out) == 2 and all(o["score"] == 1.0 for o in out)
    assert len(mod.union(a, b, thr_a=0.3, thr_b=0.5)) == 3

def test_face_by_name_compares_detectors_per_photo_type(tmp_path):
    mod = _load("face_by_name")
    for n in ("C01_G01_flat_s1_001.jpg", "C01_G01_worn_s1_001.jpg", "C01_G02_worn_s1_001.jpg", "notes.txt"):
        (tmp_path / n).write_bytes(b"")

    def row(n, box, s):
        return {"file_name": n, "width": 200, "height": 200, "bbox": box, "score": s}

    a = [row("C01_G01_flat_s1_001.jpg", [80, 80, 40, 40], 0.9), row("C01_G01_worn_s1_001.jpg", [10, 10, 30, 30], 0.9)]
    b = [row("C01_G01_worn_s1_001.jpg", [11, 11, 30, 30], 0.8), row("C01_G02_worn_s1_001.jpg", [50, 50, 30, 30], 0.8),
         row("C01_G01_flat_s1_001.jpg", [80, 80, 40, 40], 0.2)]
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    r = mod.compare(tmp_path, f"{tmp_path / 'a.json'}@0.5", f"{tmp_path / 'b.json'}@0.5", pad=0.5)
    assert (r["n_garment_photos"], r["n_worn_photos"]) == (1, 2)
    s = r["sources"]
    assert s["A"]["garment_photos_with_detection"] == 1 and s["B"]["garment_photos_with_detection"] == 0
    assert s["union"]["worn_photos_with_detection"] == 2 and s["union"]["garment_regions"] == 1
    assert r["worn_overlap"] == {"both": 1, "only_a": 0, "only_b": 1, "neither": 0}
    assert s["A"]["garment_mean_blurred_area"] == pytest.approx(0.16)


def test_blurred_share_matches_the_padding_rule():
    mod = _load("face_by_name")
    assert mod.share([[80, 80, 40, 40]], 200, 200, 0.5) == pytest.approx(0.16)
    assert mod.share([[80, 80, 40, 40]], 200, 200, 0.2) == pytest.approx(3136 / 40000)