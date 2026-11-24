import csv

import numpy as np
import pytest
from PIL import Image

from wearwise_nakul.retrieval.dataset import load_instances_csv, validate_instances
from wearwise_nakul.retrieval.prepare import load_garment_sheet, parse_photo_name, prepare_photos
from wearwise_nakul.seg.types import RawPrediction

H, W = 48, 64


def _pred(cls, score):
    m = np.zeros((H, W), bool)
    m[2:20, 2:20] = True
    return RawPrediction((2.0, 2.0, 20.0, 20.0), m, score, cls)


def test_parse_photo_name():
    info = parse_photo_name("c01_g03_Worn_s2_010.JPG")
    assert info["garment_id"] == "C01-G03" and info["photo_type"] == "worn" and info["contributor_id"] == "C01"
    assert parse_photo_name("IMG_0001.jpg") is None


def test_prepare_photos_statuses_and_outputs(tmp_path):
    names = ["C01_G01_flat_s1_001.png", "C01_G01_worn_s1_001.png", "C01_G02_hanger_s1_001.png",
             "C02_G01_flat_s1_001.png", "C03_G09_worn_s1_001.png", "notes.png"]
    for n in names:
        Image.fromarray(np.full((H, W, 3), 120, np.uint8)).save(tmp_path / n)
    sheet = tmp_path / "garments.csv"
    sheet.write_text("garment_id,category\nC01-G01,tops\nC01-G02,trousers\nC02-G01,dresses\n", encoding="utf-8")
    # consumed in sorted-name order for the 4 valid photos: flat, worn, hanger, C02 flat
    answers = iter([[_pred(0, 0.9), _pred(0, 0.7)], [_pred(0, 0.9)], [_pred(0, 0.9)], []])
    summary = prepare_photos(tmp_path, load_garment_sheet(sheet), lambda img: next(answers), threshold=0.3)
    assert summary["by_status"] == {"ambiguous": 1, "ok": 1, "class_mismatch": 1, "no_detection": 1}
    assert len(summary["skipped"]) == 2
    with open(tmp_path / "_prepared" / "instances_draft.csv", newline="", encoding="utf-8") as f:
        draft = list(csv.DictReader(f))
    assert len(draft) == 4 and {r["status"] for r in draft} == {"ambiguous", "ok", "class_mismatch", "no_detection"}
    rows = load_instances_csv(tmp_path / "_prepared" / "instances.csv")
    assert len(rows) == 1 and rows[0].garment_id == "C01-G01" and rows[0].photo_type == "worn"
    assert validate_instances(rows) == []
    mask = np.asarray(Image.open(tmp_path / rows[0].mask_path))
    assert mask.shape == (H, W) and (mask > 127).sum() == 18 * 18
    assert len(list((tmp_path / "_prepared" / "overlays").glob("*.jpg"))) == 3


def test_out_dir_must_be_inside_root(tmp_path):
    with pytest.raises(ValueError):
        prepare_photos(tmp_path, {}, lambda img: [], out_dir=tmp_path.parent / "elsewhere")


def test_prepare_photos_skips_existing_generated_masks_and_overlays(tmp_path):
    photo_name = "C01_G01_worn_s1_001.jpg"
    Image.fromarray(np.full((H, W, 3), 120, np.uint8)).save(tmp_path / photo_name)
    old_prepared = tmp_path / "_prepared"
    for folder, suffix in (("masks", ".png"), ("overlays", ".jpg")):
        target = old_prepared / folder
        target.mkdir(parents=True)
        Image.fromarray(np.full((H, W, 3), 120, np.uint8)).save(target / f"C01_G01_worn_s1_001{suffix}")

    summary = prepare_photos(
        tmp_path, {"C01-G01": "tops"}, lambda img: [_pred(0, 0.9)],
        out_dir=tmp_path / "_prepared_all")

    assert summary["photos_found"] == 1 and summary["rows"] == 1
    with open(tmp_path / "_prepared_all" / "instances_draft.csv", newline="", encoding="utf-8") as f:
        draft = list(csv.DictReader(f))
    assert len(draft) == 1 and draft[0]["photo_path"] == photo_name