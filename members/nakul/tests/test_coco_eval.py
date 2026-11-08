import json

import numpy as np
from conftest import SQUARE, make_image
from PIL import Image

from wearwise_nakul.data.masks import decode_segmentation
from wearwise_nakul.seg.coco_eval import evaluate_coco
from wearwise_nakul.seg.types import RawPrediction

MASK = decode_segmentation([SQUARE], 64, 64).astype(bool)


def _gt(tmp_path):
    imgs, anns = [], []
    for i in (1, 2, 3):
        fn = f"{i:08d}.jpg"
        make_image(tmp_path / fn, i)
        imgs.append({"id": i, "file_name": fn, "width": 64, "height": 64, "source_split": "train2020"})
        anns.append({"id": i, "image_id": i, "category_id": i % 2, "bbox": [8, 8, 32, 32], "area": 1024.0,
                     "iscrowd": 0, "segmentation": [SQUARE]})
    doc = {"info": {}, "licenses": [], "images": imgs, "annotations": anns,
           "categories": [{"id": k, "name": f"c{k}", "supercategory": "g"} for k in range(8)]}
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(doc))
    return p


def _loader(tmp_path):
    return lambda rec: np.asarray(Image.open(tmp_path / rec["file_name"]).convert("RGB"))


def _oracle(shift=0):
    order = iter([1, 2, 3])

    def predict(_img):
        i = next(order)
        return [RawPrediction((8.0, 8.0, 40.0, 40.0), MASK, 0.9, i % 2 + shift)]

    return predict


def test_oracle_scores_perfect(tmp_path):
    r = evaluate_coco(_gt(tmp_path), None, _loader(tmp_path), _oracle(), category_id_base=0)
    assert r["images_evaluated"] == 3
    assert r["segm"]["AP"] > 0.99 and r["bbox"]["AP"] > 0.99
    assert r["missed_garment_rate"] == 0.0
    assert r["inferred_class_offset"]["best_offset"] == 0


def test_shifted_classes_are_diagnosed(tmp_path):
    r = evaluate_coco(_gt(tmp_path), None, _loader(tmp_path), _oracle(shift=1), category_id_base=0)
    assert r["segm"]["AP"] < 0.1 and r["segm_class_agnostic"]["AP"] > 0.99
    assert r["missed_garment_rate"] == 1.0 and r["missed_garment_rate_class_agnostic"] == 0.0
    assert r["inferred_class_offset"]["best_offset"] == 1


def test_no_predictions_scores_zero(tmp_path):
    r = evaluate_coco(_gt(tmp_path), None, _loader(tmp_path), lambda _i: [], category_id_base=0)
    assert r["segm"]["AP"] == 0.0 and r["missed_garment_rate"] == 1.0