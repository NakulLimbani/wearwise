import json
from pathlib import Path

import numpy as np

from wearwise_malhar.attributes.data import (
    CLASSES,
    GREY,
    attribute_targets,
    load_policy,
    mask_crop,
)

REPO = Path(__file__).resolve().parents[3]


def test_mask_crop_is_square_grey_outside_and_keeps_pixels_inside():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[20:60, 50:90] = (200, 10, 10)
    mask = np.zeros((100, 200), dtype=bool)
    mask[20:60, 50:80] = True                                  # 40 x 30 garment
    crop = mask_crop(image, mask, size=64)
    assert crop.shape == (64, 64, 3)
    assert tuple(crop[2, 2]) == (GREY, GREY, GREY)             # padding corner is grey
    assert tuple(crop[32, 32]) == (200, 10, 10)                # garment pixel inside the mask is kept
    assert (crop == GREY).all(axis=2).sum() > 0.2 * 64 * 64    # background and padding are grey


def test_targets_follow_the_policy_on_real_train_annotations():
    policy = load_policy()
    train = json.loads((REPO / "data_manifests/fashionpedia-v1/canonical/train.coco.json").read_text(encoding="utf-8"))
    n_attr = len(policy["attributes"])
    for ann in train["annotations"][:300]:
        y, known = attribute_targets(ann["attribute_ids"], CLASSES[ann["category_id"]], policy)
        assert y.shape == known.shape == (n_attr,)
        for i, row in enumerate(policy["attributes"]):
            assert known[i] == float(CLASSES[ann["category_id"]] in row["applicable_classes"])
            assert y[i] == float(row["id"] in ann["attribute_ids"])
