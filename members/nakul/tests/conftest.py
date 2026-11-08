"""SYNTHETIC FIXTURES: tiny invented Fashionpedia-shaped data. Not real dataset content."""

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from wearwise_nakul.data.config import (
    DataConfig,
    ExportConfig,
    FilterConfig,
    SelectionConfig,
    SplitConfig,
)
from wearwise_nakul.data.paths import DataPaths

CATS = {
    "shirt, blouse": 0, "top, t-shirt, sweatshirt": 1, "sweater": 2, "cardigan": 3, "jacket": 4,
    "vest": 5, "pants": 6, "shorts": 7, "skirt": 8, "coat": 9, "dress": 10, "jumpsuit": 11,
    "cape": 12, "shoe": 23, "sleeve": 31, "pocket": 32,
}
MAPPED = ["shirt, blouse", "pants", "dress", "jacket", "shorts", "skirt", "sweater", "jumpsuit"]
SQUARE = [8, 8, 40, 8, 40, 40, 8, 40]


def make_image(path, seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(small).resize((64, 64), Image.Resampling.BICUBIC).save(path, format="JPEG", quality=95)


def _ann(aid, image_id, cat, attrs=(1, 3), area=1024.0, crowd=0):
    return {"id": aid, "image_id": image_id, "category_id": CATS[cat], "attribute_ids": list(attrs),
            "segmentation": [SQUARE], "bbox": [8, 8, 32, 32], "area": area, "iscrowd": crowd}


def _doc(images, annotations):
    return {
        "info": {"description": "SYNTHETIC FIXTURE"}, "licenses": [],
        "images": images, "annotations": annotations,
        "categories": [{"id": i, "name": n, "supercategory": "x"} for n, i in CATS.items()],
        "attributes": [{"id": i, "name": f"attr{i}", "supercategory": "s", "level": 2, "taxonomy_id": "t"}
                       for i in (1, 3, 7, 50, 340)],
    }


@pytest.fixture
def mini(tmp_path):
    tdir, vdir = tmp_path / "train_images", tmp_path / "val_images"
    tdir.mkdir(); vdir.mkdir()
    t_images, t_anns, aid = [], [], 1
    for i in range(1, 31):
        fn = f"{i:08d}.jpg"
        make_image(tdir / fn, i)
        t_images.append({"id": i, "file_name": fn, "width": 64, "height": 64})
        t_anns.append(_ann(aid, i, MAPPED[i % 8])); aid += 1
        if i % 2 == 0:
            t_anns.append(_ann(aid, i, MAPPED[(i + 3) % 8], attrs=(7,))); aid += 1
    t_anns.append(_ann(aid, 1, "shirt, blouse", area=0.0)); aid += 1      # zero-area defect
    t_anns.append(_ann(aid, 1, "shoe")); aid += 1                         # out of scope
    t_anns.append(_ann(aid, 2, "sleeve")); aid += 1                       # apparel part
    t_anns.append(_ann(aid, 3, "pants", crowd=1)); aid += 1               # crowd
    v_images, v_anns, vaid = [], [], 1
    for n, vid in enumerate(range(101, 107)):
        fn = f"{vid:08d}.jpg"
        make_image(vdir / fn, 1000 + n)
        v_images.append({"id": vid, "file_name": fn, "width": 64, "height": 64})
        v_anns.append(_ann(vaid, vid, MAPPED[n % 8])); vaid += 1
    # train image 30 is a byte-identical copy of val image 101 -> must be excluded from selection
    shutil.copyfile(vdir / "00000101.jpg", tdir / "00000030.jpg")
    tj, vj = tmp_path / "train.json", tmp_path / "val.json"
    tj.write_text(json.dumps(_doc(t_images, t_anns)))
    vj.write_text(json.dumps(_doc(v_images, v_anns)))
    paths = DataPaths(tj, vj, tdir, vdir, tmp_path / "artifacts", tmp_path / "manifest")
    cfg = DataConfig(
        seed=7,
        filter=FilterConfig(min_area_px=100.0, drop_crowd=True),
        selection=SelectionConfig(num_images=20, oversample=1.5, smoke_images=4, smoke_dev_images=2,
                                  overfit_images=2, exclude_val_near_duplicates=True),
        split=SplitConfig(train=0.5, dev=0.25, calibration=0.25, near_duplicate_hamming=4),
        export=ExportConfig(),
    )
    return {"paths": paths, "cfg": cfg, "tmp": tmp_path}