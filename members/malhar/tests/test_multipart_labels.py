import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from wearwise_malhar.yolo_seg.multipart_labels import (
    gt_mask,
    iou,
    join_rings,
    rings_from_segmentation,
    to_yolo_line,
)

REPO = Path(__file__).resolve().parents[3]
DEV = REPO / "data_manifests" / "fashionpedia-v1" / "canonical" / "dev.coco.json"


def square(x, y, s):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], dtype=float)


def raster(ring, h, w):
    rle = mask_utils.frPyObjects([ring.reshape(-1).tolist()], h, w)
    return mask_utils.decode(mask_utils.merge(rle)).astype(bool)


def test_join_three_squares_gives_one_ring_with_same_area():
    rings = [square(0, 0, 10), square(30, 0, 10), square(60, 5, 10)]
    joined = join_rings(rings)
    union = np.zeros((40, 80), dtype=bool)
    for r in rings:
        union |= raster(r, 40, 80)
    assert not np.array_equal(joined[0], joined[-1])          # closed implicitly, no repeated last point
    assert iou(raster(joined, 40, 80), union) == 1.0          # the bridges add no area


def test_single_ring_is_returned_unchanged():
    ring = square(2, 3, 5)
    assert np.array_equal(join_rings([ring]), ring)


def test_yolo_line_is_normalised_and_clamped():
    line = to_yolo_line(4, np.array([[0.0, 0.0], [100.0, 50.0], [120.0, 80.0]]), w=100, h=50)
    parts = line.split()
    assert parts[0] == "4" and len(parts) == 7
    assert all(0.0 <= float(v) <= 1.0 for v in parts[1:])
    assert parts[3:5] == ["1.000000", "1.000000"]


def test_real_dev_multipart_instances_are_covered_after_joining():
    data = json.loads(DEV.read_text(encoding="utf-8"))
    images = {im["id"]: im for im in data["images"]}
    checked = 0
    for ann in data["annotations"]:
        rings = rings_from_segmentation(ann["segmentation"])
        if len(rings) < 2:
            continue
        im = images[ann["image_id"]]
        h, w = im["height"], im["width"]
        assert iou(raster(join_rings(rings), h, w), gt_mask(ann, h, w)) > 0.99
        checked += 1
        if checked == 40:
            break
    assert checked == 40
