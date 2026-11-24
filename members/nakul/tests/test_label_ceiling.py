import json

import numpy as np

from wearwise_nakul.data.label_ceiling import build_label_ceiling
from wearwise_nakul.data.masks import decode_segmentation, encode_mask


def _gt(tmp_path):
    single = np.zeros((64, 64), np.uint8)
    single[10:30, 10:30] = 1
    two = np.zeros((64, 64), np.uint8)
    two[5:25, 5:25] = 1
    two[40:60, 40:60] = 1
    doc = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 64}],
        "categories": [{"id": 0, "name": "tops"}, {"id": 1, "name": "outerwear"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "iscrowd": 0, "segmentation": encode_mask(single)},
            {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 0, "segmentation": encode_mask(two)},
        ],
    }
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(doc))
    return path


def test_multi_part_garment_loses_area_and_single_part_does_not(tmp_path):
    results, summary = build_label_ceiling(_gt(tmp_path))
    assert len(results) == 2 and summary["n_multi_component"] == 1
    by = summary["by_category"]
    assert by["outerwear"]["multi_component_share"] == 1.0 and by["tops"]["multi_component_share"] == 0.0
    assert by["tops"]["mean_polygon_iou"] > 0.9 and by["outerwear"]["mean_polygon_iou"] < 0.6
    kept = decode_segmentation(results[1]["segmentation"], 64, 64).sum()
    assert 380 <= kept <= 450  # one 20x20 square survives, the other part is dropped