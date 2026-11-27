import numpy as np
from pycocotools import mask as mask_utils

from wearwise_malhar.attributes.build_crops import match_one_per_gt


def rle(box, h=40, w=40):
    m = np.zeros((h, w), np.uint8)
    y0, y1, x0, x1 = box
    m[y0:y1, x0:x1] = 1
    return mask_utils.encode(np.asfortranarray(m))


def test_one_crop_per_gt_takes_the_highest_iou_match():
    gt = [rle((0, 20, 0, 20)), rle((20, 40, 20, 40))]
    preds = [rle((0, 20, 0, 20)), rle((0, 20, 0, 15)), rle((20, 40, 20, 38))]
    match = match_one_per_gt(preds, [0.9, 0.95, 0.8], gt, iou_thr=0.5)
    assert set(match) == {0, 1}
    assert match[0][0] == 0 and match[1][0] == 2          # exact match beats the shifted duplicate


def test_below_threshold_is_not_matched():
    gt = [rle((0, 20, 0, 20))]
    preds = [rle((0, 20, 0, 6))]                           # IoU 0.3
    assert match_one_per_gt(preds, [0.9], gt, iou_thr=0.5) == {}
