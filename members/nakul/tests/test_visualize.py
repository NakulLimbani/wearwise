import numpy as np

from wearwise_nakul.seg.visualize import draw_overlay, make_cutout


def test_cutout_alpha_matches_mask():
    img = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    m = np.zeros((40, 50), bool)
    m[10:20, 5:30] = True
    c = make_cutout(img, m)
    assert c.shape == (10, 25, 4) and int((c[..., 3] == 255).sum()) == 250
    assert np.array_equal(c[..., :3], img[10:20, 5:30])


def test_overlay_only_touches_the_instance_region():
    img = np.full((40, 50, 3), 100, np.uint8)
    m = np.zeros((40, 50), bool)
    m[10:20, 5:30] = True
    out = draw_overlay(img, [{"mask": m, "box": (5, 10, 30, 20), "class_index": 0, "label": "tops", "score": 0.9}])
    assert out.shape == img.shape and not np.array_equal(out, img)
    assert np.array_equal(out[35:, 40:], img[35:, 40:])