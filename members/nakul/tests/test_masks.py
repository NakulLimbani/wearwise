import numpy as np
import pytest

from wearwise_nakul.data.masks import (
    MaskError,
    decode_segmentation,
    encode_mask,
    mask_to_polygon,
    segmentation_kind,
)


def _square_mask(h=64, w=64):
    m = np.zeros((h, w), np.uint8)
    m[10:30, 10:30] = 1
    return m


def test_polygon_decode_area_close():
    m = decode_segmentation([[8, 8, 40, 8, 40, 40, 8, 40]], 64, 64)
    assert m.shape == (64, 64) and 900 <= int(m.sum()) <= 1200


def test_compressed_rle_roundtrip_exact():
    m = _square_mask()
    out = decode_segmentation(encode_mask(m), 64, 64)
    assert np.array_equal(out, m)
    assert segmentation_kind(encode_mask(m)) == "rle_compressed"


def test_uncompressed_rle_roundtrip_exact():
    m = _square_mask()
    flat = m.flatten(order="F")
    counts, cur, run = [], 0, 0
    for v in flat:
        if v == cur:
            run += 1
        else:
            counts.append(run); cur = int(v); run = 1
    counts.append(run)
    seg = {"size": [64, 64], "counts": counts}
    assert segmentation_kind(seg) == "rle_uncompressed"
    assert np.array_equal(decode_segmentation(seg, 64, 64), m)


def test_size_mismatch_and_invalid_raise():
    with pytest.raises(MaskError):
        decode_segmentation(encode_mask(_square_mask()), 32, 32)
    with pytest.raises(MaskError):
        decode_segmentation([[1, 2]], 64, 64)
    with pytest.raises(MaskError):
        decode_segmentation("nonsense", 64, 64)


def test_polygon_fidelity_single_and_multi_component():
    r = mask_to_polygon(_square_mask(), epsilon=0.5)
    assert r.n_components == 1 and r.iou > 0.9
    m = _square_mask()
    m[40:60, 40:60] = 1
    r2 = mask_to_polygon(m, epsilon=0.5)
    assert r2.n_components == 2 and r2.iou < 0.9  # extra component dropped, and we can SEE it