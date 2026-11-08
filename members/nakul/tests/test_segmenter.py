import numpy as np
import pytest
from wearwise_core.errors import ErrorCode, PipelineError
from wearwise_core.interfaces import AvailabilityStatus, GarmentSegmenter

from wearwise_nakul.data.masks import decode_segmentation
from wearwise_nakul.seg.segmenter import RFDETRGarmentSegmenter
from wearwise_nakul.seg.types import RawPrediction


class FakePredictor:
    """TEST DOUBLE: returns canned raw predictions. Used only in tests."""

    def __init__(self, preds):
        self.preds = preds

    def predict(self, image):
        return list(self.preds)


def _mask(h, w, y1, y2, x1, x2):
    m = np.zeros((h, w), bool)
    m[y1:y2, x1:x2] = True
    return m


def test_conversion_filters_clips_and_validates():
    h, w = 40, 50
    good = RawPrediction((5.0, 5.0, 25.0, 25.0), _mask(h, w, 5, 25, 5, 25), 0.9, 0)
    clipped = RawPrediction((-3.0, 10.0, 70.0, 45.0), _mask(h, w, 10, 40, 0, 50), 0.8, 3)
    low = RawPrediction((1, 1, 9, 9), _mask(h, w, 1, 9, 1, 9), 0.1, 1)
    empty = RawPrediction((1, 1, 9, 9), np.zeros((h, w), bool), 0.9, 1)
    bad_cls = RawPrediction((1, 1, 9, 9), _mask(h, w, 1, 9, 1, 9), 0.9, 99)
    seg = RFDETRGarmentSegmenter(None, raw_predictor=FakePredictor([low, good, empty, bad_cls, clipped]))
    assert isinstance(seg, GarmentSegmenter)
    res = seg.segment(np.zeros((h, w, 3), np.uint8), image_id="img-1", score_threshold=0.3)
    assert [p.garment_class.value for p in res.proposals] == ["tops", "trousers"]
    assert [p.proposal_id for p in res.proposals] == ["img-1-p000", "img-1-p001"]
    box = res.proposals[1].box
    assert (box.x1, box.y1, box.x2, box.y2) == (0.0, 10.0, 50.0, 40.0)
    decoded = decode_segmentation({"size": [h, w], "counts": res.proposals[0].mask.counts}, h, w)
    assert np.array_equal(decoded.astype(bool), good.mask)


def test_empty_result_is_valid():
    seg = RFDETRGarmentSegmenter(None, raw_predictor=FakePredictor([]))
    res = seg.segment(np.zeros((8, 8, 3), np.uint8), image_id="img-2")
    assert res.proposals == []


def test_invalid_image_rejected():
    seg = RFDETRGarmentSegmenter(None, raw_predictor=FakePredictor([]))
    with pytest.raises(PipelineError) as e:
        seg.predict(np.zeros((8, 8), np.uint8), image_id="img-3")
    assert e.value.info.code == ErrorCode.INVALID_IMAGE


def test_missing_checkpoint_is_explicitly_unavailable():
    seg = RFDETRGarmentSegmenter(None)
    av = seg.availability()
    assert av.status == AvailabilityStatus.UNAVAILABLE
    assert av.error_code in {ErrorCode.MISSING_CHECKPOINT, ErrorCode.MISSING_DEPENDENCY}
    with pytest.raises(PipelineError):
        seg.predict(np.zeros((8, 8, 3), np.uint8), image_id="img-4")