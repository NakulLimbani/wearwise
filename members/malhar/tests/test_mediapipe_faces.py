from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from wearwise_core.interfaces import AvailabilityStatus, UnavailableComponent

from wearwise_malhar.privacy.mediapipe_faces import (
    MediaPipeFaceDetector,
    parse_detections,
    run_audit,
    run_folder,
)


def fake_result():
    box = SimpleNamespace(origin_x=10, origin_y=20, width=30, height=40)
    return SimpleNamespace(detections=[
        SimpleNamespace(bounding_box=box, categories=[SimpleNamespace(score=0.4), SimpleNamespace(score=0.9)]),
        SimpleNamespace(bounding_box=box, categories=[])])


def test_parse_detections_takes_the_best_category_score():
    assert parse_detections(fake_result()) == [(10.0, 20.0, 30.0, 40.0, 0.9), (10.0, 20.0, 30.0, 40.0, 0.0)]


def test_detect_clips_boxes_and_drops_empty_ones():
    raw = lambda image: [(-5.0, 10.0, 30.0, 20.0, 0.8), (500.0, 10.0, 20.0, 20.0, 0.9), (5.0, 5.0, 10.0, 10.0, 1.7)]  # noqa: E731
    det = MediaPipeFaceDetector(raw_detector=raw)
    out = det.detect(np.zeros((100, 200, 3), np.uint8))
    assert len(out) == 2                                       # the box fully outside the image is dropped
    assert out[0].box.x1 == 0.0 and out[0].box.x2 == 25.0      # clipped at the left border
    assert out[1].score == 1.0                                 # score clamped to [0, 1]


def test_unavailable_without_model_never_fakes():
    det = MediaPipeFaceDetector(model_path=None)
    assert det.availability().status == AvailabilityStatus.UNAVAILABLE
    with pytest.raises(UnavailableComponent):
        det.detect(np.zeros((10, 10, 3), np.uint8))


def test_run_audit_maps_ids_and_checks_sizes(tmp_path):
    for name, size in (("a.jpg", (60, 40)), ("b.jpg", (50, 30))):
        Image.new("RGB", size).save(tmp_path / name)
    ids = {"a.jpg": {"id": 7, "width": 60, "height": 40}, "b.jpg": {"id": 9, "width": 50, "height": 30}}
    det = MediaPipeFaceDetector(raw_detector=lambda image: [(5.0, 5.0, 10.0, 10.0, 0.7)])
    results, lat = run_audit(["a.jpg", "b.jpg"], ids, tmp_path, det, warmup=1)
    assert [r["image_id"] for r in results] == [7, 9] and len(lat) == 2
    assert results[0]["bbox"] == [5.0, 5.0, 10.0, 10.0]
    ids["a.jpg"]["width"] = 61
    with pytest.raises(ValueError):
        run_audit(["a.jpg"], ids, tmp_path, det, warmup=0)


def test_run_folder_applies_exif_orientation_and_keys_by_file_name(tmp_path):
    img = Image.new("RGB", (60, 40))
    exif = img.getexif()
    exif[0x0112] = 6                                       # phone photo stored sideways: must be rotated to 40 x 60
    img.save(tmp_path / "p.jpg", exif=exif)
    seen = []
    det = MediaPipeFaceDetector(raw_detector=lambda image: seen.append(image.shape) or [(1.0, 1.0, 5.0, 5.0, 0.6)])
    results, lat = run_folder([tmp_path / "p.jpg"], det, warmup=0)
    assert seen == [(60, 40, 3)]                           # height 60, width 40 after the rotation
    assert results[0]["file_name"] == "p.jpg" and (results[0]["width"], results[0]["height"]) == (40, 60)
    assert "image_id" not in results[0] and len(lat) == 1
