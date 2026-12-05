import hashlib

import pytest
from PIL import Image

from wearwise_malhar.attributes.studio_attributes import (
    crops_for_items,
    validate_items,
    verify_model_hash,
)


def test_model_hash_matches_and_rejects_mismatch(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"model bytes")
    expected = hashlib.sha256(b"model bytes").hexdigest()

    verify_model_hash(model, expected)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_model_hash(model, "0" * 64)


def test_batch_validation_rejects_unknown_class_and_duplicate_ids(tmp_path):
    cutout = tmp_path / "cutouts" / "item.png"
    cutout.parent.mkdir()
    Image.new("RGBA", (2, 2), (0, 0, 0, 255)).save(cutout)
    app = {"tops": {}}
    item = {"item_id": "item-1", "garment_class": "tops", "cutout": "cutouts/item.png"}

    assert len(validate_items([item], tmp_path, app)) == 1
    with pytest.raises(ValueError, match="unknown garment_class"):
        validate_items([{**item, "garment_class": "unknown"}], tmp_path, app)
    with pytest.raises(ValueError, match="duplicate item_id"):
        validate_items([item, item], tmp_path, app)


def test_batch_validation_rejects_empty_batches_and_escaping_paths(tmp_path):
    with pytest.raises(ValueError, match="non-empty list"):
        validate_items([], tmp_path, {"tops": {}})

    item = {"item_id": "item-1", "garment_class": "tops", "cutout": "..\\outside.png"}
    with pytest.raises(ValueError, match="escapes the batch"):
        validate_items([item], tmp_path, {"tops": {}})


def test_empty_cutout_mask_fails_instead_of_dropping_the_item(tmp_path):
    cutout = tmp_path / "empty.png"
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(cutout)
    item = {"item_id": "item-1", "garment_class": "tops", "cutout": "empty.png"}

    with pytest.raises(ValueError, match="no usable alpha mask"):
        crops_for_items([(item, cutout)])
