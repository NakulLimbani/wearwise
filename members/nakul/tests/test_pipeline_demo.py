import numpy as np

from wearwise_nakul.pipeline.demo import group_masks, mask_iou, render_index, top_neighbors


def _m(y1, y2, x1, x2):
    m = np.zeros((40, 40), bool)
    m[y1:y2, x1:x2] = True
    return m


def test_group_masks_keeps_alternative_labels_instead_of_dropping():
    a, a2, b = _m(5, 25, 5, 25), _m(5, 25, 5, 26), _m(28, 38, 28, 38)
    groups = group_masks([a2, a, b], [0.7, 0.9, 0.6], 0.9)
    assert groups == [{"primary": 1, "alternatives": [0]}, {"primary": 2, "alternatives": []}]
    assert mask_iou(a, b) == 0.0


def test_top_neighbors_exclude_the_same_photo_and_sort():
    f = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.8, 0.2]], np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    nb = top_neighbors(f, ["p1", "p1", "p2", "p3"], k=2)
    assert [j for j, _ in nb[0]] == [3, 2] and nb[0][0][1] > nb[0][1][1]


def test_index_escapes_names_and_states_the_confirmation_rule():
    page = render_index([{"photo": "<script>x</script>.jpg", "photo_id": "p1", "status": "ok", "faces_redacted": 1}], [])
    assert "<script>x" not in page and "&lt;script&gt;" in page
    assert "nothing is merged automatically" in page.lower()