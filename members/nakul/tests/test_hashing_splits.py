import numpy as np
from conftest import make_image
from PIL import Image

from wearwise_nakul.data.hashing import dhash64, hamming_matrix, nearest_hamming, to_uint64
from wearwise_nakul.data.splits import assign_partitions, build_groups


def test_hamming_known_values():
    a = np.array([0b0], dtype=np.uint64)
    b = np.array([0b111, 0b0], dtype=np.uint64)
    assert hamming_matrix(a, b).tolist() == [[3, 0]]
    d, i = nearest_hamming(a, b)
    assert d.tolist() == [0] and i.tolist() == [1]


def test_dhash_stable_under_recompression(tmp_path):
    p1, p2 = tmp_path / "a.jpg", tmp_path / "b.jpg"
    make_image(p1, 5)
    Image.open(p1).save(p2, format="JPEG", quality=85)
    d = int(hamming_matrix(to_uint64([dhash64(p1)]), to_uint64([dhash64(p2)]))[0, 0])
    assert d <= 4


def test_groups_join_identical_and_close_hashes():
    ids = [1, 2, 3, 4]
    sha = {1: "a", 2: "a", 3: "b", 4: "c"}
    dh = {1: 0, 2: 0xFFFFFFFFFFFFFFFF, 3: 0b1, 4: 0xFFFFFFFFFFFFFFFF ^ 0b11111}
    groups = build_groups(ids, sha, dh, hamming_threshold=1)
    assert [1, 2, 3] in groups  # 1~2 identical bytes, 1~3 hamming 1
    flat = sorted(i for g in groups for i in g)
    assert flat == ids


def test_partition_assignment_keeps_groups_and_is_deterministic():
    rng = np.random.default_rng(0)
    ids = list(range(1, 41))
    groups = [[i, i + 1] if i % 10 == 1 else [i] for i in ids if i % 10 != 2]
    counts = {i: rng.integers(0, 3, 8).astype(float) for i in ids}
    fr = {"train": 0.6, "dev": 0.2, "calibration": 0.2}
    a = assign_partitions(groups, counts, fr, seed=3)
    b = assign_partitions(groups, counts, fr, seed=3)
    assert a == b
    for g in groups:
        assert len({a[i] for i in g}) == 1
    assert set(a.values()) == {"train", "dev", "calibration"}