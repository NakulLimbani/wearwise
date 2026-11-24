import csv

import numpy as np
import pytest
from PIL import Image

from wearwise_nakul.retrieval.crops import NEUTRAL, make_crop
from wearwise_nakul.retrieval.dataset import Instance, load_instances_csv, validate_instances
from wearwise_nakul.retrieval.embed import embed_instances
from wearwise_nakul.retrieval.evaluate import evaluate_features
from wearwise_nakul.retrieval.metrics import (
    bootstrap_query_metrics_by_cluster,
    cross_domain_report,
    false_match_rate,
    l2_normalize,
    precision_recall_at,
    retrieval_metrics,
    threshold_for_precision,
)


def test_crop_modes():
    img = np.random.default_rng(0).integers(0, 255, (100, 80, 3), dtype=np.uint8)
    mask = np.zeros((100, 80), bool)
    mask[20:60, 10:50] = True
    img[mask] = (200, 10, 10)
    raw = make_crop(img, mask, "raw_crop")
    neutral = make_crop(img, mask, "masked_neutral_fill")
    mean = make_crop(img, mask, "masked_mean_fill")
    assert raw.shape == neutral.shape == mean.shape == (224, 224, 3)
    assert tuple(neutral[0, 0]) == NEUTRAL and tuple(mean[0, 0]) == (200, 10, 10)
    with pytest.raises(ValueError):
        make_crop(img, None, "masked_neutral_fill")


def test_retrieval_metrics_known_values():
    sim = np.array([[1.0, 0.9, 0.2, 0.1], [0.9, 1.0, 0.3, 0.2], [0.2, 0.3, 1.0, 0.8], [0.1, 0.2, 0.8, 1.0]])
    labels, photos = np.array(list("AABB")), np.array(["p1", "p2", "p3", "p4"])
    m = retrieval_metrics(sim, labels, labels, photos, photos)
    assert m["recall@1"] == 1.0 and m["mAP"] == 1.0 and m["n_eligible_queries"] == 4
    sim[0, 1], sim[0, 2] = 0.1, 0.5  # query 0 now ranks a negative first
    m = retrieval_metrics(sim, labels, labels, photos, photos)
    assert m["recall@1"] == 0.75 and m["recall@3"] == 1.0 and abs(m["mAP"] - 0.875) < 1e-9


def test_no_positive_queries_are_not_eligible():
    sim = np.array([[1.0, 0.5], [0.5, 1.0]])
    m = retrieval_metrics(sim, np.array(["A", "B"]), np.array(["A", "B"]), np.array(["p1", "p2"]),
                          np.array(["p1", "p2"]))
    assert m["n_eligible_queries"] == 0 and m["recall@1"] is None and m["mAP"] is None
    f = false_match_rate(sim, np.array(["A", "B"]), np.array(["A", "B"]), np.array(["p1", "p2"]),
                         np.array(["p1", "p2"]), 0.4)
    assert f["n_no_match_queries"] == 2 and f["false_match_rate"] == 1.0


def test_static_to_static_domain():
    feats = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    report = cross_domain_report(feats, ["A", "A", "B", "B"], ["p1", "p2", "p3", "p4"],
                                 ["flat", "hanger", "flat", "hanger"])
    row = report["static->static"]
    assert row["n_eligible_queries"] == 4
    assert row["recall@1"] == 1.0 and row["mAP"] == 1.0


def test_cluster_bootstrap_reproduces_perfect_query_metrics():
    sim = np.array([[1.0, 0.9, 0.2, 0.1], [0.9, 1.0, 0.3, 0.2],
                    [0.2, 0.3, 1.0, 0.8], [0.1, 0.2, 0.8, 1.0]])
    labels = np.array(list("AABB"))
    photos = np.array(["p1", "p2", "p3", "p4"])
    result = bootstrap_query_metrics_by_cluster(
        sim, labels, labels, photos, photos, ["A", "A", "B", "B"], n_resamples=100, seed=4)
    assert result["n_eligible_queries"] == 4 and result["n_clusters"] == 2
    assert result["recall@1"] == {"estimate": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    assert result["mAP"] == {"estimate": 1.0, "ci_low": 1.0, "ci_high": 1.0}


def test_threshold_for_precision():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    pos = np.array([True, True, False, True])
    assert threshold_for_precision(scores, pos, 0.9) == 0.8
    assert threshold_for_precision(scores, pos, 0.75) == 0.6
    assert threshold_for_precision(scores, np.zeros(4, bool), 0.5) is None
    row = precision_recall_at(scores, pos, [0.75])[0]
    assert row["tp"] == 2 and row["fp"] == 0 and abs(row["recall"] - 2 / 3) < 1e-9


def test_validation_catches_problems():
    base = dict(photo_path="a.jpg", contributor_id="C01", garment_id="G1", photo_type="worn", photo_id="a.jpg")
    rows = [Instance(instance_id="i1", **base), Instance(instance_id="i1", **base),
            Instance(instance_id="i2", **{**base, "photo_type": "selfie"}),
            Instance(instance_id="i3", **{**base, "contributor_id": "C02"})]
    text = " | ".join(validate_instances(rows))
    assert "duplicate instance_id i1" in text and "selfie" in text and "several contributors" in text


class FakeEncoder:
    """TEST DOUBLE: mean-colour features, no torch."""

    cache_id = "fake-color"

    def encode(self, crops, batch_size=32):
        return l2_normalize(np.stack([c.reshape(-1, 3).mean(axis=0) for c in crops]))


def test_pipeline_csv_embed_evaluate(tmp_path):
    colors = {"G1": (220, 30, 30), "G2": (30, 200, 40), "G3": (30, 40, 210), "G4": (230, 220, 30)}
    rng, lines = np.random.default_rng(0), []
    for g, col in colors.items():
        for k in (1, 2):
            arr = np.clip(np.array(col) + rng.integers(-8, 9, (64, 64, 3)), 0, 255).astype(np.uint8)
            name = f"{g}_p{k}.png"
            Image.fromarray(arr).save(tmp_path / name)
            lines.append({"instance_id": f"{g}-{k}", "photo_path": name, "contributor_id": "C01",
                          "garment_id": g, "photo_type": "worn" if k == 1 else "flat"})
    csv_path = tmp_path / "instances.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    rows = load_instances_csv(csv_path)
    assert validate_instances(rows) == []
    feats = embed_instances(rows, tmp_path, FakeEncoder(), "raw_crop", cache_dir=tmp_path / "cache")
    assert feats.shape == (8, 3) and len(list((tmp_path / "cache").glob("*.npy"))) == 1
    assert np.array_equal(feats, embed_instances(rows, tmp_path, FakeEncoder(), "raw_crop",
                                                 cache_dir=tmp_path / "cache"))
    rep = evaluate_features(rows, feats)
    assert rep["retrieval"]["all->all"]["recall@1"] == 1.0
    assert rep["retrieval"]["all->all"]["n_eligible_queries"] == 8
    assert rep["retrieval"]["worn->static"]["recall@1"] == 1.0