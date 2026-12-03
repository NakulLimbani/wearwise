import json
from dataclasses import replace

import pytest

from wearwise_nakul.data.exports import export_canonical, export_rfdetr, export_yolo
from wearwise_nakul.data.manifest import ManifestError, load_manifest, verify_manifest
from wearwise_nakul.data.paths import ImageResolver
from wearwise_nakul.data.prepare import config_from_manifest, load_data, prepare, prepare_full


@pytest.fixture
def prepared(mini):
    path = prepare(mini["cfg"], mini["paths"])
    return mini, path, load_manifest(path)


def test_manifest_invariants(prepared):
    mini, path, m = prepared
    parts = m["partitions"]
    all_ids = [i for ids in parts.values() for i in ids]
    assert len(all_ids) == len(set(all_ids)) == 20
    assert all(parts[p] for p in parts)  # no empty partition
    assert 30 not in all_ids  # byte-identical copy of a val image was excluded
    assert any(e["image_id"] == 30 and e["identical_bytes"] for e in m["excluded_val_near_duplicates"])
    assert m["official_val"]["role"] == "final_public_evaluation_only"
    assert len(m["official_val"]["images"]) == 6
    assert verify_manifest(m) == []


def test_manifest_deterministic_and_tamper_evident(prepared, mini):
    _, path, m = prepared
    first = m["content_sha256"]
    path2 = prepare(mini["cfg"], mini["paths"])
    assert load_manifest(path2)["content_sha256"] == first
    doc = json.loads(path.read_text())
    doc["partitions"]["train"] = doc["partitions"]["train"][:-1]
    path.write_text(json.dumps(doc))
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_exports_are_consistent(prepared, mini):
    mini, path, m = prepared
    cfg = config_from_manifest(m, mini["cfg"])
    paths = mini["paths"]
    data = load_data(cfg, paths)
    resolver = ImageResolver(paths.train_images, paths.val_images)
    out = mini["tmp"] / "exports"

    canon = export_canonical(m, data.train, data.val, data.f_train, data.f_val, data.taxonomy, out / "c", cfg.export)
    assert set(canon) == {"train", "dev", "calibration", "final_eval"}
    final = json.loads(canon["final_eval"].read_text())
    assert len(final["images"]) == 6 and len(final["categories"]) == 8

    rf = export_rfdetr(m, data.train, data.f_train, data.taxonomy, resolver, out / "rf", "full", cfg.export)
    assert not (rf / "test").exists() and not (rf / "calibration").exists()
    for split in ("train", "valid"):
        doc = json.loads((rf / split / "_annotations.coco.json").read_text())
        files = {p.name for p in (rf / split).glob("*.jpg")}
        assert {i["file_name"] for i in doc["images"]} == files
        ids = {c["id"] for c in doc["categories"]}
        assert ids == set(range(1, 9))
        assert all(a["category_id"] in ids for a in doc["annotations"])
    assert len(json.loads((rf / "train" / "_annotations.coco.json").read_text())["images"]) == len(m["partitions"]["train"])

    yo = export_yolo(m, data.train, data.f_train, data.taxonomy, resolver, out / "yolo", "overfit", cfg.export)
    labels = list((yo / "labels" / "train").glob("*.txt"))
    assert labels
    for lf in labels:
        for line in lf.read_text().splitlines():
            tok = line.split()
            assert 0 <= int(tok[0]) < 8 and (len(tok) - 1) % 2 == 0 and len(tok) - 1 >= 6
            assert all(0.0 <= float(v) <= 1.0 for v in tok[1:])
    report = json.loads((yo / "conversion_report.json").read_text())
    assert report["instances_written"] > 0 and report["polygon_vs_mask_iou"]["mean"] > 0.9
    assert "names:" in (yo / "data.yaml").read_text()


def test_prepare_full_keeps_v1_eval_partitions_and_exports_them_byte_identically(mini):
    base_path = prepare(mini["cfg"], mini["paths"])
    base = load_manifest(base_path)
    target_paths = replace(mini["paths"], manifest_dir=mini["tmp"] / "v2-manifest")
    target_cfg = replace(mini["cfg"], dataset_version="fashionpedia-v2")
    manifest_path, report_path = prepare_full(base, target_cfg, target_paths)
    v2 = load_manifest(manifest_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert v2["derived_from"] == base["content_sha256"]
    assert v2["derived_from_dataset_version"] == "fashionpedia-v1"
    assert v2["provisional"] is False
    assert v2["partitions"]["dev"] == base["partitions"]["dev"]
    assert v2["partitions"]["calibration"] == base["partitions"]["calibration"]
    assert set(base["partitions"]["train"]).issubset(v2["partitions"]["train"])
    assert not (set(v2["partitions"]["train"]) & (
        set(base["partitions"]["dev"]) | set(base["partitions"]["calibration"])
    ))
    assert 30 not in v2["partitions"]["train"]
    assert report["candidate_images"] == 30
    assert report["v1_train_images"] == len(base["partitions"]["train"])
    assert report["v2_train_images"] == len(v2["partitions"]["train"])
    assert any(r["image_id"] == 30 for r in v2["excluded_eval_near_duplicates"])
    assert any(r["image_id"] == 30 for r in report["removed_examples"])
    assert verify_manifest(v2) == []

    base_cfg = config_from_manifest(base, mini["cfg"])
    base_data = load_data(base_cfg, mini["paths"])
    base_canonical = export_canonical(
        base, base_data.train, base_data.val, base_data.f_train, base_data.f_val,
        base_data.taxonomy, mini["tmp"] / "base-canonical", base_cfg.export,
    )
    target_data = load_data(config_from_manifest(v2, target_cfg), target_paths)
    target_canonical = export_canonical(
        v2, target_data.train, target_data.val, target_data.f_train, target_data.f_val,
        target_data.taxonomy, mini["tmp"] / "target-canonical", target_cfg.export,
        evaluation_reference_dir=mini["tmp"] / "base-canonical",
    )
    for split in ("dev", "calibration", "final_eval"):
        assert target_canonical[split].read_bytes() == base_canonical[split].read_bytes()


def test_overfit_subset_uses_same_images_for_train_and_valid(prepared, mini):
    from wearwise_nakul.data.exports import plan_splits

    _, _, m = prepared
    plan = plan_splits(m, "overfit")
    assert plan["train"] == plan["valid"] and len(plan["train"]) == 2

def test_available_only_restricts_pool_and_marks_provisional(mini):
    tdir = mini["paths"].train_images
    for i in range(11, 21):
        (tdir / f"{i:08d}.jpg").unlink()
    with pytest.raises(FileNotFoundError):  # strict mode still refuses missing images
        prepare(mini["cfg"], mini["paths"])
    cfg = replace(
        mini["cfg"],
        selection=replace(mini["cfg"].selection, available_only=True, num_images=12),
    )
    m = load_manifest(prepare(cfg, mini["paths"]))
    ids = {r["image_id"] for r in m["images"]}
    assert ids.isdisjoint(range(11, 21)) and 30 not in ids
    assert m["provisional"] is True
    assert m["image_availability"]["train_eligible_on_disk"] == 20
    assert verify_manifest(m) == []