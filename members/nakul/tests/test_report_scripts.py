import importlib.util
import json
from pathlib import Path

import numpy as np

from wearwise_nakul.data.masks import decode_segmentation, encode_mask

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_square_polygon_rasterises_to_the_expected_area(tmp_path):
    gt = {"images": [{"id": 5, "file_name": "x.jpg", "width": 64, "height": 64},
                     {"id": 6, "file_name": "y.jpg", "width": 64, "height": 64}], "annotations": [], "categories": []}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    lab = tmp_path / "labels"
    lab.mkdir()
    (lab / "x.txt").write_text("3 0.15625 0.15625 0.46875 0.15625 0.46875 0.46875 0.15625 0.46875\n0 0.1 0.1\n")
    results, stats = _load("polygons_to_results").labels_to_results(tmp_path / "gt.json", lab)
    assert len(results) == 1 and results[0]["image_id"] == 5 and results[0]["category_id"] == 3
    assert int(decode_segmentation(results[0]["segmentation"], 64, 64).sum()) == 21 * 21
    assert stats["images_without_label_file"] == 1 and stats["lines_skipped"] == 1


def _gt(tmp_path):
    a, b, c = (np.zeros((64, 64), np.uint8) for _ in range(3))
    a[5:25, 5:25] = 1
    b[35:55, 35:55] = 1
    c[5:15, 40:50] = 1
    doc = {"images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 64}],
           "annotations": [
               {"id": 1, "image_id": 1, "category_id": 0, "iscrowd": 0, "area": 400.0, "bbox": [5, 5, 20, 20],
                "segmentation": encode_mask(a)},
               {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 0, "area": 400.0, "bbox": [35, 35, 20, 20],
                "segmentation": encode_mask(b)}],
           "categories": [{"id": 0, "name": "a"}, {"id": 1, "name": "b"}]}
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(doc))
    res = [{"image_id": 1, "category_id": 0, "score": 0.9, "segmentation": encode_mask(a)},
           {"image_id": 1, "category_id": 1, "score": 0.8, "segmentation": encode_mask(a)},
           {"image_id": 1, "category_id": 1, "score": 0.7, "segmentation": encode_mask(b)},
           {"image_id": 1, "category_id": 0, "score": 0.5, "segmentation": encode_mask(c)}]
    return p, res


def test_operating_point_counts_and_fp_breakdown(tmp_path):
    p, res = _gt(tmp_path)
    mod = _load("operating_point")
    out = mod.analyse(p, res, thresholds=(0.5, 0.95))
    r = out["rows"][0]
    assert (r["tp"], r["fp"], r["fn"]) == (2, 2, 0) and r["fp_wrong_class"] == 1 and r["fp_spurious"] == 1
    assert out["rows"][1]["tp"] == 0 and out["rows"][1]["fn"] == 2 and out["rows"][1]["precision"] is None
    d = mod.analyse(p, res, thresholds=(0.5,), dedupe_iou=0.9)["rows"][0]
    assert (d["tp"], d["fp"], d["fn"], d["fp_wrong_class"]) == (2, 1, 0, 0)


def test_report_notebook_is_valid_and_code_cells_compile(tmp_path):
    mod = _load("make_report_notebook")
    out = tmp_path / "r.ipynb"
    assert mod.main(["--author", "Test", "--out", str(out)]) == 0
    nb = json.loads(out.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 14
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<cell>", "exec")
    markdown = "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "markdown")
    assert "Write this section yourself" not in markdown
    assert "617 predictions" in markdown
    assert "Copilot assistance" in markdown


def test_report_helpers_find_repository_from_nested_notebook_directory(monkeypatch):
    mod = _load("make_report_notebook")
    repo = SCRIPTS.parent.resolve()
    monkeypatch.chdir(repo / "docs" / "reports" / "nakul")
    namespace = {}
    exec(compile(mod.HELPERS, "<report helpers>", "exec"), namespace)
    assert namespace["REPO"] == repo


def test_report_notebook_uses_committed_results_and_shows_operating_points():
    mod = _load("make_report_notebook")
    nb = mod.build("Test")
    code = "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")
    markdown = "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "markdown")
    assert "docs/experiments/nakul/rfdetr_scores_calibration.json" in code
    assert "docs/experiments/nakul/rfdetr_scores_final_eval.json" in code
    assert "docs/experiments/nakul/rfdetr_operating_point_final_eval.json" in code
    assert "docs/experiments/malhar/yolo26s_seg_640_e60_s0/scores_calibration.json" in code
    assert "docs/experiments/nakul/controlled_neutral_peruser.json" in code
    assert "operating_point_calibration_dedupe.json" in code
    assert "final evaluation split is not used" not in markdown
    assert "evaluated once on the 1,158-image final split" in markdown
    assert "proposal-assisted" in code
    assert "artifacts/runs/nakul/retrieval/" not in code
    assert "find_repo_root()" in code
    assert "Write this section yourself" not in code


def test_report_numbers_include_retrieval_completion_and_v2_evidence(tmp_path):
    mod = _load("build_numbers")
    exp = tmp_path / "docs" / "experiments" / "nakul"
    exp.mkdir(parents=True)
    prep = tmp_path / "data_manifests" / "fashionpedia-v2"
    prep.mkdir(parents=True)

    def write_json(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    for suffix in ("raw", "neutral"):
        write_json(exp / f"duplicates_{suffix}.json", {
            "min_precision_target": 0.9,
            "n_folds": 5,
            "seeds": [0, 1, 2],
            "mode": "raw_crop" if suffix == "raw" else "masked_neutral_fill",
            "frozen": {"precision": 0.8, "recall": 0.15, "new_item_false_proposal_rate": 0.02},
            "learned": {"mean": {
                "precision": 0.8363290175,
                "recall": 0.4717514124,
                "new_item_false_proposal_rate": 0.0696798493,
            }},
        })
    for suffix in ("contributor", "pooled"):
        write_json(exp / f"completion_mirror_{suffix}.json", {
            "n_queries": 177,
            "n_applied": 97,
            "scope": suffix if suffix == "pooled" else "per_contributor",
            "completer": "mirror",
            "raw": {"recall@1": 0.6440677966, "mAP": 0.6589131450},
            "completed": {"recall@1": 0.6497175141, "mAP": 0.6592957429},
            "diff": {
                "recall@1": {"estimate": 0.0056497175, "ci_low": -0.0338983051, "ci_high": 0.0388888889},
                "mAP": {"estimate": 0.0003825978, "ci_low": -0.0128585686, "ci_high": 0.0130422239},
            },
        })
    write_json(prep / "prepare_report.json", {
        "candidate_images": 45585,
        "removed_eval_images": 793,
        "removed_near_duplicates": 353,
        "v1_train_images": 3207,
        "v2_train_images": 44439,
        "instances_per_class": {"v1_train": {"tops": 1709}, "v2_train": {"tops": 21908}},
        "removed_examples": [{"hamming": 0, "identical_bytes": False}],
    })
    write_json(exp / "full_fashionpedia_v2_e8_dev.json", {
        "status": "done",
        "epochs": 8,
        "runtime_seconds": 18669.5,
        "dev": {
            "images": 399, "n_gt_instances": 825, "segm_AP": 0.735729958,
            "segm_AP50": 0.838403956, "bbox_AP": 0.771567784,
            "missed_garment_rate": 0.16969697,
        },
    })
    write_json(exp / "yunet_leak_intervals.json", {
        "score_threshold": 0.5,
        "pad_fraction": 0.5,
        "method": "Wilson 95% interval",
        "references": {
            "adjudicated": {
                "images_with_faces": 46, "leak_images": 1, "leak_rate": 1 / 46,
                "ci_low": 0.003848, "ci_high": 0.113353,
            },
        },
    })
    write_json(exp / "garment_only_blur_final.json", {
        "score_threshold": 0.5, "pad_fraction": 0.5, "photos": 180, "photos_with_false_blur": 13,
        "share_of_photos": 13 / 180, "mean_blurred_area_share": 0.0148,
    })

    data = mod.collect(tmp_path)
    markdown = mod.to_markdown(data)
    assert data["duplicate_suggestions"]["masked_neutral_fill"]["learned_mean"]["precision"] == 0.8363290175
    assert data["completion_mirror"]["pooled"]["n_applied"] == 97
    assert data["fashionpedia_v2_preparation"]["removed_near_duplicates"] == 353
    assert "0.8363" in markdown and "0.7357" in markdown and "353" in markdown
    assert "Wilson 95% interval" in markdown and "mean blurred-area share 1.48%" in markdown
    assert "0.0148" in markdown and "hash distances [0]" in markdown
    known = list(mod.floats(data))
    assert mod.check_text("precision 0.8363, AP 0.7357", known) == []


def test_report_numbers_read_v2_split_scores_and_locked_operating_point(tmp_path):
    mod = _load("build_numbers")
    exp = tmp_path / "docs" / "experiments" / "nakul"
    exp.mkdir(parents=True)

    def write_json(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def score(images, garments, mask_ap):
        return {
            "images_evaluated": images,
            "n_gt_instances": garments,
            "bbox": {"AP": mask_ap + 0.03},
            "segm": {"AP": mask_ap, "AP50": mask_ap + 0.1, "AP75": mask_ap + 0.05},
            "segm_class_agnostic": {"AP": mask_ap + 0.12},
        }

    for split, result in (("dev", score(399, 825, 0.7357)),
                          ("calibration", score(394, 826, 0.7224)),
                          ("final_eval", score(1158, 2031, 0.6977))):
        write_json(exp / f"rfdetr_v2_scores_{split}.json", result)

    write_json(exp / "rfdetr_v2_operating_point_calibration_dedupe.json", {
        "dedupe_iou": 0.9,
        "rows": [
            {"threshold": 0.3, "precision": 0.75, "recall": 0.8, "f1": 0.77,
             "tp": 80, "fp": 27, "fn": 20},
            {"threshold": 0.4, "precision": 0.8, "recall": 0.79, "f1": 0.795,
             "tp": 79, "fp": 20, "fn": 21},
        ],
    })
    write_json(exp / "rfdetr_v2_operating_point_final_eval.json", {
        "dedupe_iou": 0.9,
        "rows": [
            {"threshold": 0.4, "precision": 0.85, "recall": 0.86, "f1": 0.855,
             "tp": 86, "fp": 15, "fn": 14},
            {"threshold": 0.5, "precision": 0.9, "recall": 0.8, "f1": 0.85,
             "tp": 80, "fp": 9, "fn": 20},
        ],
    })

    data = mod.collect(tmp_path)
    markdown = mod.to_markdown(data)
    assert data["fashionpedia_v2_segmentation"]["dev"]["n_images"] == 399
    assert data["fashionpedia_v2_segmentation"]["calibration"]["mask_AP"] == 0.7224
    assert data["fashionpedia_v2_operating_points"]["calibration_max_f1"]["threshold"] == 0.4
    assert data["fashionpedia_v2_operating_points"]["final_eval_at_calibration_threshold"]["threshold"] == 0.4
    assert "Fashionpedia v2 canonical split evaluation" in markdown
    assert "Final-eval operating point at that calibration-selected threshold" in markdown