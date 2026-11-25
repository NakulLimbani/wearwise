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