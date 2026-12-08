import importlib.util
import json
from pathlib import Path

from test_report_scripts import _gt

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SEGJ = {"gt": "x/calibration.coco.json", "images_in_gt": 394, "n_gt_instances": 826,
        "segm": {"AP": 0.6104, "AP50": 0.7272, "AP75": 0.6643}, "bbox": {"AP": 0.6391},
        "segm_class_agnostic": {"AP": 0.7121}, "segm_per_category_AP": {"tops": 0.5427},
        "gt_instances_per_class": {"tops": 216}}


def _write(root, rel, obj):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def test_collect_records_missing_as_null_and_finds_malhar_scores(tmp_path):
    mod = _load("build_numbers")
    _write(tmp_path, "docs/experiments/nakul/rfdetr_scores_calibration.json", SEGJ)
    _write(tmp_path, "docs/experiments/malhar/yolo_a/scores_calibration.json", SEGJ)
    data = mod.collect(tmp_path)
    assert data["segmentation"]["rfdetr_calibration"]["mask_AP"] == 0.6104
    assert data["segmentation"]["rfdetr_final_eval"] is None
    assert list(data["malhar_scores_found"]) == ["docs/experiments/malhar/yolo_a/scores_calibration.json"]
    assert "segmentation.rfdetr_final_eval" in mod.missing(data)
    assert "0.6104" in mod.to_markdown(data) and "missing" in mod.to_markdown(data)


def test_check_flags_numbers_that_are_not_in_the_evidence(tmp_path):
    mod = _load("build_numbers")
    _write(tmp_path, "docs/experiments/nakul/rfdetr_scores_calibration.json", SEGJ)
    known = list(mod.floats(mod.collect(tmp_path)))
    bad = mod.check_text("Mask AP was 0.6104 (0.610) but 0.999 and 0.7272 hold.", known)
    assert [t for _, t, _ in bad] == ["0.999"]


def test_check_main_returns_nonzero_when_unmatched(tmp_path):
    mod = _load("build_numbers")
    _write(tmp_path, "docs/experiments/nakul/rfdetr_scores_calibration.json", SEGJ)
    f = tmp_path / "t.md"
    f.write_text("AP 0.6104 and 0.4242.", encoding="utf-8")
    assert mod.main(["--root", str(tmp_path), "--check", str(f)]) == 1
    f.write_text("AP 0.6104.", encoding="utf-8")
    assert mod.main(["--root", str(tmp_path), "--check", str(f)]) == 0


def test_sections_init_status_build(tmp_path):
    mod = _load("report_sections")
    d = tmp_path / "s"
    created = mod.init(d)
    assert len(created) == len(mod.SECTIONS) and mod.init(d) == []
    assert all(r["todo"] for r in mod.status(d))
    (d / "01_overview.md").write_text("<!-- owner -->\n## Overview\n\nOne two three four five.\n", encoding="utf-8")
    assert next(r for r in mod.status(d) if r["id"] == "01_overview")["words"] == 6
    text, problems = mod.build(d)
    assert any("still has TODO" in p for p in problems)
    text, problems = mod.build(d, allow_todo=True)
    assert not problems and "owner:" not in text and "## Overview" in text


def test_sections_build_can_filter_by_owner(tmp_path):
    mod = _load("report_sections")
    d = tmp_path / "s"
    mod.init(d)
    for sid, title, owner, *_ in mod.SECTIONS:
        (d / f"{sid}.md").write_text(f"## {title}\n\nDrafted by {owner}.\n", encoding="utf-8")

    team_text, team_problems = mod.build(d)
    text, problems = mod.build(d, owner="Nakul")

    assert not team_problems and "Drafted by Malhar." in team_text
    assert not problems
    assert "Drafted by Nakul." in text
    assert "Drafted by Malhar." not in text
    assert "TODO" not in text

    out = tmp_path / "nakul.md"
    assert mod.main(["build", "--dir", str(d), "--out", str(out), "--owner", "Nakul"]) == 0
    assert "Drafted by Nakul." in out.read_text(encoding="utf-8")
    assert "Drafted by Malhar." not in out.read_text(encoding="utf-8")

def test_confusion_reports_wrong_class(tmp_path):
    mod = _load("confusion")
    p, res = _gt(tmp_path)
    right = mod.confusion(p, res, thr=0.5)
    assert right["a"]["a"] == 1 and right["b"]["b"] == 1
    only_wrong = [r for r in res if r["score"] == 0.8]  # class b predicted on garment a's mask
    wrong = mod.confusion(p, only_wrong, thr=0.5)
    assert wrong["a"] == {"b": 1} and wrong["b"] == {"none": 1}

def test_confusion_problems_flag_bad_row_sums(tmp_path):
    mod = _load("build_numbers")
    seg = dict(SEGJ)
    seg["gt_instances_per_class"] = {"tops": 10, "knitwear": 5}
    _write(tmp_path, "docs/experiments/nakul/rfdetr_scores_calibration.json", seg)
    _write(tmp_path, "docs/experiments/nakul/rfdetr_confusion_calibration.json",
           {"tops": {"tops": 8, "none": 2}, "knitwear": {"knitwear": 4, "tops": 2}})
    data = mod.collect(tmp_path)
    assert mod.confusion_problems(data) == ["confusion[calibration][knitwear]: row sums to 6, ground truth has 5"]
    assert "PROBLEM" in mod.to_markdown(data)

def test_studio_metrics_compute():
    mod = _load("studio_metrics")

    def ev(ts, item, dec):
        return {"ts": ts, "kind": "review", "payload": {"item_id": item, "decision": dec}}

    export = {"reviews": [{"item_id": "a", "decision": "accepted"}, {"item_id": "b", "decision": "rejected"},
                          {"item_id": "c", "decision": "relabeled"}, {"item_id": "d", "decision": "accepted"}],
              "duplicates": [{"decision": "same"}, {"decision": "different"}],
              "events": [ev("2026-11-26T10:00:00+00:00", "a", "accepted"), ev("2026-11-26T10:00:10+00:00", "a", "accepted"),
                         ev("2026-11-26T10:00:20+00:00", "b", "rejected"), ev("2026-11-26T10:00:30+00:00", "c", "relabeled"),
                         ev("2026-11-26T10:05:30+00:00", "d", "accepted")]}
    r = mod.compute(export)
    assert r["items_decided"] == 4 and r["correction_rate"] == 0.5 and r["review_events_total"] == 5
    assert r["median_seconds_between_decisions"] == 15.0 and r["gaps_used"] == 2


def test_false_blur_summary():
    mod = _load("garment_only_blur")
    rows = [(100, 100, [(10, 10, 30, 30, 0.9)]), (100, 100, [(10, 10, 30, 30, 0.4), (50, 50, 60, 60, 0.95)]),
            (100, 100, [])]
    low, high = mod.summarize(rows, thresholds=(0.3, 0.5))
    assert (low["photos_with_false_blur"], low["blurred_regions"]) == (2, 3)
    assert (high["photos_with_false_blur"], high["blurred_regions"]) == (2, 2)
    assert 0 < low["mean_blurred_area_share"] < 0.2

def test_collect_reads_blind_face_audit_and_garment_only_tables(tmp_path):
    mod = _load("build_numbers")
    row = {"threshold": 0.3, "precision": 0.3, "recall": 0.78, "image_leak_rate": 0.22,
           "false_redaction_image_rate": 0.5, "coverage_recall": 0.78}
    _write(tmp_path, "docs/experiments/nakul/yunet_scores_blind.json",
           {"n_images": 60, "n_faces": 55, "faces_by_size": {"large": 24}, "rows": [row]})
    _write(tmp_path, "docs/experiments/nakul/garment_only_blur.json",
           [{"threshold": 0.3, "photos": 180, "photos_with_false_blur": 37, "share_of_photos": 0.2056,
             "blurred_regions": 70, "mean_blurred_area_share": 0.0392}])
    md = mod.to_markdown(mod.collect(tmp_path))
    assert "independent blind reference" in md and "| 0.3 | 180 | 37 |" in md

def test_false_blur_area_grows_with_padding():
    mod = _load("garment_only_blur")
    rows = [(200, 200, [(80, 80, 120, 120, 0.9)])]
    small = mod.summarize(rows, thresholds=(0.5,), pad=0.2)[0]["mean_blurred_area_share"]
    large = mod.summarize(rows, thresholds=(0.5,), pad=0.5)[0]["mean_blurred_area_share"]
    assert large > small > 0

def test_assemble_report_notebook(tmp_path):
    rs = _load("report_sections")
    d = tmp_path / "s"
    rs.init(d)
    mod = _load("assemble_report")
    try:
        mod.build_notebook(d, title="T")
        raised = False
    except ValueError:
        raised = True
    assert raised
    for sid, *_ in rs.SECTIONS:
        (d / f"{sid}.md").write_text(f"## {sid}\n\nBody text.\n", encoding="utf-8")
    nb = mod.build_notebook(d, title="T", numbers_md="| a |\n")
    assert nb["nbformat"] == 4 and sum(1 for c in nb["cells"] if c["cell_type"] == "markdown") >= len(rs.SECTIONS) + 2

def test_v2_confusion_is_rendered(tmp_path):
    mod = _load("build_numbers")
    _write(tmp_path, "docs/experiments/nakul/rfdetr_v2_confusion_calibration.json", {"tops": {"tops": 3, "none": 1}})
    md = mod.to_markdown(mod.collect(tmp_path))
    assert "calibration, v2 model" in md and "score >= 0.4" in md