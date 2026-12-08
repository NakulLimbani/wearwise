"""Single source of truth for report numbers.

  python scripts/build_numbers.py                      # writes docs/reports/numbers.json + numbers.md
  python scripts/build_numbers.py --check FILE [FILE]  # flags 3-4 decimal numbers that appear in no evidence file
Missing evidence files are recorded as null (never invented). .ipynb files: only markdown cells are checked.
Derived numbers (differences, ratios) are flagged by --check; write down how you computed them."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EXP = "docs/experiments/nakul"
SEG_FILES = {"rfdetr_calibration": f"{EXP}/rfdetr_scores_calibration.json",
             "rfdetr_final_eval": f"{EXP}/rfdetr_scores_final_eval.json",
             "rfdetr_v2_dev": f"{EXP}/rfdetr_v2_scores_dev.json",
             "rfdetr_v2_calibration": f"{EXP}/rfdetr_v2_scores_calibration.json",
             "rfdetr_v2_final_eval": f"{EXP}/rfdetr_v2_scores_final_eval.json"}
OP_FILES = {"calibration_no_dedupe": f"{EXP}/operating_point_calibration.json",
            "calibration_dedupe": f"{EXP}/operating_point_calibration_dedupe.json",
            "final_eval_dedupe": f"{EXP}/rfdetr_operating_point_final_eval.json"}
V2_SEG_FILES = {"dev": f"{EXP}/rfdetr_v2_scores_dev.json",
                "calibration": f"{EXP}/rfdetr_v2_scores_calibration.json",
                "final_eval": f"{EXP}/rfdetr_v2_scores_final_eval.json"}
V2_OP_FILES = {"calibration": f"{EXP}/rfdetr_v2_operating_point_calibration_dedupe.json",
               "final_eval": f"{EXP}/rfdetr_v2_operating_point_final_eval.json"}
CONTROLLED = ("neutral_peruser", "raw_peruser", "neutral_fold")
TOKEN = re.compile(r"(?<![\d.])[01]\.\d{3,4}(?!\d)")


def _read(root: Path, rel: str):
    p = root / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _seg(s):
    if not s:
        return None
    return {"gt": s.get("gt"),
            "n_images": s.get("images_in_gt", s.get("images_evaluated", s.get("images_requested"))),
            "n_garments": s.get("n_gt_instances"),
            "mask_AP": s["segm"]["AP"], "mask_AP50": s["segm"]["AP50"], "mask_AP75": s["segm"]["AP75"],
            "box_AP": s["bbox"]["AP"], "class_agnostic_mask_AP": s.get("segm_class_agnostic", {}).get("AP"),
            "per_class_AP": s.get("segm_per_category_AP"), "garments_per_class": s.get("gt_instances_per_class")}


def _op(o, thr: float = 0.3):
    if not o:
        return None
    row = next((r for r in o["rows"] if abs(r["threshold"] - thr) < 1e-9), None)
    return None if row is None else {"dedupe_iou": o.get("dedupe_iou"), **row}


def _best_op(o):
    if not o or not o.get("rows"):
        return None
    row = max(o["rows"], key=lambda r: r["f1"])
    return {"dedupe_iou": o.get("dedupe_iou"), **row}


def _controlled(c):
    if not c:
        return None
    keep = ("learned_vs_frozen", "learned_vs_shuffled", "learned_vs_abtt", "shuffled_vs_frozen", "abtt_vs_frozen")
    comps = {k: {m: {x: c["comparisons"][k][m][x] for x in ("estimate", "ci_low", "ci_high")}
                 for m in ("recall@1", "mAP")} for k in keep}
    return {"n_queries": c["n_queries"], "scope": c["scope"], "mode": c["mode"], "methods": c["methods"],
            "comparisons": comps}


def _duplicate(d):
    if not d:
        return None
    fields = ("precision", "recall", "new_item_false_proposal_rate")
    return {
        "min_precision_target": d["min_precision_target"],
        "n_folds": d["n_folds"],
        "seeds": d["seeds"],
        "mode": d["mode"],
        "frozen": {k: d["frozen"][k] for k in fields},
        "learned_mean": {k: d["learned"]["mean"][k] for k in fields},
    }


def _completion(c):
    if not c:
        return None
    return {k: c[k] for k in ("n_queries", "n_applied", "scope", "completer", "raw", "completed", "diff")}


def _v2_preparation(p):
    if not p:
        return None
    examples = p.get("removed_examples", [])
    return {
        **{k: p[k] for k in ("candidate_images", "removed_eval_images", "removed_near_duplicates",
                             "v1_train_images", "v2_train_images", "instances_per_class")},
        "removed_example_count": len(examples),
        "removed_example_hamming_values": sorted({x["hamming"] for x in examples}),
        "removed_example_identical_bytes": sorted({x["identical_bytes"] for x in examples}),
    }


def _faces(f, thresholds=(0.3, 0.6)):
    if not f:
        return None
    rows = [r for r in f["rows"] if any(abs(r["threshold"] - t) < 1e-9 for t in thresholds)]
    out = {"n_images": f["n_images"], "n_faces": f["n_faces"], "faces_by_size": f["faces_by_size"], "rows": rows}
    if "pad" in f:
        out["pad"] = f["pad"]
    return out


def collect(root) -> dict:
    root = Path(root)
    v2_calibration_op = _read(root, V2_OP_FILES["calibration"])
    v2_final_eval_op = _read(root, V2_OP_FILES["final_eval"])
    v2_calibration_best_op = _best_op(v2_calibration_op)
    out = {
        "segmentation": {k: _seg(_read(root, v)) for k, v in SEG_FILES.items()},
        "operating_point_thr0.3": {k: _op(_read(root, v)) for k, v in OP_FILES.items()},
        "fashionpedia_v2_segmentation": {
            k: _seg(_read(root, v)) for k, v in V2_SEG_FILES.items()
        },
        "fashionpedia_v2_operating_points": {
            "calibration_max_f1": v2_calibration_best_op,
            "final_eval_at_calibration_threshold": (
                _op(v2_final_eval_op, v2_calibration_best_op["threshold"])
                if v2_calibration_best_op else None
            ),
        },
        "retrieval_controlled": {k: _controlled(_read(root, f"{EXP}/controlled_{k}.json")) for k in CONTROLLED},
        "duplicate_suggestions": {
            k: _duplicate(_read(root, f"{EXP}/duplicates_{suffix}.json"))
            for k, suffix in (("raw", "raw"), ("masked_neutral_fill", "neutral"))
        },
        "completion_mirror": {
            k: _completion(_read(root, f"{EXP}/completion_mirror_{suffix}.json"))
            for k, suffix in (("per_contributor", "contributor"), ("pooled", "pooled"))
        },
        "fashionpedia_v2_preparation": _v2_preparation(
            _read(root, "data_manifests/fashionpedia-v2/prepare_report.json")
        ),
        "fashionpedia_v2_full_run_dev": _read(root, f"{EXP}/full_fashionpedia_v2_e8_dev.json"),
        "rfdetr_cpu_latency": _read(root, f"{EXP}/rfdetr_cpu_latency.json"),
        "yunet_leak_intervals": _read(root, f"{EXP}/yunet_leak_intervals.json"),
        "garment_only_blur_final": _read(root, f"{EXP}/garment_only_blur_final.json"),
        "face_audit_assisted_reference": _faces(_read(root, f"{EXP}/yunet_scores.json")),
        "yunet_latency": _read(root, f"{EXP}/yunet_latency.json"),
        "label_ceiling_calibration": _read(root, f"{EXP}/label_ceiling_calibration_summary.json"),
        "confusion_v2": {
            k: _read(root, f"{EXP}/rfdetr_v2_confusion_{k}.json")
            for k in ("calibration", "final_eval")
        },
        "confusion": {k: _read(root, f"{EXP}/rfdetr_confusion_{k}.json") for k in ("calibration", "final_eval")},
        "face_audit_blind_reference": _faces(_read(root, f"{EXP}/yunet_scores_blind.json"), (0.05, 0.3, 0.5, 0.8)),
        "face_audit_adjudicated_reference": _faces(_read(root, f"{EXP}/yunet_scores_adjudicated.json"), (0.05, 0.3, 0.5, 0.8, 0.9)),
        "face_audit_mediapipe_adjudicated_reference": _faces(
            _read(root, "docs/experiments/malhar/mediapipe_faces/scores_adjudicated.json"),
            tuple(i / 10 for i in range(1, 10)),
        ),
        "garment_only_blur": _read(root, f"{EXP}/garment_only_blur.json"),
        "face_audit_strict_reference": _faces(_read(root, f"{EXP}/yunet_scores_strict.json"), (0.05, 0.3, 0.5, 0.7, 0.9)),
        "polygon_iou_fillpoly": _read(
            root, "docs/experiments/malhar/multipart_labels/polygon_iou_fillpoly.json"
        ),
        "polygon_iou_report": _read(
            root, "docs/experiments/malhar/multipart_labels/polygon_iou_report.json"
        ),
    }
    found = {}
    base = root / "docs/experiments/malhar"
    for p in sorted(base.rglob("*.json")) if base.is_dir() else []:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(d, dict) and {"segm", "bbox", "gt"} <= set(d):
            found[p.relative_to(root).as_posix()] = _seg(d)
    out["malhar_scores_found"] = found
    return out


def floats(o):
    if isinstance(o, float):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from floats(v)
    elif isinstance(o, list):
        for v in o:
            yield from floats(v)


def missing(d: dict) -> list[str]:
    out = []
    for k, v in d.items():
        if v is None:
            out.append(k)
        elif isinstance(v, dict) and k != "malhar_scores_found":
            out += [f"{k}.{kk}" for kk, vv in v.items() if vv is None and not kk.startswith("_")]
    return out


def _f(x):
    return "n/a" if x is None else f"{x:.4f}"

def confusion_problems(data: dict) -> list[str]:
    """Row sums of each confusion table must equal the number of GT garments of that class."""
    out = []
    for split, seg_key in (("calibration", "rfdetr_calibration"), ("final_eval", "rfdetr_final_eval")):
        table = (data.get("confusion") or {}).get(split)
        seg = data["segmentation"].get(seg_key)
        if not table or not seg:
            continue
        for cls, row in table.items():
            n, want = sum(row.values()), (seg.get("garments_per_class") or {}).get(cls)
            if want is not None and n != want:
                out.append(f"confusion[{split}][{cls}]: row sums to {n}, ground truth has {want}")
    return out


def _confusion_md(split: str, table: dict, thr: float = 0.3) -> list[str]:
    cols = sorted({c for row in table.values() for c in row} | set(table))
    lines = ["", f"## Class confusion at score >= {thr} ({split}; descriptive only)", "",
             "| GT class | n | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for k, row in table.items():
        lines.append(f"| {k} | {sum(row.values())} | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    return lines

def to_markdown(d: dict) -> str:
    L = ["# Report numbers (generated by scripts/build_numbers.py; do not edit by hand)", "",
         "## Segmentation (shared scorer)", "",
         "| run | images | garments | mask AP | AP50 | AP75 | box AP | class-agnostic |", "|---|---|---|---|---|---|---|---|"]
    runs = dict(d["segmentation"])
    runs.update({f"malhar: {k}": v for k, v in d["malhar_scores_found"].items()})
    for name, s in runs.items():
        if s is None:
            L.append(f"| {name} | missing |||||||")
        else:
            L.append(f"| {name} | {s['n_images']} | {s['n_garments']} | {_f(s['mask_AP'])} | {_f(s['mask_AP50'])} | "
                     f"{_f(s['mask_AP75'])} | {_f(s['box_AP'])} | {_f(s['class_agnostic_mask_AP'])} |")
    L += ["", "## Operating point at score threshold 0.3", "",
          "| split / rule | precision | recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for name, r in d["operating_point_thr0.3"].items():
        L.append(f"| {name} | missing |||||| " if r is None else
                 f"| {name} | {_f(r['precision'])} | {_f(r['recall'])} | {_f(r['f1'])} | {r['tp']} | {r['fp']} | {r['fn']} |")
    for name, c in d["retrieval_controlled"].items():
        L += ["", f"## Retrieval controlled study: {name}", ""]
        if c is None:
            L.append("missing")
            continue
        L += [f"{c['n_queries']} queries, scope {c['scope']}, mode {c['mode']}", "",
              "| method | R@1 | R@3 | R@5 | mAP |", "|---|---|---|---|---|"]
        for m, v in c["methods"].items():
            L.append(f"| {m} | {_f(v['recall@1'])} | {_f(v['recall@3'])} | {_f(v['recall@5'])} | {_f(v['mAP'])} |")
        L += ["", "| comparison | metric | difference | 95% contributor CI |", "|---|---|---|---|"]
        for k, cmp_ in c["comparisons"].items():
            for metric, x in cmp_.items():
                L.append(f"| {k} | {metric} | {x['estimate']:+.4f} | [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}] |")
    L += ["", "## Duplicate suggestions", "",
          "| crop condition | method | minimum precision target | precision | recall | new-item false-proposal rate |",
          "|---|---|---:|---:|---:|---:|"]
    for condition, result in d["duplicate_suggestions"].items():
        if result is None:
            L.append(f"| {condition} | missing |||||")
            continue
        for method in ("frozen", "learned_mean"):
            r = result[method]
            L.append(f"| {condition} | {method} | {_f(result['min_precision_target'])} | "
                     f"{_f(r['precision'])} | {_f(r['recall'])} | {_f(r['new_item_false_proposal_rate'])} |")
    L += ["", "## Mirror-completion baseline", "",
          ("| gallery | queries | masks changed | raw R@1 | completed R@1 | raw mAP | completed mAP | "
           "R@1 difference (95% contributor CI) | mAP difference (95% contributor CI) |"),
          "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for gallery, result in d["completion_mirror"].items():
        if result is None:
            L.append(f"| {gallery} | missing ||||||||")
            continue
        r1, ap = result["diff"]["recall@1"], result["diff"]["mAP"]
        L.append(f"| {gallery} | {result['n_queries']} | {result['n_applied']} | "
                 f"{_f(result['raw']['recall@1'])} | {_f(result['completed']['recall@1'])} | "
                 f"{_f(result['raw']['mAP'])} | {_f(result['completed']['mAP'])} | "
                 f"{r1['estimate']:+.4f} [{r1['ci_low']:+.4f}, {r1['ci_high']:+.4f}] | "
                 f"{ap['estimate']:+.4f} [{ap['ci_low']:+.4f}, {ap['ci_high']:+.4f}] |")
    prep = d.get("fashionpedia_v2_preparation")
    if prep:
        L += ["", "## Fashionpedia v2 preparation", "",
              (f"Candidate images: {prep['candidate_images']}; removed eval-overlap images: "
               f"{prep['removed_eval_images']}; removed near-duplicates: {prep['removed_near_duplicates']}; "
               f"training images: {prep['v1_train_images']} in v1 and {prep['v2_train_images']} in v2."), "",
              "| garment class | v1 training instances | v2 training instances |", "|---|---:|---:|"]
        for cls, count in prep["instances_per_class"]["v1_train"].items():
            L.append(f"| {cls} | {count} | {prep['instances_per_class']['v2_train'][cls]} |")
        L.append("")
        L.append(f"The {prep['removed_example_count']} listed removal examples have hash distances "
                 f"{prep['removed_example_hamming_values']}; byte-identical flags: "
                 f"{prep['removed_example_identical_bytes']}.")
    run = d.get("fashionpedia_v2_full_run_dev")
    if run:
        ev = run["dev"]
        L += ["", "## Fashionpedia v2 full-data run (development only)", "",
              (f"Status {run['status']}; {run['epochs']} epochs; {ev['images']} images and "
               f"{ev['n_gt_instances']} garments; recorded runtime {run['runtime_seconds']:.1f} seconds."), "",
              "| mask AP | AP50 | box AP | missed-garment rate |", "|---:|---:|---:|---:|",
              (f"| {_f(ev['segm_AP'])} | {_f(ev['segm_AP50'])} | {_f(ev['bbox_AP'])} | "
               f"{_f(ev['missed_garment_rate'])} |")]
    v2_scores = d.get("fashionpedia_v2_segmentation") or {}
    if any(v2_scores.values()):
        L += ["", "## Fashionpedia v2 canonical split evaluation", "",
              "The operating threshold is selected on calibration only; final_eval is reported at that locked threshold.", "",
              "| split | images | garments | mask AP | AP50 | AP75 | box AP | class-agnostic mask AP |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for split, result in v2_scores.items():
            if result is None:
                L.append(f"| {split} | missing |||||||")
            else:
                L.append(f"| {split} | {result['n_images']} | {result['n_garments']} | "
                         f"{_f(result['mask_AP'])} | {_f(result['mask_AP50'])} | {_f(result['mask_AP75'])} | "
                         f"{_f(result['box_AP'])} | {_f(result['class_agnostic_mask_AP'])} |")
        ops = d.get("fashionpedia_v2_operating_points") or {}
        calibration_op = ops.get("calibration_max_f1")
        final_eval_op = ops.get("final_eval_at_calibration_threshold")
        if calibration_op:
            L.append(f"Calibration max-F1 operating point: threshold {_f(calibration_op['threshold'])}, "
                     f"precision {_f(calibration_op['precision'])}, recall {_f(calibration_op['recall'])}, "
                     f"F1 {_f(calibration_op['f1'])}.")
        if final_eval_op:
            L.append(f"Final-eval operating point at that calibration-selected threshold: "
                     f"precision {_f(final_eval_op['precision'])}, recall {_f(final_eval_op['recall'])}, "
                     f"F1 {_f(final_eval_op['f1'])}, TP {final_eval_op['tp']}, "
                     f"FP {final_eval_op['fp']}, FN {final_eval_op['fn']}.")
    leak = d.get("yunet_leak_intervals")
    if leak:
        L += ["", (f"## YuNet leak intervals (score threshold {leak['score_threshold']}, "
                   f"padding {leak['pad_fraction']})"), "",
              f"{leak['method']}; leak is counted over images containing reference faces.", "",
              "| reference | leak images / images with faces | leak rate | 95% interval |",
              "|---|---:|---:|---:|"]
        for name, result in leak["references"].items():
            L.append(f"| {name} | {result['leak_images']} / {result['images_with_faces']} | "
                     f"{_f(result['leak_rate'])} | [{_f(result['ci_low'])}, {_f(result['ci_high'])}] |")
    final_blur = d.get("garment_only_blur_final")
    if final_blur:
        L += ["", "## YuNet garment-only false blurs (final settings)", "",
              (f"Threshold {final_blur['score_threshold']}; padding {final_blur['pad_fraction']}; "
               f"{final_blur['photos_with_false_blur']} of {final_blur['photos']} photos; "
               f"share {_f(final_blur['share_of_photos'])}; mean blurred-area share "
               f"{100 * final_blur['mean_blurred_area_share']:.2f}% "
               f"({_f(final_blur['mean_blurred_area_share'])} as a fraction)."), ""]
    for key, title in (("rfdetr_cpu_latency", "RF-DETR CPU inference"),
                       ("yunet_latency", "YuNet CPU inference")):
        latency = d.get(key)
        if not latency:
            continue
        if key == "rfdetr_cpu_latency":
            L += ["", f"## {title}", "",
                  (f"{latency['images_timed']} smoke-validation images; {latency['threads']} threads; "
                   f"{latency['precision']}; {latency['optimization']}. "
                   f"p50 {latency['p50_ms']:.0f} ms, p95 {latency['p95_ms']:.0f} ms; "
                   f"first call about {latency['first_call_ms'] / 1000:.1f} seconds."), ""]
        else:
            L += ["", f"## {title}", "",
                  (f"{latency['images_timed']} public images; {latency['threads']} threads; "
                   f"OpenCV {latency['cv2']}; {latency['cpu']}; score threshold {latency['min_score']}. "
                   f"p50 {latency['p50_ms']:.1f} ms, p95 {latency['p95_ms']:.1f} ms."), ""]
    fa = d["face_audit_assisted_reference"]
    L += ["", "## Face audit (assisted reference; detector-assisted, not an independent result)", ""]
    if fa is None:
        L.append("missing")
    else:
        L += [f"{fa['n_images']} images, {fa['n_faces']} faces {fa['faces_by_size']}", "",
              "| threshold | precision | recall | image leak | false-blur images | coverage recall |", "|---|---|---|---|---|---|"]
        for r in fa["rows"]:
            L.append(f"| {r['threshold']} | {_f(r['precision'])} | {_f(r['recall'])} | {_f(r['image_leak_rate'])} | "
                     f"{_f(r['false_redaction_image_rate'])} | {_f(r['coverage_recall'])} |")

    for key, title in (("face_audit_blind_reference", "independent blind reference"),
                       ("face_audit_adjudicated_reference", "adjudicated reference, disagreements resolved"),
                       ("face_audit_strict_reference", "strict reference, uncertain boxes counted as faces"),
                       ("face_audit_mediapipe_adjudicated_reference", "MediaPipe on the adjudicated reference")):
        fb = d.get(key)
        if not fb:
            continue
        pad = f", padding {fb['pad']}" if "pad" in fb else ""
        L += ["", f"## Face audit ({title})", "",
              (f"{fb['n_images']} images, {fb['n_faces']} faces "
               f"{fb['faces_by_size']}{pad}"), "",
              "| threshold | precision | recall | image leak | false-blur images | coverage recall |",
              "|---|---|---|---|---|---|"]
        for r in fb["rows"]:
            L.append(f"| {r['threshold']} | {_f(r['precision'])} | {_f(r['recall'])} | {_f(r['image_leak_rate'])} | "
                     f"{_f(r['false_redaction_image_rate'])} | {_f(r['coverage_recall'])} |")
    gb = d.get("garment_only_blur")
    if gb:
        L += ["", "## Earlier garment-only false-blur sweep (padding not recorded in this file)", "",
              "| threshold | photos | with a false blur | share | regions | mean blurred area |", "|---|---|---|---|---|---|"]
        for r in gb:
            L.append(f"| {r['threshold']} | {r['photos']} | {r['photos_with_false_blur']} | {_f(r['share_of_photos'])} | "
                     f"{r['blurred_regions']} | {_f(r['mean_blurred_area_share'])} |")
    for split, table in (d.get("confusion") or {}).items():
        if table:
            L += _confusion_md(split, table)
    for split, table in (d.get("confusion_v2") or {}).items():
        if table:
            L += _confusion_md(f"{split}, v2 model", table, 0.4)
    for p in confusion_problems(d):
        L += ["", f"**PROBLEM: {p}**"]
    
    return "\n".join(L) + "\n"


def check_text(text: str, known) -> list[tuple[int, str, str]]:
    set3, set4 = {round(x, 3) for x in known}, {round(x, 4) for x in known}
    bad = []
    for n, line in enumerate(text.splitlines(), 1):
        for tok in TOKEN.findall(line):
            ok = (round(float(tok), 3) in set3) if len(tok.split(".")[1]) == 3 else (round(float(tok), 4) in set4)
            if not ok:
                bad.append((n, tok, line.strip()[:100]))
    return bad


def _text_of(p: Path) -> str:
    if p.suffix == ".ipynb":
        nb = json.loads(p.read_text(encoding="utf-8"))
        return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    return p.read_text(encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--check", type=Path, nargs="*", default=None)
    a = ap.parse_args(argv)
    data = collect(a.root)
    if a.check:
        known = list(floats(data))
        total = 0
        for p in a.check:
            for n, tok, line in check_text(_text_of(p), known):
                print(f"{p}:{n}: {tok} not found in the evidence: {line}")
                total += 1
        print(f"{total} unmatched numbers")
        return 1 if total else 0
    out = a.root / "docs/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    (out / "numbers.md").write_text(to_markdown(data), encoding="utf-8")
    print(f"wrote {out / 'numbers.json'} and numbers.md")
    for m in missing(data):
        print("MISSING evidence:", m)
    
    problems = confusion_problems(data)
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())