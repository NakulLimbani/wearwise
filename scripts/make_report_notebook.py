"""Generate a report notebook skeleton: section prompts + cells that LOAD result files (nothing is hard-coded).
The report text must be written by you. usage: python scripts/make_report_notebook.py --author "Name" --out docs/reports/nakul/report.ipynb"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HELPERS = r'''import csv, json
from pathlib import Path
REPO = Path.cwd()   # run the notebook from the repository root


def load_json(rel):
    p = REPO / rel
    if not p.is_file():
        print("MISSING:", rel)
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def md_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"
'''

DATA = r'''m = load_json("data_manifests/fashionpedia-v1/split_manifest.json")
if m:
    print("manifest sha256:", m["content_sha256"], "| provisional:", m.get("provisional"))
    md_table(["partition", "images", "instances per class"],
             [(p, s["images"], s["instances_per_class"]) for p, s in m["summary"].items()])
'''

SEG = r'''SCORES = {   # name -> scores JSON written by scripts/score_results.py --out ; add Malhar's files when merged
    "RF-DETR-Seg Small": "artifacts/runs/nakul/rfdetr_seg_small/full_fashionpedia-v1_e20_seed0/scores_calibration.json",
}
loaded = {n: load_json(p) for n, p in SCORES.items()}
loaded = {n: s for n, s in loaded.items() if s}
md_table(["model", "mask AP", "AP50", "AP75", "box AP", "class-agnostic mask AP"],
         [(n, f3(s["segm"]["AP"]), f3(s["segm"]["AP50"]), f3(s["segm"]["AP75"]), f3(s["bbox"]["AP"]),
           f3(s["segm_class_agnostic"]["AP"])) for n, s in loaded.items()])
for n, s in loaded.items():
    print("\n" + n + " per-class mask AP (garments in brackets)")
    md_table(["class", "AP", "garments"], [(k, f3(v), s["gt_instances_per_class"].get(k, 0))
                                          for k, v in s["segm_per_category_AP"].items()])
'''

CURVE = r'''p = REPO / "artifacts/runs/nakul/rfdetr_seg_small/full_fashionpedia-v1_e20_seed0/rfdetr_output/metrics.csv"
CURVE_COLUMNS = []   # fill in after reading the printed header
if p.is_file():
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    print("columns:", list(rows[0].keys()))
    if CURVE_COLUMNS:
        import matplotlib.pyplot as plt
        for col in CURVE_COLUMNS:
            pts = [(i, float(r[col])) for i, r in enumerate(rows) if r.get(col) not in (None, "")]
            plt.plot([x for x, _ in pts], [y for _, y in pts], label=col)
        plt.xlabel("logged row"); plt.legend(); plt.show()
else:
    print("MISSING:", p)
'''

CEIL = r'''c = load_json("docs/experiments/nakul/label_ceiling_calibration_summary.json")
if c:
    md_table(["class", "garments", "multi-part share", "mean polygon IoU"],
             [(k, v["n"], f3(v["multi_component_share"]), f3(v["mean_polygon_iou"])) for k, v in c["by_category"].items()])
'''

RETR = r'''CONTROLLED = {
    "masked-neutral, per-user": "artifacts/runs/nakul/retrieval/controlled_neutral_peruser.json",
    "raw crop, per-user": "artifacts/runs/nakul/retrieval/controlled_raw_peruser.json",
    "masked-neutral, fold": "artifacts/runs/nakul/retrieval/controlled_neutral_fold.json",
}
for name, rel in CONTROLLED.items():
    r = load_json(rel)
    if not r:
        continue
    print(f"\n### {name} ({r['n_queries']} queries, scope {r['scope']}, mode {r['mode']})")
    md_table(["method", "R@1", "R@3", "R@5", "mAP"],
             [(m, *[f3(v[k]) for k in ("recall@1", "recall@3", "recall@5", "mAP")]) for m, v in r["methods"].items()])
    rows = []
    for key, cmp_ in r["comparisons"].items():
        for metric in ("recall@1", "mAP"):
            d = cmp_[metric]
            rows.append((key, metric, f"{d['estimate']:+.3f}", f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"))
    md_table(["comparison", "metric", "difference", "95% contributor CI"], rows)
'''

FACE = r'''f = load_json("docs/experiments/nakul/yunet_scores.json")
if f:
    print("faces:", f["n_faces"], f["faces_by_size"], "| images with faces:", f["n_images_with_faces"])
    md_table(["threshold", "precision", "recall", "image leak", "false-blur images", "coverage recall"],
             [(r["threshold"], f3(r["precision"]), f3(r["recall"]), f3(r["image_leak_rate"]),
               f3(r["false_redaction_image_rate"]), f3(r["coverage_recall"])) for r in f["rows"]])
lat = load_json("docs/experiments/nakul/yunet_latency.json")
if lat:
    print("YuNet latency ms: p50", round(lat["p50_ms"], 1), "p95", round(lat["p95_ms"], 1),
          "| threads", lat["threads"], "| OpenCV", lat["cv2"])
'''

RUNTIME = r'''b = load_json("artifacts/runs/nakul/bench_cpu.json")
if b:
    print("CPU:", b["env"].get("processor"), "| torch", b["env"].get("torch"))
    md_table(["optimized", "threads", "p50 ms", "p95 ms", "images"],
             [(r["optimized"], r["threads"], round(r["p50_ms"]), round(r["p95_ms"]), r["n"]) for r in b["results"]])
'''

FIGS = r'''from IPython.display import Image, display
FIG_DIR = REPO / "artifacts" / "demo_e20" / "overlays"   # Fashionpedia images only; personal photos need contributor permission
for p in sorted(FIG_DIR.glob("*.jpg"))[:6]:
    display(Image(filename=str(p), width=320))
'''

SECTIONS = [
    ("1. Objectives and expected outcomes", ["What WearWise does, what you built, and the division of labour with Malhar.",
        "The questions you tested and the modest predictions you made BEFORE running experiments."]),
    ("2. Related work and attribution", ["Every dataset, model, checkpoint, library and reused code, with licences.",
        "What you wrote versus what you reused. Include the AI-assistance statement the course asks for."]),
    ("3. Data", ["Fashionpedia: source, licence, split manifest, near-duplicate handling, class mapping.",
        "Personal-photo set: consent, aggregate counts only, capture protocol, mask review, limits."]),
]
AFTER_DATA = [
    ("4. Methods", ["Segmentation (RF-DETR-Seg): input size, schedule, checkpoint selection on dev only.",
        "Retrieval: crops, frozen encoder, adapter, controls, protocol fixed before results.",
        "Privacy: YuNet, padding, threshold choice. Engineering: contracts, scorers, reproducibility."]),
    ("5.1 Segmentation results", ["Compare with Malhar's YOLO as a practical system comparison; name every confound.",
        "Report calibration, never dev only; final_eval once, after the freeze."]),
]


def build(author: str) -> dict:
    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}

    def code(text):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}

    def section(title, bullets):
        return md(f"## {title}\n\n" + "\n".join(f"- {b}" for b in bullets) + "\n\n_Write this section yourself._")

    cells = [md(f"# WearWise: report notebook\n\n{author} | COMS W4995 Deep Learning for Computer Vision | Fall 2026\n\n"
                "AI-assistance statement: _fill in honestly._"), code(HELPERS)]
    cells += [section(*s) for s in SECTIONS] + [code(DATA)]
    cells += [section(*s) for s in AFTER_DATA] + [code(SEG), code(CURVE), code(CEIL)]
    cells += [section("5.2 Retrieval results", ["Pooled frozen results with intervals, then the controlled study.",
              "State what each control rules out and what it does not (capture-protocol structure)."]), code(RETR)]
    cells += [section("5.3 Face-blur audit", ["State how the reference boxes were made. Report an independent reference.",
              "Operating-point rule fixed in advance; what a leak means for the product."]), code(FACE)]
    cells += [section("5.4 Runtime", ["Hardware, threads, image set and protocol next to every latency."]), code(RUNTIME)]
    cells += [section("6. Failure analysis", ["Show failures, not only successes; connect each to a hypothesis and say if it was tested.",
              "Personal-photo figures: only for contributors who ticked the optional permission, faces blurred."]), code(FIGS)]
    cells += [section("7. Limitations and ethics", ["Contributors, capture protocol, single seeds, annotation provenance, licences, privacy."]),
              section("8. Individual contributions", ["Exactly what you did, with commits/PRs. Shared or reused components."]),
              section("9. Bibliography", ["Fashionpedia, RF-DETR, DINOv2, YuNet/OpenCV Zoo, pycocotools, and everything else you used."])]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--author", default="Nakul Ramesh Limbani (nl3051)")
    ap.add_argument("--out", type=Path, default=Path("docs/reports/nakul/report.ipynb"))
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(build(a.author), indent=1), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())