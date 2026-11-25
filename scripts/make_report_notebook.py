"""Build the WearWise report notebook from the project's experiment evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HELPERS = r'''import csv, json
from pathlib import Path


def find_repo_root(start=Path.cwd()):
    for candidate in (start.resolve(), *start.resolve().parents):
        if ((candidate / "scripts" / "make_report_notebook.py").is_file()
                and (candidate / "data_manifests" / "fashionpedia-v1" / "split_manifest.json").is_file()):
            return candidate
    raise FileNotFoundError("Could not locate the WearWise repository above the notebook working directory.")


REPO = find_repo_root()


def load_json(rel):
    p = REPO / rel
    if not p.is_file():
        raise FileNotFoundError(f"Required report input is not present: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_optional_json(rel):
    p = REPO / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def md_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"
'''

DATA = r'''m = load_json("data_manifests/fashionpedia-v1/split_manifest.json")
print("Split manifest SHA-256:", m["content_sha256"], "| provisional:", m["provisional"])
md_table(["partition", "images", "garment instances"],
         [(p, s["images"], sum(s["instances_per_class"].values())) for p, s in m["summary"].items()])
classes = sorted(next(iter(m["summary"].values()))["instances_per_class"])
md_table(["class"] + list(m["summary"]),
         [(c, *(m["summary"][p]["instances_per_class"].get(c, 0) for p in m["summary"])) for c in classes])
'''

SEG = r'''SCORES = {
    "RF-DETR-Seg Small": "docs/experiments/nakul/rfdetr_scores_calibration.json",
    "YOLO26n-seg 640": "docs/experiments/malhar/yolo26n_seg_640_e60_s0/scores_calibration.json",
    "YOLO26n-seg 384": "docs/experiments/malhar/yolo26n_seg_384_e60_s0/scores_calibration.json",
    "YOLO26n-seg 640 multi-part": "docs/experiments/malhar/yolo26n_seg_640_multipart_e60_s0/scores_calibration.json",
    "YOLO26s-seg 640": "docs/experiments/malhar/yolo26s_seg_640_e60_s0/scores_calibration.json",
}
loaded = {n: load_json(p) for n, p in SCORES.items()}
if len(loaded) != len(SCORES):
    raise ValueError("A segmentation score file did not load.")
md_table(["model", "mask AP", "AP50", "AP75", "box AP", "class-agnostic mask AP"],
         [(n, f3(s["segm"]["AP"]), f3(s["segm"]["AP50"]), f3(s["segm"]["AP75"]), f3(s["bbox"]["AP"]),
           f3(s["segm_class_agnostic"]["AP"])) for n, s in loaded.items()])
for n, s in loaded.items():
    issues = {k: s.get(k, 0) for k in ("unknown_category_results", "size_mismatch_results", "unknown_image_results")
              if s.get(k, 0)}
    if issues:
        print("SCORING WARNING:", n, issues)
    print("\n" + n + " per-class mask AP (garments in brackets)")
    md_table(["class", "AP", "garments"], [(k, f3(v), s["gt_instances_per_class"].get(k, 0))
                                          for k, v in s["segm_per_category_AP"].items()])
'''

OPERATING_POINT = r'''for label, rel in (
    ("without deduplication", "docs/experiments/nakul/operating_point_calibration.json"),
    ("with dedupe IoU 0.9", "docs/experiments/nakul/operating_point_calibration_dedupe.json"),
):
    op = load_json(rel)
    if not op:
        continue
    print("\nOperating point:", label, "| images:", op["n_images"], "| GT garments:", op["n_gt"])
    md_table(["threshold", "precision", "recall", "F1", "proposals/image", "TP", "FP", "FN",
              "FP duplicate", "FP wrong class", "FP spurious"],
             [(f3(r["threshold"]), f3(r["precision"]), f3(r["recall"]), f3(r["f1"]),
               f3(r["proposals_per_image"]), r["tp"], r["fp"], r["fn"], r["fp_duplicate"],
               r["fp_wrong_class"], r["fp_spurious"]) for r in op["rows"]])
    best = max((r for r in op["rows"] if r["f1"] is not None), key=lambda r: r["f1"], default=None)
    if best:
        print("Best tested threshold:", best["threshold"], "| F1:", f3(best["f1"]))
'''

FINAL_EVAL = r'''e = load_json("docs/experiments/nakul/rfdetr_eval_final_eval.json")
s = load_json("docs/experiments/nakul/rfdetr_scores_final_eval.json")
op = load_json("docs/experiments/nakul/rfdetr_operating_point_final_eval.json")
print("RF-DETR-Seg Small final_eval | images:", s["images_in_gt"], "| GT garments:", s["n_gt_instances"])
print("Checkpoint SHA-256:", e["checkpoint_sha256"], "| manifest SHA-256:", e["manifest_content_sha256"])
md_table(["mask AP", "AP50", "AP75", "box AP", "class-agnostic mask AP"],
         [(f3(s["segm"]["AP"]), f3(s["segm"]["AP50"]), f3(s["segm"]["AP75"]),
           f3(s["bbox"]["AP"]), f3(s["segm_class_agnostic"]["AP"]))])
md_table(["threshold", "dedupe IoU", "precision", "recall", "F1", "TP", "FP", "FN",
          "FP duplicate", "FP wrong class", "FP spurious"],
         [(f3(r["threshold"]), f3(op["dedupe_iou"]), f3(r["precision"]), f3(r["recall"]),
           f3(r["f1"]), r["tp"], r["fp"], r["fn"], r["fp_duplicate"], r["fp_wrong_class"],
           r["fp_spurious"]) for r in op["rows"]])
'''

CURVE = r'''p = REPO / "artifacts/runs/nakul/rfdetr_seg_small/full_fashionpedia-v1_e20_seed0/rfdetr_output/metrics.csv"
if p.is_file():
    with p.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train = [(int(r["step"]), float(r["train/loss"])) for r in rows if r.get("train/loss")]
    val_by_epoch = {int(float(r["epoch"])) + 1: float(r["val/segm_mAP_50_95"])
                    for r in rows if r.get("val/segm_mAP_50_95")}
    val = sorted(val_by_epoch.items())
    print("Logged training points:", len(train), "| dev mask AP points:", len(val))
    if train or val:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        if train:
            axes[0].plot([x for x, _ in train], [y for _, y in train])
        axes[0].set(title="RF-DETR training loss", xlabel="training step", ylabel="loss")
        if val:
            axes[1].plot([x for x, _ in val], [y for _, y in val], marker="o")
        axes[1].set(title="Dev mask AP", xlabel="epoch", ylabel="AP")
        fig.tight_layout()
        plt.show()
else:
    print("Training log is not bundled in this checkout; calibration scores are reported above.")
'''

CEIL = r'''c = load_json("docs/experiments/nakul/label_ceiling_calibration_summary.json")
print("Canonical-mask to polygon comparison:", c["n_instances"], "instances;",
      c["n_multi_component"], "multi-component;", c["n_skipped_no_polygon"], "without a polygon.")
print("Overall mean IoU:", f3(c["polygon_vs_mask_iou"]["mean"]),
      "| 5th percentile:", f3(c["polygon_vs_mask_iou"]["p05"]))
md_table(["class", "garments", "multi-part share", "mean polygon IoU"],
         [(k, v["n"], f3(v["multi_component_share"]), f3(v["mean_polygon_iou"]))
          for k, v in c["by_category"].items()])
'''

RETR = r'''CONTROLLED = {
    "masked-neutral, per-user": "docs/experiments/nakul/controlled_neutral_peruser.json",
    "raw crop, per-user": "docs/experiments/nakul/controlled_raw_peruser.json",
    "masked-neutral, fold": "docs/experiments/nakul/controlled_neutral_fold.json",
}
for name, rel in CONTROLLED.items():
    r = load_json(rel)
    print(f"\n### {name} ({r['n_queries']} queries, scope {r['scope']}, mode {r['mode']}, "
          f"encoder {r['encoder']}, seeds {r['seeds']})")
    md_table(["method", "R@1", "R@3", "R@5", "mAP"],
             [(m, *[f3(v[k]) for k in ("recall@1", "recall@3", "recall@5", "mAP")]) for m, v in r["methods"].items()])
    rows = []
    for key, cmp_ in r["comparisons"].items():
        for metric in ("recall@1", "mAP"):
            d = cmp_[metric]
            rows.append((key, metric, f"{d['estimate']:+.3f}", f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"))
    md_table(["comparison", "metric", "difference", "95% contributor CI"], rows)
'''

DEDUPLICATES = r'''for name, rel in (
    ("masked-neutral", "docs/experiments/nakul/duplicates_neutral.json"),
    ("raw crop", "docs/experiments/nakul/duplicates_raw.json"),
):
    d = load_json(rel)
    frozen, learned = d["frozen"], d["learned"]
    mean = learned["mean"]
    print(f"\n### {name} (target precision {d['min_precision_target']:.2f}; {d['instances_file']} queries)")
    md_table(["method", "precision", "recall", "new-item false proposal rate"],
             [("frozen", f3(frozen["precision"]), f3(frozen["recall"]),
               f3(frozen["new_item_false_proposal_rate"])),
              ("learned, mean across seeds", f3(mean["precision"]), f3(mean["recall"]),
               f3(mean["new_item_false_proposal_rate"]))])
    if mean["precision"] < d["min_precision_target"]:
        print("The learned mean did not meet the target precision.")
'''

FACE = r'''f = load_json("docs/experiments/nakul/yunet_scores.json")
print("Reference type: YuNet-proposal-assisted visual review; these results are not an independent detector comparison.")
print("faces:", f["n_faces"], f["faces_by_size"], "| images with faces:", f["n_images_with_faces"])
md_table(["threshold", "precision", "recall", "image leak", "false-blur images", "coverage recall"],
         [(r["threshold"], f3(r["precision"]), f3(r["recall"]), f3(r["image_leak_rate"]),
           f3(r["false_redaction_image_rate"]), f3(r["coverage_recall"])) for r in f["rows"]])
print("Independent blind-reference results are pending the annotation export.")
lat = load_json("docs/experiments/nakul/yunet_latency.json")
print("YuNet latency ms: p50", round(lat["p50_ms"], 1), "p95", round(lat["p95_ms"], 1),
      "| images", lat["images_timed"], "| threads", lat["threads"], "| OpenCV", lat["cv2"])
'''

RUNTIME = r'''b = load_optional_json("artifacts/runs/nakul/bench_cpu.json")
if b:
    print("CPU:", b["env"].get("processor"), "| torch", b["env"].get("torch"))
    md_table(["optimized", "threads", "p50 ms", "p95 ms", "images"],
             [(r["optimized"], r["threads"], round(r["p50_ms"]), round(r["p95_ms"]), r["n"])
              for r in b["results"]])
    print("The optimize_for_inference attempt failed:",
          b["results"][1]["optimize_status"].get("error", "no error recorded"))
else:
    print("CPU benchmark is not bundled in this checkout.")
'''

FIGS = r'''from IPython.display import Image, display
FIG_DIR = REPO / "artifacts" / "demo_e20" / "overlays"   # Fashionpedia images only; personal photos need contributor permission
if FIG_DIR.is_dir():
    for p in sorted(FIG_DIR.glob("*.jpg"))[:6]:
        display(Image(filename=str(p), width=320))
else:
    print("Fashionpedia overlay examples are not bundled in this checkout.")
'''

SECTIONS = [
    ("1. Objectives and research questions", """
WearWise is a privacy-first digital wardrobe built from photographs people already have. This report evaluates three pieces of that pipeline: garment segmentation, image-based retrieval, and face blurring. It does not evaluate a finished consumer product.

The retrieval question is whether a learned projection improves same-contributor garment search beyond a frozen DINOv2 embedding and simple controls. The decision rule for the masked-neutral, per-contributor study was set before reviewing its result: the learned method had to beat both the shuffled-label control and ABTT on R@1 and mAP. The measured intervals are reported below; they support a result on this sample, not a claim about all users or wardrobes.

For segmentation, the practical question is how the available RF-DETR and YOLO26 runs perform on the same calibration split, and how the score threshold changes the number and kinds of errors. A cross-model ranking is treated cautiously because the model families and label/training configurations are not identical.
""".strip()),
    ("2. Related work and attribution", """
Fashionpedia supplies the garment images and instance annotations. The segmentation experiments use RF-DETR-Seg and Ultralytics YOLO26-seg implementations and pretrained weights; retrieval uses the frozen DINOv2 ViT-S/14 image encoder; the privacy experiment evaluates YuNet from the OpenCV Zoo. COCO-style metrics are computed with the project's scoring code and pycocotools. These systems are reused components, not models developed by this project.

The repository's ownership notes assign data preparation, RF-DETR-Seg, retrieval, and the privacy audit to Nakul; YOLO26-seg, attributes, calibration, UI, and outfit work to Malhar; and the versioned contracts to shared review. The references at the end identify the upstream systems. The project attribution register flags several checkpoint and dataset licences for verification before any product or commercial use; this report does not imply those rights have been cleared.

**AI assistance.** Copilot assisted with code, tests, and this report draft. The authors should review the final wording and disclose the assistance in the format required by the course.
""".strip()),
    ("3. Data", """
Segmentation uses the committed, non-provisional `fashionpedia-v1` split manifest. It records 3,207 training images, 394 calibration images, and 399 development images across eight garment classes. The manifest hash and class counts are printed in the next cell. The calibration ground truth used here contains 826 garments. RF-DETR was evaluated once on the 1,158-image final split after its checkpoint and operating point were fixed; YOLO's final evaluation is still pending.

The retrieval and assisted face audit use an in-project set of 354 reviewed photographs, 90 garments, and 10 contributors. The report presents aggregate results only: it includes no personal photographs, per-contributor rows, or filenames. The project provenance register says written consent is required and kept separate from product uploads; confirm the actual consent record and its publication scope before submission.
""".strip()),
]
AFTER_DATA = [
    ("4. Methods", """
**Segmentation.** The RF-DETR-Seg Small run used seed 0, 20 epochs, batch size 4, gradient accumulation 4, and learning rate 1e-4. The development split was used for checkpoint selection. The five-model comparison below uses calibration; RF-DETR was additionally evaluated once on final_eval after the checkpoint and operating point were fixed. Malhar's YOLO26 runs used seed 0, 60 epochs, batch size 16, AdamW, and learning rate 1e-3. The variants change model size, input resolution, or polygon-label handling. All five calibration result files were re-scored against the same committed ground truth.

**Retrieval.** The encoder is DINOv2 ViT-S/14 with CLS pooling. The controlled studies evaluate 354 queries under contributor or fold scope, with frozen, centered, ABTT, learned, and shuffled-label methods. The learned projection uses rank 32 and 200 training steps; runs use seeds 0, 1, and 2, five folds, and fold seed 7. The bootstrap intervals in the result files are contributor-level intervals.

**Duplicate proposals and privacy.** Duplicate proposals are assessed against a minimum precision target of 0.90. YuNet is scored at several thresholds using the current visually reviewed reference. That reference was assisted by YuNet proposals, so it cannot serve as an independent detector evaluation.
""".strip()),
    ("5.1 Segmentation results", """
The comparison table reports mask AP, AP50, AP75, box AP, and class-agnostic mask AP on the 394-image calibration split. RF-DETR's calibration file records 617 predictions with categories outside the configured garment taxonomy; that diagnostic is shown explicitly and makes an unqualified cross-model ranking inappropriate. The separate final-evaluation cell reports RF-DETR's one-time score on all 1,158 held-out images; no YOLO final-evaluation score is included yet.

The two calibration operating-point tables report each system's best tested F1 threshold, once without deduplication and once with deduplication at IoU 0.9. The frozen score threshold of 0.3 and dedupe IoU of 0.9 were applied to RF-DETR's final evaluation without retuning; the final counts are shown separately.
""".strip()),
]


def build(author: str) -> dict:
    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}

    def code(text):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}

    def section(title, text):
        return md(f"## {title}\n\n{text.strip()}\n")

    cells = [md(f"# WearWise: report notebook\n\n{author} | COMS W4995 Deep Learning for Computer Vision | Fall 2026\n\n"
                "Evidence checked: 25 November 2026.\n\n"
                "This draft was prepared with Copilot assistance. The authors should verify the final account and use the course's required AI-disclosure wording."), code(HELPERS)]
    cells += [section(*s) for s in SECTIONS] + [code(DATA)]
    cells += [section(*s) for s in AFTER_DATA] + [code(SEG), code(OPERATING_POINT), code(FINAL_EVAL),
                                                  code(CURVE), code(CEIL)]
    cells += [section("5.2 Retrieval results", """
The tables show all five methods for each protocol and the paired contributor-level differences for R@1 and mAP. In the masked-neutral per-contributor study, the learned method reached R@1 0.971 and mAP 0.952. Its difference from shuffled labels was +0.099 R@1 (95% CI [0.071, 0.130]) and +0.165 mAP ([0.120, 0.213]); its difference from ABTT was +0.070 R@1 ([0.038, 0.105]) and +0.111 mAP ([0.067, 0.163]). Both intervals are above zero.

The raw-crop and fold-scope results are useful checks, but they do not replace the per-contributor masked-neutral test. The result remains limited to this small, curated set and its capture protocol.
"""), code(RETR)]
    cells += [section("5.3 Duplicate proposals", """
The learned proposal method improves recall over frozen features in the committed summaries, but its mean precision is below the pre-set 0.90 target. It therefore does not meet the stated operating requirement. The false-proposal rate on genuinely new items is shown separately so that a recall gain is not mistaken for a safe product threshold.
"""), code(DEDUPLICATES)]
    cells += [section("5.4 Face-blur audit", """
At threshold 0.30, the assisted-reference run has recall 0.969 and an image-leak rate of 0.020, but the false-redaction image rate is 0.250. Among the tested thresholds, 0.30 is the only one that meets the pre-set image-leak ceiling of 0.05. Because the reference was YuNet-proposal-assisted, this is exploratory evidence only; it is not the independent audit required for a final privacy claim. Blind face annotations and MediaPipe results are still pending.
"""), code(FACE)]
    cells += [section("5.5 Runtime", """
On the recorded Windows CPU host (four threads, 16 images), RF-DETR latency was about 505 ms p50 and 539 ms p95. The attempted `optimize_for_inference` call failed because the model object has no such method; the second timing must not be presented as a successful optimized run. YuNet's separate 60-image measurement was 28.9 ms p50 and 43.5 ms p95 on four threads with OpenCV 5.0.0. These timings are machine- and workload-specific.
"""), code(RUNTIME)]
    cells += [section("6. Failure analysis", """
Several errors are visible in the evidence. The RF-DETR calibration score file contains 617 out-of-taxonomy predictions. On final_eval, the mask AP was 0.5751; at the frozen deduplicated operating point, 290 of 537 false positives were wrong-class and 227 were spurious. Deduplication alone does not resolve classification errors. The polygon-to-mask comparison is weakest for outerwear (mean IoU 0.772, with 64% multi-component instances), which is consistent with the risk of losing disconnected garment regions when masks are simplified to polygons. For face blurring, raising the threshold above 0.30 sharply increases image leakage on the assisted reference. These findings point to label handling, category calibration, and independent privacy annotation as separate issues rather than one general model failure.

The overlay cell uses Fashionpedia examples only. No personal-photo thumbnails are embedded in this report.
"""), code(FIGS)]
    cells += [section("7. Limitations and ethics", """
The segmentation comparisons use one training seed per run and differ in architecture, image size, and label representation; they are practical system comparisons, not a controlled architecture ablation. RF-DETR has one final-evaluation result; the YOLO final evaluation and independent face annotation are still pending. The retrieval sample contains 10 contributors and 354 photographs, so contributor-level intervals do not establish population-wide performance. Duplicate proposals miss the 0.90 precision target. The current face reference is not independent; blind annotation is required before making a privacy-safety claim.

The project attribution register still calls for licence review of model checkpoints, DINOv2 weights, YuNet, and the source images. No raw contributor data is committed here. Confirm consent scope before any publication beyond these aggregate results. The RF-DETR checkpoint and operating point were frozen before its single final evaluation; no tuning was done on that split.
"""),
              section("8. Individual contributions", """
The repository ownership record assigns data preparation, RF-DETR-Seg, retrieval, and the privacy audit to Nakul; YOLO26-seg, attributes, calibration, UI, and outfit work to Malhar; and the versioned contracts to shared review. The report and operating-point tooling in this branch support the analysis of those workstreams. The authors should check this summary against their actual commits and describe any work that was shared or reassigned.
"""),
              section("9. References", """
1. Jia et al. “Fashionpedia: Ontology, Segmentation, and an Attribute Localization Dataset.” CVPR 2020. [arXiv:2004.12276](https://arxiv.org/abs/2004.12276).
2. Oquab et al. “DINOv2: Learning Robust Visual Features without Supervision.” [arXiv:2304.07193](https://arxiv.org/abs/2304.07193).
3. Roboflow, [RF-DETR repository and documentation](https://github.com/roboflow/rf-detr).
4. Ultralytics, [YOLO26 model documentation](https://docs.ultralytics.com/models/yolo26/).
5. OpenCV, [Zoo YuNet face-detection model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
6. COCO, [COCO API and pycocotools](https://github.com/cocodataset/cocoapi).
7. WearWise project, `docs/attribution/DATASETS.md`, `docs/protocols/face_annotation_guidelines.md`, and the committed experiment JSON files.
""")]
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": ".venv-nakul (3.12.0)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    }, "nbformat": 4, "nbformat_minor": 4}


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