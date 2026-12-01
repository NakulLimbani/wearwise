"""Figures for the M3 section from attribute_metrics_v1.json: reliability, precision-coverage, AP vs prevalence."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETS = [("GT crops (oracle class)", "calibration_gt/oracle_class", "tab:blue"),
        ("YOLO multi-part crops (predicted class)", "calibration_yolo/predicted_class", "tab:orange"),
        ("RF-DETR crops (predicted class)", "calibration_rfdetr/predicted_class", "tab:green")]


def reliability_figure(metrics, out):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for label, key, color in SETS:
        rel = metrics[key]["reliability"]
        ax.plot([b["mean_probability"] for b in rel["table"]], [b["fraction_positive"] for b in rel["table"]],
                "o-", color=color, ms=4, label=f"{label}, ECE {rel['ece']:.3f}")
    ax.set_xlabel("predicted probability (cross-fitted calibration)")
    ax.set_ylabel("fraction positive")
    ax.set_title("Reliability, applicable pairs only")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def precision_coverage_figure(metrics, out):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for label, key, color in SETS:
        rows = [r for r in metrics[key]["precision_coverage"] if r["precision"] is not None]
        ax.plot([r["tags_shown_share"] for r in rows], [r["precision"] for r in rows], "o-", color=color, ms=4, label=label)
        if key.startswith("calibration_rfdetr"):
            for r in rows:
                ax.annotate(f"{r['threshold']:g}", (r["tags_shown_share"], r["precision"]), fontsize=7,
                            textcoords="offset points", xytext=(4, -9))
    ax.set_xlabel("share of applicable pairs shown as a tag")
    ax.set_ylabel("precision of the tags shown")
    ax.set_title("Precision vs coverage (numbers = probability threshold)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def ap_vs_prevalence_figure(metrics, out):
    rows = metrics["calibration_gt/oracle_class"]["pooled"]
    rows = [r for r in rows if r["status"] == "reported"]
    rows.sort(key=lambda r: r["ap"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([r["attribute"] for r in rows], [r["ap"] for r in rows], color="tab:blue", label="AP (GT crops)")
    ax.plot([r["n_pos"] / (r["n_pos"] + r["n_neg"]) for r in rows], range(len(rows)), "kD", ms=4,
            label="prevalence (AP of a chance ranking)")
    ax.set_xlabel("average precision")
    ax.set_title("Attribute AP against prevalence (calibration, applicable pairs)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reliability_figure(metrics, args.out_dir / "reliability.png")
    precision_coverage_figure(metrics, args.out_dir / "precision_coverage.png")
    ap_vs_prevalence_figure(metrics, args.out_dir / "ap_vs_prevalence.png")
    print("wrote 3 figures to", args.out_dir)


if __name__ == "__main__":
    main()
