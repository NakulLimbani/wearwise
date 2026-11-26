"""Report sections as separate files with explicit owners (no shared-file edit conflicts).

  python scripts/report_sections.py init                       # create missing stubs (never overwrites)
  python scripts/report_sections.py status                     # words per section, owner, page budget, TODO flags
  python scripts/report_sections.py build --out docs/reports/team_report.md [--allow-todo]
A notebook includes a section with:
  from IPython.display import Markdown, display
  display(Markdown(Path("docs/reports/sections/05_seg_rfdetr.md").read_text(encoding="utf-8")))
Stubs hold prompts only; the prose must be written by the section's owner."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SECTIONS = [
    ("01_overview", "Overview and goals", "Nakul", 1.0, "what WearWise does, the 8 classes, the privacy-first pipeline, who built what"),
    ("02_attribution_nakul", "Attribution and licences (data, RF-DETR, DINOv2, YuNet, tools)", "Nakul", 0.75, "every dataset/model/library with licence; AI-assistance statement"),
    ("02_attribution_malhar", "Attribution and licences (YOLO26, MobileNetV3, MediaPipe, tools)", "Malhar", 0.75, "include AGPL-3.0 note for YOLO weights; AI-assistance statement"),
    ("03_data", "Data and splits", "Nakul", 1.5, "Fashionpedia, manifest hash, leakage checks, personal photos (aggregate only), consent"),
    ("04_system_contracts", "System design and contracts", "Nakul", 1.0, "pipeline order, privacy gate, contracts, what is built vs designed"),
    ("05_seg_rfdetr", "Segmentation with RF-DETR-Seg", "Nakul", 1.5, "training, selection on dev, calibration, final_eval, operating point, per-class counts"),
    ("06_seg_yolo_ablations", "Segmentation with YOLO26 and ablations", "Malhar", 1.5, "variants, seeds, label geometry, latency, final_eval"),
    ("07_seg_comparison", "Segmentation: head-to-head comparison", "Nakul", 1.0, "same GT and scorer; name every confound; no causal claims beyond the ablations"),
    ("08_attributes", "Attributes, colour and calibration", "Malhar", 2.0, "policy for positive-only labels, metrics with supports, reliability, precision-coverage"),
    ("09_retrieval_duplicates", "Same-garment retrieval and duplicate suggestions", "Nakul", 2.0, "masked vs raw, controlled study, what the controls rule out, thresholds"),
    ("10_privacy_yunet", "Face redaction: YuNet", "Nakul", 1.25, "reference provenance, leak rate vs false blur, threshold rule"),
    ("11_privacy_mediapipe", "Face redaction: MediaPipe", "Malhar", 0.75, "same scorer, independent reference"),
    ("12_outfits_ui", "Outfit rules and review interface", "Malhar", 1.0, "rules, validation, what was and was not user-tested"),
    ("13_runtime", "Runtime and deployment", "Nakul", 0.75, "hardware, threads, image set next to every latency"),
    ("14_failure_nakul", "Failure analysis (segmentation, retrieval, privacy)", "Nakul", 1.0, "show failures with hypotheses; say which were tested"),
    ("15_failure_malhar", "Failure analysis (YOLO, attributes)", "Malhar", 1.0, "same rule"),
    ("16_limitations_nakul", "Limitations and ethics (Nakul)", "Nakul", 0.75, "contributors, capture protocol, seeds, consent, blur not anonymity"),
    ("17_limitations_malhar", "Limitations and ethics (Malhar)", "Malhar", 0.5, "label noise, small supports, licences"),
    ("18_contributions_nakul", "Individual contributions (Nakul)", "Nakul", 0.5, "exactly what you did; commits/PRs"),
    ("18_contributions_malhar", "Individual contributions (Malhar)", "Malhar", 0.5, "exactly what you did; commits/PRs"),
    ("19_references", "References", "Nakul", 0.5, "all papers, datasets, models, libraries; Malhar sends his entries"),
]
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def stub(sid, title, owner, pages, hint) -> str:
    return (f"<!-- owner: {owner} | budget: {pages} pages | hint: {hint} -->\n## {title}\n\n"
            "TODO: write this section in your own words. Take numbers from docs/reports/numbers.md.\n")


def words(text: str) -> int:
    return len(re.findall(r"\w+", COMMENT.sub("", text)))


def init(directory: Path) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    created = []
    for sec in SECTIONS:
        p = directory / f"{sec[0]}.md"
        if not p.exists():
            p.write_text(stub(*sec), encoding="utf-8")
            created.append(p.name)
    return created


def status(directory: Path) -> list[dict]:
    rows = []
    for sid, title, owner, pages, _ in SECTIONS:
        p = directory / f"{sid}.md"
        text = p.read_text(encoding="utf-8") if p.is_file() else None
        body = COMMENT.sub("", text) if text is not None else ""
        rows.append({"id": sid, "title": title, "owner": owner, "budget_pages": pages, "exists": text is not None,
                     "words": words(text) if text is not None else 0, "todo": "TODO" in body})
    return rows


def build(directory: Path, allow_todo: bool = False, owner: str | None = None) -> tuple[str, list[str]]:
    st = [r for r in status(directory) if owner in (None, r["owner"])]
    problems = [f"{r['id']}: missing" for r in st if not r["exists"]]
    if not allow_todo:
        problems += [f"{r['id']}: still has TODO" for r in st if r["todo"]]
    parts = []
    for r in st:
        if r["exists"]:
            parts.append(COMMENT.sub("", (directory / f"{r['id']}.md").read_text(encoding="utf-8")).strip())
    return "\n\n".join(parts) + "\n", problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["init", "status", "build"])
    ap.add_argument("--dir", type=Path, default=Path("docs/reports/sections"))
    ap.add_argument("--out", type=Path, default=Path("docs/reports/team_report.md"))
    ap.add_argument("--allow-todo", action="store_true")
    ap.add_argument("--owner", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "init":
        print("created:", init(a.dir) or "nothing (all stubs exist)")
        return 0
    if a.cmd == "status":
        total_w = total_b = 0
        print(f"{'section':<26}{'owner':<8}{'budget':>7}{'words':>7}  state")
        for r in status(a.dir):
            state = "missing" if not r["exists"] else ("TODO" if r["todo"] else "written")
            print(f"{r['id']:<26}{r['owner']:<8}{r['budget_pages']:>7}{r['words']:>7}  {state}")
            total_w += r["words"]
            total_b += r["budget_pages"]
        print(f"total {total_w} words (about {total_w / 450:.1f} text pages) against a budget of {total_b} pages")
        return 0
    text, problems = build(a.dir, a.allow_todo, owner=a.owner)
    if problems:
        print("NOT BUILT:\n  " + "\n  ".join(problems))
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())