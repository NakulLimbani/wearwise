"""Full-data YOLO26n-seg training on Kaggle (exploratory, post-freeze).

Mirrors the frozen multi-part run (yolo26n-seg.pt, 640 px, AdamW, lr0 0.001, batch 16, seed 0, patience 20).
Only the training data and the epoch count differ. Stages, in order (Kaggle notebook cells):

  !pip install -q ultralytics==8.4.215
  !python fulldata_yolo_train.py setup --src /kaggle/input/<v2-yolo-export>/full \
        --multipart-labels /kaggle/input/<v2-multipart>/multipart_labels/labels/train \
        --holdout-json calibration.coco.json final_eval.coco.json dev.coco.json
  !python fulldata_yolo_train.py smoke
  !python fulldata_yolo_train.py train --epochs 20
  !python fulldata_yolo_train.py train --epochs 20 --resume     # after a session stop

Why per-file symlinks: Ultralytics resolve()s the folder in data.yaml, so a symlinked IMAGE FOLDER would make it
look for labels next to the read-only input (the OLD labels) without any error. Real folders holding symlinked
files keep the label lookup inside /kaggle/working. The smoke stage checks this. Use --copy-images if it fails.
"""
import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

DST = Path("/kaggle/working/data/full")
PROJECT = "/kaggle/working/runs/malhar"
IMG = {".jpg", ".jpeg", ".png"}


def stems(folder, suffixes):
    return {p.stem for p in Path(folder).iterdir() if p.suffix.lower() in suffixes}


def check(holdout_json=()):
    tr_img, va_img = stems(DST / "images/train", IMG), stems(DST / "images/val", IMG)
    tr_lab, va_lab = stems(DST / "labels/train", {".txt"}), stems(DST / "labels/val", {".txt"})
    print(f"train {len(tr_img)} images / {len(tr_lab)} labels; val {len(va_img)} / {len(va_lab)}")
    problems = []
    if tr_img & va_img:
        problems.append(f"{len(tr_img & va_img)} images are in both train and val")
    if tr_img != tr_lab:
        problems.append(f"train images vs labels differ: {len(tr_img - tr_lab)} unlabeled, {len(tr_lab - tr_img)} orphan labels")
    if va_img != va_lab:
        problems.append("val images and labels differ")
    if holdout_json:
        hold = set()
        for f in holdout_json:  # canonical COCO json of calibration, final_eval (and dev)
            hold |= {Path(im["file_name"]).stem for im in json.loads(Path(f).read_text(encoding="utf-8"))["images"]}
        leaked = tr_img & hold
        print(f"holdout images {len(hold)}; in train: {len(leaked)}")
        if leaked:
            problems.append(f"{len(leaked)} train images are dev/calibration/final_eval images")
    else:
        print("WARNING: no --holdout-json, so leakage into dev/calibration/final_eval was NOT checked")
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    print("check passed (file-name level only; run scripts/verify_full_train.py for near-duplicates)")


def setup(a):
    src = Path(a.src)
    shutil.rmtree(DST, ignore_errors=True)
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True)
        for p in (src / "images" / split).iterdir():
            (shutil.copy if a.copy_images else os.symlink)(p, DST / "images" / split / p.name)
    shutil.copytree(src / "labels", DST / "labels")
    yml = re.sub(r"^path:.*$", f"path: {DST}", (src / "data.yaml").read_text(), flags=re.M)
    assert f"path: {DST}" in yml, "data.yaml has no 'path:' line to rewrite"
    (DST / "data.yaml").write_text(yml)
    if a.multipart_labels:  # overlay the joined multi-part TRAIN labels (dev labels stay unchanged)
        new, old = Path(a.multipart_labels), DST / "labels/train"
        names = {p.name for p in old.glob("*.txt")}
        assert {p.name for p in new.glob("*.txt")} == names, "multi-part label files differ from the export"
        changed = 0
        for n in names:
            o, m = (old / n).read_text().splitlines(), (new / n).read_text().splitlines()
            assert len(o) == len(m), n
            changed += sum(x != y for x, y in zip(o, m))
            shutil.copy(new / n, old / n)
        print("train label lines changed:", changed, "(compare with the multipart_labels.py report)")
    check(a.holdout_json)


def train(epochs, fraction, name, resume=False):
    import torch
    from ultralytics import YOLO

    torch.zeros(1, device="cuda:0")
    if resume:
        YOLO(f"{PROJECT}/{name}/weights/last.pt").train(resume=True)
        return
    YOLO("yolo26n-seg.pt").train(
        data=str(DST / "data.yaml"), epochs=epochs, patience=20, imgsz=640, batch=16, seed=0, device=0, workers=2,
        optimizer="AdamW", lr0=0.001, save_period=10, fraction=fraction, project=PROJECT, name=name)


def report_time(name):
    with open(f"{PROJECT}/{name}/results.csv", newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    print(f"{len(rows)} epoch(s), {float(rows[-1]['time']):.0f} s total (includes validation on the 399 dev images)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["setup", "check", "smoke", "train"])
    ap.add_argument("--src")
    ap.add_argument("--multipart-labels")
    ap.add_argument("--holdout-json", nargs="*", default=[])
    ap.add_argument("--copy-images", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.stage == "setup":
        setup(a)
    elif a.stage == "check":
        check(a.holdout_json)
    elif a.stage == "smoke":
        train(1, 0.02, "fulldata_smoke")
        report_time("fulldata_smoke")
        cache = DST / "labels/train.cache"
        print("label cache in /kaggle/working (labels read from the right place):", cache.exists())
    else:
        train(a.epochs, 1.0, f"yolo26n_seg_640_fulldata_multipart_e{a.epochs}_s0", a.resume)


if __name__ == "__main__":
    main()
