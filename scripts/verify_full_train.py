"""Independent audit of a 'full train' dataset version against the frozen v1 evaluation splits.
usage: python scripts/verify_full_train.py --v1 data_manifests/fashionpedia-v1/canonical --v2 <dir>
          [--train-images DIR --val-images DIR --sample 300 --hamming 6]
Checks: (1) dev/calibration/final_eval JSON byte-identical to v1; (2) v2 train disjoint from them by file name;
(3) every v1 train image is in v2 train; (4) category table identical; (5) annotations reference existing images, have
area > 0 and matching mask size; (6) a random sample of train images has no near-duplicate (64-bit dHash, Hamming <=
--hamming) among the dev/calibration/final_eval images. Exit code 1 on any problem."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

EVAL = ("dev", "calibration", "final_eval")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load(d, name: str) -> dict:
    return json.loads((Path(d) / f"{name}.coco.json").read_text(encoding="utf-8"))


def dhash(path: Path) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    v = 0
    for bit in (a[:, 1:] > a[:, :-1]).flatten():
        v = (v << 1) | int(bit)
    return v


def check(v1, v2, train_root=None, val_root=None, sample: int = 0, hamming: int = 6, seed: int = 0):
    v1, v2 = Path(v1), Path(v2)
    problems: list[str] = []
    info: dict = {}
    eval_data: dict = {}
    for n in EVAL:
        a, b = v1 / f"{n}.coco.json", v2 / f"{n}.coco.json"
        if not a.is_file() or not b.is_file():
            problems.append(f"missing {n}.coco.json in v1 or v2")
            continue
        if _sha(a) != _sha(b):
            problems.append(f"{n}.coco.json differs from v1: the evaluation splits must stay byte-identical")
        eval_data[n] = _load(v2, n)
    if not (v1 / "train.coco.json").is_file() or not (v2 / "train.coco.json").is_file():
        problems.append("missing train.coco.json in v1 or v2")
        return problems, info
    t1, t2 = _load(v1, "train"), _load(v2, "train")
    ev_names = {im["file_name"] for d in eval_data.values() for im in d["images"]}
    names2 = [im["file_name"] for im in t2["images"]]
    overlap = ev_names & set(names2)
    if overlap:
        problems.append(f"{len(overlap)} train images are also dev/calibration/final_eval images, e.g. {sorted(overlap)[:3]}")
    if len(set(names2)) != len(names2):
        problems.append("duplicate file names in v2 train")
    lost = {im["file_name"] for im in t1["images"]} - set(names2)
    if lost:
        problems.append(f"{len(lost)} v1 train images are missing from v2 train")
    if t1["categories"] != t2["categories"]:
        problems.append("category table differs from v1")
    by_id = {im["id"]: im for im in t2["images"]}
    bad: Counter = Counter()
    for a in t2["annotations"]:
        im = by_id.get(a["image_id"])
        if im is None:
            bad["orphan annotation"] += 1
            continue
        if not a.get("area", 0) > 0:
            bad["zero area"] += 1
        seg = a.get("segmentation")
        if isinstance(seg, dict) and [int(v) for v in seg.get("size", [])] != [im["height"], im["width"]]:
            bad["mask size mismatch"] += 1
    problems += [f"{v} annotations with {k}" for k, v in bad.items()]
    names = {c["id"]: c["name"] for c in t2["categories"]}
    info.update(train_images=len(t2["images"]), v1_train_images=len(t1["images"]),
                train_annotations=len(t2["annotations"]),
                train_instances_per_class=dict(Counter(names.get(a["category_id"], "?") for a in t2["annotations"])))
    if sample > 0 and train_root and val_root:
        idx_tr = {p.name: p for p in Path(train_root).rglob("*.jpg")}
        idx_va = {p.name: p for p in Path(val_root).rglob("*.jpg")}
        hashes = []
        for n, d in eval_data.items():
            for im in d["images"]:
                root = idx_va if "val" in str(im.get("source_split", "")) else idx_tr
                p = root.get(Path(im["file_name"]).name)
                if p is not None:
                    hashes.append((im["file_name"], dhash(p)))
        picks = random.Random(seed).sample(t2["images"], min(sample, len(t2["images"])))
        near = []
        for im in picks:
            p = idx_tr.get(Path(im["file_name"]).name)
            if p is None or not hashes:
                continue
            h = dhash(p)
            name, hv = min(hashes, key=lambda t: (h ^ t[1]).bit_count())
            if (h ^ hv).bit_count() <= hamming:
                near.append((im["file_name"], name, (h ^ hv).bit_count()))
        info["eval_images_hashed"], info["sampled_train_images"], info["near_duplicates_in_sample"] = (
            len(hashes), len(picks), len(near))
        if near:
            problems.append(f"{len(near)} sampled train images are near-duplicates of eval images: {near[:3]}")
    return problems, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--train-images", type=Path)
    ap.add_argument("--val-images", type=Path)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--hamming", type=int, default=6)
    a = ap.parse_args(argv)
    problems, info = check(a.v1, a.v2, a.train_images, a.val_images, a.sample, a.hamming)
    print(json.dumps(info, indent=1))
    if problems:
        print("\nFAILED:\n  " + "\n  ".join(problems))
        return 1
    print("\nOK: evaluation splits identical, train disjoint, v1 train kept, annotations consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())