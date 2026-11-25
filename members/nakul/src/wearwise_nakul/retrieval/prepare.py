"""Bridge from raw contributor photos to an instances CSV with PREDICTED garment masks (needs human review).

File name: C##_G##_<worn|flat|hanger>_s#_###.<jpg|jpeg|png>   e.g. C01_G03_worn_s1_001.jpg
Garment sheet CSV (one row per garment): garment_id,category   e.g. C01-G03,trousers
(category = one of the 8 taxonomy keys: tops, knitwear, outerwear, trousers, shorts, skirts, dresses, jumpsuits)

Statuses: ok = exactly one candidate of the stated category; ambiguous = several; class_mismatch = only other
classes detected (mask is the best guess); no_detection = nothing above the threshold.
Only status=ok rows go to instances.csv; fix the others by hand in instances_draft.csv (or supply your own
mask PNG) and copy the corrected rows over.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image
from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.retrieval.dataset import load_rgb
from wearwise_nakul.seg.types import RawPrediction
from wearwise_nakul.seg.visualize import draw_overlay

NAME_RE = re.compile(r"^(C\d+)_(G\d+)_(worn|flat|hanger)_s(\d+)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
COLUMNS = ["instance_id", "photo_path", "contributor_id", "garment_id", "photo_type", "mask_path", "group",
           "status", "score", "predicted_class", "n_candidates"]


def parse_photo_name(name: str) -> dict | None:
    m = NAME_RE.match(name)
    if not m:
        return None
    c, g, t, s, n, _ = m.groups()
    c, g = c.upper(), g.upper()
    return {"contributor_id": c, "garment_id": f"{c}-{g}", "photo_type": t.lower(), "session": s, "index": n}


def load_garment_sheet(path: Path) -> dict[str, str]:
    keys = set(load_garment_taxonomy().keys())
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for line in csv.DictReader(f):
            gid, cat = line["garment_id"].strip().upper(), line["category"].strip().lower()
            if cat not in keys:
                raise ValueError(f"{gid}: category {cat!r} not in {sorted(keys)}")
            out[gid] = cat
    return out


def choose_prediction(preds: list[RawPrediction], category_index: int, threshold: float):
    cands = sorted((p for p in preds if p.score >= threshold), key=lambda p: -p.score)
    same = [p for p in cands if p.class_index == category_index]
    if len(same) == 1:
        return same[0], "ok", 1
    if len(same) > 1:
        return same[0], "ambiguous", len(same)
    if cands:
        return cands[0], "class_mismatch", 0
    return None, "no_detection", 0


def prepare_photos(
    root: Path,
    garments: dict[str, str],
    predict: Callable[[np.ndarray], list[RawPrediction]],
    *,
    out_dir: Path | None = None,
    threshold: float = 0.3,
) -> dict:
    root_r = Path(root).resolve()
    out = (Path(out_dir) if out_dir else root_r / "_prepared").resolve()
    try:
        out.relative_to(root_r)
    except ValueError as exc:
        raise ValueError("out_dir must be inside root so mask paths stay relative to root") from exc
    keys = load_garment_taxonomy().keys()
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    skipped: list[dict] = []
    photos = sorted(p for p in root_r.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                    and p.parent.name not in {"masks", "overlays"} and out not in p.resolve().parents)
    for p in photos:
        rel = p.relative_to(root_r).as_posix()
        info = parse_photo_name(p.name)
        if info is None:
            skipped.append({"photo": rel, "reason": "file name does not match C##_G##_<worn|flat|hanger>_s#_###.ext"})
            continue
        cat = garments.get(info["garment_id"])
        if cat is None:
            skipped.append({"photo": rel, "reason": f"{info['garment_id']} is missing from the garment sheet"})
            continue
        image = load_rgb(root_r, rel)
        pred, status, n = choose_prediction(predict(image), keys.index(cat), threshold)
        stem = rel.rsplit(".", 1)[0].replace("/", "__")
        mask_rel = ""
        if pred is not None:
            mask = np.asarray(pred.mask).astype(bool)
            mask_file = out / "masks" / f"{stem}.png"
            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_file)
            mask_rel = mask_file.relative_to(root_r).as_posix()
            ov = draw_overlay(image, [{"mask": mask, "box": pred.box_xyxy, "class_index": pred.class_index,
                                       "label": f"{keys[pred.class_index]} [{status}]", "score": pred.score}])
            Image.fromarray(ov).save(out / "overlays" / f"{stem}.jpg", quality=90)
        rows.append({
            "instance_id": stem, "photo_path": rel, "contributor_id": info["contributor_id"],
            "garment_id": info["garment_id"], "photo_type": info["photo_type"], "mask_path": mask_rel,
            "group": "", "status": status, "score": round(pred.score, 4) if pred else "",
            "predicted_class": keys[pred.class_index] if pred else "", "n_candidates": n,
        })

    def write(path: Path, subset: list[dict]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(subset)

    write(out / "instances_draft.csv", rows)
    write(out / "instances.csv", [r for r in rows if r["status"] == "ok"])
    return {
        "photos_found": len(photos), "rows": len(rows), "by_status": dict(Counter(r["status"] for r in rows)),
        "skipped": skipped, "draft_csv": str(out / "instances_draft.csv"),
        "clean_csv": str(out / "instances.csv"), "overlays_dir": str(out / "overlays"),
    }