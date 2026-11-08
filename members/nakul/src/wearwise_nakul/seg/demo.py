"""Run the contract segmenter over a folder; write overlays, cutouts and proposals.json (report figures)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from wearwise_nakul.data.masks import decode_segmentation
from wearwise_nakul.seg.segmenter import RFDETRGarmentSegmenter
from wearwise_nakul.seg.visualize import draw_overlay, make_cutout


def run_demo(*, checkpoint: Path, images_dir: Path, out_dir: Path, size: str, threshold: float,
             max_images: int, device: str | None) -> int:
    seg = RFDETRGarmentSegmenter(checkpoint, size=size, device=device)
    av = seg.availability()
    if av.status.value != "available":
        print(f"UNAVAILABLE: {av.reason}")
        return 2
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:max_images]
    if not files:
        print(f"no images in {images_dir}")
        return 2
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    (out_dir / "cutouts").mkdir(parents=True, exist_ok=True)
    keys = seg.tax.keys()
    all_results = []
    for p in files:
        with Image.open(p) as im:
            arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        image_id = re.sub(r"[^A-Za-z0-9._:\-]", "_", p.stem)
        res = seg.segment(arr, image_id=image_id, score_threshold=threshold)
        h, w = arr.shape[:2]
        insts = []
        for prop in res.proposals:
            mask = decode_segmentation({"size": [h, w], "counts": prop.mask.counts}, h, w).astype(bool)
            insts.append({"mask": mask, "box": (prop.box.x1, prop.box.y1, prop.box.x2, prop.box.y2),
                          "class_index": keys.index(prop.garment_class.value),
                          "label": prop.garment_class.value, "score": prop.score})
            Image.fromarray(make_cutout(arr, mask), "RGBA").save(out_dir / "cutouts" / f"{prop.proposal_id}.png")
        Image.fromarray(draw_overlay(arr, insts)).save(out_dir / "overlays" / f"{image_id}.jpg", quality=92)
        all_results.append(res.model_dump(mode="json"))
        print(f"{image_id}: {len(res.proposals)} proposals, {res.latency_ms:.0f} ms")
    (out_dir / "proposals.json").write_text(json.dumps(all_results, indent=1), encoding="utf-8")
    print(f"wrote {out_dir}")
    return 0