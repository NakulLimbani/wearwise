"""PIPELINE SANITY CHECK ONLY. Builds two views of the same Fashionpedia dev garment (raw crop vs masked,
flipped, dimmed crop) and checks that retrieval finds the partner. This is NOT a scientific result:
the views are augmentations of one photo, not real cross-photo identities."""

from __future__ import annotations

import json
import time

import numpy as np
from PIL import Image

from wearwise_nakul.data.masks import decode_segmentation
from wearwise_nakul.data.paths import ImageResolver
from wearwise_nakul.retrieval.crops import make_crop
from wearwise_nakul.retrieval.dataset import Instance
from wearwise_nakul.retrieval.encoders import FrozenEncoder
from wearwise_nakul.retrieval.evaluate import evaluate_features


def run_selftest(*, cfg, paths, encoder_name: str, n: int, pool: str, device: str | None) -> int:
    canon = paths.artifact_root / "exports" / "canonical" / cfg.dataset_version / "dev.coco.json"
    if not canon.is_file():
        raise FileNotFoundError(f"missing {canon}; run: data export --format canonical")
    paths.require("train_images")
    data = json.loads(canon.read_text(encoding="utf-8"))
    images = {i["id"]: i for i in data["images"]}
    resolver = ImageResolver(paths.train_images, paths.val_images)
    anns = sorted((a for a in data["annotations"] if not a.get("iscrowd", 0) and a["area"] > 20000),
                  key=lambda a: a["id"])
    picked, seen = [], set()
    for a in anns:
        if a["image_id"] not in seen:
            seen.add(a["image_id"])
            picked.append(a)
        if len(picked) >= n:
            break
    crops_a, crops_b, ids = [], [], []
    for a in picked:
        rec = images[a["image_id"]]
        with Image.open(resolver.require(rec["source_split"], rec["file_name"])) as im:
            arr = np.asarray(im.convert("RGB"))
        mask = decode_segmentation(a["segmentation"], rec["height"], rec["width"]).astype(bool)
        crops_a.append(make_crop(arr, mask, "raw_crop"))
        b = make_crop(arr, mask, "masked_neutral_fill")
        crops_b.append(np.clip(np.fliplr(b).astype(np.float32) * 0.85, 0, 255).astype(np.uint8))
        ids.append(str(a["id"]))
    enc = FrozenEncoder(encoder_name, device=device, pool=pool)
    t0 = time.perf_counter()
    feats = enc.encode(crops_a + crops_b)
    secs = time.perf_counter() - t0
    rows = ([Instance(f"{i}-A", f"{i}-A", "selftest", i, "worn", f"{i}-A") for i in ids]
            + [Instance(f"{i}-B", f"{i}-B", "selftest", i, "flat", f"{i}-B") for i in ids])
    rep = evaluate_features(rows, feats)
    print(f"SMOKE TEST (pipeline sanity only): {len(ids)} garments, {len(rows)} crops, "
          f"{secs:.1f} s ({secs / len(rows) * 1000:.0f} ms/crop), feature dim {feats.shape[1]}")
    for dom in ("worn->static", "static->worn"):
        print(dom, rep["retrieval"][dom])
    return 0