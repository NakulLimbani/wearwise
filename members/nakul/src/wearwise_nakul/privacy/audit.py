"""Run YuNet over an annotated audit set (writes results + latency) and redact folders of images."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from wearwise_nakul.privacy.redact import DEFAULT_PAD, redact
from wearwise_nakul.privacy.yunet import YuNetDetector
from wearwise_nakul.retrieval.dataset import load_rgb


def run_face_audit(*, gt_json: Path, images_root: Path, model_path: Path, out_dir: Path,
                   min_score: float = 0.3, threads: int = 4) -> int:
    import cv2

    cv2.setNumThreads(threads)
    det = YuNetDetector(model_path, score_threshold=min_score)
    av = det.availability()
    if av.status.value != "available":
        print(f"UNAVAILABLE: {av.reason}")
        return 2
    records = json.loads(Path(gt_json).read_text(encoding="utf-8"))["images"]
    results, lat, mismatched = [], [], []
    det.detect(load_rgb(images_root, records[0]["file_name"]))  # warm-up, excluded from timing
    for rec in tqdm(records, desc="yunet"):
        img = load_rgb(images_root, rec["file_name"])
        if img.shape[:2] != (rec["height"], rec["width"]):
            mismatched.append(rec["file_name"])
            continue
        t0 = time.perf_counter()
        faces = det.detect(img)
        lat.append((time.perf_counter() - t0) * 1000.0)
        for f in faces:
            b = f.box.to_xywh()
            results.append({"image_id": rec["id"], "bbox": [b.x, b.y, b.w, b.h], "score": f.score})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "yunet_results.json").write_text(json.dumps(results), encoding="utf-8")
    arr = np.array(lat) if lat else np.array([0.0])
    stats = {"model": det.info().model_dump(mode="json"), "min_score": min_score, "images_timed": len(lat),
             "size_mismatch_skipped": mismatched, "p50_ms": float(np.percentile(arr, 50)),
             "p95_ms": float(np.percentile(arr, 95)), "mean_ms": float(arr.mean()), "threads": threads,
             "cv2": cv2.__version__, "cpu": platform.processor()}
    (out_dir / "yunet_latency.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"{len(results)} detections on {len(lat)} images; p50 {stats['p50_ms']:.1f} ms, p95 {stats['p95_ms']:.1f} ms")
    if mismatched:
        print(f"WARNING: {len(mismatched)} images skipped: size differs from the annotation (EXIF orientation?)")
    return 0


def run_redact(*, images_dir: Path, out_dir: Path, model_path: Path, mode: str, pad: float,
               min_score: float, suffix: str = "_redacted") -> int:
    if not suffix and out_dir.resolve() == images_dir.resolve():
        print("REFUSED: --keep-names with the same output folder would overwrite the originals")
        return 2

    det = YuNetDetector(model_path, score_threshold=min_score)
    av = det.availability()
    if av.status.value != "available":
        print(f"UNAVAILABLE: {av.reason}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    total = 0
    for p in files:
        img = load_rgb(images_dir, p.name)
        boxes = [(f.box.x1, f.box.y1, f.box.x2, f.box.y2) for f in det.detect(img)]
        red, applied = redact(img, boxes, pad_frac=pad, mode=mode)
        Image.fromarray(red).save(out_dir / f"{p.stem}{suffix}.jpg", quality=92)
        total += len(applied)
        print(f"{p.name}: {len(applied)} faces redacted")
    print(f"{total} faces redacted in {len(files)} images -> {out_dir} (blurring does not guarantee anonymity)")
    return 0


__all__ = ["run_face_audit", "run_redact", "DEFAULT_PAD"]