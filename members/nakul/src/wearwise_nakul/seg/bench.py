"""CPU latency benchmark: unoptimized vs optimize_for_inference, across thread counts."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from wearwise_nakul.seg.gate import env_report
from wearwise_nakul.seg.rfdetr_adapter import RFDETRSegPredictor


def run_bench(*, checkpoint: Path, images_dir: Path, size: str, n_images: int, threads: list[int],
              out_path: Path) -> int:
    import torch

    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:n_images]
    if not files:
        print(f"no images in {images_dir}")
        return 2
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in files]
    report = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "env": env_report(),
              "checkpoint": str(checkpoint), "n_images": len(imgs), "results": []}
    for optimized in (False, True):
        pred = RFDETRSegPredictor(checkpoint, size=size, num_classes=8, device="cpu", threshold=0.3, n_classes=8)
        status = pred.optimize() if optimized else {"ok": None}
        for t in threads:
            torch.set_num_threads(t)
            for im in imgs[:3]:  # warmup
                pred.predict(im)
            lat = []
            for im in imgs:
                t0 = time.perf_counter()
                pred.predict(im)
                lat.append((time.perf_counter() - t0) * 1000.0)
            row = {"optimized": optimized, "optimize_status": status, "threads": t, "n": len(lat),
                   "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                   "mean_ms": float(np.mean(lat))}
            report["results"].append(row)
            print(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0