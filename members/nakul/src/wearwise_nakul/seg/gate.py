"""Phase 2 feasibility gate: env -> short fine-tune -> checkpoint reload -> mask AP -> class alignment -> CPU latency."""

from __future__ import annotations

import gc
import inspect
import json
import platform
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from wearwise_nakul.data.manifest import load_manifest
from wearwise_nakul.data.paths import ImageResolver
from wearwise_nakul.seg.coco_eval import evaluate_coco
from wearwise_nakul.seg.rfdetr_adapter import RFDETRSegPredictor


def env_report() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                            "processor": platform.processor(), "numpy": np.__version__}
    try:
        import importlib.metadata as md
        info["rfdetr"] = md.version("rfdetr")
    except Exception as exc:
        info["rfdetr"] = f"not installed ({exc})"
    try:
        import torch
        info.update(torch=torch.__version__, torch_cuda_build=torch.version.cuda,
                    cuda_available=torch.cuda.is_available(), cpu_threads=torch.get_num_threads())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu_name=p.name, gpu_total_mem_mib=p.total_memory // 2**20)
    except Exception as exc:
        info["torch"] = f"unavailable ({exc})"
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            timeout=10).stdout.strip() or None
    except Exception:
        info["git_commit"] = None
    return info


def make_loader(resolver: ImageResolver | None, extra_dirs: list[Path]):
    def load(rec: dict) -> np.ndarray:
        fn, path = rec["file_name"], None
        if resolver is not None:
            path = resolver.resolve(rec.get("source_split", "train2020"), fn)
        if path is None:
            for d in extra_dirs:
                cand = d / Path(fn).name
                if cand.is_file():
                    path = cand
                    break
        if path is None:
            raise FileNotFoundError(f"image not found: {fn}")
        with Image.open(path) as im:  # raw pixels, matching annotation geometry (no EXIF transpose)
            return np.asarray(im.convert("RGB"))

    return load


def _filter_train_kwargs(model, wanted: dict) -> tuple[dict, list[str]]:
    named: set[str] = set()
    try:
        sig = inspect.signature(model.train)
        named = {p.name for p in sig.parameters.values()
                 if p.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)}
    except (TypeError, ValueError):
        pass
    try:
        from rfdetr.config import TrainConfig
        named |= set(TrainConfig.model_fields)
    except Exception:
        return wanted, []
    kept = {k: v for k, v in wanted.items() if k in named}
    return kept, sorted(set(wanted) - set(kept))


def run_gate(*, cfg, paths, subset: str, size: str, epochs: int, batch_size: int, grad_accum: int, lr: float,
             seed: int, cpu_bench_images: int, allow_cpu: bool, skip_train: bool, checkpoint: Path | None, extra_args: dict[str, Any] | None = None) -> int:
    manifest = load_manifest(paths.manifest_dir)
    v = cfg.dataset_version
    exports = paths.artifact_root / "exports"
    dataset_dir, canon = exports / "rfdetr" / v / subset, exports / "canonical" / v
    for p in (dataset_dir / "train" / "_annotations.coco.json", canon / "train.coco.json", canon / "dev.coco.json"):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p}; run the export commands first")
    class_map = json.loads((dataset_dir / "class_map.json").read_text())
    base, n_classes = class_map["coco_category_id_base"], len(class_map["classes"])
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{v}_{subset}"
    run_dir = paths.artifact_root / "runs" / "nakul" / f"rfdetr_seg_{size}" / run_id
    run_dir.mkdir(parents=True)
    report: dict[str, Any] = {
        "run_id": run_id, "env": env_report(), "dataset_version": v, "subset": subset,
        "manifest_content_sha256": manifest["content_sha256"], "provisional_manifest": manifest.get("provisional"),
        "coco_category_id_base": base, "stages": {},
        "config": dict(size=size, epochs=epochs, batch_size=batch_size, grad_accum=grad_accum, lr=lr, seed=seed),
    }

    def save() -> None:
        (run_dir / "gate_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    save()
    if base != 0:
        print("WARNING: export uses 1-based category ids; RF-DETR label handling is unverified. Prefer base 0.")
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        print("ERROR: torch is not installed in this environment")
        return 2
    if not has_cuda and not allow_cpu and not skip_train:
        print("ERROR: no CUDA GPU detected. Training on CPU is very slow; pass --allow-cpu to force it, "
              "or run this gate on Kaggle/Colab.")
        return 2

    ckpt = checkpoint
    if not skip_train:
        try:
            import rfdetr
            model = getattr(rfdetr, RFDETRSegPredictor.CLASS_BY_SIZE[size])(num_classes=n_classes)
            wanted = dict(dataset_dir=str(dataset_dir), epochs=epochs, batch_size=batch_size,
                          grad_accum_steps=grad_accum, lr=lr, output_dir=str(run_dir / "rfdetr_output"),
                          run_test=False, seed=seed, skip_best_epochs=min(2, max(epochs - 1, 0)))
            wanted.update(extra_args or {})
            kwargs, dropped = _filter_train_kwargs(model, wanted)
            if has_cuda:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model.train(**kwargs)
            secs = time.perf_counter() - t0
            report["stages"]["train"] = {
                "seconds": secs, "seconds_per_epoch": secs / max(epochs, 1),
                "peak_gpu_mem_mib": (torch.cuda.max_memory_allocated() / 2**20) if has_cuda else None,
                "kwargs_used": {k: str(x) for k, x in kwargs.items()}, "kwargs_dropped": dropped,
                "output_files": sorted(p.name for p in (run_dir / "rfdetr_output").glob("*")),
            }
            del model
            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()
        except Exception:
            report["stages"]["train"] = {"error": traceback.format_exc()}
            save()
            print(f"TRAIN FAILED; see {run_dir / 'gate_report.json'}")
            return 1
        out = run_dir / "rfdetr_output"
        for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
            if (out / name).is_file():
                ckpt = out / name
                break
    save()
    if ckpt is None or not Path(ckpt).is_file():
        print("ERROR: no checkpoint found after training")
        return 1
    report["checkpoint"] = str(ckpt)

    resolver = ImageResolver(paths.train_images, paths.val_images)
    loader = make_loader(resolver, [dataset_dir / "train", dataset_dir / "valid"])
    sets = [("train_subset", canon / "train.coco.json",
             manifest["subsets"]["overfit"] if subset == "overfit" else manifest["subsets"]["smoke_train"])]
    if subset == "smoke":
        sets.append(("dev_subset", canon / "dev.coco.json", manifest["subsets"]["smoke_dev"]))
    first_ids: list[int] = []
    try:
        pred = RFDETRSegPredictor(ckpt, size=size, num_classes=n_classes, threshold=0.001, n_classes=n_classes)
        for name, gt, ids in sets:
            res = evaluate_coco(gt, ids, loader, pred.predict, category_id_base=base)
            report["stages"][f"eval_{name}"] = res
            first_ids = first_ids or list(ids)
        # reload determinism check
        coco_imgs = json.loads((canon / "train.coco.json").read_text())["images"]
        rec = next(r for r in coco_imgs if r["id"] == first_ids[0])
        img = loader(rec)
        report["stages"]["reload_check"] = {"same_detection_count_twice": len(pred.predict(img)) == len(pred.predict(img))}
        recs = {r["id"]: r for r in coco_imgs}
        del pred
        gc.collect()
        cpu = RFDETRSegPredictor(ckpt, size=size, num_classes=n_classes, device="cpu", threshold=0.3, n_classes=n_classes)
        sample = [loader(recs[i]) for i in first_ids[:cpu_bench_images]]
        for im in sample[:2]:
            cpu.predict(im)
        lat = []
        for im in sample:
            t0 = time.perf_counter()
            cpu.predict(im)
            lat.append((time.perf_counter() - t0) * 1000)
        report["stages"]["cpu_latency_ms"] = {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                              "n": len(lat), "threads": torch.get_num_threads(), "warmup": 2}
    except Exception:
        report["stages"]["eval_or_latency_error"] = traceback.format_exc()
        save()
        print(f"EVAL/LATENCY FAILED; see {run_dir / 'gate_report.json'}")
        return 1
    save()
    ev = report["stages"].get("eval_train_subset", {})
    print(f"run dir: {run_dir}")
    print("train:", {k: report['stages'].get('train', {}).get(k) for k in ('seconds_per_epoch', 'peak_gpu_mem_mib')})
    print("segm AP/AP50 (train subset):", ev.get("segm", {}).get("AP"), ev.get("segm", {}).get("AP50"))
    print("class offset:", ev.get("inferred_class_offset"))
    print("missed rate:", ev.get("missed_garment_rate"), "| cpu:", report["stages"].get("cpu_latency_ms"))
    return 0