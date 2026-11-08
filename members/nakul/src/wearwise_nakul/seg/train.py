"""Real RF-DETR-Seg training run: run record, resume support, post-train dev evaluation."""

from __future__ import annotations

import gc
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wearwise_nakul.data.hashing import sha256_file
from wearwise_nakul.data.manifest import load_manifest
from wearwise_nakul.data.paths import ImageResolver
from wearwise_nakul.seg.coco_eval import evaluate_coco
from wearwise_nakul.seg.gate import _filter_train_kwargs, env_report, make_loader
from wearwise_nakul.seg.rfdetr_adapter import RFDETRSegPredictor

BEST_NAMES = ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth")


def pick_checkpoint(out_dir: Path) -> Path | None:
    for name in BEST_NAMES:
        if (out_dir / name).is_file():
            return out_dir / name
    return None


def run_train(*, cfg, paths, subset: str, size: str, epochs: int, batch_size: int, grad_accum: int,
              lr: float, seed: int, run_dir: Path | None, resume: bool, allow_cpu: bool,
              skip_best_epochs: int, extra_args: dict[str, Any] | None = None) -> int:
    manifest = load_manifest(paths.manifest_dir)
    v = cfg.dataset_version
    exports = paths.artifact_root / "exports"
    dataset_dir, canon = exports / "rfdetr" / v / subset, exports / "canonical" / v
    for p in (dataset_dir / "train" / "_annotations.coco.json", dataset_dir / "class_map.json"):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p}; export it first: data export --format rfdetr --subset {subset}")
    class_map = json.loads((dataset_dir / "class_map.json").read_text())
    base, n_classes = class_map["coco_category_id_base"], len(class_map["classes"])
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        print("ERROR: torch is not installed")
        return 2
    if not has_cuda and not allow_cpu:
        print("ERROR: no CUDA GPU; run on Colab/Kaggle (or pass --allow-cpu to force a very slow run)")
        return 2
    if run_dir is None:
        if resume:
            raise ValueError("--resume requires --run-dir")
        ts = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        run_dir = paths.artifact_root / "runs" / "nakul" / f"rfdetr_seg_{size}" / f"{ts}_{v}_{subset}_train"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = run_dir / "rfdetr_output"
    record_path = run_dir / "run_record.json"
    record: dict[str, Any] = json.loads(record_path.read_text()) if record_path.exists() else {"attempts": []}
    record.update(dataset_version=v, subset=subset, manifest_content_sha256=manifest["content_sha256"],
                  provisional_manifest=manifest.get("provisional"), coco_category_id_base=base,
                  taxonomy_version=manifest["taxonomy_version"], size=size)
    attempt: dict[str, Any] = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "env": env_report(),
        "config": dict(epochs=epochs, batch_size=batch_size, grad_accum=grad_accum, lr=lr, seed=seed,
                       skip_best_epochs=skip_best_epochs, resume=resume), "status": "running"}
    record["attempts"].append(attempt)

    def save() -> None:
        record_path.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")

    save()
    try:
        import rfdetr
        model = getattr(rfdetr, RFDETRSegPredictor.CLASS_BY_SIZE[size])(num_classes=n_classes)
        wanted: dict[str, Any] = dict(
            dataset_dir=str(dataset_dir), epochs=epochs, batch_size=batch_size, grad_accum_steps=grad_accum,
            lr=lr, output_dir=str(out_dir), run_test=False, seed=seed, skip_best_epochs=skip_best_epochs)
        wanted.update(extra_args or {})
        if resume:
            last = out_dir / "last.ckpt"
            if not last.is_file():
                raise FileNotFoundError(f"cannot resume: {last} not found")
            wanted["resume"] = str(last)
        kwargs, dropped = _filter_train_kwargs(model, wanted)
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.train(**kwargs)
        attempt.update(status="trained", seconds=time.perf_counter() - t0,
                       peak_gpu_mem_mib=(torch.cuda.max_memory_allocated() / 2**20) if has_cuda else None,
                       kwargs_used={k: str(x) for k, x in kwargs.items()}, kwargs_dropped=dropped)
        del model
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
    except Exception:
        attempt.update(status="failed", error=traceback.format_exc())
        save()
        print(f"TRAIN FAILED; see {record_path}")
        return 1
    ckpt = pick_checkpoint(out_dir)
    if ckpt is None:
        attempt["status"] = "no_checkpoint"
        save()
        print("ERROR: training finished but no best checkpoint was written")
        return 1
    attempt.update(checkpoint=str(ckpt), checkpoint_sha256=sha256_file(ckpt))
    save()

    # post-train evaluation on the development partition (never on final_eval)
    try:
        if subset == "overfit":
            gt, ids = canon / "train.coco.json", manifest["subsets"]["overfit"]
        elif subset == "smoke":
            gt, ids = canon / "dev.coco.json", manifest["subsets"]["smoke_dev"]
        else:
            gt, ids = canon / "dev.coco.json", manifest["partitions"]["dev"]
        loader = make_loader(ImageResolver(paths.train_images, paths.val_images),
                             [dataset_dir / "train", dataset_dir / "valid"])
        pred = RFDETRSegPredictor(ckpt, size=size, num_classes=n_classes, threshold=0.001, n_classes=n_classes)
        res = evaluate_coco(gt, ids, loader, pred.predict, category_id_base=base)
        (run_dir / "eval_dev_after_train.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        attempt["eval_dev"] = {"segm_AP": res["segm"]["AP"], "segm_AP50": res["segm"]["AP50"],
                               "bbox_AP": res["bbox"]["AP"], "missed_garment_rate": res["missed_garment_rate"],
                               "n_gt_instances": res["n_gt_instances"], "images": res["images_evaluated"]}
        attempt["status"] = "done"
    except Exception:
        attempt.update(status="trained_eval_failed", eval_error=traceback.format_exc())
    attempt["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save()
    print(f"run dir: {run_dir}\nstatus: {attempt['status']}\neval_dev: {attempt.get('eval_dev')}")
    return 0 if attempt["status"] == "done" else 1