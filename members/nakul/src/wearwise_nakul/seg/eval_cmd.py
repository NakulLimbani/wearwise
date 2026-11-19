"""Evaluate any checkpoint on a canonical split. The official-val split is guarded and ledgered."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from wearwise_nakul.data.hashing import sha256_file
from wearwise_nakul.data.manifest import load_manifest
from wearwise_nakul.data.paths import ImageResolver
from wearwise_nakul.seg.coco_eval import evaluate_coco
from wearwise_nakul.seg.gate import make_loader
from wearwise_nakul.seg.rfdetr_adapter import RFDETRSegPredictor


def run_eval(*, cfg, paths, checkpoint: Path, split: str, size: str, eval_threshold: float,
             operating_threshold: float, confirm_final: bool, out_dir: Path | None, limit: int | None, subset: str | None = None) -> int:
    manifest = load_manifest(paths.manifest_dir)
    v = cfg.dataset_version
    canon = paths.artifact_root / "exports" / "canonical" / v
    gt = canon / f"{split}.coco.json"
    if not gt.is_file():
        raise FileNotFoundError(f"missing {gt}; run: data export --format canonical")
    class_map = json.loads((canon / "class_map.json").read_text())
    base, n_classes = class_map["coco_category_id_base"], len(class_map["classes"])
    ckpt_sha = sha256_file(checkpoint)
    ids: list[int] | None
    if split == "final_eval":
        if not confirm_final:
            print("REFUSED: final_eval is reserved for the final public evaluation. Re-run with --confirm-final "
                  "only when the model and thresholds are frozen; every use is recorded in the ledger.")
            return 2
        ledger = paths.artifact_root / "runs" / "nakul" / "final_eval_ledger.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "checkpoint": str(checkpoint), "checkpoint_sha256": ckpt_sha,
                                "manifest_content_sha256": manifest["content_sha256"],
                                "provisional_manifest": manifest.get("provisional")}) + "\n")
        ids = None
    else:
        # ids = list(manifest["partitions"][split])
        ids = list(manifest["subsets"][subset]) if subset else list(manifest["partitions"][split])
    gtdoc = json.loads(gt.read_text())
    if limit:
        pool = ids if ids is not None else sorted(r["id"] for r in gtdoc["images"])
        ids = pool[:limit]
    idset = set(ids) if ids is not None else None
    names = {c["id"]: c["name"] for c in gtdoc["categories"]}
    counts: Counter = Counter()
    for a in gtdoc["annotations"]:
        if (idset is None or a["image_id"] in idset) and not a.get("iscrowd", 0):
            counts[names[a["category_id"]]] += 1

    exports = paths.artifact_root / "exports" / "rfdetr" / v
    extra = [d for sub in ("full", "smoke", "overfit") for d in (exports / sub / "train", exports / sub / "valid")
             if d.is_dir()]
    loader = make_loader(ImageResolver(paths.train_images, paths.val_images), extra)
    pred = RFDETRSegPredictor(checkpoint, size=size, num_classes=n_classes, threshold=eval_threshold,
                              n_classes=n_classes)
    res = evaluate_coco(gt, ids, loader, pred.predict, category_id_base=base,
                        operating_threshold=operating_threshold, results_out=(out_dir or checkpoint.parent.parent) / f"results_{subset or split}.json",)
    res.update(split=split, checkpoint=str(checkpoint), checkpoint_sha256=ckpt_sha,
               manifest_content_sha256=manifest["content_sha256"], provisional_manifest=manifest.get("provisional"),
               gt_instances_per_class=dict(counts), eval_threshold=eval_threshold, subset=subset)
    out = (out_dir or checkpoint.parent.parent)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"eval_{split}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    target.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {target}")
    print(f"images {res['images_evaluated']}/{res['images_requested']} (size-mismatch skipped: "
          f"{res['size_mismatch_skipped']}), GT instances {res['n_gt_instances']}")
    print(f"segm AP {res['segm']['AP']:.4f}  AP50 {res['segm']['AP50']:.4f}  | bbox AP {res['bbox']['AP']:.4f}")
    print(f"missed garment rate @{operating_threshold}: {res['missed_garment_rate']}")
    for k, ap in res["segm_per_category_AP"].items():
        print(f"  {k:10s} AP={ap if ap is None else round(ap, 4)}  gt_instances={counts.get(k, 0)}")
    return 0