"""wearwise-nakul data {show-config,audit,prepare,prepare-full,verify-manifest,export,attribute-stats}"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.data.attribute_stats import compute_attribute_stats, write_attribute_stats
from wearwise_nakul.data.audit import (
    audit_annotations,
    compare_releases,
    summarize,
    write_report,
)
from wearwise_nakul.data.config import ConfigError, DataConfig, load_config
from wearwise_nakul.data.exports import export_canonical, export_rfdetr, export_yolo
from wearwise_nakul.data.manifest import ManifestError, load_manifest
from wearwise_nakul.data.paths import (
    ImageIndex,
    ImageResolver,
    find_repo_root,
    load_dotenv,
    resolve_paths,
)
from wearwise_nakul.data.prepare import config_from_manifest, load_data, prepare, prepare_full


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None)
    for k in ("train-json", "val-json", "train-images", "val-images", "artifact-root", "manifest-dir"):
        p.add_argument(f"--{k}", default=None)
    p.add_argument("--dataset-version", default=None)


def _setup(args) -> tuple[DataConfig, "object", Path]:
    root = find_repo_root()
    load_dotenv(root)
    cfg_path = args.config or (root / "members" / "nakul" / "configs" / "data" / "fashionpedia_v1.yaml")
    cfg = load_config(cfg_path)
    if getattr(args, "dataset_version", None):
        cfg = replace(cfg, dataset_version=args.dataset_version)
    if getattr(args, "available_only", False):
        cfg = replace(cfg, selection=replace(cfg.selection, available_only=True))
    cli = {k: getattr(args, k) for k in
           ("train_json", "val_json", "train_images", "val_images", "artifact_root", "manifest_dir")}
    paths = resolve_paths(cfg.paths, cli, repo_root=root, dataset_version=cfg.dataset_version)
    return cfg, paths, root


def cmd_show_config(args) -> int:
    cfg, paths, _ = _setup(args)
    print(json.dumps(cfg.to_manifest_dict(), indent=2))
    print("resolved paths:")
    for k in ("train_json", "val_json", "train_images", "val_images", "artifact_root", "manifest_dir"):
        print(f"  {k}: {getattr(paths, k)}")
    return 0


def cmd_audit(args) -> int:
    cfg, paths, _ = _setup(args)
    paths.require("train_json", "val_json")
    tax = load_garment_taxonomy(cfg.taxonomy_version)
    from wearwise_nakul.data.annotations import load_annotations

    train, val = load_annotations(paths.train_json), load_annotations(paths.val_json)
    out = paths.artifact_dir(cfg.dataset_version)
    reports = {}
    for label, ann, root in (("train", train, paths.train_images), ("val", val, paths.val_images)):
        idx = ImageIndex(root) if root else None
        rep = audit_annotations(ann, tax, image_index=idx, mask_sample=args.mask_sample,
                                image_size_sample=args.image_size_sample, seed=cfg.seed, allow_missing=cfg.selection.available_only)
        write_report(out / f"audit_{label}.json", rep)
        reports[label] = rep
        print(summarize(label, rep))
    cross = compare_releases(train, val)
    write_report(out / "audit_cross.json", cross)
    print(summarize("cross-release", cross))
    print(f"reports written to {out}")
    blocking = any(r["blocking_errors"] for r in (*reports.values(), cross))
    return 1 if blocking else 0


def cmd_prepare(args) -> int:
    cfg, paths, _ = _setup(args)
    path = prepare(cfg, paths)
    m = load_manifest(path)
    print(f"manifest: {path}")
    print(f"content_sha256: {m['content_sha256']}")
    for part, s in m["summary"].items():
        print(f"  {part}: {s['images']} images; instances/class {s['instances_per_class']}")
    print(f"near-duplicate groups (review manually): {len(m['near_duplicate_groups'])}")
    print(f"val near-duplicate check: {m['val_near_duplicate_check']}; "
          f"train images dropped for val similarity: {len(m['excluded_val_near_duplicates'])}")
    if m.get("provisional"):
        print("NOTE: PROVISIONAL manifest (available_only). Do not share as the final split; "
              "regenerate on the full dataset under the plain dataset_version.")
    print(f"image availability: {m['image_availability']}")
    return 0


def cmd_prepare_full(args) -> int:
    cfg, paths, root = _setup(args)
    if not args.dataset_version:
        raise ValueError("--dataset-version is required for data prepare-full")
    base_path = Path(args.base_manifest) if args.base_manifest else (
        root / "data_manifests" / args.base_version
    )
    base_manifest = load_manifest(base_path)
    if base_manifest["dataset_version"] != args.base_version:
        raise ValueError(
            f"base manifest version {base_manifest['dataset_version']!r} "
            f"does not match --base-version {args.base_version!r}"
        )
    manifest_path, report_path = prepare_full(base_manifest, cfg, paths)
    manifest = load_manifest(manifest_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(f"manifest: {manifest_path}")
    print(f"prepare report: {report_path}")
    print(f"content_sha256: {manifest['content_sha256']}")
    print(f"eligible candidates: {report['candidate_images']}")
    print(f"removed near duplicates: {report['removed_near_duplicates']}")
    print(f"v1 train images retained despite eval similarity: {report['v1_train_near_eval_retained']}")
    print(f"v2 train images: {report['v2_train_images']}")
    print(f"instances per class: {report['instances_per_class']}")
    return 0


def cmd_verify(args) -> int:
    _, paths, _ = _setup(args)
    target = Path(args.manifest) if args.manifest else paths.manifest_dir
    try:
        m = load_manifest(target)
    except (ManifestError, FileNotFoundError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"OK content_sha256={m['content_sha256']}  (compare this value with your teammate's)")
    return 0


def cmd_export(args) -> int:
    cfg, paths, root = _setup(args)
    manifest = load_manifest(Path(args.manifest) if args.manifest else paths.manifest_dir)
    cfg = config_from_manifest(manifest, cfg)
    paths.require("train_json", "val_json", "train_images")
    data = load_data(cfg, paths)
    for key, ann in (("train_json", data.train), ("val_json", data.val)):
        if ann.sha256 != manifest["source_files"][key]["sha256"]:
            print(f"ERROR: {key} differs from the files used to build the manifest", file=sys.stderr)
            return 1
    resolver = ImageResolver(paths.train_images, paths.val_images)
    base = paths.artifact_root / "exports"
    v = cfg.dataset_version
    fmt = args.format
    if fmt in ("canonical", "all"):
        evaluation_reference_dir = None
        base_version = manifest.get("derived_from_dataset_version")
        if base_version:
            base_manifest = load_manifest(root / "data_manifests" / base_version)
            if base_manifest["content_sha256"] != manifest.get("derived_from"):
                raise ValueError("derived-from manifest hash does not match the recorded base manifest")
            evaluation_reference_dir = (
                root / "data_manifests" / base_version / "canonical"
            )
        out = export_canonical(manifest, data.train, data.val, data.f_train, data.f_val,
                               data.taxonomy, base / "canonical" / v, cfg.export,
                               evaluation_reference_dir=evaluation_reference_dir)
        print("canonical:", {k: str(p) for k, p in out.items()})
    if fmt in ("rfdetr", "all"):
        p = export_rfdetr(manifest, data.train, data.f_train, data.taxonomy, resolver,
                          base / "rfdetr" / v / args.subset, args.subset, cfg.export)
        print("rfdetr:", p)
    if fmt in ("yolo", "all"):
        p = export_yolo(manifest, data.train, data.f_train, data.taxonomy, resolver,
                        base / "yolo" / v / args.subset, args.subset, cfg.export)
        print("yolo:", p, "(see conversion_report.json)")
    return 0


def cmd_attr_stats(args) -> int:
    cfg, paths, _ = _setup(args)
    manifest = load_manifest(Path(args.manifest) if args.manifest else paths.manifest_dir)
    cfg = config_from_manifest(manifest, cfg)
    paths.require("train_json", "val_json")
    data = load_data(cfg, paths)
    stats = compute_attribute_stats(manifest, data.train, data.f_train, data.taxonomy, args.min_support)
    jp, cp = write_attribute_stats(stats, paths.artifact_dir(cfg.dataset_version), data.taxonomy.keys())
    print(f"wrote {jp}\nwrote {cp}")
    return 0

def cmd_seg_env(args) -> int:
    from wearwise_nakul.seg.gate import env_report

    print(json.dumps(env_report(), indent=2))
    return 0


def cmd_seg_gate(args) -> int:
    from wearwise_nakul.seg.gate import run_gate

    cfg, paths, _ = _setup(args)
    return run_gate(
        cfg=cfg, paths=paths, subset=args.subset, size=args.size, epochs=args.epochs,
        batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr, seed=args.seed,
        cpu_bench_images=args.cpu_bench_images, allow_cpu=args.allow_cpu, skip_train=args.skip_train,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        extra_args=_parse_train_args(args.train_arg),
    )

def _parse_train_args(items: list[str] | None) -> dict:
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--train-arg expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        try:
            out[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[key.strip()] = value
    return out

def cmd_seg_train(args) -> int:
    from wearwise_nakul.seg.train import run_train

    cfg, paths, _ = _setup(args)
    return run_train(cfg=cfg, paths=paths, subset=args.subset, size=args.size, epochs=args.epochs,
                     batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr, seed=args.seed,
                     run_dir=Path(args.run_dir) if args.run_dir else None, resume=args.resume,
                     allow_cpu=args.allow_cpu, skip_best_epochs=args.skip_best_epochs, extra_args=_parse_train_args(args.train_arg))


def cmd_seg_eval(args) -> int:
    from wearwise_nakul.seg.eval_cmd import run_eval

    cfg, paths, _ = _setup(args)
    return run_eval(cfg=cfg, paths=paths, checkpoint=Path(args.checkpoint), split=args.split, size=args.size,
                    eval_threshold=args.eval_threshold, operating_threshold=args.operating_threshold,
                    confirm_final=args.confirm_final, out_dir=Path(args.out_dir) if args.out_dir else None,
                    limit=args.limit, subset=args.subset)


def cmd_seg_demo(args) -> int:
    from wearwise_nakul.seg.demo import run_demo

    return run_demo(checkpoint=Path(args.checkpoint), images_dir=Path(args.images), out_dir=Path(args.out),
                    size=args.size, threshold=args.threshold, max_images=args.max_images, device=args.device)


def cmd_seg_bench(args) -> int:
    from wearwise_nakul.seg.bench import run_bench

    return run_bench(checkpoint=Path(args.checkpoint), images_dir=Path(args.images), size=args.size,
                     n_images=args.n_images, threads=[int(t) for t in args.threads.split(",")],
                     out_path=Path(args.out))

def cmd_retr_selftest(args) -> int:
    from wearwise_nakul.retrieval.selftest import run_selftest

    cfg, paths, _ = _setup(args)
    return run_selftest(cfg=cfg, paths=paths, encoder_name=args.encoder, n=args.n, pool=args.pool,
                        device=args.device)


def cmd_retr_eval(args) -> int:
    from wearwise_nakul.retrieval.evaluate import run_eval_cli

    return run_eval_cli(instances=Path(args.instances), root=Path(args.root), encoder_name=args.encoder,
                        pool=args.pool, modes=args.modes.split(","), device=args.device, out=Path(args.out),
                        cache_dir=Path(args.cache_dir) if args.cache_dir else None, batch_size=args.batch_size)

def cmd_retr_prepare(args) -> int:
    from wearwise_nakul.retrieval.prepare import load_garment_sheet, prepare_photos
    from wearwise_nakul.seg.rfdetr_adapter import RFDETRSegPredictor

    pred = RFDETRSegPredictor(Path(args.checkpoint), size="small", num_classes=8, threshold=0.05,
                              n_classes=8, drop_out_of_range=True)
    summary = prepare_photos(Path(args.root), load_garment_sheet(Path(args.garments)), pred.predict,
                             out_dir=Path(args.out_dir) if args.out_dir else None, threshold=args.threshold)
    print(json.dumps(summary, indent=2))
    return 0

def cmd_privacy_audit(args) -> int:
    from wearwise_nakul.privacy.audit import run_face_audit

    return run_face_audit(gt_json=Path(args.gt), images_root=Path(args.images), model_path=Path(args.model),
                          out_dir=Path(args.out_dir), min_score=args.min_score, threads=args.threads)


def cmd_privacy_redact(args) -> int:
    from wearwise_nakul.privacy.audit import run_redact

    return run_redact(images_dir=Path(args.images), out_dir=Path(args.out), model_path=Path(args.model),
                      mode=args.mode, pad=args.pad, min_score=args.min_score,
                      suffix="" if args.keep_names else "_redacted")


def cmd_label_ceiling(args) -> int:
    from wearwise_nakul.data.label_ceiling import build_label_ceiling

    cfg, paths, _ = _setup(args)
    gt = paths.artifact_root / "exports" / "canonical" / cfg.dataset_version / f"{args.split}.coco.json"
    if not gt.is_file():
        raise FileNotFoundError(f"missing {gt}; run: data export --format canonical")
    results, summary = build_label_ceiling(gt, cfg.export.yolo_simplify_epsilon)
    out_dir = Path(args.out_dir) if args.out_dir else paths.artifact_dir(cfg.dataset_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"label_ceiling_{args.split}_results.json"
    res_path.write_text(json.dumps(results), encoding="utf-8")
    (out_dir / f"label_ceiling_{args.split}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{summary['n_instances']} garments; multi-component {summary['n_multi_component']}; "
          f"polygon-vs-mask IoU {summary['polygon_vs_mask_iou']}")
    for name, v in summary["by_category"].items():
        print(f"  {name:10s} n={v['n']:4d} multi-component={v['multi_component_share']:.0%} "
              f"mean polygon IoU={v['mean_polygon_iou']:.3f}")
    print(f"now score it: python scripts\\score_results.py --gt {gt} --results {res_path}")
    return 0

def cmd_retr_projection(args) -> int:
    from wearwise_nakul.retrieval.dataset import load_instances_csv, validate_instances
    from wearwise_nakul.retrieval.embed import embed_instances
    from wearwise_nakul.retrieval.encoders import FrozenEncoder
    from wearwise_nakul.retrieval.projection import run_study

    rows = load_instances_csv(Path(args.instances))
    problems = validate_instances(rows)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 2
    enc = FrozenEncoder(args.encoder, device=args.device, pool=args.pool)
    feats = embed_instances(rows, Path(args.root), enc, args.mode, batch_size=args.batch_size,
                            cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    res = run_study(rows, feats, n_folds=args.folds, fold_seed=args.fold_seed, seeds=tuple(range(args.seeds)),
                    n_resamples=args.resamples, rank=args.rank, steps=args.steps, lr=args.lr,
                    weight_decay=args.weight_decay, margin=args.margin, p=args.p, k=args.k,
                    scope=args.scope, shuffle_train_labels=args.shuffle_labels)
    res.update(instances_file=args.instances, encoder=args.encoder, pool=args.pool, mode=args.mode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{res['n_queries']} queries, {res['n_folds']} contributor folds, steps={args.steps}")
    for name, r in res["results"].items():
        c, g = r["diff_by_contributor"], r["diff_by_garment"]
        print(f"{name}: frozen {r['frozen']:.3f} -> learned {r['learned']:.3f} | diff {c['estimate']:+.3f} "
              f"contributor-CI [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] garment-CI [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}]")
    print(f"wrote {out}")
    return 0

def cmd_retr_duplicates(args) -> int:
    from wearwise_nakul.retrieval.dataset import load_instances_csv, validate_instances
    from wearwise_nakul.retrieval.duplicates import run_duplicate_study
    from wearwise_nakul.retrieval.embed import embed_instances
    from wearwise_nakul.retrieval.encoders import FrozenEncoder

    rows = load_instances_csv(Path(args.instances))
    problems = validate_instances(rows)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 2
    enc = FrozenEncoder(args.encoder, device=args.device, pool="cls")
    feats = embed_instances(rows, Path(args.root), enc, args.mode, batch_size=32,
                            cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    res = run_duplicate_study(rows, feats, n_folds=args.folds, fold_seed=args.fold_seed,
                              seeds=tuple(range(args.seeds)), min_precision=args.min_precision,
                              rank=args.rank, steps=args.steps)
    res.update(instances_file=args.instances, encoder=args.encoder, mode=args.mode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    fz, ln = res["frozen"], res["learned"]["mean"]
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    print(f"target precision {args.min_precision} | present-queries {fz['n_present']} new-item-queries {fz['n_absent']}")
    print(f"frozen : precision {f(fz['precision'])} recall {f(fz['recall'])} new-item false proposals {f(fz['new_item_false_proposal_rate'])}")
    print(f"learned: precision {f(ln['precision'])} recall {f(ln['recall'])} new-item false proposals {f(ln['new_item_false_proposal_rate'])}")
    print(f"wrote {out}")
    return 0

def cmd_retr_controlled(args) -> int:
    from wearwise_nakul.retrieval.controls import run_controlled_study
    from wearwise_nakul.retrieval.dataset import load_instances_csv, validate_instances
    from wearwise_nakul.retrieval.embed import embed_instances
    from wearwise_nakul.retrieval.encoders import FrozenEncoder

    rows = load_instances_csv(Path(args.instances))
    problems = validate_instances(rows)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 2
    enc = FrozenEncoder(args.encoder, device=args.device, pool="cls")
    feats = embed_instances(rows, Path(args.root), enc, args.mode, batch_size=32,
                            cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    res = run_controlled_study(rows, feats, n_folds=args.folds, fold_seed=args.fold_seed,
                               seeds=tuple(range(args.seeds)), scope=args.scope, abtt_components=args.abtt,
                               n_resamples=args.resamples, rank=args.rank, steps=args.steps)
    res.update(instances_file=args.instances, encoder=args.encoder, mode=args.mode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{res['n_queries']} queries | scope {args.scope} | mode {args.mode}")
    print(f"{'method':<10}" + "".join(f"{n:>10}" for n in ("recall@1", "recall@3", "recall@5", "mAP")))
    for m, v in res["methods"].items():
        print(f"{m:<10}" + "".join(f"{v[n]:10.3f}" for n in ("recall@1", "recall@3", "recall@5", "mAP")))
    for key in ("learned_vs_frozen", "learned_vs_shuffled", "learned_vs_abtt", "shuffled_vs_frozen",
                "abtt_vs_frozen"):
        for n in ("recall@1", "mAP"):
            d = res["comparisons"][key][n]
            print(f"{key:<20}{n:<10}{d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
    print(f"wrote {out}")
    return 0

def cmd_pipeline_run(args) -> int:
    from wearwise_nakul.pipeline.demo import run_pipeline

    return run_pipeline(images_dir=Path(args.images), out_dir=Path(args.out), checkpoint=Path(args.checkpoint),
                        yunet_model=Path(args.yunet_model), encoder_name=args.encoder,
                        score_threshold=args.threshold, dedupe_iou=args.dedupe_iou,
                        face_threshold=args.face_threshold, k=args.k, max_images=args.max_images,
                        device=args.device)

def cmd_studio_live(args) -> int:
    from wearwise_nakul.pipeline.ingest import PhotoProcessor
    from wearwise_nakul.studio.app import load_engine
    from wearwise_nakul.studio.upload import UploadStudioApp, make_upload_server

    batch = Path(args.batch)
    batch.mkdir(parents=True, exist_ok=True)
    if not (batch / "items.json").is_file():
        (batch / "items.json").write_text("[]", encoding="utf-8")
    processor = PhotoProcessor(batch, checkpoint=Path(args.checkpoint), yunet_model=Path(args.yunet_model),
                               encoder_name=args.encoder, face_threshold=args.face_threshold,
                               score_threshold=args.threshold, device=args.device)
    engine = load_engine(args.outfit_engine) if args.outfit_engine else None
    app = UploadStudioApp(batch, processor=processor, db_path=Path(args.db) if args.db else None,
                          numbers_path=Path(args.numbers) if args.numbers else None, outfit_engine=engine)
    app.start()
    srv = make_upload_server(app, args.port)
    print(f"WearWise Studio (live uploads): http://127.0.0.1:{srv.server_address[1]}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        srv.server_close()
    return 0


def cmd_studio_serve(args) -> int:
    from wearwise_nakul.studio.app import StudioApp, load_engine, make_server

    engine = load_engine(args.outfit_engine) if args.outfit_engine else None
    app = StudioApp(Path(args.batch), db_path=Path(args.db) if args.db else None,
                    numbers_path=Path(args.numbers) if args.numbers else None, outfit_engine=engine)
    srv = make_server(app, args.port)
    print(f"WearWise Studio: http://127.0.0.1:{srv.server_address[1]}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0

def _resolve_completer(spec, registry):
    if spec in registry:
        return registry[spec]
    import importlib
    import importlib.util

    target, _, func = spec.rpartition(":")
    if not target or not func:
        raise SystemExit(f"unknown completer {spec!r}: use identity, mirror, module:function or path/to/file.py:function")
    if target.endswith(".py"):
        s = importlib.util.spec_from_file_location("wearwise_completer", target)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, func)


def cmd_retr_completion(args) -> int:
    from wearwise_nakul.retrieval.completion import COMPLETERS, evaluate_completion
    from wearwise_nakul.retrieval.dataset import load_instances_csv, validate_instances
    from wearwise_nakul.retrieval.encoders import FrozenEncoder

    rows = load_instances_csv(Path(args.instances))
    problems = validate_instances(rows)
    if problems:
        for p in problems:
            print("PROBLEM:", p)
        return 2
    enc = FrozenEncoder(args.encoder, device=args.device, pool="cls")
    res = evaluate_completion(rows, Path(args.root), enc, _resolve_completer(args.completer, COMPLETERS), mode=args.mode,
                              n_resamples=args.resamples,
                              example_dir=Path(args.examples_dir) if args.examples_dir else None, scope=args.scope)
    res["completer"] = args.completer
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    d = res["diff"]
    print(f"{res['n_queries']} worn queries; completer changed {res['n_applied']}")
    print(f"raw       R@1 {res['raw']['recall@1']:.3f}  mAP {res['raw']['mAP']:.3f}")
    print(f"completed R@1 {res['completed']['recall@1']:.3f}  mAP {res['completed']['mAP']:.3f}")
    for k in ("recall@1", "mAP"):
        print(f"diff {k}: {d[k]['estimate']:+.3f} [{d[k]['ci_low']:+.3f}, {d[k]['ci_high']:+.3f}]")
    return 0

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="wearwise-nakul")
    top = ap.add_subparsers(dest="area", required=True)
    data = top.add_parser("data").add_subparsers(dest="cmd", required=True)

    p = data.add_parser("show-config"); _common(p); p.set_defaults(fn=cmd_show_config)
    p = data.add_parser("audit"); _common(p); p.add_argument("--available-only", action="store_true")
    p.add_argument("--mask-sample", type=int, default=2000)
    p.add_argument("--image-size-sample", type=int, default=500)
    p.set_defaults(fn=cmd_audit)
    p = data.add_parser("prepare"); _common(p); p.set_defaults(fn=cmd_prepare); p.add_argument("--available-only", action="store_true")
    p = data.add_parser("prepare-full"); _common(p)
    p.add_argument("--base-version", required=True)
    p.add_argument("--base-manifest", default=None)
    p.set_defaults(fn=cmd_prepare_full)
    p = data.add_parser("verify-manifest"); _common(p)
    p.add_argument("--manifest", default=None); p.set_defaults(fn=cmd_verify)
    p = data.add_parser("export"); _common(p)
    p.add_argument("--format", choices=["canonical", "rfdetr", "yolo", "all"], default="all")
    p.add_argument("--subset", choices=["full", "smoke", "overfit"], default="full")
    p.add_argument("--manifest", default=None); p.set_defaults(fn=cmd_export)
    p = data.add_parser("attribute-stats"); _common(p)
    p.add_argument("--min-support", type=int, default=200)
    p.add_argument("--manifest", default=None); p.set_defaults(fn=cmd_attr_stats)
    
    seg = top.add_parser("seg").add_subparsers(dest="cmd", required=True)
    p = seg.add_parser("env")
    p.set_defaults(fn=cmd_seg_env)
    p = seg.add_parser("gate")
    _common(p)
    p.add_argument("--subset", choices=["overfit", "smoke"], default="overfit")
    p.add_argument("--size", choices=["nano", "small", "medium"], default="small")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu-bench-images", type=int, default=10)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--train-arg", action="append", default=[], metavar="KEY=VALUE")
    p.set_defaults(fn=cmd_seg_gate)
    

    p = seg.add_parser("train")
    _common(p)
    p.add_argument("--subset", choices=["overfit", "smoke", "full"], default="full")
    p.add_argument("--size", choices=["nano", "small", "medium"], default="small")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--skip-best-epochs", type=int, default=2)
    p.add_argument("--train-arg", action="append", default=[], metavar="KEY=VALUE")
    p.set_defaults(fn=cmd_seg_train)

    p = seg.add_parser("eval")
    _common(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["train", "dev", "calibration", "final_eval"], default="dev")
    p.add_argument("--size", choices=["nano", "small", "medium"], default="small")
    p.add_argument("--eval-threshold", type=float, default=0.001)
    p.add_argument("--operating-threshold", type=float, default=0.3)
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--subset", choices=["smoke_dev", "smoke_train", "overfit"], default=None)
    p.set_defaults(fn=cmd_seg_eval)

    p = seg.add_parser("demo")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", choices=["nano", "small", "medium"], default="small")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--max-images", type=int, default=20)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_seg_demo)

    p = seg.add_parser("bench-cpu")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--size", choices=["nano", "small", "medium"], default="small")
    p.add_argument("--n-images", type=int, default=16)
    p.add_argument("--threads", default="1,2,4")
    p.add_argument("--out", default="artifacts/runs/nakul/bench_cpu.json")
    p.set_defaults(fn=cmd_seg_bench)

    retr = top.add_parser("retr").add_subparsers(dest="cmd", required=True)
    p = retr.add_parser("selftest")
    _common(p)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--pool", default="cls", choices=["cls", "mean"])
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_retr_selftest)

    p = retr.add_parser("eval")
    p.add_argument("--instances", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--pool", default="cls", choices=["cls", "mean"])
    p.add_argument("--modes", default="raw_crop,masked_neutral_fill,masked_mean_fill")
    p.add_argument("--out", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_retr_eval)

    p = retr.add_parser("prepare-photos")
    p.add_argument("--root", required=True)
    p.add_argument("--garments", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--threshold", type=float, default=0.4)
    p.set_defaults(fn=cmd_retr_prepare)

    p = retr.add_parser("projection-study")
    p.add_argument("--instances", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--pool", default="cls", choices=["cls", "mean"])
    p.add_argument("--mode", default="masked_neutral_fill",
                   choices=["raw_crop", "masked_neutral_fill", "masked_mean_fill"])
    p.add_argument("--out", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=7)
    p.add_argument("--scope", choices=["fold", "contributor"], default="fold")
    p.add_argument("--shuffle-labels", action="store_true")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--p", type=int, default=16)
    p.add_argument("--k", type=int, default=4)
    p.set_defaults(fn=cmd_retr_projection)

    p = retr.add_parser("completion-study")
    p.add_argument("--instances", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--completer", default="mirror", help="identity | mirror | module:function | path/to/file.py:function")
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--mode", default="masked_neutral_fill", choices=["raw_crop", "masked_neutral_fill", "masked_mean_fill"])
    p.add_argument("--out", required=True)
    p.add_argument("--examples-dir", default=None)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--device", default=None)
    p.add_argument("--scope", choices=["contributor", "pooled"], default="contributor")
    p.set_defaults(fn=cmd_retr_completion)

    priv = top.add_parser("privacy").add_subparsers(dest="cmd", required=True)
    p = priv.add_parser("audit")
    p.add_argument("--gt", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-score", type=float, default=0.05)
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(fn=cmd_privacy_audit)
    p = priv.add_parser("redact")
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", choices=["blur", "pixelate"], default="blur")
    p.add_argument("--pad", type=float, default=0.5)
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--keep-names", action="store_true")
    p.set_defaults(fn=cmd_privacy_redact)
    p = data.add_parser("label-ceiling")
    _common(p)
    p.add_argument("--split", choices=["train", "dev", "calibration"], default="calibration")
    p.add_argument("--out-dir", default=None)
    p.set_defaults(fn=cmd_label_ceiling)

    p = retr.add_parser("duplicate-study")
    p.add_argument("--instances", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--mode", default="masked_neutral_fill",
                   choices=["raw_crop", "masked_neutral_fill", "masked_mean_fill"])
    p.add_argument("--out", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=7)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--min-precision", type=float, default=0.9)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=200)
    p.set_defaults(fn=cmd_retr_duplicates)

    p = retr.add_parser("controlled-study")
    p.add_argument("--instances", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--mode", default="masked_neutral_fill",
                   choices=["raw_crop", "masked_neutral_fill", "masked_mean_fill"])
    p.add_argument("--out", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=7)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--scope", choices=["fold", "contributor"], default="contributor")
    p.add_argument("--abtt", type=int, default=5)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=200)
    p.set_defaults(fn=cmd_retr_controlled)

    pipe = top.add_parser("pipeline").add_subparsers(dest="cmd", required=True)
    p = pipe.add_parser("run")
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default="artifacts/runs/nakul/rfdetr_seg_small/full_fashionpedia-v2_e8_seed0/rfdetr_output/checkpoint_best_total.pth")
    p.add_argument("--yunet-model", required=True)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--dedupe-iou", type=float, default=0.9)
    p.add_argument("--face-threshold", type=float, default=0.5)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_pipeline_run)

    stu = top.add_parser("studio").add_subparsers(dest="cmd", required=True)
    p = stu.add_parser("serve")
    p.add_argument("--batch", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--db", default=None)
    p.add_argument("--numbers", default=None)
    p.add_argument("--outfit-engine", default=None)
    p.set_defaults(fn=cmd_studio_serve)
    p = stu.add_parser("live")
    p.add_argument("--batch", required=True)
    p.add_argument("--checkpoint", default="artifacts/runs/nakul/rfdetr_seg_small/full_fashionpedia-v2_e8_seed0/rfdetr_output/checkpoint_best_total.pth")
    p.add_argument("--yunet-model", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--db", default=None)
    p.add_argument("--numbers", default=None)
    p.add_argument("--outfit-engine", default=None)
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "clip_vitb16"])
    p.add_argument("--face-threshold", type=float, default=0.5)
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_studio_live)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (ConfigError, FileNotFoundError, ManifestError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())