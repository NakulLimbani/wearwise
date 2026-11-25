"""End-to-end demo: privacy -> segmentation -> cutouts -> embeddings -> duplicate SUGGESTIONS (never merged).

Privacy order: segmentation runs on the in-memory original; only the face-redacted copy and cutouts made from it are
written. The original is never copied to the output folder. If the face detector is unavailable, or fails on an image,
that image is NOT processed further."""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
from wearwise_core.duplicates import DuplicateCandidate, DuplicateCandidateSet
from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.data.masks import decode_segmentation
from wearwise_nakul.privacy.redact import DEFAULT_PAD, redact
from wearwise_nakul.privacy.yunet import YuNetDetector
from wearwise_nakul.retrieval.crops import make_crop
from wearwise_nakul.retrieval.dataset import load_rgb
from wearwise_nakul.retrieval.encoders import FrozenEncoder
from wearwise_nakul.seg.segmenter import RFDETRGarmentSegmenter
from wearwise_nakul.seg.visualize import draw_overlay, make_cutout


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def group_masks(masks, scores, iou_thr: float) -> list[dict]:
    """Group proposals that cover the same garment. The highest-scoring one is the primary; lower-scoring masks
    with IoU >= iou_thr to it become ALTERNATIVE labels (kept, not dropped)."""
    groups: list[dict] = []
    for i in sorted(range(len(masks)), key=lambda j: -scores[j]):
        for g in groups:
            if mask_iou(masks[g["primary"]], masks[i]) >= iou_thr:
                g["alternatives"].append(i)
                break
        else:
            groups.append({"primary": i, "alternatives": []})
    return groups


def top_neighbors(feats, photos, k: int) -> list[list[tuple[int, float]]]:
    """For each row: the k most similar rows from OTHER photos with cosine similarity (feats are L2-normalised)."""
    feats = np.asarray(feats, np.float32)
    photos = np.asarray(photos)
    sim = feats @ feats.T
    out = []
    for i in range(len(feats)):
        cand = np.nonzero(photos != photos[i])[0]
        order = cand[np.argsort(-sim[i][cand], kind="stable")][:k]
        out.append([(int(j), float(sim[i][j])) for j in order])
    return out


def render_index(photo_log: list[dict], items: list[dict]) -> str:
    by_photo: dict[str, list[dict]] = {}
    for it in items:
        by_photo.setdefault(it["photo_id"], []).append(it)
    parts = [
        "<!doctype html><meta charset='utf-8'><title>WearWise demo</title>"
        "<style>body{font-family:sans-serif;margin:24px}.row{display:flex;gap:16px;border-bottom:1px solid #ccc;"
        "padding:12px 0}.item{display:inline-block;margin:4px;vertical-align:top;font-size:12px;max-width:170px}"
        "img{max-height:170px}</style><h1>WearWise demo</h1><p>Suggestions only: nothing is merged automatically; "
        "the user confirms every match. Faces are blurred; blurring does not guarantee anonymity.</p>"
    ]
    for rec in photo_log:
        pid = html.escape(rec["photo_id"])
        parts.append(f"<div class='row'><div><b>{html.escape(rec['photo'])}</b><br>status: "
                     f"{html.escape(str(rec.get('status')))}<br>faces blurred: {rec.get('faces_redacted', 0)}")
        if rec.get("status") == "ok":
            parts.append(f"<br><img src='overlays/{pid}.jpg'>")
        parts.append("</div><div>")
        for it in by_photo.get(rec["photo_id"], []):
            alt = ", ".join(f"{html.escape(a['garment_class'])} {a['score']}" for a in it["alternatives"]) or "none"
            sug = "".join(
                f"<span class='item'><img src='cutouts/{html.escape(s['item_id'])}.png' style='max-height:70px'>"
                f"<br>{html.escape(s['item_id'])}<br>sim {s['similarity']}</span>" for s in it.get("suggestions", []))
            parts.append(f"<div class='item'><img src='{html.escape(it['cutout'])}'><br>"
                         f"<b>{html.escape(it['garment_class'])}</b> {it['score']}<br>other labels: {alt}"
                         f"<br>similar items: {sug or 'none'}</div>")
        parts.append("</div></div>")
    return "".join(parts)


def run_pipeline(*, images_dir: Path, out_dir: Path, checkpoint: Path, yunet_model: Path,
                 encoder_name: str = "dinov2_vits14", score_threshold: float = 0.3, alt_threshold: float = 0.1,
                 dedupe_iou: float = 0.9, face_threshold: float = 0.3, k: int = 3, max_images: int | None = None,
                 device: str | None = None) -> int:
    t_start = time.perf_counter()
    det = YuNetDetector(yunet_model, score_threshold=face_threshold)
    av = det.availability()
    if av.status.value != "available":
        print(f"STOPPED: privacy step unavailable ({av.reason}). Nothing was processed.")
        return 2
    seg = RFDETRGarmentSegmenter(checkpoint, device=device)
    av = seg.availability()
    if av.status.value != "available":
        print(f"STOPPED: segmenter unavailable ({av.reason}).")
        return 2
    images_dir, out = Path(images_dir), Path(out_dir)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if max_images:
        files = files[:max_images]
    if not files:
        print(f"no images in {images_dir}")
        return 2
    for sub in ("redacted", "cutouts", "overlays"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    keys = load_garment_taxonomy().keys()
    items: list[dict] = []
    crops: list[np.ndarray] = []
    photo_log: list[dict] = []
    for p in files:
        stem = re.sub(r"[^A-Za-z0-9._:\-]", "_", p.stem)
        rec = {"photo": p.name, "photo_id": stem}
        try:
            image = load_rgb(images_dir, p.name)
            faces = det.detect(image)
        except Exception as exc:  # privacy step failed: this image goes no further
            rec.update(status="privacy_failed", error=repr(exc)[:300])
            photo_log.append(rec)
            continue
        redacted, applied = redact(image, [(f.box.x1, f.box.y1, f.box.x2, f.box.y2) for f in faces],
                                   pad_frac=DEFAULT_PAD)
        Image.fromarray(redacted).save(out / "redacted" / f"{stem}.jpg", quality=92)
        h, w = image.shape[:2]
        try:
            props = seg.predict(image, image_id=stem, score_threshold=alt_threshold)
        except Exception as exc:
            rec.update(status="segmentation_failed", error=repr(exc)[:300], faces_redacted=len(applied))
            photo_log.append(rec)
            continue
        masks = [decode_segmentation({"size": [h, w], "counts": q.mask.counts}, h, w).astype(bool) for q in props]
        groups = [g for g in group_masks(masks, [q.score for q in props], dedupe_iou)
                  if props[g["primary"]].score >= score_threshold]
        overlay = []
        for n, g in enumerate(groups):
            q, m = props[g["primary"]], masks[g["primary"]]
            item_id = f"{stem}-i{n:02d}"
            Image.fromarray(make_cutout(redacted, m)).save(out / "cutouts" / f"{item_id}.png")
            crops.append(make_crop(redacted, m, "masked_neutral_fill"))
            items.append({
                "item_id": item_id, "photo_id": stem, "garment_class": q.garment_class.value,
                "score": round(q.score, 4), "box": [q.box.x1, q.box.y1, q.box.x2, q.box.y2],
                "alternatives": [{"garment_class": props[a].garment_class.value, "score": round(props[a].score, 4)}
                                 for a in g["alternatives"]],
                "cutout": f"cutouts/{item_id}.png"})
            overlay.append({"mask": m, "box": (q.box.x1, q.box.y1, q.box.x2, q.box.y2),
                            "class_index": keys.index(q.garment_class.value), "label": q.garment_class.value,
                            "score": q.score})
        Image.fromarray(draw_overlay(redacted, overlay)).save(out / "overlays" / f"{stem}.jpg", quality=90)
        rec.update(status="ok", faces_redacted=len(applied), items=len(groups))
        photo_log.append(rec)

    suggestions: list[dict] = []
    if items:
        enc = FrozenEncoder(encoder_name, device=device, pool="cls")
        feats = enc.encode(crops)
        space_id = enc.provenance("masked_neutral_fill").space_id
        neighbors = top_neighbors(feats, [it["photo_id"] for it in items], k)
        for it, nb in zip(items, neighbors, strict=True):
            cands = [DuplicateCandidate(query_item_id=it["item_id"], candidate_item_id=items[j]["item_id"],
                                        similarity=max(-1.0, min(1.0, s)), rank=r + 1, embedding_space_id=space_id)
                     for r, (j, s) in enumerate(nb)]
            cs = DuplicateCandidateSet(query_item_id=it["item_id"], candidates=cands)  # validates the contract
            suggestions.append(cs.model_dump(mode="json"))
            it["suggestions"] = [{"item_id": c.candidate_item_id, "similarity": round(c.similarity, 3), "rank": c.rank}
                                 for c in cands]
    (out / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    (out / "duplicates.json").write_text(json.dumps(suggestions, indent=1), encoding="utf-8")
    secs = time.perf_counter() - t_start
    (out / "pipeline_log.json").write_text(json.dumps({"photos": photo_log, "seconds": secs}, indent=1),
                                           encoding="utf-8")
    (out / "index.html").write_text(render_index(photo_log, items), encoding="utf-8")
    ok = sum(1 for r in photo_log if r.get("status") == "ok")
    print(f"{ok}/{len(photo_log)} photos processed, {len(items)} garments, {secs:.0f} s -> {out / 'index.html'}")
    failed = [r for r in photo_log if r.get("status") != "ok"]
    if failed:
        print(f"WARNING: {len(failed)} photos did not complete: " + ", ".join(f"{r['photo']} ({r['status']})" for r in failed))
    return 0