"""Per-photo ingestion for the Studio upload queue: privacy -> segmentation -> cutouts. Same privacy order as
pipeline/demo.py: faces are blurred first; segmentation runs on the in-memory original; only the redacted copy,
the overlay and the cutouts are written. The original is never written to the batch folder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from wearwise_core.taxonomy import load_garment_taxonomy

from wearwise_nakul.data.masks import decode_segmentation
from wearwise_nakul.pipeline.demo import group_masks
from wearwise_nakul.privacy.redact import DEFAULT_PAD, redact
from wearwise_nakul.privacy.yunet import YuNetDetector
from wearwise_nakul.retrieval.crops import make_crop
from wearwise_nakul.retrieval.encoders import FrozenEncoder
from wearwise_nakul.seg.segmenter import RFDETRGarmentSegmenter
from wearwise_nakul.seg.visualize import draw_overlay, make_cutout


class PhotoProcessor:
    def __init__(self, batch, *, checkpoint, yunet_model, encoder_name: str = "dinov2_vits14",
                 face_threshold: float = 0.5, score_threshold: float = 0.4, alt_threshold: float = 0.1,
                 dedupe_iou: float = 0.9, device: str | None = None) -> None:
        self.batch, self.checkpoint, self.yunet_model = Path(batch), Path(checkpoint), Path(yunet_model)
        self.encoder_name, self.face_threshold, self.device = encoder_name, face_threshold, device
        self.score_threshold, self.alt_threshold, self.dedupe_iou = score_threshold, alt_threshold, dedupe_iou
        self._det = self._seg = self._enc = None

    def _load(self) -> None:
        if self._det is not None:
            return
        det = YuNetDetector(self.yunet_model, score_threshold=self.face_threshold)
        av = det.availability()
        if av.status.value != "available":
            raise RuntimeError(f"privacy step unavailable: {av.reason}")
        seg = RFDETRGarmentSegmenter(self.checkpoint, device=self.device)
        av = seg.availability()
        if av.status.value != "available":
            raise RuntimeError(f"segmenter unavailable: {av.reason}")
        self._enc = FrozenEncoder(self.encoder_name, device=self.device, pool="cls")
        self._det, self._seg = det, seg

    def process(self, image: np.ndarray, stem: str, display_name: str) -> dict:
        self._load()
        h, w = image.shape[:2]
        faces = self._det.detect(image)  # a failure here stops the job before anything is stored
        redacted, applied = redact(image, [(f.box.x1, f.box.y1, f.box.x2, f.box.y2) for f in faces],
                                   pad_frac=DEFAULT_PAD)
        for sub in ("redacted", "cutouts", "overlays"):
            (self.batch / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(redacted).save(self.batch / "redacted" / f"{stem}.jpg", quality=92)
        props = self._seg.predict(image, image_id=stem, score_threshold=self.alt_threshold)
        masks = [decode_segmentation({"size": [h, w], "counts": q.mask.counts}, h, w).astype(bool) for q in props]
        groups = [g for g in group_masks(masks, [q.score for q in props], self.dedupe_iou)
                  if props[g["primary"]].score >= self.score_threshold]
        keys = load_garment_taxonomy().keys()
        items, overlay = [], []
        for n, g in enumerate(groups):
            q, m = props[g["primary"]], masks[g["primary"]]
            item_id = f"{stem}-i{n:02d}"
            Image.fromarray(make_cutout(redacted, m)).save(self.batch / "cutouts" / f"{item_id}.png")
            items.append({
                "item_id": item_id, "photo_id": stem, "garment_class": q.garment_class.value,
                "score": round(q.score, 4), "box": [q.box.x1, q.box.y1, q.box.x2, q.box.y2],
                "alternatives": [{"garment_class": props[a].garment_class.value, "score": round(props[a].score, 4)}
                                 for a in g["alternatives"]],
                "cutout": f"cutouts/{item_id}.png"})
            overlay.append({"mask": m, "box": (q.box.x1, q.box.y1, q.box.x2, q.box.y2),
                            "class_index": keys.index(q.garment_class.value), "label": q.garment_class.value,
                            "score": q.score})
        Image.fromarray(draw_overlay(redacted, overlay)).save(self.batch / "overlays" / f"{stem}.jpg", quality=90)
        rec = {"photo": display_name, "photo_id": stem, "status": "ok", "faces_redacted": len(applied),
               "items": len(items)}
        return {"photo": rec, "items": items}

    def embed_cutouts(self, paths) -> np.ndarray:
        """L2-normalised DINOv2 features of saved RGBA cutouts (alpha = garment mask), masked-neutral-fill crops."""
        self._load()
        crops = []
        for p in paths:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGBA"))
            mask = arr[..., 3] > 24
            if mask.any():
                crops.append(make_crop(np.ascontiguousarray(arr[..., :3]), mask, "masked_neutral_fill"))
            else:
                crops.append(np.full((224, 224, 3), 124, np.uint8))
        return self._enc.encode(crops) if crops else np.zeros((0, self._enc.dimension), np.float32)