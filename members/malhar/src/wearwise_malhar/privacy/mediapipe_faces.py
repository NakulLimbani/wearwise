"""MediaPipe face detection (Tasks API) behind the shared FaceDetector protocol, plus the audit runner.

Needs: pip install mediapipe, and the BlazeFace .tflite model file (MODEL_URL). If either is missing the component
reports UNAVAILABLE with the reason; it never fakes a detection.
Audit: python -m wearwise_malhar.privacy.mediapipe_faces --images DIR --list images.txt --ids-from faces.coco.json
       --model blaze_face_short_range.tflite --out results_mediapipe.json --meta meta_mediapipe.json
Folder mode (private photos, local only): --folder DIR --model ... --out results.json --meta meta.json
       Records are keyed by file name; boxes are in the EXIF-corrected frame (as a viewer shows the photo); the
       meta file holds counts and timings only, never file names or pixels.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from wearwise_core.common import BoxXYXY, ModelInfo
from wearwise_core.errors import ErrorCode, PipelineError, make_error
from wearwise_core.image import FaceDetection
from wearwise_core.interfaces import (
    AvailabilityStatus,
    ComponentAvailability,
    UnavailableComponent,
    available,
    unavailable,
)

COMPONENT = "mediapipe-face-detector"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/"
             "blaze_face_short_range.tflite")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def parse_detections(result):
    """MediaPipe DetectionResult -> list of (x, y, w, h, score) in pixels (fields as in mediapipe 1.2.3 / 0.10.x)."""
    out = []
    for det in result.detections:
        box = det.bounding_box
        score = max((c.score for c in det.categories), default=0.0)
        out.append((float(box.origin_x), float(box.origin_y), float(box.width), float(box.height), float(score)))
    return out


def make_mediapipe_raw(model_path, min_confidence, suppression):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_confidence, min_suppression_threshold=suppression)
    detector = vision.FaceDetector.create_from_options(options)

    def raw(image: np.ndarray):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        return parse_detections(detector.detect(mp_image))

    return raw


class MediaPipeFaceDetector:
    def __init__(self, model_path: Path | None = None, *, min_confidence: float = 0.1, suppression: float = 0.3,
                 raw_detector=None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.min_confidence = min_confidence
        self.suppression = suppression
        self._raw = raw_detector          # test double or pre-built detector; never used to fake success
        self._sha: str | None = None

    def info(self) -> ModelInfo:
        if self._sha is None and self.model_path is not None and self.model_path.is_file():
            self._sha = sha256_file(self.model_path)
        try:
            version = md.version("mediapipe")
        except md.PackageNotFoundError:
            version = "unknown"
        name = f"mediapipe-{self.model_path.stem}" if self.model_path else "mediapipe-face-detector"
        return ModelInfo(name=name, version=version, framework="mediapipe-tasks", checkpoint_sha256=self._sha,
                         license_note="MediaPipe is Apache-2.0; check the licence of the .tflite model card before any "
                                      "commercial use")

    def availability(self) -> ComponentAvailability:
        if self._raw is not None:
            return available()
        if importlib.util.find_spec("mediapipe") is None:
            return unavailable("mediapipe is not installed in this environment", ErrorCode.MISSING_DEPENDENCY)
        if self.model_path is None or not self.model_path.is_file():
            return unavailable(f"model file not found: {self.model_path} (download: {MODEL_URL})",
                               ErrorCode.MISSING_CHECKPOINT)
        return available()

    def _detector(self):
        if self._raw is None:
            self._raw = make_mediapipe_raw(self.model_path, self.min_confidence, self.suppression)
        return self._raw

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        av = self.availability()
        if av.status != AvailabilityStatus.AVAILABLE:
            raise UnavailableComponent(COMPONENT, av.reason or "unavailable")
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise PipelineError(make_error(ErrorCode.INVALID_IMAGE, "expected an HxWx3 uint8 RGB array",
                                           component=COMPONENT))
        h, w = image.shape[:2]
        out: list[FaceDetection] = []
        for x, y, bw, bh, score in self._detector()(image):
            x1, x2 = min(max(x, 0.0), float(w)), min(max(x + bw, 0.0), float(w))
            y1, y2 = min(max(y, 0.0), float(h)), min(max(y + bh, 0.0), float(h))
            if x2 <= x1 or y2 <= y1:
                continue
            out.append(FaceDetection(box=BoxXYXY(x1=x1, y1=y1, x2=x2, y2=y2), score=min(max(score, 0.0), 1.0)))
        return out


def run_audit(names, id_map, images_dir, detector, warmup: int = 3):
    """Detect faces in every listed image. id_map: file name -> {"id", "width", "height"}. Returns (results, latencies_ms)."""
    arrays = []
    for name in names:
        with Image.open(Path(images_dir) / name) as img:
            rgb = np.asarray(img.convert("RGB"))
        meta = id_map[name]
        if (rgb.shape[1], rgb.shape[0]) != (meta["width"], meta["height"]):
            raise ValueError(f"{name}: file is {rgb.shape[1]}x{rgb.shape[0]} but the id file says "
                             f"{meta['width']}x{meta['height']}")
        arrays.append(rgb)
    for rgb in arrays[:warmup]:
        detector.detect(rgb)
    results, latencies = [], []
    for name, rgb in zip(names, arrays):
        t0 = time.perf_counter()
        found = detector.detect(rgb)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        for d in found:
            b = d.box
            results.append({"image_id": id_map[name]["id"], "bbox": [b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1],
                            "score": d.score})
    return results, latencies


def run_folder(paths, detector, warmup: int = 3):
    """Detect faces in a list of photo paths. Returns (results keyed by file name, latencies in ms)."""
    arrays = []
    for path in paths:
        with Image.open(path) as img:
            arrays.append(np.asarray(ImageOps.exif_transpose(img).convert("RGB")))    # same frame a viewer shows
    for rgb in arrays[:warmup]:
        detector.detect(rgb)
    results, latencies = [], []
    for path, rgb in zip(paths, arrays):
        t0 = time.perf_counter()
        found = detector.detect(rgb)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        for d in found:
            b = d.box
            results.append({"file_name": Path(path).name, "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                            "bbox": [b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1], "score": d.score})
    return results, latencies


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, help="audit mode: folder with the 60 audit images")
    ap.add_argument("--list", type=Path, help="audit mode: images.txt (one file name per line)")
    ap.add_argument("--ids-from", type=Path, help="audit mode: faces.coco.json (only its image ids are read)")
    ap.add_argument("--folder", type=Path, help="folder mode: every .jpg/.jpeg/.png in this folder (private photos)")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--min-confidence", type=float, default=0.1)
    ap.add_argument("--suppression", type=float, default=0.3)
    a = ap.parse_args()
    detector = MediaPipeFaceDetector(a.model, min_confidence=a.min_confidence, suppression=a.suppression)
    av = detector.availability()
    if av.status != AvailabilityStatus.AVAILABLE:
        raise SystemExit(f"STOP: detector unavailable: {av.reason}")
    if a.folder:
        paths = sorted(p for p in a.folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not paths:
            raise SystemExit(f"STOP: no images in {a.folder}")
        results, lat = run_folder(paths, detector)
        n_images, mode = len(paths), "folder (keyed by file name, EXIF-corrected frame)"
    else:
        if not (a.images and a.list and a.ids_from):
            raise SystemExit("STOP: give either --folder, or --images + --list + --ids-from")
        names = [n.strip() for n in a.list.read_text(encoding="utf-8").splitlines() if n.strip()]
        coco = json.loads(a.ids_from.read_text(encoding="utf-8"))
        id_map = {Path(im["file_name"]).name: {"id": im["id"], "width": im["width"], "height": im["height"]}
                  for im in coco["images"]}
        missing = [n for n in names if n not in id_map]
        if missing:
            raise SystemExit(f"STOP: {len(missing)} listed images have no id in {a.ids_from.name}, e.g. {missing[:3]}")
        results, lat = run_audit(names, id_map, a.images, detector)
        n_images, mode = len(names), "audit (keyed by image id)"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results), encoding="utf-8")
    info = detector.info()
    meta = {"detector": info.name, "mediapipe": info.version, "model_sha256": info.checkpoint_sha256,
            "min_detection_confidence": a.min_confidence, "min_suppression_threshold": a.suppression,
            "mode": mode, "images": n_images, "detections": len(results), "warmup_images": 3,
            "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                           "mean": float(np.mean(lat))},
            "cpu": platform.processor(), "python": platform.python_version(),
            "note": "latency = detect() only, image array in, boxes out, CPU, one image at a time"}
    a.meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
