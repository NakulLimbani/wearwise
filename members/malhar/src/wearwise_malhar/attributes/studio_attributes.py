"""Write <batch>/attributes.json for Studio from a processed batch folder (items.json + cutouts/).

Crop spec (attribute_policy_v1): tight mask bbox, outside-mask neutral grey (128,128,128), padded to a square
with the same grey, 224x224 bilinear. Studio cutouts are RGBA (alpha = garment mask, use alpha > 24).
status "unknown" = attribute does not apply to this class (policy v1), no probability.
status "predicted" = applicable and calibrated probability >= --threshold (default 0.8, the display threshold).
Temperature and model SHA-256 are read from the deployment config (temperature 1.31); contributor images stay local.
"""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image

from wearwise_malhar.attributes.data import load_policy
from wearwise_malhar.attributes.infer import load_model, logits_for_crops

GREY = 128
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_PATH = PACKAGE_ROOT / "configs" / "attribute_deploy_v1.json"


def crop_from_rgba(path, size=224, alpha_min=24):
    arr = np.asarray(Image.open(path).convert("RGBA"))
    mask = arr[..., 3] > alpha_min
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = np.full(arr[y0:y1, x0:x1, :3].shape, GREY, np.uint8)
    m = mask[y0:y1, x0:x1]
    rgb[m] = arr[y0:y1, x0:x1, :3][m]
    h, w = rgb.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), GREY, np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = rgb
    return np.asarray(Image.fromarray(sq).resize((size, size), Image.BILINEAR))


def applicable_map(policy):
    """class -> {attribute name: bool}. Fails loudly (prints keys) if the policy layout is not recognised."""
    names = [a["name"] for a in policy["attributes"]]
    for key in ("applicability", "applicable", "applies_to"):
        app = policy.get(key)
        if not isinstance(app, dict):
            continue
        out = {}
        for cls, val in app.items():
            if isinstance(val, dict):
                out[cls] = {n: bool(val.get(n, False)) for n in names}
            elif isinstance(val, list):
                out[cls] = {n: (n in val) for n in names}
        if out:
            return out
        # attribute -> classes layout
        out = {}
        for n in names:
            v = app.get(n)
            if isinstance(v, (list, dict)):
                for cls in (v if isinstance(v, list) else [c for c, ok in v.items() if ok]):
                    out.setdefault(cls, {x: False for x in names})[n] = True
        if out:
            return out
    for a in policy["attributes"]:
        for key in ("applicable_classes", "applies_to_classes"):
            if key in a:
                out = {}
                for b in policy["attributes"]:
                    for cls in b.get(key, []):
                        out.setdefault(cls, {x: False for x in names})[b["name"]] = True
                return out
    raise SystemExit("policy layout not recognised; top-level keys: " + ", ".join(policy)
                     + " | attribute keys: " + ", ".join(policy["attributes"][0]))


def verify_model_hash(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"model file does not exist: {path}")
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected)):
        raise ValueError("deployment config has an invalid model SHA-256")

    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual.lower() != expected.lower():
        raise ValueError(f"model SHA-256 mismatch: expected {expected}, got {actual}")


def validate_items(items, batch_root, app):
    if not isinstance(items, list) or not items:
        raise ValueError("items.json must contain a non-empty list")

    root = Path(batch_root).resolve()
    seen = set()
    validated = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"items.json entry {index} must be an object")

        item_id = item.get("item_id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"items.json entry {index} has no valid item_id")
        if item_id in seen:
            raise ValueError(f"duplicate item_id in items.json: {item_id}")
        seen.add(item_id)

        garment_class = item.get("garment_class")
        if not isinstance(garment_class, str) or garment_class not in app:
            raise ValueError(f"{item_id}: unknown garment_class {garment_class!r}")

        cutout = item.get("cutout")
        if not isinstance(cutout, str) or not cutout:
            raise ValueError(f"{item_id}: missing cutout path")
        windows_cutout_path = PureWindowsPath(cutout)
        if (Path(cutout).is_absolute() or windows_cutout_path.is_absolute()
                or windows_cutout_path.drive):
            raise ValueError(f"{item_id}: cutout path must be relative to the batch")
        cutout_path = Path(cutout.replace("\\", "/"))
        resolved_cutout = (root / cutout_path).resolve()
        try:
            resolved_cutout.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"{item_id}: cutout path escapes the batch directory") from exc
        if not resolved_cutout.is_file():
            raise FileNotFoundError(f"{item_id}: cutout does not exist: {resolved_cutout}")
        validated.append((item, resolved_cutout))
    return validated


def crops_for_items(validated):
    crops, items = [], []
    for item, path in validated:
        crop = crop_from_rgba(path)
        if crop is None:
            raise ValueError(f"{item['item_id']}: cutout has no usable alpha mask")
        crops.append(crop)
        items.append(item)
    return crops, items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="crops + applicability only, no model")
    args = ap.parse_args()

    if not 0 <= args.threshold <= 1:
        ap.error("--threshold must be between 0 and 1")

    policy = load_policy()
    names = [a["name"] for a in policy["attributes"]]
    app = applicable_map(policy)
    batch = args.batch.resolve()
    items = json.loads((batch / "items.json").read_text(encoding="utf-8"))
    validated = validate_items(items, batch, app)
    crops, valid_items = crops_for_items(validated)
    print(f"{len(items)} items, {len(crops)} usable crops")
    if args.dry_run:
        print("applicability classes:", sorted(app)); return

    deployment = json.loads(DEPLOY_PATH.read_text(encoding="utf-8"))
    verify_model_hash(args.model, deployment.get("sha256"))
    temperature = deployment.get("temperature")
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("deployment config has an invalid temperature")

    model = load_model(args.model, n_out=len(names), device="cpu")
    prob = 1 / (1 + np.exp(-logits_for_crops(model, crops) / temperature))
    out, shown = {}, 0
    for it, p in zip(valid_items, prob):
        cls = it["garment_class"]
        row = []
        for j, n in enumerate(names):
            if not app.get(cls, {}).get(n, False):
                row.append({"name": n, "status": "unknown"})
            elif p[j] >= args.threshold:
                row.append({"name": n, "probability": round(float(p[j]), 3), "status": "predicted"}); shown += 1
        out[it["item_id"]] = row
    path = args.out or args.batch / "attributes.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}: {len(out)} items, {shown} predicted tags at >= {args.threshold}")


if __name__ == "__main__":
    main()
