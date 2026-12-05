"""Write <batch>/attributes.json for Studio from a processed batch folder (items.json + cutouts/).

Crop spec (attribute_policy_v1): tight mask bbox, outside-mask neutral grey (128,128,128), padded to a square
with the same grey, 224x224 bilinear. Studio cutouts are RGBA (alpha = garment mask, use alpha > 24).
status "unknown" = attribute does not apply to this class (policy v1), no probability.
status "predicted" = applicable and calibrated probability >= --threshold (default 0.8, the display threshold).
Temperature is the frozen 1.31. Contributor images are read locally and never leave the machine.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from wearwise_malhar.attributes.data import load_policy
from wearwise_malhar.attributes.infer import load_model, logits_for_crops

TEMPERATURE = 1.31
GREY = 128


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="crops + applicability only, no model")
    args = ap.parse_args()

    policy = load_policy()
    names = [a["name"] for a in policy["attributes"]]
    app = applicable_map(policy)
    items = json.loads((args.batch / "items.json").read_text(encoding="utf-8"))
    crops, ids = [], []
    for it in items:
        c = crop_from_rgba(args.batch / it["cutout"])
        if c is not None:
            crops.append(c); ids.append(it)
    print(f"{len(items)} items, {len(crops)} usable crops")
    if args.dry_run:
        print("applicability classes:", sorted(app)); return
    model = load_model(args.model, n_out=len(names), device="cpu")
    prob = 1 / (1 + np.exp(-logits_for_crops(model, crops) / TEMPERATURE))
    out, shown = {}, 0
    for it, p in zip(ids, prob):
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
