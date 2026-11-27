"""M3 data building blocks, following configs/attribute_policy_v1.json (frozen): crops and masked targets."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"]
GREY = 128
POLICY_PATH = Path(__file__).resolve().parents[3] / "configs" / "attribute_policy_v1.json"


def load_policy(path=POLICY_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mask_crop(image, mask, size=224):
    """Crop spec of the policy: tight mask bbox, grey outside the mask, grey padding to a square, resize."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = image[y0:y1, x0:x1].copy()
    patch[~mask[y0:y1, x0:x1]] = GREY
    h, w = patch.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), GREY, dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top:top + h, left:left + w] = patch
    return np.asarray(Image.fromarray(canvas).resize((size, size), Image.BILINEAR))


def attribute_targets(attribute_ids, class_name, policy):
    """Return (y, known): y[i] = 1 if attribute i is labelled, else 0; known[i] = 1 only where the attribute
    is applicable to the class. Not applicable -> known 0: masked out of the loss, predicted as UNKNOWN."""
    present = set(attribute_ids)
    y = np.array([1.0 if row["id"] in present else 0.0 for row in policy["attributes"]], dtype=np.float32)
    known = np.array([1.0 if class_name in row["applicable_classes"] else 0.0 for row in policy["attributes"]],
                     dtype=np.float32)
    return y, known
