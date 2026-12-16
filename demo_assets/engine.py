"""WearWise outfit engine: suggest(wardrobe) -> [{"title", "group_ids", "rationale"}].

Self-contained on purpose (stdlib + numpy + Pillow): Studio loads this file by path inside another environment.
Studio passes only CONFIRMED garment groups: {"group_id", "item_ids", "garment_class", "classes", "cutout_paths"}.
Optional key "last_worn_days" (int) enables the recency rule; groups with partial=True are skipped by default. This module only SUGGESTS: a suggestion is a plan,
never a worn event, and nothing is stored or read from studio.db.
Rules: slots (top + bottom, or one-piece, optional outer layer); colour harmony from the cutout's dominant colour
(k-means in Lab on the garment pixels, hue relations in HSV); warmth consistency; recency penalty; variety.
Not available without extra inputs: formality and weather (the wardrobe entries carry no attributes).
"""
from __future__ import annotations

import colorsys
import itertools

import numpy as np

SLOT = {"tops": "top", "knitwear": "top", "trousers": "bottom", "shorts": "bottom", "skirts": "bottom",
        "dresses": "one_piece", "jumpsuits": "one_piece", "outerwear": "outer"}
WARMTH = {"shorts": 1, "skirts": 2, "tops": 2, "dresses": 2, "jumpsuits": 2, "trousers": 3, "knitwear": 4,
          "outerwear": 5}
SINGULAR = {"tops": "top", "knitwear": "knitwear", "trousers": "trousers", "shorts": "shorts", "skirts": "skirt",
            "dresses": "dress", "jumpsuits": "jumpsuit", "outerwear": "outerwear"}
RECENT_DAYS = 7          # worn within this many days -> penalty
MAX_USES = 2             # one garment group appears in at most this many suggestions
HUE_NAMES = [(15, "red"), (40, "orange"), (70, "yellow"), (170, "green"), (200, "teal"), (260, "blue"),
             (300, "purple"), (345, "pink"), (361, "red")]


# ---------- colour ----------
def rgb_to_lab(rgb):
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = (c @ m.T) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def dominant_rgb(pixels, k=3, iterations=8):
    """Mean RGB of the largest k-means cluster (Lab space, deterministic start)."""
    if len(pixels) > 4000:
        pixels = pixels[np.linspace(0, len(pixels) - 1, 4000).astype(int)]
    lab = rgb_to_lab(pixels)
    order = np.argsort(lab[:, 0])
    centers = lab[order[np.linspace(0, len(order) - 1, k).astype(int)]]
    for _ in range(iterations):
        labels = np.argmin(((lab[:, None, :] - centers[None]) ** 2).sum(axis=2), axis=1)
        for j in range(k):
            if (labels == j).any():
                centers[j] = lab[labels == j].mean(axis=0)
    biggest = np.bincount(labels, minlength=k).argmax()
    return pixels[labels == biggest].mean(axis=0)


def describe_colour(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(float(x) / 255.0 for x in rgb))
    hue = h * 360.0
    if v < 0.2:
        name, neutral = "black", True
    elif s < 0.12:
        name, neutral = ("white" if v > 0.85 else "grey"), True
    elif s < 0.28 and 25 <= hue <= 60:
        name, neutral = "beige", True
    elif 200 <= hue <= 260 and v < 0.4:
        name, neutral = "navy", True
    else:
        name, neutral = next(n for limit, n in HUE_NAMES if hue < limit), False
    return {"name": name, "hue": hue, "sat": s, "val": v, "neutral": neutral}


def cutout_colour(paths):
    """Dominant colour of the first readable cutout (garment pixels only), or None."""
    try:
        from PIL import Image
    except ImportError:
        return None
    for p in paths or []:
        try:
            with Image.open(p) as img:
                arr = np.asarray(img.convert("RGBA"))
        except (OSError, ValueError):
            continue
        pixels = arr[arr[..., 3] > 0][:, :3]
        if len(pixels) >= 20:
            return describe_colour(dominant_rgb(pixels))
    return None


def pair_harmony(a, b):
    if a is None or b is None:
        return 0.5, "colour unknown"
    if a["neutral"] or b["neutral"]:
        return 0.9, "neutral pairing"
    d = abs(a["hue"] - b["hue"])
    d = min(d, 360 - d)
    if d <= 30:
        return 0.85, "analogous colours"
    if d >= 150:
        return 0.8, "complementary colours"
    if 105 <= d <= 135:
        return 0.6, "triadic colours"
    return 0.35, "contrasting colours"


# ---------- candidates and scoring ----------
def _entry(e):
    cls = str(e.get("garment_class", "")).lower()
    return {"group_id": e["group_id"], "cls": cls, "slot": SLOT.get(cls), "colour": cutout_colour(e.get("cutout_paths")),
            "last_worn_days": e.get("last_worn_days")}


def _score(pieces):
    base = [p for p in pieces if p["slot"] != "outer"]
    outer = [p for p in pieces if p["slot"] == "outer"]
    pairs = list(itertools.combinations(pieces, 2)) or []
    harmonies = [pair_harmony(a["colour"], b["colour"]) for a, b in pairs] or [(0.8, "single piece, nothing to pair")]
    harmony = sum(h for h, _ in harmonies) / len(harmonies)
    warm = [WARMTH[p["cls"]] for p in base]
    consistency = 1.0 - (max(warm) - min(warm)) / 4.0
    penalty = 0.15 if outer and any(p["cls"] == "shorts" for p in base) else 0.0
    recent = [p for p in pieces if p["last_worn_days"] is not None and p["last_worn_days"] < RECENT_DAYS]
    recency = sum(0.3 * (1 - p["last_worn_days"] / RECENT_DAYS) for p in recent)
    score = 0.6 * harmony + 0.4 * consistency - penalty - recency
    return score, harmonies[0][1], consistency, recent


def _title(pieces):
    def label(p):
        name = SINGULAR[p["cls"]]
        return f"{p['colour']['name']} {name}" if p["colour"] else name
    base = " + ".join(label(p) for p in pieces if p["slot"] != "outer")
    outer = [label(p) for p in pieces if p["slot"] == "outer"]
    return (base + (" with " + outer[0] if outer else "")).capitalize()


def _rationale(pieces, reason, consistency, recent):
    parts = [f"{p['slot'].replace('_', ' ')}: {p['colour']['name'] + ' ' if p['colour'] else ''}{SINGULAR[p['cls']]}"
             for p in pieces]
    warm = "warmth levels are consistent" if consistency >= 0.75 else "warmth levels differ"
    text = f"{'; '.join(parts)}. Colours: {reason}. {warm.capitalize()}."
    if recent:
        text += f" Worn within the last {RECENT_DAYS} days: {', '.join(SINGULAR[p['cls']] for p in recent)} (ranked lower)."
    return text


def candidates(items):
    tops = [i for i in items if i["slot"] == "top"]
    bottoms = [i for i in items if i["slot"] == "bottom"]
    ones = [i for i in items if i["slot"] == "one_piece"]
    outers = [i for i in items if i["slot"] == "outer"]
    bases = [[t, b] for t in tops for b in bottoms] + [[o] for o in ones]
    for base in bases:
        yield base
        for outer in outers:
            yield base + [outer]


def suggest(wardrobe, max_suggestions: int = 5, include_partial: bool = False):
    """Return up to max_suggestions distinct outfits, best first. Empty list if nothing valid can be built.

    Groups flagged partial=True (only worn views, may be cut off) are skipped unless include_partial is True.
    """
    items = [_entry(e) for e in wardrobe if e.get("group_id") is not None and (include_partial or not e.get("partial"))]
    items = [i for i in items if i["slot"] is not None]
    scored = []
    for pieces in candidates(items):
        score, reason, consistency, recent = _score(pieces)
        ids = [p["group_id"] for p in pieces]
        scored.append((score, sorted(map(str, ids)), pieces, reason, consistency, recent))
    scored.sort(key=lambda s: (-s[0], s[1]))
    uses, chosen, seen_bases = {}, [], set()
    for score, key, pieces, reason, consistency, recent in scored:
        ids = [p["group_id"] for p in pieces]
        base = tuple(sorted(str(p["group_id"]) for p in pieces if p["slot"] != "outer"))
        if base in seen_bases or any(uses.get(i, 0) >= MAX_USES for i in ids):
            continue                      # one suggestion per base outfit: the best variant (with or without outer layer)
        seen_bases.add(base)
        for i in ids:
            uses[i] = uses.get(i, 0) + 1
        chosen.append({"title": _title(pieces), "group_ids": ids,
                       "rationale": _rationale(pieces, reason, consistency, recent)})
        if len(chosen) == max_suggestions:
            break
    return chosen


def validate(suggestions, wardrobe):
    """Problems found in suggestions (empty list = valid): unknown ids, duplicates inside one outfit, empty outfits."""
    known = {e["group_id"] for e in wardrobe}
    problems = []
    for s in suggestions:
        ids = s["group_ids"]
        if not ids:
            problems.append(f"{s['title']}: no garments")
        if len(set(ids)) != len(ids):
            problems.append(f"{s['title']}: a garment appears twice")
        problems += [f"{s['title']}: unknown group {i}" for i in ids if i not in known]
    return problems


if __name__ == "__main__":
    demo = [{"group_id": "g1", "garment_class": "tops", "cutout_paths": []},
            {"group_id": "g2", "garment_class": "trousers", "cutout_paths": []}]
    for s in suggest(demo):
        print(s)
