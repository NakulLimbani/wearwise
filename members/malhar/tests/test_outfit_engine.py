import numpy as np
from PIL import Image

from wearwise_malhar.outfits import engine


def cutout(path, rgb):
    arr = np.zeros((40, 40, 4), np.uint8)
    arr[10:30, 10:30] = (*rgb, 255)                        # garment pixels; the transparent border must be ignored
    Image.fromarray(arr, "RGBA").save(path)
    return str(path)


def entry(gid, cls, path=None, **extra):
    return {"group_id": gid, "item_ids": [gid + "-i"], "garment_class": cls, "classes": [cls],
            "cutout_paths": [path] if path else [], **extra}


def test_dominant_colour_ignores_transparent_pixels(tmp_path):
    red = engine.cutout_colour([cutout(tmp_path / "r.png", (200, 20, 20))])
    assert red["name"] == "red" and not red["neutral"]
    black = engine.cutout_colour([cutout(tmp_path / "k.png", (10, 10, 10))])
    assert black["name"] == "black" and black["neutral"]
    assert engine.cutout_colour([str(tmp_path / "missing.png")]) is None


def test_harmony_rules():
    red, orange = engine.describe_colour((200, 20, 20)), engine.describe_colour((220, 110, 20))
    cyan, black = engine.describe_colour((20, 190, 190)), engine.describe_colour((10, 10, 10))
    green = engine.describe_colour((20, 160, 40))
    assert engine.pair_harmony(red, black)[0] > engine.pair_harmony(red, green)[0]
    assert engine.pair_harmony(red, black)[1] == "neutral pairing"
    assert engine.pair_harmony(red, orange)[1] == "analogous colours"
    assert engine.pair_harmony(red, cyan)[1] == "complementary colours"
    assert engine.pair_harmony(red, green)[1] == "triadic colours"        # about 129 degrees apart
    assert engine.pair_harmony(None, red)[1] == "colour unknown"


def test_slots_are_respected_and_ids_exist():
    wardrobe = [entry("t1", "tops"), entry("t2", "knitwear"), entry("b1", "trousers"), entry("b2", "skirts"),
                entry("d1", "dresses"), entry("o1", "outerwear"), entry("x1", "mystery")]
    out = engine.suggest(wardrobe, max_suggestions=20)
    assert out and engine.validate(out, wardrobe) == []
    slot_of = {e["group_id"]: engine.SLOT.get(e["garment_class"]) for e in wardrobe}
    for s in out:
        slots = [slot_of[g] for g in s["group_ids"]]
        assert "x1" not in s["group_ids"]
        assert slots.count("bottom") <= 1 and slots.count("top") <= 1 and slots.count("outer") <= 1
        assert ("one_piece" in slots) == (slots.count("top") + slots.count("bottom") == 0)
        assert set(s) == {"title", "group_ids", "rationale"}


def test_warmth_and_recency_change_the_ranking(tmp_path):
    grey = cutout(tmp_path / "g.png", (120, 120, 120))
    base = [entry("sh", "shorts", grey), entry("tp", "tops", grey), entry("kn", "knitwear", grey)]
    first = engine.suggest(base, max_suggestions=1)[0]
    assert first["group_ids"] == ["tp", "sh"]              # shorts + knitwear are inconsistent in warmth
    worn = [entry("sh", "shorts", grey), entry("tp", "tops", grey, last_worn_days=0), entry("kn", "knitwear", grey)]
    assert engine.suggest(worn, max_suggestions=1)[0]["group_ids"] == ["kn", "sh"]   # recency outweighs the warmth gap here


def test_nothing_valid_gives_no_suggestions_and_output_is_deterministic():
    assert engine.suggest([]) == []
    assert engine.suggest([entry("t1", "tops")]) == []
    wardrobe = [entry("t1", "tops"), entry("b1", "trousers"), entry("b2", "shorts")]
    assert engine.suggest(wardrobe) == engine.suggest(wardrobe)


def test_a_garment_is_not_overused():
    wardrobe = [entry("t1", "tops")] + [entry(f"b{i}", "trousers") for i in range(5)]
    out = engine.suggest(wardrobe, max_suggestions=5)
    assert sum("t1" in s["group_ids"] for s in out) <= engine.MAX_USES


def test_one_suggestion_per_base_outfit_and_singular_titles(tmp_path):
    grey = cutout(tmp_path / "g.png", (120, 120, 120))
    wardrobe = [entry("d1", "dresses", grey), entry("o1", "outerwear", grey), entry("t1", "tops", grey),
                entry("s1", "skirts", grey)]
    out = engine.suggest(wardrobe, max_suggestions=10)
    bases = [tuple(sorted(g for g in s["group_ids"] if g != "o1")) for s in out]
    assert len(bases) == len(set(bases))                   # no "dress" and "dress with outerwear" as two suggestions
    assert all("dresses" not in s["title"].lower() and "skirts" not in s["title"].lower() for s in out)
