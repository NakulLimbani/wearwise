import json
import sqlite3
from collections import Counter

import pytest
from test_studio import CLASSES, _batch, _items

from wearwise_nakul.studio.app import StudioApp, display_cutout
from wearwise_nakul.studio.planner import daterange, look_problems, plan_days, to_ics
from wearwise_nakul.studio.store import Store

POOL = ([{"group_id": f"t{i}", "classes": ["tops"]} for i in range(3)]
        + [{"group_id": f"b{i}", "classes": ["trousers"]} for i in range(3)]
        + [{"group_id": "o0", "classes": ["outerwear"]}])
CLS = {g["group_id"]: g["classes"] for g in POOL}


def test_daterange_validation():
    assert daterange("2026-11-29", "2026-12-02") == ["2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02"]
    for bad in (("2026-12-02", "2026-11-29"), ("2026-01-01", "2028-01-01"), ("26-1-1", "2026-01-02")):
        with pytest.raises(ValueError):
            daterange(*bad)


def test_plan_days_is_deterministic_valid_and_unique():
    days = daterange("2026-12-01", "2026-12-06")
    a = plan_days(days, pool=POOL, seed=3, repeat_look_days=10, repeat_garment_days=1)
    assert a == plan_days(days, pool=POOL, seed=3, repeat_look_days=10, repeat_garment_days=1) and len(a) == 6
    assert all(not look_problems([CLS[g] for g in e["group_ids"]]) for e in a)
    assert len({tuple(sorted(e["group_ids"])) for e in a}) == 6


def test_next_day_avoids_yesterdays_garments():
    a, b = plan_days(daterange("2026-12-01", "2026-12-02"), pool=POOL, seed=5, repeat_look_days=10,
                     repeat_garment_days=1)
    assert not set(a["group_ids"]) & set(b["group_ids"])


def test_outerwear_every_n_days_and_empty_pool():
    days = daterange("2026-12-01", "2026-12-06")
    r = plan_days(days, pool=POOL, outerwear_every=3, repeat_look_days=0)
    assert ["o0" in e["group_ids"] for e in r] == [False, False, True, False, False, True]
    tops_only = [g for g in POOL if g["group_id"].startswith("t")]
    assert all("problem" in e for e in plan_days(days[:2], pool=tops_only))


def test_saved_source_rotates_and_respects_occasion():
    looks = [{"look_id": 1, "group_ids": ["t0", "b0"], "occasion": "work"},
             {"look_id": 2, "group_ids": ["t1", "b1"], "occasion": "casual"}]
    days = daterange("2026-12-01", "2026-12-04")
    r = plan_days(days, pool=POOL, source="saved", saved_looks=looks, repeat_look_days=0, repeat_garment_days=0)
    assert sorted(Counter(e["look_id"] for e in r).values()) == [2, 2]
    w = plan_days(days, pool=POOL, source="saved", saved_looks=looks, repeat_look_days=0,
                  occasion_for=lambda d: "work")
    assert {e["look_id"] for e in w} == {1} and not any(e["relaxed"] for e in w)
    f = plan_days(days, pool=POOL, source="saved", saved_looks=looks, repeat_look_days=0,
                  occasion_for=lambda d: "formal")
    assert all(e["relaxed"] for e in f)


def test_ics_export_escapes_and_lists_planned_days():
    ics = to_ics({"2026-12-01": {"look_id": 1, "note": ""}},
                 {1: {"title": "Work, smart; v2", "description": "tops + trousers"}}, now_utc="20261126T000000Z")
    assert "DTSTART;VALUE=DATE:20261201" in ics and "DTEND;VALUE=DATE:20261202" in ics
    assert "SUMMARY:WearWise: Work\\, smart\\; v2" in ics and ics.endswith("\r\n")


def test_display_cutout_prefers_flat_then_hanger_then_worn():
    by = {m: {"cutout": f"cutouts/{m}.png", "score": s} for m, s in
          [("C01_G01_worn_s1_001-i00", 0.99), ("C01_G01_hanger_s1_001-i00", 0.9), ("C01_G01_flat_s1_001-i00", 0.8)]}
    assert display_cutout(list(by), by).endswith("C01_G01_flat_s1_001-i00.png")
    del by["C01_G01_flat_s1_001-i00"]
    assert display_cutout(list(by), by).endswith("C01_G01_hanger_s1_001-i00.png")


def test_update_look_and_old_database_migration(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE looks(look_id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, "
                "item_ids TEXT NOT NULL, created_utc TEXT NOT NULL)")
    con.execute("INSERT INTO looks(title, item_ids, created_utc) VALUES ('old', '[\"p1-i00\"]', '2026-01-01')")
    con.commit()
    con.close()
    s = Store(db, CLASSES, {i["item_id"]: i for i in _items()})
    assert s.looks()[0]["occasion"] == "" and s.looks()[0]["source"] == "manual"
    s.update_look(1, "renamed", ["p1-i00", "p1-i01"], "work")
    assert s.looks()[0]["title"] == "renamed" and s.looks()[0]["occasion"] == "work"
    with pytest.raises(KeyError):
        s.update_look(99, "x", [], "")


def test_autofill_preview_and_apply(tmp_path):
    _batch(tmp_path)
    app = StudioApp(tmp_path)
    for i in ("p1-i00", "p2-i00", "p3-i00", "p1-i01"):
        app.store.review(i, "accept", None, True)
    body = {"start": "2099-01-01", "end": "2099-01-03", "mode": "empty", "source": "generate", "seed": 1,
            "repeat_look_days": 5, "repeat_garment_days": 0, "outerwear_every": 0}
    prev = app.autofill(body)
    assert prev["applied"] is False and prev["filled"] == 3 and app.store.plan() == {}
    done = app.autofill({**body, "apply": True})
    assert done["applied"] is True and len(app.store.plan()) == 3 and len(app.store.looks()) == 3
    assert app.autofill({**body, "apply": True})["filled"] == 0
    with pytest.raises(ValueError):
        app.autofill({**body, "mode": "everything"})

def _named_batch(tmp_path):
    (tmp_path / "cutouts").mkdir()
    rows = [("C01_G01_worn_s1_001-i00", "tops"), ("C01_G01_flat_s1_001-i00", "tops"),
            ("C01_G02_worn_s1_001-i00", "trousers")]
    items = [{"item_id": i, "photo_id": i.rsplit("-", 1)[0], "garment_class": c, "score": 0.9,
              "cutout": f"cutouts/{i}.png", "alternatives": [], "suggestions": []} for i, c in rows]
    (tmp_path / "items.json").write_text(json.dumps(items))
    return tmp_path


def test_worn_only_garments_are_flagged_partial_and_left_out_of_autofill(tmp_path):
    app = StudioApp(_named_batch(tmp_path))
    for i in ("C01_G01_worn_s1_001-i00", "C01_G01_flat_s1_001-i00", "C01_G02_worn_s1_001-i00"):
        app.store.review(i, "accept", None, True)
    app.store.duplicate("C01_G01_worn_s1_001-i00", "C01_G01_flat_s1_001-i00", "same")
    groups = {g["group_id"]: g for g in app.state()["wardrobe"]}
    assert groups["C01_G01_flat_s1_001-i00"]["partial"] is False
    assert groups["C01_G02_worn_s1_001-i00"]["partial"] is True
    body = {"start": "2099-01-01", "end": "2099-01-01", "source": "generate",
            "repeat_look_days": 0, "repeat_garment_days": 0}
    assert app.autofill(body)["filled"] == 0
    assert app.autofill({**body, "include_partial": True})["filled"] == 1
    app.autofill({**body, "include_partial": True, "apply": True})
    assert app.store.looks()[0]["title"] == "tops + trousers"

def test_outfit_engine_receives_wear_history(tmp_path):
    from datetime import date, timedelta

    _batch(tmp_path)
    seen = []
    app = StudioApp(tmp_path, outfit_engine=lambda w: seen.append(w) or [])
    for i in ("p1-i00", "p1-i01"):
        app.store.review(i, "accept", None, True)
    lid = app.save_look("x", ["p1-i00", "p1-i01"])["look_id"]
    app.outfits()
    assert all(e["last_worn_days"] is None and e["times_worn"] == 0 for e in seen[0])
    app.store.log_worn((date.today() - timedelta(days=3)).isoformat(), lid)
    app.outfits()
    assert {e["group_id"]: (e["last_worn_days"], e["times_worn"]) for e in seen[1]} == {
        "p1-i00": (3, 1), "p1-i01": (3, 1)}
    assert all(e["display_cutout"].endswith(".png") and e["partial"] is False for e in seen[1])