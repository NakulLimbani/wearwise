import json
import threading
import urllib.error
import urllib.request

import pytest

from wearwise_nakul.studio.app import StudioApp, make_server
from wearwise_nakul.studio.store import Conflict, Store, components

CLASSES = ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"]


def _items():
    def mk(i, p, c):
        return {"item_id": i, "photo_id": p, "garment_class": c, "score": 0.9, "cutout": f"cutouts/{i}.png",
                "alternatives": [], "suggestions": []}
    return [mk("p1-i00", "p1", "tops"), mk("p2-i00", "p2", "tops"), mk("p3-i00", "p3", "tops"),
            mk("p1-i01", "p1", "trousers")]


def test_components_union_find():
    assert components(["a", "b", "c"], [("a", "b")]) == [["a", "b"], ["c"]]


def test_review_rules(tmp_path):
    s = Store(tmp_path / "s.db", CLASSES, {i["item_id"]: i for i in _items()})
    with pytest.raises(ValueError):
        s.review("p1-i00", "accept")
    with pytest.raises(ValueError):
        s.review("p1-i00", "relabel", "capes", True)
    with pytest.raises(KeyError):
        s.review("nope", "reject")
    assert s.review("p1-i00", "accept", None, True)["decision"] == "accepted"
    assert s.review("p2-i00", "relabel", "knitwear", True)["decision"] == "relabeled"
    assert s.review("p3-i00", "reject")["decision"] == "rejected"
    s.review("p3-i00", "reset")
    assert "p3-i00" not in s.reviews() and len(s.events()) == 4


def test_duplicate_rules(tmp_path):
    s = Store(tmp_path / "s.db", CLASSES, {i["item_id"]: i for i in _items()})
    with pytest.raises(Conflict):
        s.duplicate("p1-i00", "p2-i00", "same")
    for i in ("p1-i00", "p2-i00", "p3-i00", "p1-i01"):
        s.review(i, "accept", None, True)
    with pytest.raises(ValueError):
        s.duplicate("p1-i00", "p1-i01", "same")
    s.duplicate("p1-i00", "p2-i00", "same")
    s.duplicate("p2-i00", "p3-i00", "different")
    with pytest.raises(Conflict):
        s.duplicate("p1-i00", "p3-i00", "same")
    assert s.groups() == [["p1-i00", "p2-i00"], ["p1-i01"], ["p3-i00"]]
    s.review("p2-i00", "reject")
    assert s.groups() == [["p1-i00"], ["p1-i01"], ["p3-i00"]]


def _batch(tmp_path):
    (tmp_path / "cutouts").mkdir()
    (tmp_path / "cutouts" / "p1-i00.png").write_bytes(b"png")
    (tmp_path / "items.json").write_text(json.dumps(_items()))
    (tmp_path / "pipeline_log.json").write_text(json.dumps(
        {"photos": [{"photo": "p1.jpg", "photo_id": "p1", "status": "ok", "faces_redacted": 1}]}))


def test_http_flow_and_file_safety(tmp_path):
    _batch(tmp_path)
    srv = make_server(StudioApp(tmp_path), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, obj, ctype="application/json"):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), headers={"Content-Type": ctype},
                                     method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        assert post("/api/review", {"item_id": "p1-i00", "action": "accept"})[0] == 400
        assert post("/api/review", {"item_id": "p1-i00", "action": "accept"}, "text/plain")[0] == 415
        assert post("/api/review", {"item_id": "p1-i00", "action": "accept", "ownership_confirmed": True})[0] == 200
        st = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert st["stats"]["accepted"] == 1 and st["wardrobe"][0]["members"] == ["p1-i00"]
        assert urllib.request.urlopen(base + "/files/cutouts/p1-i00.png").read() == b"png"
        for bad in ("/files/items.json", "/files/cutouts/../items.json", "/files/studio.db"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 404
        assert json.loads(urllib.request.urlopen(base + "/api/outfits").read())["status"] == "unavailable"
    finally:
        srv.shutdown()
        srv.server_close()


def test_outfit_engine_output_is_validated(tmp_path):
    _batch(tmp_path)

    def engine(wardrobe):
        return [{"title": "ok", "group_ids": [wardrobe[0]["group_id"]], "rationale": "r"},
                {"title": "uses an unconfirmed item", "group_ids": ["p9-i00"]}]

    app = StudioApp(tmp_path, outfit_engine=engine)
    app.store.review("p1-i00", "accept", None, True)
    out = app.outfits()
    assert out["status"] == "available" and len(out["outfits"]) == 1 and out["dropped_invalid"] == 1