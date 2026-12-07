import io
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from wearwise_nakul.studio.upload import (
    JobStore,
    UploadStudioApp,
    make_upload_server,
    validate_image,
)

CLASSES = ["tops", "knitwear", "outerwear", "trousers", "shorts", "skirts", "dresses", "jumpsuits"]


def _png(size=(96, 96)):
    b = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(b, format="PNG")
    return b.getvalue()


class FakeProcessor:
    def __init__(self, batch):
        self.batch = batch

    def process(self, image, stem, display_name):
        (self.batch / "cutouts").mkdir(exist_ok=True)
        (self.batch / "cutouts" / f"{stem}-i00.png").write_bytes(b"png")
        item = {"item_id": f"{stem}-i00", "photo_id": stem, "garment_class": "tops", "score": 0.9,
                "box": [0, 0, 1, 1], "alternatives": [], "cutout": f"cutouts/{stem}-i00.png"}
        return {"photo": {"photo": display_name, "photo_id": stem, "status": "ok", "faces_redacted": 0, "items": 1},
                "items": [item]}

    def embed_cutouts(self, paths):
        out = np.zeros((len(paths), 4), np.float32)
        for k in range(len(paths)):
            out[k, k % 4] = 1.0
        return out


class BrokenProcessor(FakeProcessor):
    def process(self, image, stem, display_name):
        raise RuntimeError("face detector failed")


def _app(tmp_path, cls=FakeProcessor):
    (tmp_path / "items.json").write_text("[]")
    app = UploadStudioApp(tmp_path, processor=cls(tmp_path))
    app.start()
    return app


def _wait(app, n, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        done = [j for j in app.store.jobs() if j["status"] in ("done", "failed")]
        if len(done) >= n:
            return done
        time.sleep(0.05)
    raise AssertionError("jobs did not finish")


def test_validate_image_rules():
    assert validate_image(_png()) == (96, 96)
    for bad in (b"not an image", _png((9000, 64)), _png((32, 32))):
        with pytest.raises(ValueError):
            validate_image(bad)


def test_upload_is_processed_in_the_background_and_the_original_is_deleted(tmp_path):
    app = _app(tmp_path)
    try:
        app.submit_upload("My Photo!.png", _png())
        _wait(app, 1)
        st = app.state()
        assert len(st["items"]) == 1 and len(st["photos"]) == 1 and st["upload_enabled"] is True
        assert list(app.inbox.iterdir()) == []
        assert len(json.loads((tmp_path / "items.json").read_text())) == 1 and (tmp_path / "embeddings.npz").is_file()
        first = st["items"][0]["item_id"]
        app.submit_upload("second.png", _png())
        _wait(app, 2)
        items = app.state()["items"]
        assert len(items) == 2 and items[1]["suggestions"][0]["item_id"] == first
        assert items[1]["suggestions"][0]["similarity"] == 1.0 and items[1]["suggestions"][0]["rank"] == 1
    finally:
        app.stop()


def test_failed_job_stores_nothing_and_still_deletes_the_original(tmp_path):
    app = _app(tmp_path, BrokenProcessor)
    try:
        app.submit_upload("a.png", _png())
        job = _wait(app, 1)[0]
        assert job["status"] == "failed" and "face detector failed" in job["error"]
        assert list(app.inbox.iterdir()) == [] and app.state()["items"] == []
    finally:
        app.stop()


def test_unfinished_jobs_are_failed_on_restart(tmp_path):
    s = JobStore(tmp_path / "s.db", CLASSES, {})
    s.job_add("a.png")
    s.job_add("b.png")
    assert s.job_claim()["attempts"] == 1
    assert s.jobs_recover() == 2
    assert {j["status"] for j in s.jobs()} == {"failed"} and "interrupted" in s.jobs()[0]["error"]


def test_http_upload_requires_consent_and_validates(tmp_path):
    app = _app(tmp_path)
    srv = make_upload_server(app, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(data, consent=True):
        headers = {"Content-Type": "image/png", "X-Filename": "a.png"}
        if consent:
            headers["X-Upload-Consent"] = "confirmed"
        req = urllib.request.Request(base + "/api/upload", data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        assert post(_png(), consent=False)[0] == 400
        assert post(b"garbage")[0] == 400
        code, body = post(_png())
        assert code == 200 and body["result"]["job_id"] >= 1
        _wait(app, 1)
        jobs = json.loads(urllib.request.urlopen(base + "/api/jobs").read())["jobs"]
        assert jobs[0]["status"] == "done"
        assert len(json.loads(urllib.request.urlopen(base + "/api/state").read())["items"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()
        app.stop()