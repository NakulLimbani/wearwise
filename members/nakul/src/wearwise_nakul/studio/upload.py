"""Live uploads for WearWise Studio: raw-bytes endpoint, SQLite job queue, one background worker.

Privacy rules: the original upload lives only in a hidden inbox folder until its job ends (success OR failure),
then it is deleted; it is never served and never copied into the batch. If the face detector is unavailable or
fails, the job fails and nothing from that photo is stored. Jobs interrupted by a restart are marked failed and
their originals purged (a retry would require keeping originals)."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image, ImageOps

from wearwise_nakul.studio.app import StudioApp, make_handler
from wearwise_nakul.studio.store import Conflict, Store, now

MAX_UPLOAD = 25 * 1024 * 1024
MIN_SIDE, MAX_SIDE = 64, 8000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_ATTEMPTS = 2

JOBS_DDL = """CREATE TABLE IF NOT EXISTS jobs(
  job_id INTEGER PRIMARY KEY AUTOINCREMENT,
  filename TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('queued','running','done','failed')),
  stage TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  attempts INTEGER NOT NULL DEFAULT 0,
  lease_until REAL NOT NULL DEFAULT 0,
  created_utc TEXT NOT NULL,
  finished_utc TEXT NOT NULL DEFAULT '',
  photo_id TEXT NOT NULL DEFAULT '',
  items INTEGER NOT NULL DEFAULT 0
)"""


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def validate_image(data: bytes) -> tuple[int, int]:
    if len(data) > MAX_UPLOAD:
        raise ValueError(f"file is larger than {MAX_UPLOAD // 1048576} MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, size = im.format, im.size
            im.verify()
    except Exception as exc:
        raise ValueError("not a readable image") from exc
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"unsupported format {fmt!r} (use JPEG, PNG or WEBP)")
    if max(size) > MAX_SIDE or min(size) < MIN_SIDE:
        raise ValueError(f"image sides must be between {MIN_SIDE} and {MAX_SIDE} px")
    return size


def safe_stem(job_id: int, filename: str) -> str:
    base = re.split(r"[\\/]", str(filename))[-1].rsplit(".", 1)[0]
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)[:40] or "photo"
    return f"up{job_id:04d}_{base}"


class JobStore(Store):
    def _migrate(self) -> None:
        super()._migrate()
        self._db.execute(JOBS_DDL)
        self._db.commit()

    def job_add(self, filename: str) -> int:
        with self._lock:
            cur = self._db.execute("INSERT INTO jobs(filename, status, created_utc) VALUES (?,?,?)",
                                   (filename, "queued", now()))
            self._log("upload", {"job_id": cur.lastrowid, "filename": filename})
            self._db.commit()
            return int(cur.lastrowid)

    def job_claim(self, lease_s: float = 600.0):
        t = time.time()
        with self._lock:
            row = self._db.execute("SELECT * FROM jobs WHERE status='queued' OR (status='running' AND lease_until < ?) "
                                   "ORDER BY job_id LIMIT 1", (t,)).fetchone()
            if row is None:
                return None
            self._db.execute("UPDATE jobs SET status='running', attempts=attempts+1, lease_until=?, stage='starting' "
                             "WHERE job_id=?", (t + lease_s, row["job_id"]))
            self._db.commit()
            d = dict(row)
            d["attempts"] += 1
            return d

    def job_stage(self, job_id: int, stage: str, lease_s: float = 600.0) -> None:
        with self._lock:
            self._db.execute("UPDATE jobs SET stage=?, lease_until=? WHERE job_id=?",
                             (stage, time.time() + lease_s, job_id))
            self._db.commit()

    def job_finish(self, job_id: int, *, ok: bool, error: str = "", photo_id: str = "", items: int = 0) -> None:
        with self._lock:
            self._db.execute("UPDATE jobs SET status=?, stage=?, error=?, photo_id=?, items=?, finished_utc=?, "
                             "lease_until=0 WHERE job_id=?",
                             ("done" if ok else "failed", "", error[:300], photo_id, items, now(), job_id))
            self._log("job_done" if ok else "job_failed", {"job_id": job_id, "items": items, "error": error[:120]})
            self._db.commit()

    def jobs(self, limit: int = 30) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT job_id, filename, status, stage, error, attempts, created_utc, "
                                    "finished_utc, photo_id, items FROM jobs ORDER BY job_id DESC LIMIT ?",
                                    (limit,)).fetchall()
        return [dict(r) for r in rows]

    def jobs_recover(self) -> int:
        msg = "interrupted: originals are not kept across restarts, please upload again"
        with self._lock:
            cur = self._db.execute("UPDATE jobs SET status='failed', stage=?, error=?, finished_utc=? "
                                   "WHERE status IN ('queued','running')", ("", msg, now()))
            self._db.commit()
            return cur.rowcount


class UploadStudioApp(StudioApp):
    store_class = JobStore

    def __init__(self, batch_dir, *, processor, **kw) -> None:
        super().__init__(batch_dir, **kw)
        self.processor = processor
        self.inbox = self.batch / ".inbox"
        self._reg_lock = threading.Lock()
        self._wake, self._stop = threading.Event(), threading.Event()
        self._emb: dict = {}
        f = self.batch / "embeddings.npz"
        if f.is_file():
            z = np.load(f, allow_pickle=False)
            self._emb = dict(zip([str(i) for i in z["ids"]], z["emb"], strict=True))
        self._thread = None

    def start(self) -> None:
        shutil.rmtree(self.inbox, ignore_errors=True)
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.store.jobs_recover()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def state(self) -> dict:
        s = super().state()
        s["upload_enabled"] = True
        return s

    def jobs_view(self) -> dict:
        return {"enabled": True, "jobs": self.store.jobs(30)}

    def submit_upload(self, filename: str, data: bytes) -> dict:
        validate_image(data)
        name = re.split(r"[\\/]", str(filename))[-1][:80] or "photo"
        self.inbox.mkdir(parents=True, exist_ok=True)
        job_id = self.store.job_add(name)
        (self.inbox / f"{job_id}.bin").write_bytes(data)
        self._wake.set()
        return {"job_id": job_id, "filename": name}

    def _worker(self) -> None:
        while not self._stop.is_set():
            job = self.store.job_claim()
            if job is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            jid, path = job["job_id"], self.inbox / f"{job['job_id']}.bin"
            try:
                if job["attempts"] > MAX_ATTEMPTS:
                    raise RuntimeError("gave up after repeated attempts")
                for _ in range(30):  # the file is written just after the job row
                    if path.is_file():
                        break
                    time.sleep(0.1)
                if not path.is_file():
                    raise RuntimeError("original no longer available (originals are not kept)")
                self.store.job_stage(jid, "reading")
                with Image.open(path) as im:
                    image = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                stem = safe_stem(jid, job["filename"])
                self.store.job_stage(jid, "privacy and segmentation")
                result = self.processor.process(image, stem, job["filename"])
                self.store.job_stage(jid, "indexing")
                n = self._register(result["photo"], result["items"])
                self.store.job_finish(jid, ok=True, photo_id=stem, items=n)
            except Exception as exc:  # any failure ends the job; the original is still deleted below
                self.store.job_finish(jid, ok=False, error=repr(exc))
            finally:
                try:
                    path.unlink()
                except OSError:
                    pass

    def _register(self, rec: dict, items: list[dict]) -> int:
        with self._reg_lock:
            existing = list(self.items_list)
            need = [i for i in existing if i["item_id"] not in self._emb] + list(items)
            if need:
                vecs = self.processor.embed_cutouts([self.batch / i["cutout"] for i in need])
                for it, v in zip(need, vecs, strict=True):
                    self._emb[it["item_id"]] = np.asarray(v, np.float32)
            if existing:
                mat = np.stack([self._emb[i["item_id"]] for i in existing])
                old_photo = np.array([i["photo_id"] for i in existing])
            new_items = []
            for it in items:
                sugg = []
                if existing:
                    sims = mat @ self._emb[it["item_id"]]
                    cand = np.nonzero(old_photo != it["photo_id"])[0]
                    order = cand[np.argsort(-sims[cand], kind="stable")][:3]
                    sugg = [{"item_id": existing[j]["item_id"],
                             "similarity": round(float(max(-1.0, min(1.0, sims[j]))), 3), "rank": r + 1}
                            for r, j in enumerate(order)]
                new_items.append({**it, "suggestions": sugg})
            # copy-on-write: readers iterating the old lists are unaffected
            self.items_list = self.items_list + new_items
            self.store.items = {**self.store.items, **{i["item_id"]: i for i in new_items}}
            self.photos = self.photos + [rec]
            _write_json_atomic(self.batch / "items.json", self.items_list)
            _write_json_atomic(self.batch / "pipeline_log.json", {"photos": self.photos})
            ids = list(self._emb)
            np.savez(self.batch / "embeddings.npz", ids=np.array(ids), emb=np.stack([self._emb[i] for i in ids]))
            return len(new_items)


def make_upload_handler(app: UploadStudioApp):
    Base = make_handler(app)

    class Handler(Base):
        def do_GET(self):
            if urlparse(self.path).path == "/api/jobs":
                return self._json(200, app.jobs_view())
            return super().do_GET()

        def do_POST(self):
            if urlparse(self.path).path != "/api/upload":
                return super().do_POST()
            if self.headers.get("X-Upload-Consent", "") != "confirmed":
                return self._json(400, {"error": "consent is required: confirm that you own the photos or have permission"})
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                return self._json(400, {"error": "bad content-length"})
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(413, {"error": f"file must be between 1 byte and {MAX_UPLOAD // 1048576} MB"})
            data = self.rfile.read(n)
            try:
                out = app.submit_upload(unquote(self.headers.get("X-Filename", "photo")), data)
            except Conflict as exc:
                return self._json(409, {"error": str(exc)})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            self._json(200, {"ok": True, "result": out})

    return Handler


def make_upload_server(app: UploadStudioApp, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_upload_handler(app))