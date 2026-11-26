"""SQLite store for review decisions. The product's safety rules are enforced here, not only in the UI."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews(
  item_id TEXT PRIMARY KEY,
  decision TEXT NOT NULL CHECK(decision IN ('accepted','rejected','relabeled')),
  garment_class TEXT NOT NULL,
  ownership_confirmed INTEGER NOT NULL,
  updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS duplicates(
  pair_id TEXT PRIMARY KEY,
  item_a TEXT NOT NULL,
  item_b TEXT NOT NULL,
  decision TEXT NOT NULL CHECK(decision IN ('same','different')),
  updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  kind TEXT NOT NULL,
  payload TEXT NOT NULL
);
"""
WARDROBE_SQL = "SELECT item_id FROM reviews WHERE decision IN ('accepted','relabeled') ORDER BY item_id"


class Conflict(Exception):
    """A well-formed request that violates a product rule (HTTP 409)."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pair_id(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def components(ids, edges) -> list[list[str]]:
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return [sorted(v) for _, v in sorted(groups.items())]


class Store:
    def __init__(self, path, classes, items: dict) -> None:
        self.classes = list(classes)
        self.items = items
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._db.commit()

    def _log(self, kind: str, payload: dict) -> None:
        self._db.execute("INSERT INTO events(ts, kind, payload) VALUES (?,?,?)", (now(), kind, json.dumps(payload)))

    def reviews(self) -> dict:
        with self._lock:
            return {r["item_id"]: dict(r) for r in self._db.execute("SELECT * FROM reviews")}

    def duplicates(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute("SELECT * FROM duplicates")]

    def events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT ts, kind, payload FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"ts": r["ts"], "kind": r["kind"], "payload": json.loads(r["payload"])} for r in rows]

    def groups(self) -> list[list[str]]:
        with self._lock:
            ids = [r["item_id"] for r in self._db.execute(WARDROBE_SQL)]
            edges = [(r["item_a"], r["item_b"]) for r in
                     self._db.execute("SELECT item_a, item_b FROM duplicates WHERE decision='same'")]
        return components(ids, edges)

    def review(self, item_id, action, garment_class=None, ownership_confirmed=False) -> dict:
        if item_id not in self.items:
            raise KeyError(f"unknown item {item_id!r}")
        model_class = self.items[item_id]["garment_class"]
        with self._lock:
            if action == "reset":
                self._db.execute("DELETE FROM reviews WHERE item_id=?", (item_id,))
                result = {"item_id": item_id, "decision": "pending", "garment_class": model_class,
                          "ownership_confirmed": False}
            elif action == "reject":
                self._db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)",
                                 (item_id, "rejected", model_class, 0, now()))
                result = {"item_id": item_id, "decision": "rejected", "garment_class": model_class,
                          "ownership_confirmed": False}
            elif action in ("accept", "relabel"):
                if not ownership_confirmed:
                    raise ValueError("confirm that this is your garment before accepting it")
                cls = garment_class or model_class
                if cls not in self.classes:
                    raise ValueError(f"unknown garment class {cls!r}")
                decision = "accepted" if cls == model_class else "relabeled"
                self._db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)",
                                 (item_id, decision, cls, 1, now()))
                result = {"item_id": item_id, "decision": decision, "garment_class": cls,
                          "ownership_confirmed": True}
            else:
                raise ValueError("action must be accept, relabel, reject or reset")
            self._log("review", {**result, "model_class": model_class})
            self._db.commit()
        return result

    def duplicate(self, item_a, item_b, decision) -> dict:
        for i in (item_a, item_b):
            if i not in self.items:
                raise KeyError(f"unknown item {i!r}")
        if item_a == item_b:
            raise ValueError("an item cannot be a duplicate of itself")
        if self.items[item_a]["photo_id"] == self.items[item_b]["photo_id"]:
            raise ValueError("two garments from the same photo cannot be the same garment")
        if decision not in ("same", "different", "reset"):
            raise ValueError("decision must be same, different or reset")
        pid = pair_id(item_a, item_b)
        with self._lock:
            wardrobe = {r["item_id"] for r in self._db.execute(WARDROBE_SQL)}
            if decision != "reset" and not {item_a, item_b} <= wardrobe:
                raise Conflict("accept both items first: only confirmed wardrobe items can be matched")
            if decision == "same":
                rows = self._db.execute("SELECT item_a, item_b, decision FROM duplicates WHERE pair_id != ?",
                                        (pid,)).fetchall()
                edges = [(r["item_a"], r["item_b"]) for r in rows if r["decision"] == "same"] + [(item_a, item_b)]
                comp = {}
                for k, members in enumerate(components(sorted(wardrobe), edges)):
                    for m in members:
                        comp[m] = k
                for r in rows:
                    ca = comp.get(r["item_a"])
                    if r["decision"] == "different" and ca is not None and ca == comp.get(r["item_b"]):
                        raise Conflict("this contradicts an earlier 'different' decision (matches are transitive)")
            if decision == "reset":
                self._db.execute("DELETE FROM duplicates WHERE pair_id=?", (pid,))
            else:
                a, b = sorted((item_a, item_b))
                self._db.execute("INSERT OR REPLACE INTO duplicates VALUES (?,?,?,?,?)", (pid, a, b, decision, now()))
            result = {"pair_id": pid, "decision": decision}
            self._log("duplicate", result)
            self._db.commit()
        return result

    def export(self) -> dict:
        return {"reviews": list(self.reviews().values()), "duplicates": self.duplicates(),
                "events": self.events(100000)}