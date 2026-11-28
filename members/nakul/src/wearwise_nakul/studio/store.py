"""SQLite store for review decisions, looks, plans and wear logs. Product rules are enforced here, not only in the UI."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone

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
CREATE TABLE IF NOT EXISTS looks(
  look_id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  item_ids TEXT NOT NULL,
  created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plan(
  day TEXT PRIMARY KEY,
  look_id INTEGER NOT NULL,
  note TEXT NOT NULL,
  updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS worn(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  day TEXT NOT NULL,
  look_id INTEGER NOT NULL,
  logged_utc TEXT NOT NULL
);
"""
WARDROBE_SQL = "SELECT item_id FROM reviews WHERE decision IN ('accepted','relabeled') ORDER BY item_id"


class Conflict(Exception):
    """A well-formed request that violates a product rule (HTTP 409)."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pair_id(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def _parse_day(day) -> date:
    try:
        return datetime.strptime(str(day), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("day must look like YYYY-MM-DD") from exc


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
        self._migrate()

    def _migrate(self) -> None:
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(looks)")}
        if "occasion" not in cols:
            self._db.execute("ALTER TABLE looks ADD COLUMN occasion TEXT NOT NULL DEFAULT ''")
        if "source" not in cols:
            self._db.execute("ALTER TABLE looks ADD COLUMN source TEXT NOT NULL DEFAULT 'manual'")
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
        if action == "reset":
            target = None
        elif action == "reject":
            target = ("rejected", model_class, 0)
        elif action in ("accept", "relabel"):
            if not ownership_confirmed:
                raise ValueError("confirm that this is your garment before accepting it")
            cls = garment_class or model_class
            if cls not in self.classes:
                raise ValueError(f"unknown garment class {cls!r}")
            target = ("accepted" if cls == model_class else "relabeled", cls, 1)
        else:
            raise ValueError("action must be accept, relabel, reject or reset")
        with self._lock:
            row = self._db.execute("SELECT decision, garment_class, ownership_confirmed FROM reviews WHERE item_id=?",
                                   (item_id,)).fetchone()
            current = None if row is None else (row["decision"], row["garment_class"], row["ownership_confirmed"])
            result = {"item_id": item_id, "decision": target[0] if target else "pending",
                      "garment_class": target[1] if target else model_class,
                      "ownership_confirmed": bool(target and target[2])}
            if current == target:
                return {**result, "noop": True}  # a repeated identical decision is not logged
            if target is None:
                self._db.execute("DELETE FROM reviews WHERE item_id=?", (item_id,))
            else:
                self._db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)", (item_id, *target, now()))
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
            existing = self._db.execute("SELECT decision FROM duplicates WHERE pair_id=?", (pid,)).fetchone()
            if (existing["decision"] if existing else None) == (None if decision == "reset" else decision):
                return {"pair_id": pid, "decision": decision, "noop": True}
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

    # looks, plan and wear log ------------------------------------------------------------------
    def add_look(self, title: str, item_ids: list[str], occasion: str = "", source: str = "manual") -> dict:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO looks(title, item_ids, created_utc, occasion, source) VALUES (?,?,?,?,?)",
                (title, json.dumps(item_ids), now(), occasion, source))
            self._log("look", {"look_id": cur.lastrowid, "title": title, "item_ids": item_ids, "occasion": occasion})
            self._db.commit()
            return {"look_id": cur.lastrowid}

    def delete_look(self, look_id: int) -> dict:
        with self._lock:
            if self._db.execute("SELECT 1 FROM looks WHERE look_id=?", (look_id,)).fetchone() is None:
                raise KeyError(f"unknown look {look_id!r}")
            self._db.execute("DELETE FROM looks WHERE look_id=?", (look_id,))
            self._db.execute("DELETE FROM plan WHERE look_id=?", (look_id,))
            self._log("look_deleted", {"look_id": look_id})
            self._db.commit()
        return {"look_id": look_id, "deleted": True}

    def looks(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM looks ORDER BY look_id").fetchall()
        return [{"look_id": r["look_id"], "title": r["title"], "item_ids": json.loads(r["item_ids"]),
                 "created_utc": r["created_utc"], "occasion": r["occasion"], "source": r["source"]} for r in rows]

    def update_look(self, look_id: int, title: str, item_ids: list[str], occasion: str = "") -> dict:
        with self._lock:
            cur = self._db.execute("UPDATE looks SET title=?, item_ids=?, occasion=? WHERE look_id=?",
                                   (title, json.dumps(item_ids), occasion, look_id))
            if cur.rowcount == 0:
                raise KeyError(f"unknown look {look_id!r}")
            self._log("look_updated", {"look_id": look_id, "title": title, "item_ids": item_ids})
            self._db.commit()
        return {"look_id": look_id}

    def apply_plan(self, entries: list[dict]) -> dict:
        """entries: {"day", "look_id"} or {"day", "new_look": {"title", "item_ids", "occasion"}}; one transaction."""
        with self._lock:
            made = 0
            for e in entries:
                lid = e.get("look_id")
                if lid is None:
                    nl = e["new_look"]
                    cur = self._db.execute(
                        "INSERT INTO looks(title, item_ids, created_utc, occasion, source) VALUES (?,?,?,?,?)",
                        (nl["title"], json.dumps(nl["item_ids"]), now(), nl.get("occasion", ""), "auto"))
                    lid, made = cur.lastrowid, made + 1
                self._db.execute("INSERT OR REPLACE INTO plan VALUES (?,?,?,?)", (e["day"], int(lid), "", now()))
            self._log("autofill", {"days": len(entries), "new_looks": made})
            self._db.commit()
        return {"planned": len(entries), "new_looks": made}

    def clear_plan(self, days: list[str]) -> dict:
        with self._lock:
            self._db.executemany("DELETE FROM plan WHERE day=?", [(d,) for d in days])
            self._log("plan_cleared", {"days": len(days)})
            self._db.commit()
        return {"cleared": len(days)}

    def plan(self) -> dict:
        with self._lock:
            return {r["day"]: {"look_id": r["look_id"], "note": r["note"]}
                    for r in self._db.execute("SELECT * FROM plan")}

    def worn(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT day, look_id, logged_utc FROM worn ORDER BY id DESC LIMIT ?",
                                    (limit,)).fetchall()
        return [dict(r) for r in rows]

    def set_plan(self, day, look_id, note: str = "") -> dict:
        d = _parse_day(day).isoformat()
        with self._lock:
            if look_id is None:
                self._db.execute("DELETE FROM plan WHERE day=?", (d,))
            else:
                if self._db.execute("SELECT 1 FROM looks WHERE look_id=?", (look_id,)).fetchone() is None:
                    raise KeyError(f"unknown look {look_id!r}")
                self._db.execute("INSERT OR REPLACE INTO plan VALUES (?,?,?,?)", (d, int(look_id), str(note)[:200], now()))
            self._log("plan", {"day": d, "look_id": look_id})
            self._db.commit()
        return {"day": d, "look_id": look_id}

    def log_worn(self, day, look_id) -> dict:
        d = _parse_day(day)
        if d > datetime.now(timezone.utc).date() + timedelta(days=1):  # one day of tolerance for time zones
            raise ValueError("a future day cannot be logged as worn (a plan is not a worn event)")
        with self._lock:
            if look_id is None or self._db.execute("SELECT 1 FROM looks WHERE look_id=?", (look_id,)).fetchone() is None:
                raise KeyError(f"unknown look {look_id!r}")
            self._db.execute("INSERT INTO worn(day, look_id, logged_utc) VALUES (?,?,?)", (d.isoformat(), int(look_id), now()))
            self._log("worn", {"day": d.isoformat(), "look_id": look_id})
            self._db.commit()
        return {"day": d.isoformat(), "look_id": look_id}

    def export(self) -> dict:
        return {"reviews": list(self.reviews().values()), "duplicates": self.duplicates(),
                "looks": self.looks(), "plan": self.plan(), "worn": self.worn(100000),
                "events": self.events(100000)}