"""Review statistics from a Studio session (audit log): correction rate and time between decisions.
usage: python scripts/studio_metrics.py --db artifacts/demo_c01/studio.db     (or --export export.json)
A 'correction' = a rejected or relabeled proposal. Time uses gaps between the FIRST decisions per item and ignores
pauses longer than --idle seconds. Small samples: report counts next to every rate."""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median


def compute(export: dict, idle_s: float = 60.0) -> dict:
    reviews = export["reviews"]
    by = Counter(r["decision"] for r in reviews)
    n = len(reviews)
    first: dict[str, datetime] = {}
    review_events = 0
    for e in sorted(export["events"], key=lambda e: e["ts"]):
        if e["kind"] != "review":
            continue
        review_events += 1
        p = e["payload"]
        if p.get("decision") in ("accepted", "relabeled", "rejected") and p["item_id"] not in first:
            first[p["item_id"]] = datetime.fromisoformat(e["ts"])
    times = sorted(first.values())
    active = [g for g in ((b - a).total_seconds() for a, b in itertools.pairwise(times)) if g <= idle_s]
    dups = Counter(d["decision"] for d in export.get("duplicates", []))

    def rate(k):
        return by[k] / n if n else None

    return {"items_decided": n, "accepted_as_proposed": by["accepted"], "relabeled": by["relabeled"],
            "rejected": by["rejected"], "correction_rate": ((by["relabeled"] + by["rejected"]) / n) if n else None,
            "relabel_rate": rate("relabeled"), "reject_rate": rate("rejected"),
            "duplicate_same": dups["same"], "duplicate_different": dups["different"],
            "review_events_total": review_events,
            "median_seconds_between_decisions": median(active) if active else None, "gaps_used": len(active)}


def load_db(path: Path) -> dict:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return {"reviews": [dict(r) for r in con.execute("SELECT * FROM reviews")],
            "duplicates": [dict(r) for r in con.execute("SELECT * FROM duplicates")],
            "events": [{"ts": r["ts"], "kind": r["kind"], "payload": json.loads(r["payload"])}
                       for r in con.execute("SELECT ts, kind, payload FROM events")]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path)
    ap.add_argument("--export", type=Path)
    ap.add_argument("--idle", type=float, default=60.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if bool(a.db) == bool(a.export):
        ap.error("give exactly one of --db or --export")
    data = load_db(a.db) if a.db else json.loads(a.export.read_text(encoding="utf-8"))
    res = compute(data, a.idle)
    for k, v in res.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())