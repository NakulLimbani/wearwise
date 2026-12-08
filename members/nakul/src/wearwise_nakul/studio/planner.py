"""Deterministic outfit planner for the calendar. It rotates garments so nothing repeats too soon.
No ML and no style claims: it only enforces structure (look_problems) and the spacing rules the user chose."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from datetime import date, datetime, timedelta, timezone

SLOT_OF = {"tops": "top", "knitwear": "top", "outerwear": "outer", "trousers": "bottom", "shorts": "bottom",
           "skirts": "bottom", "dresses": "full", "jumpsuits": "full"}
NEVER = 999


def look_problems(classes: list[list[str]]) -> list[str]:
    """Structural rules for a look. classes: for each chosen garment, the list of its classes."""
    slots = []
    for cs in classes:
        slot = SLOT_OF.get(cs[0]) if cs else None
        if slot is None:
            return ["unknown garment class"]
        slots.append(slot)
    problems = [f"more than one {s}" for s in sorted(set(slots)) if slots.count(s) > 1]
    present = set(slots)
    if "full" in present and ({"top", "bottom"} & present):
        problems.append("a dress or jumpsuit cannot be combined with a separate top or bottom")
    if not ("full" in present or {"top", "bottom"} <= present):
        problems.append("a look needs a dress/jumpsuit or a top and a bottom")
    return problems


def daterange(start, end, max_days: int = 400) -> list[str]:
    try:
        a = datetime.strptime(str(start), "%Y-%m-%d").date()
        b = datetime.strptime(str(end), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("dates must look like YYYY-MM-DD") from exc
    if b < a:
        raise ValueError("the end date is before the start date")
    n = (b - a).days + 1
    if n > max_days:
        raise ValueError(f"range too long ({n} days; maximum {max_days})")
    return [(a + timedelta(days=i)).isoformat() for i in range(n)]


def _ord(day: str) -> int:
    return datetime.strptime(day, "%Y-%m-%d").date().toordinal()


def _gap(uses: dict, key, o: int) -> int:
    xs = uses.get(key)
    return NEVER if not xs else min(abs(o - x) for x in xs)


def _score(ids, o, uses, counts, repeat_garment_days, rng) -> float:
    s = 0.0
    for g in ids:
        gap = _gap(uses, g, o)
        s += min(gap, 30)
        if gap <= repeat_garment_days:
            s -= 100.0
        s -= 0.5 * counts[g]
    return s + rng.random() * 0.01


def plan_days(days, *, pool, source="generate", saved_looks=(), uses=None, look_uses=None, repeat_look_days=4,
              repeat_garment_days=2, outerwear_every=0, seed=0, occasion_for=None, max_pairs=300) -> list[dict]:
    """pool: [{"group_id", "classes"}]; saved_looks: [{"look_id", "group_ids", "occasion"}];
    uses: group_id -> ordinals of earlier use; look_uses: sorted tuple of group ids -> ordinals."""
    rng = random.Random(seed)
    uses = {k: list(v) for k, v in (uses or {}).items()}
    look_uses = {k: list(v) for k, v in (look_uses or {}).items()}
    counts: Counter = Counter()
    by_slot: dict[str, list[str]] = {s: [] for s in ("top", "bottom", "outer", "full")}
    for g in pool:
        slot = SLOT_OF.get(g["classes"][0]) if g["classes"] else None
        if slot:
            by_slot[slot].append(g["group_id"])
    out: list[dict] = []
    for i, day in enumerate(days):
        o = _ord(day)
        occ = (occasion_for(day) if occasion_for else None) or ""
        relaxed = False
        if source == "saved":
            cands = [(lk["look_id"], list(lk["group_ids"])) for lk in saved_looks
                     if not occ or lk.get("occasion") == occ]
            if not cands and occ:
                cands = [(lk["look_id"], list(lk["group_ids"])) for lk in saved_looks]
                relaxed = True
        else:
            cands = [(None, [g]) for g in by_slot["full"]]
            if by_slot["top"] and by_slot["bottom"]:
                pairs = list(itertools.product(by_slot["top"], by_slot["bottom"]))
                if len(pairs) > max_pairs:
                    pairs = rng.sample(pairs, max_pairs)
                cands += [(None, [t, b]) for t, b in pairs]
            if outerwear_every and by_slot["outer"] and i % outerwear_every == outerwear_every - 1:
                outs = sorted(by_slot["outer"], key=lambda g: -_gap(uses, g, o))[:2]
                cands = [(lid, ids + [x]) for lid, ids in cands for x in outs]
        if not cands:
            out.append({"day": day, "problem": "no garments available for a valid look"})
            continue
        strict = [c for c in cands if _gap(look_uses, tuple(sorted(c[1])), o) > repeat_look_days]
        if not strict:
            relaxed = True
        eligible = strict or cands

        if source == "saved":
            best = max(
                eligible,
                key=lambda c: _score(
                    c[1], o, uses, counts, repeat_garment_days, rng
                ),
            )
        else:
            ranked = sorted(
                eligible,
                key=lambda c: _score(
                    c[1], o, uses, counts, repeat_garment_days, rng
                ),
                reverse=True,
            )
            best = rng.choice(ranked[:min(5, len(ranked))])
        lid, ids = best
        for g in ids:
            uses.setdefault(g, []).append(o)
            counts[g] += 1
        look_uses.setdefault(tuple(sorted(ids)), []).append(o)
        out.append({"day": day, "look_id": lid, "group_ids": ids, "occasion": occ, "relaxed": relaxed})
    return out


def _esc(s) -> str:
    return str(s).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def to_ics(plan: dict, looks: dict, now_utc: str | None = None) -> str:
    """iCalendar export: all-day events with the look's title and its garment classes (no images, no ids)."""
    stamp = now_utc or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//WearWise Studio//EN", "CALSCALE:GREGORIAN"]
    for day in sorted(plan):
        look = looks.get(plan[day]["look_id"])
        if not look:
            continue
        nxt = (date.fromisoformat(day) + timedelta(days=1)).strftime("%Y%m%d")
        lines += ["BEGIN:VEVENT", f"UID:wearwise-{day}@studio.local", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{day.replace('-', '')}", f"DTEND;VALUE=DATE:{nxt}",
                  f"SUMMARY:{_esc('WearWise: ' + look['title'])}"]
        if look.get("description"):
            lines.append(f"DESCRIPTION:{_esc(look['description'])}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"