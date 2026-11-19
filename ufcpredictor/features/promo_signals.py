"""Point-in-time lookups for the batch-3 data: promotional push (fight-night bonuses), dated social-media follower
counts (Wikidata P8687), venue capacity and contract status (``sources/contract_status.py``).

Each class reads its table once and answers "what was known at the cutoff" for one fighter / event:

* :class:`PromoHistory` - bonuses a fighter earned at events strictly before the cutoff: Fight of the Night (both
  fighters of the bout), Performance of the Night (Knockout / Submission of the Night before 2014) and, from the
  2026 bonus regime (UFC 324, 24 January 2026: $100k FOTN / POTN and $25k for every other finish), each finish win
  that did not already earn a POTN. Bonuses are announced on fight night, so an event before the cutoff is public.
  NaN before the first event with bonus data on record (2006).
* :class:`Followers` - the latest follower count per platform dated before the cutoff (log10 of the largest), only
  counts dated within ``MAX_AGE_DAYS``; NaN when none. Like the Wikidata birthplaces (``wiki_signals``), counts
  only count for fighters who were notable at the cutoff (``notable_at``), because whether an item carries
  counts at all depends on later fame.
* :class:`VenueCapacity` - seats of the event's venue (Wikipedia venue article linked from the event infobox).
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from datetime import date, timedelta

from .. import db

FINISH_BONUS_START = "2026-01-24"     # UFC 324: every finish not given a POTN earns $25k
FINISHES = ("KO/TKO", "SUB")


class PromoHistory:
    """``features(f, cutoff, n_fights, last_bout_id)`` -> (career bonuses, bonuses in the last 2 years, bonuses per
    UFC fight, last bout earned a bonus)."""

    def __init__(self) -> None:
        self.by: dict[str, list[tuple[str, str]]] = defaultdict(list)    # fighter -> sorted (date, bout_id)
        try:
            aw = db.query("""SELECT a.bout_id, a.fighter_id, a.award, a.event_date, b.fighter1_id, b.fighter2_id
                             FROM bonus_awards a JOIN bouts b ON b.bout_id = a.bout_id""")
            fin = db.query("""SELECT b.bout_id, b.winner_id, e.date FROM bouts b JOIN events e ON e.event_id = b.event_id
                              WHERE e.date >= ? AND b.method IN ('KO/TKO', 'SUB') AND b.winner_id IS NOT NULL""",
                           (FINISH_BONUS_START,))
            first = db.query("""SELECT MIN(event_date) d FROM bonus_state WHERE COALESCE(fotn, 0) + COALESCE(potn, 0) > 0""")
        except Exception:      # tables missing in an old database
            aw, fin, first = [], [], [{"d": None}]
        seen: set[tuple[str, str]] = set()
        for r in aw:
            d = r["event_date"]
            if not d:
                continue
            who = [r["fighter_id"]] if r["award"] == "potn" else [r["fighter1_id"], r["fighter2_id"]]
            for f in who:
                if f and (f, r["bout_id"], r["award"]) not in seen:
                    seen.add((f, r["bout_id"], r["award"]))
                    self.by[f].append((d, r["bout_id"]))
        potn = {(r["fighter_id"], r["bout_id"]) for r in aw if r["award"] == "potn"}
        for r in fin:
            if (r["winner_id"], r["bout_id"]) not in potn:
                self.by[r["winner_id"]].append((r["date"], r["bout_id"]))
        for v in self.by.values():
            v.sort()
        self.start = first[0]["d"] if first else None

    def known(self, cutoff: str) -> bool:
        return self.start is not None and cutoff > self.start

    def features(self, f: str, cutoff: str, n_fights: float, last_bout_id: str | None) -> tuple[float, float, float, float]:
        if not self.known(cutoff):
            return math.nan, math.nan, math.nan, math.nan
        v = self.by.get(f) or []
        i = bisect.bisect_left(v, (cutoff,))
        lo = (date.fromisoformat(cutoff[:10]) - timedelta(days=730)).isoformat()
        j = bisect.bisect_left(v, (lo,))
        career = float(i)
        recent = float(max(0, i - j))
        try:
            n = float(n_fights)
        except (TypeError, ValueError):
            n = math.nan
        per = career / n if n and not math.isnan(n) and n > 0 else math.nan
        last = 1.0 if last_bout_id and any(b == last_bout_id for _, b in v[:i]) else 0.0
        return career, recent, per, last


class Followers:
    """``log_followers(f, cutoff, notable)`` -> log10(1 + largest latest count per platform dated before the
    cutoff and within MAX_AGE_DAYS), NaN when unknown or not notable."""

    MAX_AGE_DAYS = 3 * 365

    def __init__(self) -> None:
        self.by: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        try:
            rows = db.query("SELECT fighter_id, platform, point_in_time, followers FROM wikidata_followers")
        except Exception:
            rows = []
        for r in rows:
            self.by[r["fighter_id"]][r["platform"]].append((r["point_in_time"], int(r["followers"])))
        for p in self.by.values():
            for v in p.values():
                v.sort()
        self.by = {f: dict(p) for f, p in self.by.items()}      # plain dicts (picklable, no accidental inserts)
        self.n = len(rows)

    def log_followers(self, f: str, cutoff: str, notable: float = 1.0) -> float:
        if not notable or f not in self.by:
            return math.nan
        lo = (date.fromisoformat(cutoff[:10]) - timedelta(days=self.MAX_AGE_DAYS)).isoformat()
        best = -1
        for v in self.by[f].values():
            i = bisect.bisect_left(v, (cutoff,))       # strictly before the cutoff day
            if i and v[i - 1][0] >= lo:
                best = max(best, v[i - 1][1])
        return math.log10(1 + best) if best >= 0 else math.nan


class VenueCapacity:
    """``capacity(event_id)`` -> seats of the event's venue, NaN when unknown."""

    def __init__(self) -> None:
        try:
            rows = db.query("""SELECT v.event_id, c.capacity FROM event_venues v JOIN venue_capacity c
                               ON c.venue_title = v.venue_title WHERE c.capacity IS NOT NULL""")
        except Exception:
            rows = []
        self.cap = {r["event_id"]: float(r["capacity"]) for r in rows}

    def capacity(self, event_id: str | None) -> float:
        return self.cap.get(event_id, math.nan) if event_id else math.nan
