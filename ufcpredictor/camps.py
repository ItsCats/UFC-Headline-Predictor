"""Gym / camp strength, point in time (KnockoutCast 5.0 test, item #20; fight-pick group "camp").

The item asked for ESPN's athlete ``association`` (Sherdog as a fallback). Both only give the gym a fighter trains at
*now*: the earliest ESPN athlete record this project holds is from November 2026, so no backtest bout comes after
the record was first seen, and a current gym leaks the future (fighters who win move to the big camps). It is
therefore not used. Instead the camp comes from the same Wikipedia reads as the training base
(``sources/wiki_base.py``): the infobox "team" field of a revision dated before the bout (``teams_by_bout``) -
point in time by construction, at the cost of coverage (fighters with an article and a filled-in field).

Per camp, from the UFC bouts before the day of the fight of every fighter whose camp at that bout was the same:
``camp_wr`` = wins / bouts shrunk toward 0.5 by ``CAMP_K`` bouts, ``camp_n`` = log(1 + bouts). NaN without a camp.
"""
from __future__ import annotations

import bisect
import math
import re
from collections import defaultdict

from . import db
from .ingest.normalize import strip_accents

CAMP_K = 10.0
CAMP_COLS = ["camp_wr", "camp_n"]
_GENERIC = {"mma", "team", "academy", "the", "gym", "fight", "club", "training", "center", "centre", "and", "of",
            "fighting", "martial", "arts", "jiu", "jitsu", "bjj", "fitness"}


def camp_key(team: str | None) -> str:
    """Comparison key of a camp name ("Jackson Wink MMA Academy" and "Jackson-Wink MMA" -> "jackson wink")."""
    t = re.sub(r"[^a-z0-9 ]", " ", strip_accents((team or "").split(",")[0]).lower())
    words = [w for w in t.split() if w not in _GENERIC]
    return " ".join(words[:3])


class _Series:
    """Sorted (day, won) records with cumulative wins: (bouts, wins) before a day."""

    def __init__(self, lst: list[tuple[str, float]]):
        lst.sort()
        self.days = [d for d, _ in lst]
        self.cum = [0.0]
        for _, w in lst:
            self.cum.append(self.cum[-1] + w)

    def before(self, when: str) -> tuple[int, float]:
        n = bisect.bisect_left(self.days, when)
        return n, self.cum[n]


class CampStats:
    """``at(team, when, fighter)`` -> [camp_wr, camp_n] from the bouts dated before ``when`` of the camp's *other*
    fighters (point in time). The fighter's own bouts are left out: whether a fighter's own article survived until
    today (and so whether his earlier bouts count for the camp) depends on how his career went later."""

    def __init__(self, teams: dict[tuple[str, str], str] | None = None, rows: list[dict] | None = None):
        if teams is None:
            from .sources import wiki_base

            teams = wiki_base.teams_by_bout()
        if rows is None:
            rows = db.query("SELECT b.bout_id, e.date, b.fighter1_id, b.fighter2_id, b.winner_id, b.result "
                            "FROM bouts b JOIN events e ON e.event_id = b.event_id WHERE e.status = 'completed'")
        by: dict[str, list[tuple[str, float]]] = defaultdict(list)
        own: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
        for r in rows:
            if r.get("result") != "win" or not r.get("winner_id"):
                continue
            for f in (r["fighter1_id"], r["fighter2_id"]):
                k = camp_key(teams.get((r["bout_id"], f)))
                if k:
                    rec = (str(r["date"])[:10], float(r["winner_id"] == f))
                    by[k].append(rec)
                    own[(k, f)].append(rec)
        self._camp = {k: _Series(v) for k, v in by.items()}
        self._own = {k: _Series(v) for k, v in own.items()}

    def at(self, team: str | None, when: str, fighter: str | None = None) -> list[float]:
        k = camp_key(team)
        if not k:
            return [math.nan, math.nan]
        day = str(when)[:10]
        n, w = self._camp[k].before(day) if k in self._camp else (0, 0.0)
        if fighter is not None and (k, fighter) in self._own:
            n0, w0 = self._own[(k, fighter)].before(day)
            n, w = n - n0, w - w0
        return [(w + 0.5 * CAMP_K) / (n + CAMP_K), math.log1p(n)]
