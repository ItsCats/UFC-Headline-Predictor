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


class CampStats:
    """``at(team, when)`` -> [camp_wr, camp_n] from the bouts dated before ``when`` (point in time)."""

    def __init__(self, teams: dict[tuple[str, str], str] | None = None, rows: list[dict] | None = None):
        if teams is None:
            from .sources import wiki_base

            teams = wiki_base.teams_by_bout()
        if rows is None:
            rows = db.query("SELECT b.bout_id, e.date, b.fighter1_id, b.fighter2_id, b.winner_id, b.result "
                            "FROM bouts b JOIN events e ON e.event_id = b.event_id WHERE e.status = 'completed'")
        by: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for r in rows:
            if r.get("result") != "win" or not r.get("winner_id"):
                continue
            for f in (r["fighter1_id"], r["fighter2_id"]):
                k = camp_key(teams.get((r["bout_id"], f)))
                if k:
                    by[k].append((str(r["date"])[:10], float(r["winner_id"] == f)))
        self._days: dict[str, list[str]] = {}
        self._cum: dict[str, list[float]] = {}
        for k, lst in by.items():
            lst.sort()
            self._days[k] = [d for d, _ in lst]
            c, acc = [0.0], 0.0
            for _, w in lst:
                acc += w
                c.append(acc)
            self._cum[k] = c

    def at(self, team: str | None, when: str) -> list[float]:
        k = camp_key(team)
        if not k:
            return [math.nan, math.nan]
        if k not in self._days:
            return [0.5, 0.0]
        n = bisect.bisect_left(self._days[k], str(when)[:10])
        w = self._cum[k][n]
        return [(w + 0.5 * CAMP_K) / (n + CAMP_K), math.log1p(n)]
