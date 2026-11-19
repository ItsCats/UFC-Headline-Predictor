"""Referee tendencies for the fight-night pass of the fight picks (KnockoutCast 5.0 test, item #18).

A referee is assigned to a bout by the athletic commission and is known on fight night only, so these columns may
never feed a prediction made days ahead: the fight-pick model reads them only in its *fight-night* layer
(``FightPickModel(ref_night=True)``), which is applied only to bouts whose referee is known, and the backtest
measures it the same way (every completed bout has its referee on UFCStats, i.e. "known on fight night").

Per referee, from the completed UFC bouts he or she refereed strictly before the day of the bout:

* ``ref_n``   - bouts refereed;
* ``ref_fin`` - finish-rate residual: mean over those bouts of (finished? - the UFC finish rate of the 365 days
  before that bout), shrunk toward 0 by ``REF_K`` bouts (sum / (n + REF_K)); positive = more finishes than usual;
* ``ref_ko``  - the same for KO/TKO finishes; ``ref_sub`` for submissions.

The residual against the trailing UFC rate removes the drift of finish rates over the years; it does not remove
which bouts a referee is given (main events, heavyweights), so the fight-night layer is fitted on top of the full
model's own method probabilities (``FightPickModel._fit_ref_night``). Judges are not used: their names are public
per bout only for decisions (UFCStats, ESPN, the Nevada results PDFs), so a judge input would leak the outcome.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from datetime import date, timedelta

import numpy as np

from . import db

REF_K = 30.0
REF_COLS = ["ref_n", "ref_fin", "ref_ko", "ref_sub"]


def _key(name: str | None) -> str:
    return " ".join((name or "").lower().replace(".", " ").split())


def _mclass(method: str | None) -> str | None:
    """KO / SUB / DEC of a canonical method (as ``fight_picks._method_class``)."""
    return {"KO/TKO": "KO", "SUB": "SUB", "DEC_U": "DEC", "DEC_S": "DEC", "DEC_M": "DEC"}.get(method or "")


class RefereeStats:
    """Point-in-time referee tendencies (``at(referee, when)`` reads only bouts dated before ``when``)."""

    def __init__(self, rows: list[dict] | None = None):
        if rows is None:
            rows = db.query("SELECT e.date AS date, b.referee AS referee, b.method AS method, b.result AS result "
                            "FROM bouts b JOIN events e ON e.event_id = b.event_id "
                            "WHERE e.status = 'completed' ORDER BY e.date")
        recs = []
        for r in rows:
            mc = _mclass(r.get("method"))
            if r.get("result") != "win" or mc is None or not r.get("date"):
                continue
            recs.append((str(r["date"])[:10], _key(r.get("referee")), mc))
        recs.sort()
        days = [d for d, _, _ in recs]
        fin = np.array([mc != "DEC" for _, _, mc in recs], dtype=float)
        ko = np.array([mc == "KO" for _, _, mc in recs], dtype=float)
        sub = np.array([mc == "SUB" for _, _, mc in recs], dtype=float)
        cf, ck, cs = (np.concatenate([[0.0], np.cumsum(v)]) for v in (fin, ko, sub))
        by: dict[str, list] = defaultdict(list)
        for i, (d, ref, _mc) in enumerate(recs):
            # the UFC rates of the 365 days before this bout's day (strictly earlier days only)
            lo = bisect.bisect_left(days, (date.fromisoformat(d) - timedelta(days=365)).isoformat())
            hi = bisect.bisect_left(days, d)
            n = hi - lo
            if not ref:
                continue
            if n >= 50:
                by[ref].append((d, fin[i] - (cf[hi] - cf[lo]) / n, ko[i] - (ck[hi] - ck[lo]) / n,
                                sub[i] - (cs[hi] - cs[lo]) / n))
            else:       # too few earlier bouts for a baseline: counted, residual 0
                by[ref].append((d, 0.0, 0.0, 0.0))
        self._days: dict[str, list[str]] = {}
        self._cum: dict[str, np.ndarray] = {}
        for ref, lst in by.items():
            self._days[ref] = [x[0] for x in lst]
            self._cum[ref] = np.vstack([np.zeros(3), np.cumsum(np.array([x[1:] for x in lst]), axis=0)])

    def at(self, referee: str | None, when: str) -> list[float]:
        """[ref_n, ref_fin, ref_ko, ref_sub] from the referee's bouts before ``when``; NaN for an unknown referee."""
        k = _key(referee)
        if not k:
            return [math.nan] * len(REF_COLS)
        if k not in self._days:
            return [0.0, 0.0, 0.0, 0.0]
        n = bisect.bisect_left(self._days[k], str(when)[:10])
        s = self._cum[k][n]
        return [float(n)] + [float(v) / (n + REF_K) for v in s]
