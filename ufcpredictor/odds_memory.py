"""Odds-memory rating: how strong each fighter looked in his or her *earlier* fights (KnockoutCast 5.0).

One Kalman filter per fighter on the log-odds scale. After a card every bout of it updates both fighters with

1. the closing line (no-vig log-odds that A wins; noise ``LINE_VAR``): what everybody knew before that fight,
2. how one-sided it was (noise ``DOMINANCE_VAR``): a logistic regression on the differences in knockdowns, strikes,
   takedowns, submission attempts and control time turns the fight's statistics into log-odds of having won it,
3. the result, the way Glicko does.

Between fights the uncertainty grows (``DRIFT`` per year). All bouts of a day are read before any of them updates a
rating, so a fight's own line, statistics and result never reach its own inputs: **the rating uses the odds of past
fights, never those of the fight being picked** (that is the with-odds version's market blend). Backtest 2015-2026:
winner accuracy +0.84 points (+0.17 to +1.50) for the stats-only version (docs/METHODOLOGY.md section 14).

Inputs per fighter: ``om`` (the rating) and ``om_sd`` (its uncertainty). Nothing of it is exported or shown.
"""
from __future__ import annotations

import bisect
import math
from datetime import date

import numpy as np
import pandas as pd

from . import db
from .logging_setup import get_logger

log = get_logger("odds_memory")

OM_SIDE = ["om", "om_sd"]
START = "2005-01-01"            # first bouts read (the fight-pick model's TRAIN_START)
START_VAR = 0.8                 # variance of a debutant's rating (mean 0)
DRIFT = 0.2                     # variance added per year between fights
MAX_VAR, MIN_VAR = 1.5 * START_VAR, 0.02
LINE_VAR, DOMINANCE_VAR = 0.15, 2.0
LINE_CLIP = (0.02, 0.98)
DOMINANCE_CLIP = 2.5
DOMINANCE_FIT_UNTIL = "2013-01-01"      # the regression is fitted once, on the bouts before this day
DOMINANCE_MIN_BOUTS = 200
DOMINANCE_STATS = ("kd", "sig_landed", "total_landed", "td_landed", "sub_att", "ctrl_sec", "head_landed", "ground_landed")


def _bouts() -> pd.DataFrame:
    """Decisive bouts (KO/TKO, submission, decision) in date order."""
    rows = db.query("SELECT b.bout_id, e.date, b.fighter1_id AS a, b.fighter2_id AS b, b.winner_id, b.method, "
                    "b.total_time_sec AS sec FROM bouts b JOIN events e USING(event_id) WHERE b.result='win' AND "
                    "b.winner_id IS NOT NULL AND b.fighter1_id IS NOT NULL AND b.fighter2_id IS NOT NULL AND e.date >= ? "
                    "ORDER BY e.date, b.event_id, b.bout_order", (START,))
    from .fight_picks import _method_class

    B = pd.DataFrame(rows, columns=["bout_id", "date", "a", "b", "winner_id", "method", "sec"])
    B = B[B["method"].map(_method_class).notna()].reset_index(drop=True)
    B["a_won"] = (B["winner_id"] == B["a"]).astype(float)
    return B


def dominance(B: pd.DataFrame) -> pd.Series:
    """Log-odds of having won each bout given its statistics (corner a's view); NaN without statistics."""
    out = pd.Series(np.nan, index=B["bout_id"].to_numpy(), dtype=float)
    S = pd.DataFrame(db.query("SELECT bout_id, fighter_id, %s FROM bout_stats" % ", ".join(DOMINANCE_STATS)))
    if S.empty or B.empty:
        return out
    S = S.drop_duplicates(["bout_id", "fighter_id"]).set_index(["bout_id", "fighter_id"]).fillna(0.0).astype(float)
    ka, kb = pd.MultiIndex.from_frame(B[["bout_id", "a"]]), pd.MultiIndex.from_frame(B[["bout_id", "b"]])
    have = ka.isin(S.index) & kb.isin(S.index)
    minutes = np.clip(pd.to_numeric(B["sec"], errors="coerce").to_numpy(float) / 60.0, 1.0, None)
    diff = S.reindex(ka).to_numpy() - S.reindex(kb).to_numpy()
    scale = np.ones((len(B), len(DOMINANCE_STATS))) * np.sqrt(minutes)[:, None]
    scale[:, DOMINANCE_STATS.index("kd")] = 1.0           # knockdowns are a count, not a rate
    Z = diff / scale
    fit = have & np.isfinite(Z).all(axis=1) & (B["date"] < DOMINANCE_FIT_UNTIL).to_numpy()
    y = B["a_won"].to_numpy()
    if fit.sum() < DOMINANCE_MIN_BOUTS or len(np.unique(y[fit])) < 2:
        return out
    from sklearn.linear_model import LogisticRegression

    sd = Z[fit].std(axis=0, ddof=1)
    Z = Z / np.where(sd > 0, sd, 1.0)
    m = LogisticRegression(C=1.0, fit_intercept=False).fit(np.vstack([Z[fit], -Z[fit]]), np.r_[y[fit], 1 - y[fit]])
    ok = have & np.isfinite(Z).all(axis=1)
    out[:] = np.where(ok, np.clip(np.nan_to_num(Z) @ m.coef_[0], -DOMINANCE_CLIP, DOMINANCE_CLIP), np.nan)
    return out


def _update(sa: tuple[float, float], sb: tuple[float, float], observations: list[tuple[float, float]],
            a_won: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Both ratings (mean, variance) after a bout: Gaussian observations (value, noise) of a - b, then the result."""
    (ma, va), (mb, vb) = sa, sb
    for value, noise in observations:
        e, s = value - (ma - mb), va + vb + noise
        ma, mb, va, vb = ma + va / s * e, mb - vb / s * e, va - va * va / s, vb - vb * vb / s
    p = 1 / (1 + math.exp(-(ma - mb) / math.sqrt(1 + math.pi * (va + vb) / 8)))
    w = p * (1 - p)
    s = 1 + w * (va + vb)
    return ((ma + va * (a_won - p) / s, max(va - va * va * w / s, MIN_VAR)),
            (mb - vb * (a_won - p) / s, max(vb - vb * vb * w / s, MIN_VAR)))


class OddsMemory:
    """Point-in-time ratings of every fighter: ``before(fighter, bout)`` for completed bouts, ``at(fighter, day)``
    for any day (upcoming bouts). Both return (rating, uncertainty)."""

    def __init__(self, lines: dict[str, tuple[str | None, float]] | None = None):
        from .sources import odds_history

        lines = odds_history.all_lines() if lines is None else lines
        B = _bouts()
        dom = dominance(B).to_numpy()
        self._before: dict[tuple[str, str], tuple[float, float]] = {}
        self._days: dict[str, list[int]] = {}               # fighter -> days of the bouts, and the state after each
        self._states: dict[str, list[tuple[float, float]]] = {}
        rows = list(zip(B["date"], B["bout_id"], B["a"], B["b"], B["a_won"], dom))
        i = 0
        while i < len(rows):
            j, day = i, rows[i][0]
            while j < len(rows) and rows[j][0] == day:
                j += 1
            t = date.fromisoformat(day[:10]).toordinal()
            pending = []
            for _, bid, a, b, won, x in rows[i:j]:           # read the whole day first ...
                sa, sb = self._state(a, t), self._state(b, t)
                self._before[(a, bid)], self._before[(b, bid)] = sa, sb
                obs = []
                line = lines.get(bid)
                if line is not None and line[0] in (None, a, b):
                    q = 0.5 if line[0] is None else (line[1] if line[0] == a else 1 - line[1])
                    q = min(max(float(q), LINE_CLIP[0]), LINE_CLIP[1])
                    obs.append((math.log(q / (1 - q)), LINE_VAR))
                if x == x:
                    obs.append((float(x), DOMINANCE_VAR))
                pending.append((a, b, _update(sa, sb, obs, float(won))))
            for a, b, (na, nb) in pending:                   # ... then learn from it
                for f, s in ((a, na), (b, nb)):
                    self._days.setdefault(f, []).append(t)
                    self._states.setdefault(f, []).append(s)
            i = j

    def _state(self, f: str | None, t: int) -> tuple[float, float]:
        """(mean, variance) on day ``t`` from the bouts before it."""
        days = self._days.get(f) if f else None
        k = bisect.bisect_left(days, t) - 1 if days else -1
        if k < 0:
            return 0.0, START_VAR
        m, v = self._states[f][k]
        return m, min(MAX_VAR, v + DRIFT * (t - days[k]) / 365.25)

    def before(self, f: str | None, bout_id: str) -> tuple[float, float]:
        m, v = self._before.get((f, bout_id), (0.0, START_VAR))
        return m, math.sqrt(v)

    def at(self, f: str | None, when: str) -> tuple[float, float]:
        m, v = self._state(f, date.fromisoformat(when[:10]).toordinal())
        return m, math.sqrt(v)
