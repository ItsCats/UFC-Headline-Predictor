"""Elo ratings computed chronologically from UFC results.

Each fighter starts at ``BASE``. After every bout the ratings move by
``K * mult * (score - expected)``, where ``mult`` rewards finishes and title
fights, and K is larger for a fighter's first few UFC bouts (rating uncertainty).
No-contests and overturned results are ignored; draws score 0.5.

Leakage: ratings are a running state. ``pre_elo`` of a bout only depends on
earlier bouts, so "Elo as of date t" = ``post_elo`` of the fighter's last bout
strictly before t (see :func:`elo_as_of`).

The K-factor/multipliers are tuned by :func:`tune_elo`, which minimises the
log-loss of *predicting each fight's winner from pre-fight ratings* (a strictly
forward-looking objective).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

BASE = 1500.0


@dataclass(frozen=True)
class EloParams:
    k: float = 32.0
    k_new: float = 48.0          # K for a fighter's first `new_bouts` UFC bouts
    new_bouts: int = 4
    finish_mult: float = 1.15    # KO/TKO or submission win
    title_mult: float = 1.10
    scale: float = 400.0


def _expected(ra: float, rb: float, scale: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / scale))


def compute_elo(bouts: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """Return one row per (bout, fighter) with pre/post Elo.

    ``bouts`` needs columns: bout_id, date (YYYY-MM-DD), event_id, bout_order,
    fighter1_id, fighter2_id, winner_id, result ('win'|'draw'|'nc'), method, is_title_bout.
    Bouts with a missing fighter id are skipped.
    """
    cols = ["bout_id", "date", "event_id", "bout_order", "fighter1_id", "fighter2_id", "winner_id",
            "result", "method", "is_title_bout"]
    df = bouts[cols].dropna(subset=["fighter1_id", "fighter2_id"]).copy()
    # chronological: date, then within an event from the first bout of the night (highest order) to main event
    df = df.sort_values(["date", "event_id", "bout_order"], ascending=[True, True, False], kind="mergesort")
    rating: dict[str, float] = {}
    nbouts: dict[str, int] = {}
    out_rows = []
    for b in df.itertuples(index=False):
        a, c = b.fighter1_id, b.fighter2_id
        ra, rc = rating.get(a, BASE), rating.get(c, BASE)
        pa = _expected(ra, rc, params.scale)
        res = b.result
        if res == "nc" or b.method in ("OVERTURNED",) or (res == "win" and b.winner_id not in (a, c)):
            sa = None
        elif res == "draw":
            sa = 0.5
        else:
            sa = 1.0 if b.winner_id == a else 0.0
        if sa is None:
            na, nc_ = ra, rc
        else:
            mult = 1.0
            if sa in (0.0, 1.0) and b.method in ("KO/TKO", "SUB"):
                mult *= params.finish_mult
            if b.is_title_bout:
                mult *= params.title_mult
            ka = params.k_new if nbouts.get(a, 0) < params.new_bouts else params.k
            kc = params.k_new if nbouts.get(c, 0) < params.new_bouts else params.k
            na = ra + ka * mult * (sa - pa)
            nc_ = rc + kc * mult * ((1.0 - sa) - (1.0 - pa))
        out_rows.append((b.bout_id, b.date, a, ra, na, pa, sa))
        out_rows.append((b.bout_id, b.date, c, rc, nc_, 1.0 - pa, None if sa is None else 1.0 - sa))
        rating[a], rating[c] = na, nc_
        nbouts[a] = nbouts.get(a, 0) + 1
        nbouts[c] = nbouts.get(c, 0) + 1
    return pd.DataFrame(out_rows, columns=["bout_id", "date", "fighter_id", "pre_elo", "post_elo", "expected", "score"])


def elo_log_loss(elo_rows: pd.DataFrame, since: str | None = None) -> float:
    """Mean log-loss of pre-fight win expectations (decisive results only)."""
    r = elo_rows.dropna(subset=["score"])
    r = r[r["score"] != 0.5]
    if since:
        r = r[r["date"] >= since]
    p = r["expected"].clip(1e-6, 1 - 1e-6).to_numpy()
    s = r["score"].to_numpy()
    return float(-(s * np.log(p) + (1 - s) * np.log(1 - p)).mean())


def tune_elo(bouts: pd.DataFrame, since: str = "2005-01-01", until: str | None = None) -> tuple[EloParams, float]:
    """Small grid search for Elo parameters (forward-looking objective).

    ``until`` limits the objective to fights before that date so a backtest can tune
    on its own training window only.
    """
    best: tuple[EloParams, float] | None = None
    for k in (24.0, 32.0, 40.0):
        for k_new in (k, k * 1.5):
            for fm in (1.0, 1.2):
                p = EloParams(k=k, k_new=k_new, finish_mult=fm)
                rows = compute_elo(bouts, p)
                if until:
                    rows = rows[rows["date"] < until]
                ll = elo_log_loss(rows, since)
                if best is None or ll < best[1]:
                    best = (p, ll)
    assert best is not None
    return best


def elo_as_of(elo_rows: pd.DataFrame, cutoff: str) -> dict[str, float]:
    """Rating of every fighter after their last bout strictly before ``cutoff``."""
    r = elo_rows[elo_rows["date"] < cutoff]
    last = r.groupby("fighter_id", sort=False)["post_elo"].last()
    return last.to_dict()


def win_probability(ra: float, rb: float, scale: float = 400.0) -> float:
    return _expected(ra, rb, scale)


def is_finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))
