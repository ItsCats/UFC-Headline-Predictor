"""Fighting-style profiles from a fighter's own earlier UFC fights (UFCStats per-bout statistics).

Used by the fight-pick model (KnockoutCast, feature group "style") and meant to be reused by BonusCast
(``fighter_style``). Every value at ``when`` uses only the fighter's bouts dated strictly before ``when``.

Continuous axes (``STYLE_AXES``):

* ``sty_att_pm`` - significant strikes attempted per minute (volume);
* ``sty_out_share`` - share of all significant strikes attempted in the fighter's fights that were the fighter's
  own (> 0.5 = out-throws opponents: pressure / volume; < 0.5 = lets the opponent lead);
* ``sty_acc_edge`` - own significant-strike accuracy minus the opponents' accuracy against the fighter (a counter
  striker typically throws less but lands cleaner);
* ``sty_td_att15`` - takedown attempts per 15 minutes; ``sty_td_def`` - share of opponents' takedown attempts
  stopped;
* ``sty_ctrl_frac`` - share of fight time spent in control of the opponent; ``sty_octrl_frac`` - controlled by
  the opponent;
* ``sty_sub15`` - submission attempts per 15 minutes;
* ``sty_dist_share`` / ``sty_ground_share`` - significant strikes landed at distance / on the ground;
* ``sty_grapple`` - grappling index ``ctrl_frac / 0.25 + td_att15 / 4 + sub15 / 1.5`` (about 1 for a typical
  wrestler, near 0 for a pure striker); ``sty_strike`` - striking index ``dist_share * min(att_pm / 8, 1.5)``.

Labels (``style_label``, fixed thresholds, no fitting): "wrestler", "submission grappler", "pressure striker",
"counter striker", "striker", or "unknown" (fewer than ``MIN_MINUTES`` minutes of statistics).
"""
from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np
import pandas as pd

from . import db

STYLE_AXES = ["sty_att_pm", "sty_out_share", "sty_acc_edge", "sty_td_att15", "sty_td_def", "sty_ctrl_frac",
              "sty_octrl_frac", "sty_sub15", "sty_dist_share", "sty_ground_share", "sty_grapple", "sty_strike"]
MIN_MINUTES = 5.0
LABELS = ("wrestler", "submission grappler", "pressure striker", "counter striker", "striker", "unknown")

# cumulative totals per fighter (one row per bout with statistics)
_KEYS = ("t", "att", "land", "oatt", "oland", "tda", "tdl", "otda", "otdl", "sub", "ctrl", "octrl", "dist", "ground")


def _read(sql: str) -> pd.DataFrame:
    try:
        return db.read_df(sql)
    except Exception:
        return pd.DataFrame()


class StyleStats:
    """One pass over ``bout_stats``; ``at(fighter, when)`` = the style axes from the bouts dated before ``when``."""

    def __init__(self, ctx=None):
        rows = _read("""SELECT s.bout_id, s.fighter_id, e.date, b.total_time_sec,
                               s.sig_attempted att, s.sig_landed land, o.sig_attempted oatt, o.sig_landed oland,
                               s.td_attempted tda, s.td_landed tdl, o.td_attempted otda, o.td_landed otdl,
                               s.sub_att sub, s.ctrl_sec ctrl, o.ctrl_sec octrl, s.distance_landed dist,
                               s.ground_landed ground
                        FROM bout_stats s JOIN bouts b USING(bout_id) JOIN events e ON e.event_id = b.event_id
                        JOIN bout_stats o ON o.bout_id = s.bout_id AND o.fighter_id != s.fighter_id
                        WHERE s.sig_attempted IS NOT NULL AND o.sig_attempted IS NOT NULL
                          AND b.total_time_sec > 0""")
        self.data: dict[str, tuple[list[str], np.ndarray]] = {}
        if rows.empty:
            return
        rows["t"] = rows["total_time_sec"].astype(float) / 60.0
        for c in _KEYS[1:]:
            rows[c] = pd.to_numeric(rows[c], errors="coerce").fillna(0.0).astype(float)
        rows = rows.sort_values(["fighter_id", "date"], kind="mergesort")
        vals = rows[list(_KEYS)].to_numpy(dtype=float)
        fids = rows["fighter_id"].to_numpy(dtype=object)
        dates = rows["date"].to_numpy(dtype=object)
        starts = np.flatnonzero(np.r_[True, fids[1:] != fids[:-1]])
        ends = np.r_[starts[1:], len(fids)]
        for s, e in zip(starts, ends):
            self.data[fids[s]] = (list(dates[s:e]), np.cumsum(vals[s:e], axis=0))

    def totals(self, f: str | None, when: str) -> dict[str, float] | None:
        d = self.data.get(f) if f else None
        if d is None:
            return None
        i = bisect.bisect_left(d[0], when)          # bouts strictly before ``when``
        if i <= 0:
            return None
        return dict(zip(_KEYS, d[1][i - 1]))

    def at(self, f: str | None, when: str) -> list[float]:
        return axes(self.totals(f, when))


def axes(c: dict[str, float] | None) -> list[float]:
    """The STYLE_AXES values from cumulative totals (NaN without MIN_MINUTES minutes of statistics)."""
    if not c or c["t"] < MIN_MINUTES:
        return [math.nan] * len(STYLE_AXES)

    def r(a, b):
        return a / b if b > 0 else math.nan

    t = c["t"]
    att_pm = c["att"] / t
    td15 = c["tda"] / t * 15
    ctrl = c["ctrl"] / (t * 60)
    sub15 = c["sub"] / t * 15
    dist = r(c["dist"], c["land"])
    v = {"sty_att_pm": att_pm, "sty_out_share": r(c["att"], c["att"] + c["oatt"]),
         "sty_acc_edge": r(c["land"], c["att"]) - r(c["oland"], c["oatt"]) if c["att"] > 0 and c["oatt"] > 0 else math.nan,
         "sty_td_att15": td15, "sty_td_def": 1 - r(c["otdl"], c["otda"]) if c["otda"] > 0 else math.nan,
         "sty_ctrl_frac": ctrl, "sty_octrl_frac": c["octrl"] / (t * 60), "sty_sub15": sub15,
         "sty_dist_share": dist, "sty_ground_share": r(c["ground"], c["land"]),
         "sty_grapple": ctrl / 0.25 + td15 / 4 + sub15 / 1.5,
         "sty_strike": dist * min(att_pm / 8, 1.5) if not math.isnan(dist) else math.nan}
    return [float(v[k]) for k in STYLE_AXES]


def style_label(ax: list[float] | dict[str, float] | None) -> str:
    """A readable style from the axes (fixed thresholds): grappling first (control / takedowns or submission
    attempts), then strikers by how much they out-throw their opponents."""
    if ax is None:
        return "unknown"
    a = dict(zip(STYLE_AXES, ax)) if not isinstance(ax, dict) else ax
    if any(math.isnan(float(a.get(k, math.nan))) for k in ("sty_att_pm", "sty_grapple")):
        return "unknown"
    if a["sty_grapple"] >= 1.3:
        return "submission grappler" if a["sty_sub15"] >= 1.2 and a["sty_sub15"] / 1.5 >= a["sty_td_att15"] / 4 \
            else "wrestler"
    if a["sty_sub15"] >= 1.5:
        return "submission grappler"
    out = a.get("sty_out_share", math.nan)
    if not math.isnan(out) and out >= 0.56:
        return "pressure striker"
    edge = a.get("sty_acc_edge", math.nan)
    if not math.isnan(out) and out <= 0.46 and not math.isnan(edge) and edge > 0:
        return "counter striker"
    return "striker"


_STATS: dict[str, Any] = {}


def fighter_style(fighter_id: str, when: str | None = None, stats: StyleStats | None = None) -> dict[str, Any]:
    """{"label", "axes": {...}} of a fighter from the UFC bouts before ``when`` (default: all bouts so far).
    Reusable outside the fight-pick model (e.g. BonusCast); builds and caches one StyleStats per process."""
    if stats is None:
        stats = _STATS.get("s")
        if stats is None:
            stats = _STATS["s"] = StyleStats()
    ax = stats.at(fighter_id, when or "9999-12-31")
    return {"label": style_label(ax), "axes": dict(zip(STYLE_AXES, ax))}


# ----------------------------------------------------------------------------- bout-level match-up features
# side columns (a_ / b_ / d_ in the design matrix) and the pair columns below form the "style" feature group
STYLE_SIDE = list(STYLE_AXES)
STYLE_PAIR = ["a_sty_td_edge", "b_sty_td_edge", "a_sty_ctrl_edge", "b_sty_ctrl_edge", "a_sty_grap_vs_strk",
              "b_sty_grap_vs_strk"]
STYLE_CONTEXT = ["sty_pace", "sty_grapple_sum"]
STYLE_SWAP = (("a_sty_td_edge", "b_sty_td_edge"), ("a_sty_ctrl_edge", "b_sty_ctrl_edge"),
              ("a_sty_grap_vs_strk", "b_sty_grap_vs_strk"))


def matchup_columns(A: pd.DataFrame, B: pd.DataFrame) -> dict[str, np.ndarray]:
    """Style-vs-style interactions of a bout (each side's frame holds the STYLE_SIDE columns):

    * ``a_sty_td_edge``: A's takedown attempts per 15 min times the share B fails to stop - expected takedowns;
    * ``a_sty_ctrl_edge``: mean of A's control share and the share B spends being controlled;
    * ``a_sty_grap_vs_strk``: A's grappling index times B's striking index (grappler against striker);
    * ``sty_pace`` / ``sty_grapple_sum``: both fighters' strike volume / grappling index added (symmetric)."""
    def col(F, c):
        return F[c].to_numpy(dtype=float) if c in F else np.full(len(F), np.nan)

    out = {}
    for s, X, Y in (("a", A, B), ("b", B, A)):
        out[f"{s}_sty_td_edge"] = col(X, "sty_td_att15") * (1 - col(Y, "sty_td_def"))
        out[f"{s}_sty_ctrl_edge"] = (col(X, "sty_ctrl_frac") + col(Y, "sty_octrl_frac")) / 2
        out[f"{s}_sty_grap_vs_strk"] = col(X, "sty_grapple") * col(Y, "sty_strike")
    out["sty_pace"] = col(A, "sty_att_pm") + col(B, "sty_att_pm")
    out["sty_grapple_sum"] = col(A, "sty_grapple") + col(B, "sty_grapple")
    return out
