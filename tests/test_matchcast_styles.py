"""MatchCast batch 4d: fighting-style pair columns (``matchcast.style_pair_columns``, from ``styles.py``). Every
column must use only bouts dated before the prediction date (each past opponent's profile: before that bout)."""
from __future__ import annotations

import math
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from helpers import add_detail_stats, make_world, truncate_after
from ufcpredictor import db
from ufcpredictor import matchcast as M
from ufcpredictor import styles as S

STYLE_COLS = [c for g in M.STYLE_GROUPS for c in M.NEW_FEATURE_GROUPS[g]]


def _ax(**kw):
    base = dict(zip(S.STYLE_AXES, [8.0, 0.5, 0.0, 1.0, 0.7, 0.05, 0.05, 0.2, 0.8, 0.05, 0.4, 0.8]))   # a "striker"
    return {**base, **kw}


class FakeStats:
    """Profiles by (fighter, date): the latest entry dated strictly before ``when``."""

    def __init__(self, ax: dict[str, list[tuple[str, dict]]]):
        self.ax = ax

    def at(self, f, when):
        rows = [a for d, a in self.ax.get(f, []) if d < when]
        return [math.nan] * len(S.STYLE_AXES) if not rows else [rows[-1].get(k, math.nan) for k in S.STYLE_AXES]


def test_style_column_definitions():
    W = _ax(sty_grapple=2.0, sty_td_att15=6.0, sty_sub15=0.5, sty_strike=0.3, sty_att_pm=4.0, sty_ctrl_frac=0.4)
    stats = FakeStats({
        "f": [("2019-01-01", _ax(sty_att_pm=10.0))],
        "s": [("2019-01-01", _ax(sty_att_pm=10.0))],          # same profile as F
        "w": [("2019-01-01", W)],                               # wrestler
        "u": [],                                                # no statistics yet
        "o1": [("2018-01-01", W), ("2019-06-01", _ax())],       # a wrestler when F fought him, a striker later
        "o2": [("2018-01-01", _ax())],
    })
    recent = {"f": [("2019-05-01", "o1", "W"), ("2019-03-01", "o2", "L")]}
    data = SimpleNamespace(styles=stats, recent=lambda f, cut, n=3: recent.get(f, [])[:n])
    ff = pd.DataFrame(index=["f", "s", "w", "u", "o1", "o2"])
    fa, xa = np.array([0, 0, 0]), np.array([1, 2, 3])
    P = M.style_pair_columns(data, ff, fa, xa, "2020-01-01")
    assert set(P) == set(STYLE_COLS)
    s, w, u = 0, 1, 2
    assert P["sty_dist"][s] == pytest.approx(0.0) and P["sty_dist"][w] > 1.0 and math.isnan(P["sty_dist"][u])
    assert P["sty_same_label"][s] == 1 and P["sty_same_label"][w] == 0 and math.isnan(P["sty_same_label"][u])
    assert list(P["sty_unknown_n"]) == [0, 0, 1]
    assert list(P["sty_mixed"]) == [0, 1, 0] and list(P["sty_both_grapplers"]) == [0, 0, 0]
    assert P["sty_grap_vs_strk"][w] == pytest.approx(max(0.4 * 0.3, 2.0 * 0.8))
    assert P["sty_grapple_gap"][w] == pytest.approx(1.6)
    assert P["sty_pace"][s] == pytest.approx(20.0) and P["sty_pace_gap"][w] == pytest.approx(6.0)
    assert P["x_sty_att_pm"][w] == pytest.approx(4.0) and math.isnan(P["x_sty_att_pm"][u])
    # past opponents as of the bouts against F: o1 was a wrestler then (a striker only later), o2 a striker
    assert P["sty_opp_hist_label"][w] == pytest.approx(0.5) and P["sty_opp_hist_label"][s] == pytest.approx(0.5)
    assert math.isnan(P["sty_opp_hist_label"][u]) and math.isnan(P["sty_opp_hist_dist"][u])
    assert P["sty_opp_hist_dist"][s] > 0
    # no statistics at all -> every column NaN
    data0 = SimpleNamespace(styles=None, recent=data.recent)
    assert all(np.isnan(v).all() for v in M.style_pair_columns(data0, ff, fa, xa, "2020-01-01").values())


def test_style_columns_are_not_model_inputs():
    """Measured in the batch-4d backtest and not adopted: computed, not given to the model."""
    assert not set(STYLE_COLS) & set(M.FEATURES)
    assert set(STYLE_COLS) <= set(M.CANDIDATE_FEATURES)


def test_style_columns_use_only_bouts_before_the_cutoff(tmp_db, monkeypatch):
    """The style columns of every pair at a cutoff are identical when the statistics of every bout on/after the
    cutoff are first changed wildly and then deleted with those bouts."""
    start = date.today() - timedelta(days=14 * 70 + 30)
    make_world(n_events=70, fighters_per_div=30, start=start)
    add_detail_stats()
    monkeypatch.setattr(M, "FEATURES", list(M.CANDIDATE_FEATURES))
    cutoff = (start + timedelta(days=14 * 45 + 3)).isoformat()

    def build():
        data = M.MatchCastData()
        ff = data.frame(cutoff)
        return M.build_sets(data, cutoff, list(ff.index[:8]), set())

    full = build()
    X = full.X[STYLE_COLS].to_numpy(dtype=float)
    assert np.isfinite(X[:, STYLE_COLS.index("sty_dist")]).mean() > 0.5
    assert np.isfinite(X[:, STYLE_COLS.index("sty_opp_hist_dist")]).mean() > 0.5
    with db.session() as conn:
        conn.execute("UPDATE bout_stats SET sig_attempted = sig_attempted * 10 + 50, sub_att = sub_att + 9, "
                     "td_attempted = td_attempted + 7, ctrl_sec = ctrl_sec + 200 WHERE bout_id IN "
                     "(SELECT bout_id FROM bouts JOIN events USING(event_id) WHERE events.date >= ?)", (cutoff,))
    mid = build()
    truncate_after(cutoff)
    cut = build()
    for other in (mid, cut):
        assert list(full.anchor) == list(other.anchor) and list(full.cand) == list(other.cand)
        Y = other.X[STYLE_COLS].to_numpy(dtype=float)
        assert np.allclose(np.nan_to_num(X, nan=-999), np.nan_to_num(Y, nan=-999))
