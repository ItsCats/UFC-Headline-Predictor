"""BonusCast 2.5: fighting-style inputs (``bonuscast.style_inputs``, from ``styles.py``). Every input must use only the
fighters' bouts before the event, and the reason lines must read plainly."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ufcpredictor import bonuscast as BC
from ufcpredictor import db
from ufcpredictor import styles as S

from .helpers import add_detail_stats, make_world, truncate_after


class FakeStats:
    def __init__(self, ax: dict[str, dict[str, float]]):
        self.ax = ax

    def at(self, f, when):
        a = self.ax.get(f)
        return [math.nan] * len(S.STYLE_AXES) if a is None else [a.get(k, math.nan) for k in S.STYLE_AXES]


def _ax(**kw):
    base = dict(zip(S.STYLE_AXES, [8.0, 0.5, 0.0, 1.0, 0.7, 0.05, 0.05, 0.2, 0.8, 0.05, 0.4, 0.8]))   # a "striker"
    return {**base, **kw}


def test_style_input_definitions():
    st = FakeStats({"s1": _ax(sty_att_pm=11.0), "s2": _ax(sty_att_pm=12.0), "s3": _ax(sty_att_pm=9.0),
                    "w": _ax(sty_grapple=2.0, sty_td_att15=6.0, sty_sub15=0.5, sty_strike=0.3),
                    "g": _ax(sty_grapple=2.0, sty_sub15=2.5, sty_td_att15=1.0)})
    assert S.style_label(st.at("w", "x")) == "wrestler" and S.style_label(st.at("g", "x")) == "submission grappler"
    E = BC.style_inputs(st, ["s1", "s1", "w", "s3", None], ["s2", "s3", "g", "w", "s2"], "2020-01-01")
    assert list(E.columns) == BC.STYLE_INPUTS
    r = E.to_dict("records")
    assert r[0]["sty_strikers"] == 1 and r[0]["sty_high_pace"] == 1 and r[0]["sty_pace"] == pytest.approx(23.0)
    assert r[1]["sty_strikers"] == 1 and r[1]["sty_high_pace"] == 0          # 9 attempts a minute: not high pace
    assert r[2]["sty_grapplers"] == 2 and r[2]["sty_mixed"] == 0 and r[2]["sty_sub_threat"] == pytest.approx(3.0)
    assert r[3]["sty_mixed"] == 1 and r[3]["sty_grapplers"] == 1
    assert r[3]["sty_grap_vs_strk"] == pytest.approx(max(2.0 * 0.8, 0.4 * 0.3))
    assert r[4]["sty_unknown"] == 1 and math.isnan(r[4]["sty_pace"]) and r[4]["sty_strikers"] == 0
    # symmetric in the corners
    F = BC.style_inputs(st, ["s2", "s3", "g", "w", "s2"], ["s1", "s1", "w", "s3", None], "2020-01-01")
    pd.testing.assert_frame_equal(E, F)
    assert BC.style_inputs(None, ["a"], ["b"], "2020-01-01").isna().all().all()


def test_style_inputs_use_only_bouts_before_the_event(tmp_db):
    """The style inputs of a bout are the same whether or not the database holds that card's own statistics and
    everything after it: only each fighter's earlier bouts count."""
    make_world(n_events=40)
    add_detail_stats()
    ev = db.query("SELECT event_id, date FROM events ORDER BY date")
    bouts = db.read_df("SELECT b.event_id, b.fighter1_id, b.fighter2_id, e.date FROM bouts b JOIN events e USING(event_id) "
                       "ORDER BY e.date, b.bout_order")

    def card_inputs(stats, upto):
        out = []
        for e in ev:
            if e["date"] >= upto:
                break
            g = bouts[bouts["event_id"] == e["event_id"]]
            out.append(BC.style_inputs(stats, list(g["fighter1_id"]), list(g["fighter2_id"]), e["date"]))
        return pd.concat(out, ignore_index=True)

    cutoff = ev[len(ev) * 2 // 3]["date"]
    full = card_inputs(S.StyleStats(), cutoff)
    assert full["sty_pace"].notna().mean() > 0.5 and full["sty_unknown"].max() >= 1
    # every bout of the first card is a debut for its fighters: no style yet
    first = card_inputs(S.StyleStats(), ev[1]["date"])
    assert (first["sty_unknown"] == 2).all() and first["sty_pace"].isna().all()
    # the cutoff card's own statistics and all later cards change wildly, then disappear: nothing earlier moves
    with db.session() as conn:
        conn.execute("UPDATE bout_stats SET sig_attempted = sig_attempted * 10, sub_att = sub_att + 9 WHERE bout_id IN "
                     "(SELECT bout_id FROM bouts JOIN events USING(event_id) WHERE events.date >= ?)", (cutoff,))
    pd.testing.assert_frame_equal(full, card_inputs(S.StyleStats(), cutoff))
    truncate_after(cutoff)
    pd.testing.assert_frame_equal(full, card_inputs(S.StyleStats(), cutoff))
    # the same profiles as the reusable styles.fighter_style
    st = S.StyleStats()
    e = ev[len(ev) // 2]
    g = bouts[bouts["event_id"] == e["event_id"]].iloc[0]
    one = BC.style_inputs(st, [g["fighter1_id"]], [g["fighter2_id"]], e["date"]).iloc[0]
    fa, fb = (S.fighter_style(f, e["date"], stats=st) for f in (g["fighter1_id"], g["fighter2_id"]))
    assert one["sty_unknown"] == (fa["label"] == "unknown") + (fb["label"] == "unknown")
    if fa["label"] != "unknown" and fb["label"] != "unknown":
        assert one["sty_pace"] == pytest.approx(fa["axes"]["sty_att_pm"] + fb["axes"]["sty_att_pm"])


def test_styles_feed_the_fotn_scorer_only():
    assert set(BC.STYLE_INPUTS) <= set(BC.AWARD_FEATURES["fotn"])
    assert not set(BC.STYLE_INPUTS) & set(BC.AWARD_FEATURES["potn"])
    assert BC.FACTOR_GROUPS["style"] == BC.STYLE_INPUTS


def test_style_reason_lines():
    def side(nm, style, pm):
        return {"name": nm, "style": style, "att_pm": pm}

    row = pd.Series({"sty_high_pace": 1.0, "sty_strikers": 1.0, "sty_pace": 23.0, "sty_mixed": 0.0, "sty_sub_threat": 0.4})
    a, b = side("Max A", "pressure striker", 12.4), side("Leon B", "striker", 10.6)
    assert BC.reason("style", "fotn", row, a, b) == \
        "Two high-volume strikers: Max A and Leon B throw 12 and 11 significant strikes a minute"
    row2 = row.copy()
    row2["sty_high_pace"] = 0.0
    assert BC.reason("style", "fotn", row2, a, b).startswith("Striker vs striker: Max A and Leon B")
    row3 = pd.Series({"sty_high_pace": 0.0, "sty_strikers": 0.0, "sty_pace": 14.0, "sty_mixed": 1.0, "sty_sub_threat": 1.0})
    w = side("Kh N", "wrestler", 6.0)
    assert BC.reason("style", "fotn", row3, w, a) == "Striker vs grappler: Max A (pressure striker) against Kh N (wrestler)"
    row4 = pd.Series({"sty_high_pace": 0.0, "sty_strikers": 0.0, "sty_pace": 21.0, "sty_mixed": 0.0, "sty_sub_threat": 0.4})
    assert BC.reason("style", "fotn", row4, w, w) == "High-volume styles: 21 significant strikes thrown per minute between them"
    row5 = pd.Series({"sty_high_pace": 0.0, "sty_strikers": 0.0, "sty_pace": 12.0, "sty_mixed": 0.0, "sty_sub_threat": 3.0})
    assert BC.reason("style", "fotn", row5, w, w).startswith("Submission threats: 3.0")
    row6 = pd.Series({"sty_high_pace": 0.0, "sty_strikers": 0.0, "sty_pace": np.nan, "sty_mixed": 0.0, "sty_sub_threat": np.nan})
    assert BC.reason("style", "fotn", row6, w, w) is None          # nothing to say: the next factor group speaks
    for txt in (BC.reason("style", "fotn", r, a, b) for r in (row, row2)):
        for word in ("odds", "bet", "lock", "parlay"):
            assert word not in txt.lower()
