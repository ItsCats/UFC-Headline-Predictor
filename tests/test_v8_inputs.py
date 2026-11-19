"""v8 inputs of the fight-pick model (KnockoutCast tests): fighting styles, judges' round scores, FightMatrix
pre-fight ranks, the age curve and the line move. Every input must use only information from before the fight."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ufcpredictor import db
from ufcpredictor import fight_picks as F
from ufcpredictor import styles as S
from ufcpredictor.sources import fightmatrix as FM
from ufcpredictor.sources import scorecards as SC

from .helpers import add_detail_stats, make_world, truncate_after


def _ctx():
    from ufcpredictor.features.builder import FeatureContext

    return FeatureContext()


V8_SIDE = F.STYLE_SIDE + F.CARD_SIDE + F.FM_SIDE + F.FM_ALL_SIDE + F.AGE2_SIDE


def _v8_cols(D):
    return [c for c in D.columns if any(c in (f"a_{s}", f"b_{s}", f"d_{s}") for s in V8_SIDE)] + \
        S.STYLE_PAIR + S.STYLE_CONTEXT


def _decisions_with_cards(rnd_seed: int = 4) -> int:
    """Judges' round scores for every decision of the synthetic world (winner takes most rounds)."""
    import random

    rnd = random.Random(rnd_seed)
    rows = []
    for b in db.query("SELECT bout_id, fighter1_id, fighter2_id, winner_id, scheduled_rounds FROM bouts "
                      "WHERE method LIKE 'DEC%'"):
        for j in (1, 2, 3):
            for r in range(1, int(b["scheduled_rounds"] or 3) + 1):
                m = rnd.choice([1, 1, 1, -1, 2]) if b["winner_id"] == b["fighter1_id"] else rnd.choice([-1, -1, -1, 1, -2])
                rows.append((b["bout_id"], j, r, b["fighter1_id"], b["fighter2_id"], float(m)))
                rows.append((b["bout_id"], j, r, b["fighter2_id"], b["fighter1_id"], float(-m)))
    with db.session() as conn:
        conn.executemany("INSERT OR REPLACE INTO judge_rounds(bout_id, judge, round, fighter_id, opponent_id, margin) "
                         "VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def _fightmatrix_rows():
    """A FightMatrix row (rank, pre-fight rating) for both fighters of every bout."""
    rows = []
    for k, b in enumerate(db.query("SELECT b.bout_id, b.event_id, e.date, b.fighter1_id, b.fighter2_id FROM bouts b "
                                   "JOIN events e USING(event_id)")):
        for f in (b["fighter1_id"], b["fighter2_id"]):
            rows.append((f"e{b['event_id']}", f"fm{f}", b["event_id"], b["bout_id"], f, b["date"], f, "Lightweight",
                         (k % 300) + 1, 0, 1500.0 + k, 1490.0 + k, 1510.0 + k, "event", "now"))
    with db.session() as conn:
        conn.executemany("INSERT OR REPLACE INTO fightmatrix_ranks(fm_event_id, fm_fighter_id, event_id, bout_id, "
                         "fighter_id, event_date, name, division, rank, unranked, elo_pre, elo_mod_pre, glicko_pre, "
                         "capture, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)


def test_v8_inputs_ignore_everything_after_the_fight(tmp_db):
    """The style, judges' cards, FightMatrix and age columns of every bout before a cutoff are identical whether or
    not the database holds the bouts after the cutoff (nothing later leaks back)."""
    make_world(n_events=50)
    add_detail_stats()
    assert _decisions_with_cards() > 100
    _fightmatrix_rows()
    D_full = F.training_data(_ctx(), start="2000-01-01")
    cols = _v8_cols(D_full)
    assert D_full["a_sty_att_pm"].notna().mean() > 0.5 and D_full["a_jr_share"].notna().any()
    assert D_full["a_fm_elo"].notna().any() and D_full["a_age_x_wt"].notna().any()
    cutoff = sorted(D_full["date"].unique())[len(D_full["date"].unique()) * 2 // 3]
    truncate_after(cutoff)
    with db.session() as conn:      # also drop the later cards' FightMatrix rows and judges' scores
        conn.execute("DELETE FROM fightmatrix_ranks WHERE event_date >= ?", (cutoff,))
        conn.execute("DELETE FROM judge_rounds WHERE bout_id NOT IN (SELECT bout_id FROM bouts)")
    D_cut = F.training_data(_ctx(), start="2000-01-01")
    early = D_full[D_full["date"] < cutoff].set_index("bout_id").sort_index()
    D_cut = D_cut.set_index("bout_id").sort_index()
    assert list(early.index) == list(D_cut.index)
    pd.testing.assert_frame_equal(early[cols], D_cut[cols], check_dtype=False)


def test_style_stats_use_only_earlier_bouts_and_labels(tmp_db):
    make_world(n_events=40)
    add_detail_stats()
    ctx = _ctx()
    st = S.StyleStats(ctx)
    b = ctx.history.bouts.sort_values(["date", "bout_order"], ascending=[True, False])
    first = b.iloc[0]
    assert all(math.isnan(v) for v in st.at(first["fighter1_id"], first["date"]))     # no earlier bout
    f = ctx.history.fb["fighter_id"].value_counts().index[0]
    mine = b[(b["fighter1_id"] == f) | (b["fighter2_id"] == f)]
    when = mine.iloc[-1]["date"]
    rows = db.query("""SELECT s.sig_attempted att, o.sig_attempted oatt, bb.total_time_sec t FROM bout_stats s
                       JOIN bout_stats o ON o.bout_id = s.bout_id AND o.fighter_id != s.fighter_id
                       JOIN bouts bb ON bb.bout_id = s.bout_id JOIN events e ON e.event_id = bb.event_id
                       WHERE s.fighter_id = ? AND e.date < ? AND bb.total_time_sec > 0""", (f, when))
    v = dict(zip(S.STYLE_AXES, st.at(f, when)))
    assert v["sty_att_pm"] == pytest.approx(sum(r["att"] for r in rows) / (sum(r["t"] for r in rows) / 60))
    assert v["sty_out_share"] == pytest.approx(sum(r["att"] for r in rows) / sum(r["att"] + r["oatt"] for r in rows))
    D = F.training_data(_ctx(), start="2000-01-01")
    row = D[D["bout_id"] == mine.iloc[-1]["bout_id"]].iloc[0]
    sd = "a" if mine.iloc[-1]["fighter1_id"] == f else "b"
    assert np.allclose([row[f"{sd}_{c}"] for c in S.STYLE_AXES], list(v.values()), equal_nan=True)  # live = training
    # the reusable label (BonusCast): fixed thresholds
    assert S.style_label(None) == "unknown"
    base = dict(zip(S.STYLE_AXES, [8.0, 0.5, 0.0, 1.0, 0.7, 0.05, 0.05, 0.2, 0.8, 0.05, 0.4, 0.8]))
    assert S.style_label(base) == "striker"
    assert S.style_label({**base, "sty_grapple": 2.0, "sty_td_att15": 6.0}) == "wrestler"
    assert S.style_label({**base, "sty_grapple": 2.0, "sty_sub15": 2.5, "sty_td_att15": 1.0}) == "submission grappler"
    assert S.style_label({**base, "sty_out_share": 0.6}) == "pressure striker"
    assert S.style_label({**base, "sty_out_share": 0.44, "sty_acc_edge": 0.05}) == "counter striker"
    out = S.fighter_style(f, when, stats=st)
    assert out["label"] in S.LABELS and out["axes"]["sty_att_pm"] == pytest.approx(v["sty_att_pm"])


def test_style_matchups_swap_with_the_corners(tmp_db):
    make_world(n_events=40)
    add_detail_stats()
    D = F.training_data(_ctx(), start="2000-01-01")
    X = D.dropna(subset=["a_sty_td_edge", "b_sty_td_edge"]).head(30).reset_index(drop=True)
    Sw = F._swap(X)
    for ca, cb in S.STYLE_SWAP:
        assert np.allclose(Sw[ca], X[cb], equal_nan=True) and np.allclose(Sw[cb], X[ca], equal_nan=True)
    assert np.allclose(Sw["sty_pace"], X["sty_pace"])
    assert np.allclose(X["a_sty_td_edge"], X["a_sty_td_att15"] * (1 - X["b_sty_td_def"]))


def test_judges_cards_are_point_in_time_and_linked_by_name(tmp_db):
    make_world(n_events=40)
    b = db.query("SELECT bout_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM bouts "
                 "WHERE method LIKE 'DEC%' LIMIT 1")[0]
    csv_text = ("fight_id,judge_pos,round,primary_is_f1,primary_name,opponent_name,margin_raw\n"
                f"{b['bout_id']},1,1,True,{b['fighter2_name']},{b['fighter1_name']},1\n"
                f"{b['bout_id']},1,2,True,{b['fighter2_name']},{b['fighter1_name']},-2\n")
    rows = SC.link(SC.parse_rows(csv_text))
    # the name wins over the dataset's fighter-1 flag
    assert rows[0][3] == b["fighter2_id"] and rows[0][5] == 1.0 and rows[1][3] == b["fighter1_id"] and rows[1][5] == -1.0
    _decisions_with_cards()
    ctx = _ctx()
    cs = SC.CardStats(ctx)
    f = db.query("SELECT fighter_id, COUNT(DISTINCT bout_id) n FROM judge_rounds GROUP BY 1 ORDER BY n DESC LIMIT 1")[0]
    dates = db.query("SELECT DISTINCT e.date FROM judge_rounds j JOIN bouts bb USING(bout_id) JOIN events e "
                     "ON e.event_id = bb.event_id WHERE j.fighter_id = ? ORDER BY 1", (f["fighter_id"],))
    d0, d1 = dates[0]["date"], dates[1]["date"]
    assert cs.at(f["fighter_id"], d0)[3] == 0 and math.isnan(cs.at(f["fighter_id"], d0)[0])   # first decision: none before
    rr = db.query("SELECT j.margin FROM judge_rounds j JOIN bouts bb USING(bout_id) JOIN events e ON e.event_id = "
                  "bb.event_id WHERE j.fighter_id = ? AND e.date < ?", (f["fighter_id"], d1))
    won = sum(1.0 if r["margin"] > 0 else 0.5 if r["margin"] == 0 else 0.0 for r in rr)
    v = cs.at(f["fighter_id"], d1)
    assert v[3] == 1 and v[0] == pytest.approx((won + SC.SHRINK_ROUNDS / 2) / (len(rr) + SC.SHRINK_ROUNDS))
    assert v[1] == pytest.approx(np.mean([r["margin"] for r in rr]))


def test_cards_decision_shift_and_move_features(tmp_db, monkeypatch):
    make_world(n_events=60)
    _decisions_with_cards()
    D = F.training_data(_ctx(), start="2000-01-01").reset_index(drop=True)
    monkeypatch.setattr(F, "CARDS_DEC_MIN", 10)
    monkeypatch.setattr(F, "FIGHT_WEEK_INNER_YEARS", 1)
    m0 = F.FightPickModel().fit(D)
    m1 = F.FightPickModel(cards_dec=True).fit(D)
    assert m1.cd is not None and m0.cd is None
    X = D.tail(60).reset_index(drop=True)
    p0, p1 = m0.outcome_proba(X), m1.outcome_proba(X)
    # only the split of the decisions moves: P(decision) and each side's KO / submission stay
    assert np.allclose(p0[:, 2] + p0[:, 5], p1[:, 2] + p1[:, 5]) and np.allclose(p0[:, [0, 1, 3, 4]], p1[:, [0, 1, 3, 4]])
    # the line move is an input only of the with-betting-odds trees, never of the stats-only model
    st = F.FightPickModel(move_features=True).fit(D)
    mk = F.FightPickModel(market=True, move_features=True).fit(D)
    assert not set(st.cols) & set(F.PROP_COLS) and set(F.MOVE_COLS) <= set(mk.cols)
    assert not set(mk.cols) & (set(F.PROP_COLS) - set(F.MOVE_COLS))


def test_age_curve_follows_the_imputed_age(tmp_db):
    make_world(n_events=40)
    with db.session() as conn:
        conn.execute("UPDATE fighters SET dob = NULL WHERE fighter_id IN (SELECT fighter_id FROM fighters LIMIT 5)")
    D = F.training_data(_ctx(), start="2000-01-01")
    miss = D["a_age"].isna()
    assert miss.any() and D.loc[miss, "a_age_over30"].isna().all()
    imp = F.Imputer().fit(D)
    X = imp.transform(D)
    med = imp.median["age"]
    ac = F.age_columns(np.full(int(miss.sum()), med), X.loc[miss, "weight_lbs"], X.loc[miss, "a_layoff"],
                       X.loc[miss, "a_ufc_min"], X.loc[miss, "a_ko_loss_rate"])
    for c, v in ac.items():       # a missing date of birth looks exactly like a median-age fighter
        assert np.allclose(X.loc[miss, f"a_{c}"], v, equal_nan=True)
    v = F.age_columns([36.0, 25.0, np.nan], [265.0, 125.0, 155.0], [365.0, 100.0, 50.0], [120.0, 0.0, 10.0],
                      [0.5, 0.0, 0.1])
    assert v["age_over30"][0] == 6 and v["age_over34"][0] == 2 and v["age_x_wt"][0] == pytest.approx(6 * 105 / 100)
    assert v["age_wear"][0] == pytest.approx(12.0) and v["age_layoff"][0] == pytest.approx(6.0)
    assert v["age_over30"][1] == 0 and np.isnan(v["age_chin"][2])


CARD_HTML = """<table class="tblRank"><tr><td>Bout</td></tr><tr>
<td onmouseover="LoadCustomData('stat','|1500|<span style=color:green>1560</span>|1490|<span style=color:green>1550</span>|1510|<span style=color:green>1570</span>||'); TagToTip('tip_div')">
<span style='white-space: nowrap;'>[#212 LW]</span><br/><strong><a class='sherLink' href='/fighter-profile/Jane%20Roe/111/'>John O'Doe</a></strong></td>
<td onmouseover="LoadCustomData('stat','|1700|<span style=color:red>1650</span>|1690|<span style=color:red>1640</span>|1720|<span style=color:red>1660</span>||'); TagToTip('tip_div')">
[NR]<br/><strong><a class='sherLink' href='/fighter-profile/Max%20Poe/222/'>Max Poe</a></strong></td></tr></table>
<div id="comments"><a href='/fighter-profile/Someone%20Else/333/'>Someone Else</a></div>"""


def test_fightmatrix_parsing_keeps_only_pre_fight_values(tmp_db):
    cells = FM.parse_card(CARD_HTML)
    assert [c["fm_fighter_id"] for c in cells] == ["111", "222"]          # comments / menus never count
    a, b = cells
    assert a["rank"] == 212 and a["division"] == "Lightweight" and a["unranked"] == 0
    assert (a["elo_pre"], a["elo_mod_pre"], a["glicko_pre"]) == (1500.0, 1490.0, 1510.0)   # not the post-fight 1560
    assert b["rank"] is None and b["unranked"] == 1 and b["elo_pre"] == 1700.0
    lst = FM.parse_event_list("<tr><td class='tdRank'>2026-11-14</td><td class='tdRank'><a class='redLink' "
                              "href='/event/UFC%20334/343880/'>UFC 334: A vs. B</a></td></tr>")
    assert lst == [{"fm_event_id": "343880", "date": "2026-11-14", "name": "UFC 334: A vs. B",
                    "path": "/event/UFC%20334/343880/"}]
    bouts = [{"bout_id": "b1", "fighter1_id": "f1", "fighter2_id": "f2", "fighter1_name": "John O'Doe",
              "fighter2_name": "Maxwell Poe"}]
    linked = FM.link_fighters(cells, bouts)
    assert [(r["fighter_id"], r["bout_id"]) for r in linked] == [("f1", "b1"), ("f2", "b1")]   # name, then surname
    # only early-career fighters get the FM_SIDE values; FM_ALL_SIDE for everyone
    v = F.fm_values([{"rank": 212, "unranked": 0, "elo_pre": 1500.0, "glicko_pre": 1510.0}, None,
                     {"rank": 3, "unranked": 0, "elo_pre": 2100.0, "glicko_pre": 2000.0}], [0.0, 1.0, 9.0])
    assert v["fm_elo"][0] == 1500.0 and v["fm_lrank"][0] == pytest.approx(math.log(212))
    assert math.isnan(v["fm_elo"][1]) and math.isnan(v["fm_nr"][1])
    assert math.isnan(v["fm_elo"][2]) and v["fm_elo_all"][2] == 2100.0


PROFILE_HTML = """<h2>Complete Professional MMA Fight History</h2><table>
<tr onmouseover="LoadCustomData('stat','A|B|NR|NR|A|B|||||'); TagToTip('tip_div')"><td>upcoming</td></tr>
<tr onmouseover="LoadCustomData('stat','A|C|#9 LW|#4 LW|A|C|1600|<span style=color:green>1650</span>|1700|<span style=color:red>1660</span>|1590|<span style=color:green>1640</span>|1690|<span style=color:red>1655</span>|1610|<span style=color:green>1666</span>|1705|<span style=color:red>1670</span>||'); TagToTip('tip_div')"><td>W</td></tr>
<tr onmouseover="LoadCustomData('stat','A|D|NR|NR|A|D|1500|<span style=color:green>1600</span>|1400|<span style=color:red>1380</span>|1500|<span style=color:green>1590</span>|1400|<span style=color:red>1390</span>|1500|<span style=color:green>1610</span>|1400|<span style=color:red>1370</span>||'); TagToTip('tip_div')"><td>W</td></tr>
</table>"""


def test_fightmatrix_update_reads_cards_and_respects_robots(tmp_db):
    import httpx

    from ufcpredictor.http import HttpClient, _Robots
    from ufcpredictor.ingest import pipeline

    make_world(n_events=6)
    ev = db.query("SELECT e.event_id, e.date FROM events e ORDER BY e.date LIMIT 1")[0]
    b = db.query("SELECT fighter1_name, fighter2_name FROM bouts WHERE event_id=? LIMIT 1", (ev["event_id"],))[0]
    card = CARD_HTML.replace("John O'Doe", b["fighter1_name"]).replace("Max Poe", b["fighter2_name"])
    listing = (f"<tr><td class='tdRank'>{ev['date']}</td><td class='tdRank'><a class='redLink' "
               f"href='/event/Card/9001/'>UFC Test</a></td></tr>")
    seen: list[str] = []

    def handler(robots):
        def h(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text=robots)
            if request.url.path.startswith("/past-events-search"):
                return httpx.Response(200, text=listing)
            if request.url.path == "/event/Card/9001/":
                return httpx.Response(200, text=card)
            return httpx.Response(404)
        return h

    _Robots.clear()
    http = HttpClient("fightmatrix", min_interval=0.0, max_retries=0,
                      transport=httpx.MockTransport(handler("User-agent: *\nDisallow:\n")))
    out = FM.backfill(http=http, since="2000-01-01")
    assert out["events"] == 1 and out["linked"] == 2
    rows = db.query("SELECT fighter_id, bout_id, rank, elo_pre, elo_post FROM fightmatrix_ranks ORDER BY rank IS NULL, rank")
    assert rows[0]["rank"] == 212 and rows[0]["elo_pre"] == 1500.0 and rows[0]["elo_post"] == 1560.0
    assert all(r["bout_id"] for r in rows)
    # the next bout of that fighter carries the value after this card, never this card's pre-fight value
    cur = FM.current_ratings([rows[0]["fighter_id"]], "2100-01-01")
    assert cur[rows[0]["fighter_id"]]["elo_pre"] == 1560.0
    assert FM.current_ratings([rows[0]["fighter_id"]], ev["date"]) == {}          # nothing before the card itself
    assert FM.backfill(http=http, since="2000-01-01")["events"] == 0             # resumable: done cards are skipped
    # robots.txt disallowing the site: nothing is fetched beyond robots.txt
    with db.session() as conn:
        conn.execute("DELETE FROM fightmatrix_status")
    _Robots.clear()
    seen.clear()
    blocked = HttpClient("fightmatrix", min_interval=0.0, max_retries=0, cache_path=tmp_db / "empty_cache.sqlite3",
                         transport=httpx.MockTransport(handler("User-agent: *\nDisallow: /\n")))
    assert FM.backfill(http=blocked, since="2000-01-01")["events"] == 0
    assert set(seen) <= {"/robots.txt"}
    _Robots.clear()
    assert pipeline.STEP_ORDER.index("fightmatrix") < pipeline.STEP_ORDER.index("finalize")
    assert pipeline.STEP_SOURCE["fightmatrix"] is None


def test_fightmatrix_live_rating_is_the_value_after_the_last_fight():
    # the rating carried into the next fight = the fighter's own value after the newest completed fight
    assert FM.parse_profile_rating(PROFILE_HTML) == {"elo_pre": 1650.0, "elo_mod_pre": 1640.0, "glicko_pre": 1666.0}
    assert FM.parse_profile_rating("<html></html>") == dict.fromkeys(FM.RATING_KEYS)
    assert FM.parse_upcoming_date("<p>Saturday, November 21st 2026</p>") == "2026-11-21"
