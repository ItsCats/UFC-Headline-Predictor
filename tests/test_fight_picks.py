"""Fight picks: point-in-time training data, corner symmetry, backtest output and card predictions."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ufcpredictor import db
from ufcpredictor import fight_picks as F

from .helpers import make_world


def _ctx():
    from ufcpredictor.features.builder import FeatureContext

    return FeatureContext()


def test_training_data_is_point_in_time(tmp_db):
    w = make_world(n_events=50)
    D = F.training_data(_ctx(), start="2000-01-01")
    assert len(D) > 100 and set(D["y"]) <= set(range(6))
    first = D.sort_values("date").iloc[0]
    # nobody has UFC history before the first event: features cannot leak that bout's own result
    assert first["a_n_fights"] == 0 and first["b_n_fights"] == 0
    # a fighter's record features only count bouts strictly before the bout date
    ev_date = {e["event_id"]: e["date"] for e in w["events"]}
    last = D.sort_values("date").iloc[-1]
    a_id = db.query("SELECT fighter1_id FROM bouts WHERE bout_id=?", (last["bout_id"],))[0]["fighter1_id"]
    n_before = sum(1 for b in w["bouts"] if a_id in (b["fighter1_id"], b["fighter2_id"]) and ev_date[b["event_id"]] < last["date"])
    assert last["a_n_fights"] == n_before


def test_a_result_without_a_weight_class_does_not_stop_training(tmp_db):
    """UFCStats lists some bouts without a division ('UFC BMF Title Bout', December 2026): pandas reads that as NaN."""
    make_world(n_events=30)
    bid = db.query("SELECT b.bout_id FROM bouts b JOIN events e USING(event_id) ORDER BY e.date DESC, b.bout_order")[0]["bout_id"]
    with db.session() as conn:
        conn.execute("UPDATE bouts SET weight_class=NULL WHERE bout_id=?", (bid,))
    D = F.training_data(_ctx(), start="2000-01-01").set_index("bout_id")
    assert np.isnan(D.loc[bid, "weight_lbs"]) and D["weight_lbs"].notna().sum() == len(D) - 1


def test_model_is_corner_symmetric_and_backtest_reports(tmp_db, monkeypatch):
    make_world(n_events=60)
    D = F.training_data(_ctx(), start="2000-01-01")
    m = F.FightPickModel().fit(D)
    X = D[m.cols].head(20)
    p = m.outcome_proba(X)
    q = m.outcome_proba(F._swap(X))
    assert np.allclose(p, q[:, F.SWAP], atol=1e-9)              # swapping corners mirrors every outcome
    assert np.allclose(p.sum(axis=1), 1)
    rp = m.round_proba(X, 0.0, np.full(len(X), 3.0))
    assert np.allclose(rp.sum(axis=1), 1) and np.all(rp[:, 3:] == 0)   # no rounds 4-5 in 3-round bouts
    years = sorted({d[:4] for d in D["date"]})
    monkeypatch.setattr(F, "FIRST_TEST_YEAR", int(years[len(years) // 2]))
    ev = F.backtest(D.assign(date=D["date"]))
    if ev.get("available"):
        for k in ("winner_accuracy", "elo_winner_accuracy", "exact_outcome_accuracy", "method_accuracy_given_winner"):
            assert 0 <= ev[k] <= 1


def test_predict_card(tmp_db, monkeypatch, tmp_path):
    make_world(n_events=50)
    monkeypatch.setattr(F, "_path", lambda: tmp_path / "fight_picks.joblib")
    F._CACHE.clear()
    res = F.train(progress=lambda p, m: None, with_backtest=False)
    assert res["n_bouts"] > 0
    ev_date = (date.today() + timedelta(days=10)).isoformat()
    c = _ctx()
    champ = c.champs.state_at(ev_date, c.ranks.at(ev_date))["Lightweight"]["undisputed"]   # title bouts: lightweight
    assert champ
    fighters = [r["fighter_id"] for r in db.query("SELECT fighter_id FROM fighters WHERE fighter_id LIKE 'li%' "
                                                  "ORDER BY fighter_id") if r["fighter_id"] != champ][:4]
    lw_opp, lw_champ = fighters[3], champ
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": "up1", "name": "UFC 999: A vs. B", "date": ev_date,
                                         "event_type": "numbered", "status": "scheduled", "source": "t", "retrieved_at": "x"}], ["event_id"])
        db.upsert_many(conn, "scheduled_bouts", [
            {"event_id": "up1", "source": "espn", "bout_order": 0, "is_main_event": 1, "fighter1_name": "A", "fighter2_name": "B",
             "fighter1_id": fighters[0], "fighter2_id": fighters[1], "weight_class": "Lightweight", "first_seen_at": "x", "last_seen_at": "2026-01-02"},
            {"event_id": "up1", "source": "espn", "bout_order": 1, "is_main_event": 0, "fighter1_name": "C", "fighter2_name": "New Guy",
             "fighter1_id": fighters[2], "fighter2_id": None, "weight_class": "Lightweight", "first_seen_at": "x", "last_seen_at": "2026-01-02"},
            {"event_id": "up1", "source": "espn", "bout_order": 2, "is_main_event": 0, "fighter1_name": "D", "fighter2_name": "Champ",
             "fighter1_id": lw_opp, "fighter2_id": lw_champ, "weight_class": "Lightweight", "first_seen_at": "x", "last_seen_at": "2026-01-02"}],
            ["event_id", "source", "fighter1_name", "fighter2_name"])
    from ufcpredictor import predict as PR
    monkeypatch.setattr(PR, "live_context", _ctx)
    card = F.predict_card(db.query("SELECT * FROM events WHERE event_id='up1'")[0])
    assert card["available"] and len(card["bouts"]) == 3 and card["disclaimer"]
    main, debut, title = card["bouts"]
    # a champion defending the title outside the main event: still a 5-round title fight
    assert title["title_fight"] and title["scheduled_rounds"] == 5
    assert not any(str(k).startswith("_") for k in (card["evaluation"] or {}))
    assert main["scheduled_rounds"] == 5 and abs(sum(main["outcomes"].values()) - 1) < 1e-6
    assert main["pick"]["method"] in ("KO/TKO", "Submission", "Decision")
    assert (main["pick"]["round"] is None) == (main["pick"]["method"] == "Decision")
    assert set(main["finish_by_round"]) == {"1", "2", "3", "4", "5"}
    assert debut["debut"] == ["New Guy"] and debut["scheduled_rounds"] == 3


def test_ratings_are_point_in_time_and_glicko_rd_shrinks(tmp_db):
    make_world(n_events=40)
    ctx = _ctx()
    R = F.Ratings(ctx)
    b = ctx.history.bouts.dropna(subset=["fighter1_id", "fighter2_id"]).sort_values("date")
    first = b.iloc[0]
    # before anyone's first bout: neutral rating, maximum uncertainty, no adjusted stats yet
    off, dfn, tdo, tdd, r, rd = R.before(first["fighter1_id"], first["bout_id"])
    assert r == 1500.0 and rd == F.Ratings.RD0 and off == 0.0
    # a fighter with several bouts ends with a smaller rating deviation than a newcomer
    busiest = ctx.history.fb["fighter_id"].value_counts().index[0]
    assert R.state[busiest]["rd"] < F.Ratings.RD0
    # Glicko win probability is symmetric
    p = R.win_prob(1700, 80, 1500, 200)
    assert 0.5 < p < 1 and abs(p + R.win_prob(1500, 200, 1700, 80) - 1) < 1e-9


def test_new_feature_groups_are_switchable(tmp_db):
    make_world(n_events=30)
    D = F.training_data(_ctx(), start="2000-01-01")
    for g in ("adjusted", "glicko", "pre_ufc"):
        assert F.group_columns([g]) <= set(D.columns)
    on = F.FightPickModel(excluded_groups=()).fit(D)
    off = F.FightPickModel(excluded_groups=("adjusted", "glicko", "pre_ufc")).fit(D)
    assert "d_glicko" in on.cols and "d_glicko" not in off.cols


def test_pick_explanations_point_the_right_way(tmp_db):
    make_world(n_events=60)
    D = F.training_data(_ctx(), start="2000-01-01")
    m = F.FightPickModel().fit(D)
    X = D[m.cols].head(30).reset_index(drop=True)
    A = D[[c for c in D.columns if c.startswith("a_")]].head(30).rename(columns=lambda c: c[2:]).reset_index(drop=True)
    B = D[[c for c in D.columns if c.startswith("b_")]].head(30).rename(columns=lambda c: c[2:]).reset_index(drop=True)
    p = m.outcome_proba(X)[:, :3].sum(axis=1)
    pick_a = [bool(v >= 0.5) for v in p]
    why = F.explain_picks(m, X, A, B, ["A"] * 30, ["B"] * 30, pick_a)
    assert len(why) == 30
    for w in why:
        assert all(f["impact"] > 0 for f in w["factors_for"]) and all(f["impact"] < 0 for f in w["factors_against"])
        assert w["summary"]
    # corner symmetry: explaining the mirrored bout gives the same factor sizes
    c1 = F._contributions(m, X)
    c2 = F._contributions(m, F._swap(X))
    contrib = (c1 - c2) / 2
    contrib_sw = (c2 - c1) / 2
    assert np.allclose(contrib, -contrib_sw)
    # the new stat features have readable labels
    labels = {f[0]: f[1] for f in F.FACTORS}
    assert labels["control"] == "Control time" and labels["ko_durability"] == "Durability vs knockouts"
    assert labels["replacement"] == "Short-notice replacement"
    assert all(F._BASE_TO_FACTOR.get(c) for c in F.STATS2 + F.REPL_SIDE)


def test_missing_physical_data_carries_no_signal(tmp_db):
    from .helpers import add_detail_stats

    make_world(n_events=60)
    add_detail_stats()
    D = F.training_data(_ctx(), start="2000-01-01")
    m = F.FightPickModel().fit(D)
    imp = m.imputer
    phys = ("reach", "height", "southpaw", "age", "home", "region_home")
    X = D.head(40).reset_index(drop=True)
    # a fighter without reach / height / stance / age on record is treated as a typical fighter of the division
    gone = X.copy()
    for c in phys:
        gone[f"a_{c}"] = np.nan
    filled = imp.transform(gone)
    for c in phys:
        assert filled[f"a_{c}"].notna().all()
        assert np.allclose(filled[f"d_{c}"], filled[f"a_{c}"] - filled[f"b_{c}"])
    key = f"{int(X['weight_lbs'][0])}|0"
    assert filled["a_reach"][0] == imp.by_div["reach"].get(key, imp.median["reach"])
    assert filled["a_southpaw"].eq(0).all() and filled["a_home"].eq(0).all()
    # ... so "missing" and "typical for the division" give exactly the same prediction
    typical = X.copy()
    for c in phys:
        typical[f"a_{c}"] = filled[f"a_{c}"]
        typical[f"d_{c}"] = typical[f"a_{c}"] - typical[f"b_{c}"]
    assert np.allclose(m.outcome_proba(gone), m.outcome_proba(typical))
    # the medians come from the training rows only
    early = D[D["date"] < D["date"].iloc[len(D) // 2]]
    assert F.Imputer().fit(early).median["reach"] == np.nanmedian(np.concatenate([early["a_reach"], early["b_reach"]]))


def test_title_fight_rule():
    champs = {"Lightweight": {"undisputed": "champ", "interim": "interim"}, "Welterweight": {"undisputed": "ww", "interim": None}}
    assert F.bout_format("Lightweight", "champ", "x", False, champs) == (1.0, 5.0)     # co-main title fight
    assert F.bout_format("Lightweight", "y", "interim", False, champs) == (1.0, 5.0)   # interim title
    assert F.bout_format("Lightweight", "x", "y", True, champs) == (0.0, 5.0)          # non-title main event
    assert F.bout_format("Lightweight", "ww", "y", False, champs) == (0.0, 3.0)        # champion of another division
    assert F.bout_format("Catch Weight", "champ", "y", False, champs) == (0.0, 3.0)
    assert F.bout_format("Catch Weight", "champ", "y", True, champs) == (1.0, 5.0)
    assert F.bout_format(None, "x", "y", False, {}) == (0.0, 3.0)


def test_round_prior():
    import pandas as pd

    rows = []
    # more than 10 years before the last bout: only round-3 KOs (ignored); recent: KOs mostly in round 1, subs round 2
    rows += [{"date": "2005-06-01", "y": 0, "round": 3, "five_rounds": 0.0}] * 50
    rows += [{"date": "2020-06-01", "y": 0, "round": 1, "five_rounds": 0.0}] * 60
    rows += [{"date": "2021-06-01", "y": 3, "round": 2, "five_rounds": 0.0}] * 20
    rows += [{"date": "2022-06-01", "y": 1, "round": 2, "five_rounds": 0.0}] * 30
    rows += [{"date": "2022-06-01", "y": 2, "round": 3, "five_rounds": 0.0}] * 100      # decisions ignored
    rows += [{"date": "2023-06-01", "y": 4, "round": 4, "five_rounds": 1.0}] * 10
    pr = F.RoundPrior().fit(pd.DataFrame(rows))
    ko = pr.proba(0.0, [3, 5])
    sub = pr.proba(1.0, [3, 5])
    assert np.allclose(ko.sum(axis=1), 1) and np.allclose(sub.sum(axis=1), 1)
    assert np.all(ko[0, 3:] == 0)                                          # no rounds 4-5 in 3-round bouts
    assert np.allclose(ko[0, :3], (np.array([60, 20, 0]) + 1) / 83)         # Laplace-smoothed shares
    assert int(np.argmax(sub[0])) == 1 and int(np.argmax(sub[1])) == 3
    assert np.allclose(ko[1], 1 / 5)                                        # no 5-round KOs: uniform
    # the model's round_proba is this prior
    m = F.FightPickModel()
    m.rounds = pr
    assert np.allclose(m.round_proba(None, 0.0, np.array([3.0, 5.0])), ko)


def _round_world(n=3000, seed=0):
    """Synthetic finishes: the more both fighters finished in round 1 before, the likelier a round-1 finish."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 0.5, n), rng.uniform(0, 0.5, n)
    five = (rng.uniform(size=n) < 0.2).astype(float)
    y = rng.choice([0, 1, 3, 4], n)
    p1 = np.clip(0.25 + (a + b), 0, 0.95)
    rnd = np.where(rng.uniform(size=n) < p1, 1, np.where(five > 0, rng.integers(2, 6, n), rng.integers(2, 4, n)))
    days = rng.integers(0, 10 * 365, n)
    dates = (pd.Timestamp("2014-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    D = pd.DataFrame({"date": dates, "y": y, "round": rnd, "five_rounds": five,
                      "a_r1_fin_win_rate": a, "b_r1_fin_win_rate": b, "a_elo": 1500.0, "b_elo": 1500.0,
                      "weight_lbs": 155.0, "womens": 0.0, "title": 0.0})
    return D.sort_values("date").reset_index(drop=True)


def test_round_model_learns_fight_specific_rounds():
    D = _round_world()
    rm = F.RoundModel().fit(D)
    assert rm.weight > 0 and rm.lam in F.ROUND_LAMBDAS            # chosen inside the training data
    X = D.head(200)
    for sub in (0.0, 1.0):
        for n in (3.0, 5.0):
            p = rm.proba(X, sub, np.full(len(X), n))
            assert np.allclose(p.sum(axis=1), 1) and np.all(p >= 0)
            assert np.all(p[:, int(n):] == 0)                       # nothing beyond the scheduled rounds
    lo = D.head(1).assign(a_r1_fin_win_rate=0.0, b_r1_fin_win_rate=0.0)
    hi = D.head(1).assign(a_r1_fin_win_rate=0.5, b_r1_fin_win_rate=0.5)
    assert rm.proba(hi, 0.0, [3.0])[0, 0] > rm.proba(lo, 0.0, [3.0])[0, 0] + 0.1
    # corner symmetric: the inputs are the mean of both fighters
    sw = X.rename(columns={"a_r1_fin_win_rate": "b_r1_fin_win_rate", "b_r1_fin_win_rate": "a_r1_fin_win_rate"})
    assert np.allclose(rm.proba(sw, 0.0, np.full(len(X), 3.0)), rm.proba(X, 0.0, np.full(len(X), 3.0)))
    # weight 0 (or no signal / too little data) is exactly the prior
    pr = F.RoundPrior().fit(D)
    flat = F.RoundModel(lam=10.0, weight=0.0).fit(D)
    assert np.allclose(flat.proba(X, 1.0, np.full(len(X), 5.0)), pr.proba(1.0, np.full(len(X), 5.0)))
    tiny = F.RoundModel().fit(D.head(50))
    assert tiny.weight == 0 and np.allclose(tiny.proba(X, 0.0, np.full(len(X), 3.0)), F.RoundPrior().fit(D.head(50)).proba(0.0, np.full(len(X), 3.0)))
    # the model's round_proba uses it
    m = F.FightPickModel()
    m.rounds = rm
    assert np.allclose(m.round_proba(X, 0.0, np.full(len(X), 3.0)), rm.proba(X, 0.0, np.full(len(X), 3.0)))


def test_backtest_per_bout_probabilities_and_bootstrap(tmp_db, monkeypatch):
    make_world(n_events=60)
    D = F.training_data(_ctx(), start="2000-01-01")
    years = sorted({d[:4] for d in D["date"]})
    monkeypatch.setattr(F, "FIRST_TEST_YEAR", int(years[-1]))
    ev = F.backtest(D, seeds=(7, 11), min_train=100)
    assert ev["available"]
    R = ev["_bouts"]
    assert len(R) == ev["n_bouts"] and np.allclose(R[[f"p{k}" for k in range(6)]].sum(axis=1), 1)
    assert "_bouts" not in F.public_evaluation(ev) and "missing_physical_bouts" in ev
    same = F.paired_bootstrap(R, R, n_boot=200)
    assert same["n"] == len(R) and all(same[k] == (0.0, 0.0, 0.0) for k in ("d_win", "d_win_ll", "d_out_ll"))
    worse = R.copy()
    worse[[f"p{k}" for k in range(6)]] = 1 / 6
    d = F.paired_bootstrap(R, worse, n_boot=200)
    assert d["d_out_ll"][0] == pytest.approx(np.log(6) + np.mean(np.log(R[[f"p{k}" for k in range(6)]].to_numpy()[np.arange(len(R)), R["y"]])))


def test_career_stats_and_replacements_are_point_in_time(tmp_db):
    from .helpers import add_detail_stats

    w = make_world(n_events=40)
    add_detail_stats()
    ctx = _ctx()
    cs = F.CareerStats(ctx)
    b = ctx.history.bouts.sort_values(["date", "bout_order"], ascending=[True, False])
    first = b.iloc[0]
    v = cs.before(first["fighter1_id"], first["bout_id"], first["date"])
    assert np.isnan(v[F.STATS2.index("ko_loss_rate")]) and np.isnan(v[F.STATS2.index("ctrl15")])
    # after all bouts: KO-loss rate = KO losses / UFC fights, last result = the last bout's
    f = ctx.history.fb["fighter_id"].value_counts().index[0]
    mine = b[(b["fighter1_id"] == f) | (b["fighter2_id"] == f)]
    ko_losses = ((mine["winner_id"] != f) & (mine["method"] == "KO/TKO")).sum()
    live = cs.live(f, "2100-01-01")
    assert abs(live[F.STATS2.index("ko_loss_rate")] - ko_losses / len(mine)) < 1e-9
    assert live[F.STATS2.index("last_res")] == (1.0 if mine.iloc[-1]["winner_id"] == f else -1.0)
    # the value before a bout equals the live value on that date (training and serving agree)
    k = mine.iloc[-1]
    assert np.allclose(cs.before(f, k["bout_id"], k["date"]), cs.live(f, k["date"]), equal_nan=True)
    # replacements from the withdrawals table: the stayed opponent's new opponent replaced the withdrawn fighter
    bt = w["bouts"][-5]
    ev_date = next(e["date"] for e in w["events"] if e["event_id"] == bt["event_id"])
    with db.session() as conn:
        db.upsert_many(conn, "withdrawals", [{"event_id": bt["event_id"], "fighter_id": "someone_else",
                                              "opponent": bt["fighter1_name"], "note_date": ev_date, "event_date": ev_date,
                                              "days_before": 9}], ["event_id", "fighter_id", "note_date"])
    D = F.training_data(_ctx(), start="2000-01-01")
    row = D[D["bout_id"] == bt["bout_id"]].iloc[0]
    assert row["b_repl"] == 1 and row["a_repl"] == 0 and row["b_repl_days"] == 9
    assert D.loc[D["date"] < ev_date, "a_repl"].isna().all()                   # before the data starts: unknown
    assert (D.loc[(D["date"] >= ev_date) & (D["bout_id"] != bt["bout_id"]), "a_repl"] == 0).all()


def test_live_replacements(tmp_db):
    from types import SimpleNamespace

    import pandas as pd

    ev_day = date(2030, 6, 1)

    def iso(n):
        return (ev_day - timedelta(days=n)).isoformat() + "T00:00:00Z"

    card = [{"fighter1_id": "a", "fighter2_id": "b", "fighter1_name": "Alpha One", "fighter2_name": "Bravo Two",
             "first_seen_at": iso(10)},
            {"fighter1_id": "c", "fighter2_id": "e", "fighter1_name": "Charlie", "fighter2_name": "Echo", "first_seen_at": iso(10)},
            {"fighter1_id": "g", "fighter2_id": "h", "fighter1_name": "Golf", "fighter2_name": "Hotel", "first_seen_at": iso(60)}]
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": "up", "name": "UFC X", "date": ev_day.isoformat(), "status": "scheduled",
                                         "source": "t"}], ["event_id"])
        db.upsert_many(conn, "withdrawals", [{"event_id": "up", "fighter_id": "gone", "opponent": "Alpha One",
                                              "note_date": iso(12)[:10], "event_date": ev_day.isoformat(), "days_before": 12}],
                       ["event_id", "fighter_id", "note_date"])
        db.upsert_many(conn, "scheduled_bouts", [{"event_id": "up", "source": "espn", "bout_order": i, "is_main_event": int(i == 0),
                                                  "last_seen_at": iso(1), **r} for i, r in enumerate(card)],
                       ["event_id", "source", "fighter1_name", "fighter2_name"])
        # c was logged earlier on this card against someone else: c stayed, e stepped in
        db.upsert_many(conn, "pick_log", [{"event_id": "up", "pair": "c|old", "kind": "first", "fighter1_id": "c",
                                           "fighter2_id": "old", "made_at": iso(30)}], ["event_id", "pair", "kind"])
    bouts = pd.DataFrame(columns=["event_id", "bout_id", "fighter1_id", "fighter2_id", "fighter1_name", "fighter2_name"])
    R = F.Replacements(SimpleNamespace(history=SimpleNamespace(bouts=bouts)))
    out = R.live({"event_id": "up", "date": ev_day.isoformat()}, card)
    assert out[0] == ("b", 12.0)          # from the withdrawal note: Alpha One's opponent pulled out
    assert out[1] == ("e", 10.0)          # a late addition to an announced card
    assert out[2][0] is None              # booked two months out
    # v6: the event article's bout changes come first (read on every data update, so a late change reaches the picks)
    with db.session() as conn:
        db.upsert_many(conn, "bout_changes", [{"event_id": "up", "fighter_id": "h", "event_date": ev_day.isoformat(),
                                               "bout_id": None, "report_date": None, "days_before": 5, "source": "t",
                                               "sentence": "Hotel stepped in."}], ["event_id", "fighter_id"])
        db.upsert_many(conn, "fight_week_state", [{"title": "UFC X", "event_id": "up", "event_date": "2001-01-01"}], ["title"])
    R = F.Replacements(SimpleNamespace(history=SimpleNamespace(bouts=bouts)))
    out = R.live({"event_id": "up", "date": ev_day.isoformat()}, card)
    assert out[2] == ("h", 5.0) and out[0] == ("b", 12.0)
    assert F.short_notice([1.0, 1.0, 1.0, 0.0, float("nan")], [5.0, 30.0, float("nan"), float("nan"), float("nan")])[:4] == \
        [1.0, 0.0, 0.0, 0.0]


def test_fight_week_shift(tmp_db, monkeypatch):
    """v6: short-notice replacements shift P(win) through a coefficient fitted inside the training data."""
    make_world(n_events=60)
    D = F.training_data(_ctx(), start="2000-01-01").reset_index(drop=True)
    assert {"a_short_notice", "b_short_notice", "d_short_notice"} <= set(D.columns)
    # the short-notice fighter loses most of the time in this world
    rng = np.random.default_rng(0)
    flag = rng.random(len(D)) < 0.3
    a_won = D["y"].to_numpy() < 3
    lose_a = flag & (~a_won | (rng.random(len(D)) < 0.15))
    lose_b = flag & ~lose_a
    D["a_short_notice"] = lose_a.astype(float)
    D["b_short_notice"] = lose_b.astype(float)
    D["d_short_notice"] = D["a_short_notice"] - D["b_short_notice"]
    monkeypatch.setattr(F, "FIGHT_WEEK_INNER_YEARS", 1)
    monkeypatch.setattr(F, "FIGHT_WEEK_MIN_FLAGGED", 10)
    m = F.FightPickModel().fit(D)
    assert m.fw is not None and m.fw["beta"] < -0.3 and "d_short_notice" not in m.cols   # not a tree / regression input
    off = F.FightPickModel(fight_week=False).fit(D)
    assert off.fw is None
    X = D.head(60).reset_index(drop=True)
    p, q, p0 = m.outcome_proba(X), m.outcome_proba(F._swap(X)), off.outcome_proba(X)
    assert np.allclose(p, q[:, F.SWAP], atol=1e-9) and np.allclose(p.sum(axis=1), 1)     # still corner symmetric
    s = X["d_short_notice"].to_numpy()
    assert np.allclose(p[s == 0], p0[s == 0])                                             # no replacement: no change
    pa, pa0 = p[:, :3].sum(axis=1), p0[:, :3].sum(axis=1)
    assert (pa[s > 0] < pa0[s > 0]).all() and (pa[s < 0] > pa0[s < 0]).all()
    assert np.allclose(p[:, :3] / pa[:, None], p0[:, :3] / pa0[:, None])                  # method shares kept
    # the explanation names the replacement when it moved the pick
    A = X[[c for c in X.columns if c.startswith("a_")]].rename(columns=lambda c: c[2:])
    B = X[[c for c in X.columns if c.startswith("b_")]].rename(columns=lambda c: c[2:])
    why = F.explain_picks(m, X, A, B, ["A"] * len(X), ["B"] * len(X), [bool(v >= 0.5) for v in pa])
    i = int(np.flatnonzero(s > 0)[0])
    keys = [f["key"] for f in why[i]["factors_for"] + why[i]["factors_against"]]
    assert "replacement" in keys
    # an old bundle without the attribute keeps working
    del m.fw
    assert np.allclose(m.outcome_proba(X), p0)


# --------------------------------------------------------------------------- betting market (v5)
def _add_lines(world, every: int = 2, seed: int = 1):
    """Pre-fight lines for every ``every``-th bout of the second half of the world: the winner is the favourite about
    70% of the time; one pick'em and one line of an unknown capture type (must be ignored)."""
    import random

    rnd = random.Random(seed)
    bouts = world["bouts"][len(world["bouts"]) // 2::every]
    rows = []
    for k, b in enumerate(bouts):
        loser = b["fighter2_id"] if b["winner_id"] == b["fighter1_id"] else b["fighter1_id"]
        fav = b["winner_id"] if rnd.random() < 0.7 else loser
        rows.append({"espn_competition_id": f"c{k}", "espn_event_id": "e", "event_id": b["event_id"], "bout_id": b["bout_id"],
                     "fighter1_id": b["fighter1_id"], "fighter2_id": b["fighter2_id"], "favourite_espn_id": f"x{fav}",
                     "favourite_id": fav, "p_favourite": round(0.55 + 0.3 * rnd.random(), 3), "source": "espn",
                     "is_final": 1, "capture": "archive"})
    rows[0].update(favourite_espn_id=None, favourite_id=None, p_favourite=0.5)          # pick'em
    rows[1].update(capture="in_play")                                                   # never used
    with db.session() as conn:
        db.upsert_many(conn, "bout_favourites", rows, ["espn_competition_id"])
    return rows


def test_market_feature_and_corner_symmetry(tmp_db, monkeypatch):
    assert F.market_p_a(("a", 0.7), "a", "b") == 0.7 and abs(F.market_p_a(("b", 0.7), "a", "b") - 0.3) < 1e-12
    assert F.market_p_a((None, 0.5), "a", "b") == 0.5                                   # pick'em
    assert np.isnan(F.market_p_a(("z", 0.7), "a", "b")) and np.isnan(F.market_p_a(None, "a", "b"))
    w = make_world(n_events=60)
    lines = _add_lines(w)
    D = F.training_data(_ctx(), start="2000-01-01")
    by = D.set_index("bout_id")
    pick_em, in_play, normal = lines[0], lines[1], lines[2]
    assert by.loc[pick_em["bout_id"], "market_p_a"] == 0.5 and by.loc[pick_em["bout_id"], "has_market"] == 1
    assert np.isnan(by.loc[in_play["bout_id"], "market_p_a"]) and by.loc[in_play["bout_id"], "has_market"] == 0
    exp = normal["p_favourite"] if normal["favourite_id"] == normal["fighter1_id"] else 1 - normal["p_favourite"]
    assert abs(by.loc[normal["bout_id"], "market_p_a"] - exp) < 1e-9
    first_line = min(D.loc[D["has_market"] > 0, "date"])
    assert D.loc[D["date"] < first_line, "market_p_a"].isna().all()       # no line: NaN, log-odds 0
    assert (D.loc[D["has_market"] == 0, "market_logit_a"] == 0).all()
    # swapping corners: P(A) -> 1 - P(A), log-odds negated, the indicator unchanged; swapping twice is the identity
    S = F._swap(D)
    m = D["has_market"] > 0
    assert np.allclose(S.loc[m, "market_p_a"], 1 - D.loc[m, "market_p_a"])
    assert np.allclose(S["market_logit_a"], -D["market_logit_a"]) and S["has_market"].equals(D["has_market"])
    SS = F._swap(S)
    assert np.allclose(SS["market_p_a"], D["market_p_a"], equal_nan=True)
    # the stats-only model never sees the market. The with-market model: the same trees + regression, and on bouts
    # with a line a blend with the market log-odds whose weights are chosen inside the training data
    monkeypatch.setattr(F, "MARKET_BLEND_INNER_YEARS", 1)       # the small world spans 2.3 years
    monkeypatch.setattr(F, "MARKET_BLEND_MIN_BOUTS", 20)
    st = F.FightPickModel().fit(D)
    mk = F.FightPickModel(market=True).fit(D)
    assert not set(st.cols) & set(F.MARKET_COLS) and not set(st.lr_cols) & set(F.MARKET_COLS)
    assert mk.cols == st.cols and mk.blend is not None and mk.blend["b"] > 0 and st.blend is None
    X = D.head(40).reset_index(drop=True)
    nl = X["has_market"].to_numpy() == 0
    assert nl.any() and np.allclose(mk.outcome_proba(X)[nl], st.outcome_proba(X)[nl])   # no line: stats only
    # the experimental variant with the market as an input of the trees and the regression
    mf = F.FightPickModel(market=True, market_features=True, market_blend=False).fit(D)
    assert set(F.MARKET_COLS) <= set(mf.cols) and {"market_logit_a", "has_market"} <= set(mf.lr_cols)
    for m_ in (mk, mf):
        p, q = m_.outcome_proba(X), m_.outcome_proba(F._swap(X))
        assert np.allclose(p, q[:, F.SWAP], atol=1e-9)                   # corner symmetric with the market too
        assert np.allclose(p.sum(axis=1), 1)
    # the market moves the with-market model: making corner A a heavy favourite raises P(A wins)
    lo = X.assign(**F.market_columns(np.full(len(X), 0.2)))
    hi = X.assign(**F.market_columns(np.full(len(X), 0.8)))
    assert (mk.outcome_proba(hi)[:, :3].sum(axis=1) > mk.outcome_proba(lo)[:, :3].sum(axis=1)).all()
    # ... keeping each side's method shares (the blend only moves the winner split)
    ph, ps = mk.outcome_proba(hi), st.outcome_proba(hi)
    assert np.allclose(ph[:, :3] / ph[:, :3].sum(axis=1, keepdims=True), ps[:, :3] / ps[:, :3].sum(axis=1, keepdims=True))
    assert (mf.outcome_proba(hi)[:, :3].sum(axis=1) > mf.outcome_proba(lo)[:, :3].sum(axis=1)).mean() > 0.9
    # ... but not the stats-only one
    assert np.allclose(st.outcome_proba(hi), st.outcome_proba(lo))
    # explanations of the with-market model name the favourite, without numbers
    A = D[[c for c in D.columns if c.startswith("a_")]].head(40).rename(columns=lambda c: c[2:]).reset_index(drop=True)
    B = D[[c for c in D.columns if c.startswith("b_")]].head(40).rename(columns=lambda c: c[2:]).reset_index(drop=True)
    Xh = hi.reset_index(drop=True)
    pa = mk.outcome_proba(Xh)[:, :3].sum(axis=1)
    why = F.explain_picks(mk, Xh, A, B, ["Ann"] * 40, ["Bea"] * 40, [bool(v >= 0.5) for v in pa])
    for wy, p_ann in zip(why, pa):
        fav = [f for f in wy["factors_for"] + wy["factors_against"] if f["key"] == "market"]
        assert len(fav) == 1 and fav[0]["label"] == "Betting favourite" and fav[0]["detail"] == "Ann is the betting favourite"
        # the line pushes toward Ann: for the pick when Ann is picked, against it otherwise
        assert fav[0] in (wy["factors_for"] if p_ann >= 0.5 else wy["factors_against"])
    assert not any(f["key"] == "market" for wy in F.explain_picks(st, Xh, A, B, ["Ann"] * 40, ["Bea"] * 40, [True] * 40)
                   for f in wy["factors_for"] + wy["factors_against"])


def test_compare_variants_decision():
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 1200
    y = rng.integers(0, 6, n)
    pc = [f"p{k}" for k in range(6)]

    def frame(sharp):
        P = np.full((n, 6), (1 - sharp) / 5)
        P[np.arange(n), y] = sharp
        return pd.DataFrame(P, columns=pc).assign(bout_id=[f"b{i}" for i in range(n)], y=y, round_hit=np.nan,
                                                   round_pick=np.nan, p_round_true_method=np.nan)

    D = pd.DataFrame({"bout_id": [f"b{i}" for i in range(n)], "date": ["2020-01-01"] * n,
                      "market_p_a": np.where(np.arange(n) % 2 == 0, np.where(y < 3, 0.7, 0.3), np.nan)})
    Rs = frame(0.3)
    line = D["market_p_a"].notna().to_numpy()
    better = Rs.copy()
    better.loc[line, pc] = frame(0.4).loc[line, pc].to_numpy()          # better on bouts with a line, same elsewhere
    cmp = F.compare_variants(D, Rs, better, n_boot=200)
    assert cmp["n_with_line"] == n // 2 and cmp["n_without_line"] == n - n // 2 and cmp["adopt_market"]
    assert cmp["overall"]["favourite"]["n"] == n // 2 and cmp["overall"]["favourite"]["winner_accuracy"] == 1.0
    assert cmp["overall"]["default"]["winner_log_loss"] == pytest.approx(cmp["overall"]["market"]["winner_log_loss"])
    assert cmp["without_line"]["market_minus_stats"]["d_win_ll"]["mean"] == 0
    worse = better.copy()
    worse.loc[~line, pc] = frame(0.2).loc[~line, pc].to_numpy()          # hurts bouts without a line
    assert not F.compare_variants(D, Rs, worse, n_boot=200)["adopt_market"]
    assert not F.compare_variants(D, Rs, Rs, n_boot=200)["adopt_market"]            # no improvement: stats only


def test_predict_card_variants_contract(tmp_db, monkeypatch):
    import json as _json

    w = make_world(n_events=60)
    _add_lines(w)
    monkeypatch.setattr(F, "MARKET_BLEND_INNER_YEARS", 1)       # the small world spans 2.3 years
    monkeypatch.setattr(F, "MARKET_BLEND_MIN_BOUTS", 20)
    D = F.training_data(_ctx(), start="2000-01-01")
    bundle = {"model": F.FightPickModel().fit(D), "market_model": F.FightPickModel(market=True).fit(D),
              "default_variant": "market", "evaluation": None, "market_evaluation": None, "trained_at": "x",
              "n_bouts": len(D), "data_until": "x", "feature_signature": F.feature_signature()}
    monkeypatch.setattr(F, "load", lambda: bundle)
    ev_date = (date.today() + timedelta(days=10)).isoformat()
    ids = [r["fighter_id"] for r in db.query("SELECT fighter_id FROM fighters WHERE fighter_id LIKE 'we%' ORDER BY fighter_id")]
    names = {r["fighter_id"]: r["name"] for r in db.query("SELECT fighter_id, name FROM fighters")}
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": "up2", "name": "UFC Fight Night: X vs. Y", "date": ev_date,
                                         "event_type": "fight_night", "status": "scheduled", "source": "t", "retrieved_at": "x"}], ["event_id"])
        db.upsert_many(conn, "scheduled_bouts", [
            {"event_id": "up2", "source": "espn", "bout_order": k, "is_main_event": int(k == 0), "fighter1_name": names[ids[2 * k]],
             "fighter2_name": names[ids[2 * k + 1]], "fighter1_id": ids[2 * k], "fighter2_id": ids[2 * k + 1],
             "weight_class": "Welterweight", "first_seen_at": "x", "last_seen_at": "2026-01-02"} for k in range(3)],
            ["event_id", "source", "fighter1_name", "fighter2_name"])
        # upcoming lines: bout 0 fighter 2 a heavy favourite (ESPN lists the athletes the other way round), bout 1 a pick'em
        db.upsert_many(conn, "bout_favourites", [
            {"espn_competition_id": "u0", "espn_event_id": "e2", "event_id": "up2", "fighter1_id": ids[1], "fighter2_id": ids[0],
             "favourite_espn_id": "k", "favourite_id": ids[1], "p_favourite": 0.85, "source": "espn", "is_final": 0,
             "capture": "pre_fight"},
            {"espn_competition_id": "u1", "espn_event_id": "e2", "event_id": "up2", "fighter1_id": ids[2], "fighter2_id": ids[3],
             "favourite_espn_id": None, "favourite_id": None, "p_favourite": 0.5, "source": "espn", "is_final": 0,
             "capture": "pre_fight"}], ["espn_competition_id"])
    from ufcpredictor import predict as PR
    monkeypatch.setattr(PR, "live_context", _ctx)
    event = db.query("SELECT * FROM events WHERE event_id='up2'")[0]
    card = F.predict_card(event)
    assert card["available"] and len(card["bouts"]) == 3
    v = card["variants"]
    assert set(v) == {"default", "market_name", "stats_name", "with_line", "since", "live", "rule"}
    assert v["live"]["n"] == 0          # nothing scored live yet: the backtest's choice is the default
    assert v["default"] == "market" and v["with_line"] == 2
    assert v["market_name"] == "KnockoutCast 5.0 (with betting odds)" and v["stats_name"] == "KnockoutCast 5.0 (stats only)"
    keys = {"p_fighter1_wins", "pick", "outcomes", "p_decision", "p_ko", "p_sub", "finish_by_round", "why"}
    fav_bout, pickem, no_line = card["bouts"]
    for b in card["bouts"]:
        assert keys <= set(b) and set(b["stats_only"]) == keys
        # both versions are always in the payload (with_odds: only with a betting line), so both keep being scored
        assert (b["with_odds"] is None) if not b["market"]["available"] else set(b["with_odds"]) == keys
        assert set(b["market"]) == {"available", "favourite"}
        assert b["market"]["favourite"] is None or isinstance(b["market"]["favourite"], str)
    assert fav_bout["variant"] == "market" and fav_bout["market"] == {"available": True, "favourite": names[ids[1]]}
    assert pickem["variant"] == "market" and pickem["market"] == {"available": True, "favourite": None}
    assert no_line["variant"] == "stats" and no_line["market"] == {"available": False, "favourite": None}
    assert {k: fav_bout[k] for k in keys} == fav_bout["with_odds"]
    # no line: the top-level fields are exactly the stats-only prediction
    assert {k: no_line[k] for k in keys} == no_line["stats_only"]
    # with a line: the with-market model (fighter 2 a heavy favourite pulls toward fighter 2)
    assert fav_bout["p_fighter1_wins"] < fav_bout["stats_only"]["p_fighter1_wins"]
    detail = [f["detail"] for f in fav_bout["why"]["factors_for"] + fav_bout["why"]["factors_against"] if f["key"] == "market"]
    assert detail == [f"{names[ids[1]]} is the betting favourite"]
    assert not any(f["key"] == "market" for f in fav_bout["stats_only"]["why"]["factors_for"]
                   + fav_bout["stats_only"]["why"]["factors_against"])
    # both versions read a rating that uses the odds of past fights: the page text says so
    assert "never those of the fight being picked" in card["method"] and "both versions" in card["method"]
    # no prices, implied probabilities or bookmakers anywhere in the exported picks
    txt = _json.dumps(card).lower()
    for word in ("p_favourite", "moneyline", "market_p", "draftkings", "fanduel", "bet365", "consensus", "espn bet"):
        assert word not in txt
    # stats-only default: the same payload shape, every bout "stats"
    bundle["default_variant"] = "stats"
    card2 = F.predict_card(event)
    assert card2["variants"]["default"] == "stats" and card2["variants"]["with_line"] == 2
    assert all(b["variant"] == "stats" and {k: b[k] for k in keys} == b["stats_only"] for b in card2["bouts"])
    assert card2["bouts"][0]["market"] == fav_bout["market"]
    assert card2["bouts"][0]["with_odds"] == fav_bout["with_odds"]      # still predicted, so it can win its place back
    # the live record decides over the backtest's choice (versions.py)
    from ufcpredictor import versions as V

    db.set_meta(V.META_KEY, _json.dumps({"default": "market"}))
    assert F.predict_card(event)["variants"]["default"] == "market"


# --------------------------------------------------------------------------- v7: pace, cage, crowd, props
def test_pace_stats_are_point_in_time(tmp_db):
    from .helpers import add_detail_stats

    make_world(n_events=40)
    add_detail_stats()
    ctx = _ctx()
    ps = F.PaceStats(ctx)
    b = ctx.history.bouts.sort_values(["date", "bout_order"], ascending=[True, False])
    first = b.iloc[0]
    assert all(np.isnan(v) for v in ps.at(first["fighter1_id"], first["date"]))        # no earlier bout: unknown
    f = ctx.history.fb["fighter_id"].value_counts().index[0]
    mine = b[(b["fighter1_id"] == f) | (b["fighter2_id"] == f)]
    when = mine.iloc[-1]["date"]
    # rounds won: share of earlier rounds with more significant strikes landed than the opponent (ties half)
    rows = db.query("""SELECT s.round, s.sig_landed sig, o.sig_landed osig, e.date FROM bout_round_stats s
                       JOIN bout_round_stats o ON o.bout_id = s.bout_id AND o.round = s.round AND o.fighter_id != s.fighter_id
                       JOIN bouts bb ON bb.bout_id = s.bout_id JOIN events e ON e.event_id = bb.event_id
                       WHERE s.fighter_id = ? AND e.date < ?""", (f, when))
    won = sum(1.0 if r["sig"] > r["osig"] else 0.5 if r["sig"] == r["osig"] else 0.0 for r in rows)
    v = ps.at(f, when)
    assert rows and v[F.PACE_SIDE.index("rd_win_share")] == pytest.approx(won / len(rows))
    # chin wear decays with time when no new damage comes in
    j = F.PACE_SIDE.index("chin_wear")
    assert ps.at(f, "2100-01-01")[j] < ps.at(f, "2040-01-01")[j]
    D = F.training_data(_ctx(), start="2000-01-01")
    row = D[D["bout_id"] == mine.iloc[-1]["bout_id"]].iloc[0]
    side = "a" if mine.iloc[-1]["fighter1_id"] == f else "b"
    assert np.allclose([row[f"{side}_{c}"] for c in F.PACE_SIDE], v, equal_nan=True)   # training = live rule


def test_apex_crowd_and_home_crowd():
    assert F.is_apex("Las Vegas", "fight_night", "2020-05-30", "United States")
    assert F.is_apex("Las Vegas", "numbered", "2020-06-06") and not F.is_apex("Las Vegas", "numbered", "2023-07-08")
    assert not F.is_apex("Las Vegas", "fight_night", "2019-06-01")
    assert not F.is_apex("Abu Dhabi", "fight_night", "2021-01-20", "United Arab Emirates")
    assert not F.is_apex("Las Vegas", "fight_night", "2024-05-01", venue="T-Mobile Arena")
    assert F.is_apex("Las Vegas", "numbered", "2025-05-01", venue="Meta APEX")
    assert not F.has_crowd(True, "2024-01-01") and not F.has_crowd(False, "2020-07-12")      # Apex / empty arena
    assert F.has_crowd(False, "2021-04-24") and F.has_crowd(False, "2019-01-01")
    c = F._context("Lightweight", 3, 0, 0, "Abu Dhabi", "numbered", "2020-07-12", "United Arab Emirates")
    assert c["apex"] == 0 and c["crowd"] == 0
    assert list(F.home_crowd([1.0, np.nan, 1.0], [1.0, 1.0, 0.0])) == [1.0, 0.0, 0.0]


def test_prop_columns_swap_and_decision_shift():
    import pandas as pd

    pr = {"total_rounds": 1.5, "p_over": 0.4, "method": {"a": (0.3, 0.1, 0.2), "b": (0.2, 0.05, 0.15)},
          "open": {"a": 0.6, "b": 0.4}, "close": {"a": 0.7, "b": 0.3}}
    c = F.prop_columns([pr, None], ["a", "x"], ["b", "y"], [3.0, 3.0])
    h = -np.log(0.4) / 1.5
    assert c["mkt_p_distance"][0] == pytest.approx(np.exp(-3 * h)) and c["has_total"].tolist() == [1.0, 0.0]
    assert [c[f"mkt_m{k}"][0] for k in range(6)] == [0.3, 0.1, 0.2, 0.2, 0.05, 0.15]
    assert c["mkt_move_a"][0] == pytest.approx(np.log(0.7 / 0.3) - np.log(0.6 / 0.4)) and c["mkt_move_a"][1] == 0
    assert np.isnan(c["mkt_p_over"][1]) and c["has_method"][1] == 0
    X = pd.DataFrame(c)
    S = F._swap(X)
    assert [S[f"mkt_m{k}"][0] for k in range(6)] == [0.2, 0.05, 0.15, 0.3, 0.1, 0.2]
    assert S["mkt_move_a"][0] == -X["mkt_move_a"][0] and S["mkt_p_distance"][0] == X["mkt_p_distance"][0]
    # the decision shift: P(decision) moves to the target, each side keeps its P(win) and KO / submission ratio
    p = np.array([0.2, 0.1, 0.25, 0.15, 0.05, 0.25])
    q = F._shift_decision(p, 0.3)
    assert q[2] + q[5] == pytest.approx(0.3, abs=1e-6) and q.sum() == pytest.approx(1.0)
    assert q[:3].sum() == pytest.approx(p[:3].sum()) and q[0] / q[1] == pytest.approx(p[0] / p[1])


def _add_props(world, every: int = 2, seed: int = 2):
    """Total-rounds lines and method odds for the bouts _add_lines gave a line: the market's P(over) is higher for
    decisions, and its method odds favour the true method."""
    import random

    rnd = random.Random(seed)
    rows = []
    names = ["p1_ko", "p1_sub", "p1_dec", "p2_ko", "p2_sub", "p2_dec"]
    for k, b in enumerate(world["bouts"][len(world["bouts"]) // 2::every]):
        dec = str(b["method"]).startswith("DEC")
        p_over = min(max((0.7 if dec else 0.35) + rnd.uniform(-0.15, 0.15), 0.05), 0.95)
        m = [0.12] * 6
        win = 0 if b["winner_id"] == b["fighter1_id"] else 3
        m[win + {"KO/TKO": 0, "SUB": 1}.get(b["method"], 2)] += 0.4
        rows.append({"espn_competition_id": f"c{k}", "espn_event_id": "e", "event_id": b["event_id"],
                     "bout_id": b["bout_id"], "fighter1_id": b["fighter1_id"], "fighter2_id": b["fighter2_id"],
                     "total_rounds": 2.5, "p_over": p_over, "n_total_books": 3,
                     **{n: v / sum(m) for n, v in zip(names, m)},
                     "p1_open": 0.5, "p1_close": 0.55, "is_final": 1, "capture": "archive"})
    with db.session() as conn:
        db.upsert_many(conn, "bout_props", rows, ["espn_competition_id"])
    return rows


def test_props_method_blend_round_inputs_and_home_dec(tmp_db, monkeypatch):
    w = make_world(n_events=60)
    _add_lines(w)
    _add_props(w)
    D = F.training_data(_ctx(), start="2000-01-01").reset_index(drop=True)
    assert D["has_total"].sum() > 50 and (D.loc[D["has_total"] == 0, "mkt_move_a"] == 0).all()
    for k, v in (("MARKET_BLEND_INNER_YEARS", 1), ("MARKET_BLEND_MIN_BOUTS", 20), ("PROPS_MIN_BOUTS", 20),
                 ("MARKET_MOVE_MIN_BOUTS", 20), ("HOME_DEC_MIN_FLAGGED", 5)):
        monkeypatch.setattr(F, k, v)
    mk = F.FightPickModel(market=True, props_method=False).fit(D)
    pm = F.FightPickModel(market=True, props_method=True, props_round=True).fit(D)
    st = F.FightPickModel(props_method=True, props_round=True).fit(D)
    # the props never reach the trees / regression, nor the stats-only variant
    assert not set(pm.cols) & set(F.PROP_COLS) and pm.cols == mk.cols
    assert st.pm is None and st.rounds.extra == [] and pm.rounds.extra == list(F.PROPS_ROUND_COLS)
    assert pm.pm is not None and pm.pm["w_total"] > 0 and pm.pm["w_method"] > 0   # both pools carry weight here
    X = D.tail(80).reset_index(drop=True)
    p, p0 = pm.outcome_proba(X), mk.outcome_proba(X)
    has = (X["has_total"] > 0).to_numpy()
    assert has.any() and (~has).any()
    assert np.allclose(p[~has], p0[~has])                                       # no props: the market variant
    assert np.allclose(p[:, :3].sum(axis=1), p0[:, :3].sum(axis=1))             # the winner split is the blend's
    assert np.allclose(p, pm.outcome_proba(F._swap(X))[:, F.SWAP], atol=1e-9) and np.allclose(p.sum(axis=1), 1)
    # the method odds favour the true method: its share of the true winner's wins rises
    y = X["y"].to_numpy()
    side, i = np.where(y < 3, 0, 3), np.arange(len(y))

    def true_share(q):
        return q[i, y] / (q[i, side] + q[i, side + 1] + q[i, side + 2])

    assert true_share(p)[has].mean() > true_share(p0)[has].mean()
    # the total alone (no method odds): its P(distance) raises P(decision) on the decisions
    pt = F.FightPickModel(market=True, props_method=True)
    pt.props_odds = False
    pt.fit(D)
    assert pt.pm is not None and pt.pm["w_method"] == 0 and pt.pm["w_total"] > 0
    q = pt.outcome_proba(X)
    dec = y % 3 == 2
    assert (q[has & dec, 2] + q[has & dec, 5]).mean() > (p0[has & dec, 2] + p0[has & dec, 5]).mean()
    assert np.allclose(q[:, :3].sum(axis=1), p0[:, :3].sum(axis=1))
    assert np.allclose(pm.round_proba(X, 0.0, np.full(len(X), 3.0)).sum(axis=1), 1)
    # the opening-to-closing move as a third term of the winner blend
    mv = F.FightPickModel(market=True, market_move=True).fit(D)
    assert mv.blend is not None and "c" in mv.blend
    assert np.allclose(mv.outcome_proba(X), mv.outcome_proba(F._swap(X))[:, F.SWAP], atol=1e-9)
    # home crowd on decisions: only the decision split moves, toward the home fighter, corner symmetric
    hd = F.FightPickModel(home_dec=True).fit(D)
    hd.hd, hd.fw = {"gamma": 0.5, "n": 10}, None
    base = F.FightPickModel(home_dec=False).fit(D)
    base.fw = None
    Xh = X.assign(a_home_crowd=1.0, b_home_crowd=0.0)
    q, q0 = hd.outcome_proba(Xh), base.outcome_proba(Xh)
    assert np.allclose(q[:, [0, 1, 3, 4]], q0[:, [0, 1, 3, 4]]) and (q[:, 2] > q0[:, 2]).all()
    assert np.allclose(q, hd.outcome_proba(F._swap(Xh))[:, F.SWAP], atol=1e-9)
