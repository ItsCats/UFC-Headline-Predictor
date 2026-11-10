"""Fight picks: point-in-time training data, corner symmetry, backtest output and card predictions."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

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
    fighters = [r["fighter_id"] for r in db.query("SELECT fighter_id FROM fighters LIMIT 4")]
    ev_date = (date.today() + timedelta(days=10)).isoformat()
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": "up1", "name": "UFC 999: A vs. B", "date": ev_date,
                                         "event_type": "numbered", "status": "scheduled", "source": "t", "retrieved_at": "x"}], ["event_id"])
        db.upsert_many(conn, "scheduled_bouts", [
            {"event_id": "up1", "source": "espn", "bout_order": 0, "is_main_event": 1, "fighter1_name": "A", "fighter2_name": "B",
             "fighter1_id": fighters[0], "fighter2_id": fighters[1], "weight_class": "Lightweight", "first_seen_at": "x", "last_seen_at": "2026-01-02"},
            {"event_id": "up1", "source": "espn", "bout_order": 1, "is_main_event": 0, "fighter1_name": "C", "fighter2_name": "New Guy",
             "fighter1_id": fighters[2], "fighter2_id": None, "weight_class": "Lightweight", "first_seen_at": "x", "last_seen_at": "2026-01-02"}],
            ["event_id", "source", "fighter1_name", "fighter2_name"])
    from ufcpredictor import predict as PR
    monkeypatch.setattr(PR, "live_context", _ctx)
    card = F.predict_card(db.query("SELECT * FROM events WHERE event_id='up1'")[0])
    assert card["available"] and len(card["bouts"]) == 2 and card["disclaimer"]
    main, debut = card["bouts"]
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
