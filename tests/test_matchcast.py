"""MatchCast (next-opponent model): notes parsing, point-in-time choice sets, backtest, live payloads, log + calls."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

from helpers import make_world, truncate_after
from ufcpredictor import db
from ufcpredictor import matchcast as M

N_EVENTS = 100


def _start() -> date:
    # the synthetic world ends about a month ago, so its fighters are "active" for the live predictions
    return date.today() - timedelta(days=14 * N_EVENTS + 30)


@pytest.fixture()
def world(tmp_db):
    w = make_world(n_events=N_EVENTS, fighters_per_div=50, start=_start())
    return w


# ------------------------------------------------------------------------------------------- notes
def test_parse_next_fight_note():
    assert M.parse_next_fight_note("UFC 300 (Las Vegas) - Aleksandar Rakić") == ("next", "Aleksandar Rakić")
    assert M.parse_next_fight_note("UFC Fight Night 240 - (Las Vegas) - Mohammed Usman") == ("next", "Mohammed Usman")
    assert M.parse_next_fight_note("Win - UFC 297 (Toronto) - Malcolm Gordon") is None
    assert M.parse_next_fight_note("Loss - UFC 298 (Anaheim)- Rinya Nakamura") is None
    assert M.parse_next_fight_note("UFC 302 (Newark) - TBA") == ("next", None)
    assert M.parse_next_fight_note("1-year suspension by NSAC; eligible to fight again on June 24, 2024.") is None
    kind, opp = M.parse_next_fight_note("(January 11, 2024) - Undisclosed reasons - Out of UFC Fight Night 236 (Las Vegas) - Hyder Amil")
    assert kind == "withdrawal" and opp == "Hyder Amil"
    assert M.parse_next_fight_note(None) is None


# ------------------------------------------------------------------------------------------- choice sets
def test_examples_are_consistent(world):
    data = M.MatchCastData()
    cs, skipped = M.historical_examples(data)
    assert len(cs.groups) > 200
    assert skipped.get("debut", 0) > 0                       # every fighter's first bout has no history
    # contiguous groups, at most one positive each, the positive is the real opponent
    change = np.flatnonzero(cs.group[1:] != cs.group[:-1])
    assert len(set(cs.group)) == len(change) + 1
    pos = {}
    for g, a, c, y in zip(cs.group, cs.anchor, cs.cand, cs.y):
        assert a != c
        if y:
            assert g not in pos
            pos[g] = c
    for g, opp in pos.items():
        assert cs.groups.loc[g, "opponent"] == opp
    assert cs.groups["in_candidates"].mean() > 0.4    # random synthetic schedules: opponents often fought in between
    # every prediction date is at least HORIZON_DAYS before the bout, and after the anchor's previous bout
    gap = (np.array(cs.groups["bout_date"], dtype="datetime64[D]") - np.array(cs.groups["cutoff"], dtype="datetime64[D]"))
    assert (gap.astype(int) >= M.HORIZON_DAYS).all()
    for g, r in cs.groups.head(50).iterrows():
        prev, _ = data.last_bout(r["anchor"], r["bout_date"])
        assert prev < r["cutoff"]


def test_features_are_point_in_time(world):
    """Features at a cutoff are identical when everything on/after the cutoff is deleted from the database."""
    data = M.MatchCastData()
    cutoff = (_start() + timedelta(days=14 * 60 + 3)).isoformat()
    ff = data.frame(cutoff)
    anchors = list(ff.index[:6])
    full = M.build_sets(data, cutoff, anchors, set())
    truncate_after(cutoff)
    data2 = M.MatchCastData()
    cut = M.build_sets(data2, cutoff, anchors, set())
    assert list(full.anchor) == list(cut.anchor) and list(full.cand) == list(cut.cand)
    # the home-event features read the schedule of the next 45 days (public at the cutoff; the truncation deletes it)
    cols = [c for c in M.FEATURES if c not in ("home_event_both", "x_home_event")]
    a = full.X[cols].to_numpy(dtype=float)
    b = cut.X[cols].to_numpy(dtype=float)
    assert np.allclose(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999))


def test_rematch_and_common_opponent_features(world):
    data = M.MatchCastData()
    bouts = world["bouts"]
    b0 = bouts[40]
    f, x = b0["fighter1_id"], b0["fighter2_id"]
    ev = next(e for e in world["events"] if e["event_id"] == b0["event_id"])
    cutoff = (date.fromisoformat(ev["date"]) + timedelta(days=1)).isoformat()
    cs = M.build_sets(data, cutoff, [f], set())
    row = cs.X[cs.cand == x].iloc[0]
    assert row["prior_meetings"] >= 1
    assert row["f_won_meetings"] + row["x_won_meetings"] == row["prior_meetings"]
    assert row["days_since_meeting"] == 1


# ------------------------------------------------------------------------------------------- model
@pytest.fixture()
def trained(world):
    data = M.MatchCastData()
    res = M.train(lambda p, m: None, with_backtest=True, data=data)
    return data, res


def test_backtest_and_training(trained):
    data, res = trained
    bt = res["backtest"]
    names = {c["model"] for c in bt["comparison"]}
    assert {"clogit", "lgbm", "closest_rank", "highest_elo", "random"} <= names
    for c in bt["comparison"]:
        assert 0 <= c["top1"] <= c["top3"] <= c["top5"] <= 1
        assert c["log_loss"] > 0
    rnd = next(c for c in bt["comparison"] if c["model"] == "random")
    assert rnd["top1"] < 0.2
    bundle = M.load()
    assert bundle["version"] == M.MODEL_VERSION and bundle["evaluation"]["n"] > 0
    assert (M.get_settings().artifacts_dir / "matchcast_backtest.json").exists()


def test_live_predictions_and_export_contract(trained):
    data, _ = trained
    # one announced bout: both fighters are "booked" and get no prediction
    f1, f2 = "li10", "li11"
    future = (date.today() + timedelta(days=20)).isoformat()
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, event_type, status, source) VALUES "
                     "('up1', 'UFC 999: A vs. B', ?, 'numbered', 'scheduled', 'test')", (future,))
        conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name,"
                     " fighter1_id, fighter2_id, weight_class, first_seen_at, last_seen_at) VALUES "
                     "('up1','espn',0,1,'Lightweight Fighter 0','Lightweight Fighter 1',?,?,'Lightweight',?,?)",
                     (f1, f2, db.utcnow_iso(), db.utcnow_iso()))
    live = M.live_predictions(data=data, bundle=M.load())
    fighters = live["fighters"]
    assert fighters[f1]["booked"]["opponent_id"] == f2 and fighters[f1]["candidates"] == []
    assert fighters[f1]["booked"]["event_path"] == "/predictions/ufc-999"
    free = [r for r in fighters.values() if not r["booked"] and r["candidates"]]
    assert len(free) > 10
    for r in free:
        ps = [c["p"] for c in r["candidates"]]
        assert ps == sorted(ps, reverse=True) and len(ps) <= M.TOP_N
        assert sum(ps) + r["p_other"] <= 1.0 + 1e-6
        assert all(c["opponent_id"] not in (f1, f2) for c in r["candidates"])     # booked fighters are not candidates
        assert all(c["summary"] and isinstance(c["factors_for"], list) for c in r["candidates"])
    index, files = M.export_payloads(live)
    assert set(index) == {"model", "as_of", "evaluation", "fighters"}
    assert index["model"] == {"name": "MatchCast", "label": "MatchCast 1.5"}
    assert set(index["evaluation"]) == {"top1", "top3", "top5", "n", "horizon_days"}
    row = next(r for r in index["fighters"] if r["fighter_id"] == f1)
    assert row["booked"] is True and row["top"] is None
    assert set(row) == {"fighter_id", "name", "division", "rank", "booked", "top"}
    one = files[free[0]["fighter"]["fighter_id"]]
    assert set(one) == {"fighter", "booked", "as_of", "model", "candidates", "p_other", "evaluation", "disclaimer"}
    assert set(one["fighter"]) == {"fighter_id", "name", "division", "rank", "ufc_record", "last_fight"}
    c = one["candidates"][0]
    assert set(c) == {"opponent_id", "name", "division", "rank", "ufc_record", "p", "summary", "factors_for",
                      "factors_against"}
    for fct in c["factors_for"] + c["factors_against"]:
        assert set(fct) == {"label", "detail"}
    json.dumps(index)
    json.dumps(one)
    # keep_all (internal benchmark log) adds every candidate's probability and changes nothing else
    full = M.live_predictions(data=data, bundle=M.load(), with_factors=False, keep_all=True)
    for f, r in fighters.items():
        g = full["fighters"][f]
        assert [(c["opponent_id"], c["p"]) for c in g["candidates"]] == [(c["opponent_id"], c["p"]) for c in r["candidates"]]
        if r["candidates"]:
            assert all(g["p_all"][c["opponent_id"]] == pytest.approx(c["p"]) for c in r["candidates"])
            assert len(g["p_all"]) >= len(r["candidates"]) and sum(g["p_all"].values()) + g["p_other"] <= 1.0 + 1e-6
        else:
            assert "p_all" not in g or not g["p_all"]
    assert M.export_payloads(full)[1][free[0]["fighter"]["fighter_id"]].keys() == one.keys()


# ------------------------------------------------------------------------------------------- log + calls
def _live_stub(top: dict[str, list[str]]) -> dict:
    return {"model": {"name": "MatchCast", "label": "MatchCast 1.0"}, "as_of": "x",
            "fighters": {f: {"fighter": {"fighter_id": f}, "booked": None, "p_other": 0.3,
                             "candidates": [{"opponent_id": x, "p": 0.3 - 0.05 * i} for i, x in enumerate(xs)]}
                         for f, xs in top.items()}}


def test_log_only_on_change(tmp_db):
    db.init_db()
    assert M.log_predictions(_live_stub({"a": ["b", "c"], "d": ["e"]}))["logged"] == 2
    assert M.log_predictions(_live_stub({"a": ["b", "c"], "d": ["e"]}))["logged"] == 0    # unchanged
    assert M.log_predictions(_live_stub({"a": ["c", "b"], "d": ["e"]}))["logged"] == 1    # a changed (same day: replaced)
    rows = db.query("SELECT * FROM nextfight_log ORDER BY fighter_id")
    assert [r["rank1_opponent_id"] for r in rows] == ["c", "e"]
    assert json.loads(rows[0]["top5"])[0]["opponent_id"] == "c"


def test_called_it_and_live_record(tmp_db):
    from ufcpredictor import live_record as L

    db.init_db()
    today = date.today()
    with db.session() as conn:
        db.upsert_many(conn, "fighters", [{"fighter_id": f, "name": f.upper(), "name_norm": f} for f in "abcdef"],
                       ["fighter_id"])
        conn.execute("INSERT INTO events(event_id, name, date, event_type, status, source) VALUES "
                     "('up', 'UFC 999', ?, 'numbered', 'scheduled', 't')", ((today + timedelta(days=50)).isoformat(),))
        rows = [("a", (today - timedelta(days=90)).isoformat(), "b"),     # 90 days before the announcement: a call
                ("c", (today - timedelta(days=30)).isoformat(), "d"),     # only 30 days early: no call
                ("e", (today - timedelta(days=100)).isoformat(), "a")]    # named someone else
        for f, made, x in rows:
            conn.execute("INSERT INTO nextfight_log(fighter_id, made_at, rank1_opponent_id, top5, p1, model_version) "
                         "VALUES (?,?,?,?,?,?)", (f, made, x, json.dumps([{"opponent_id": x, "p": 0.2}]), 0.2, "MatchCast 1.0"))
        seen = today.isoformat() + "T03:00:00Z"
        for f1, f2 in (("a", "b"), ("c", "d"), ("e", "f")):
            conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, "
                         "fighter2_name, fighter1_id, fighter2_id, weight_class, first_seen_at, last_seen_at) VALUES "
                         "('up','espn',0,0,?,?,?,?,'Lightweight',?,?)", (f1.upper(), f2.upper(), f1, f2, seen, seen))
    assert M.score_calls() == {"calls": 1}
    assert M.score_calls() == {"calls": 1}                 # idempotent (INSERT OR IGNORE)
    calls = M.calls()
    assert len(calls) == 1
    c = calls[0]
    assert (c["fighter"], c["opponent"], c["days_early"], c["rank"]) == ("A", "B", 90, 1)
    assert c["announced_at"] == today.isoformat() and c["event"] == "UFC 999"
    rec = L.live_record()
    assert rec["nextfight_calls_count"] == 1 and rec["nextfight_calls"][0]["opponent_id"] == "b"
    for k in ("fight_picks", "called_it", "perfect_calls", "definitions", "disclaimer", "generated_at"):
        assert k in rec                                    # existing keys unchanged
    out = L.run()                                         # the track step: MatchCast not trained here -> reported
    assert "nextfight" in out and "error" in out["nextfight"]["logged"]


def test_model_names():
    from ufcpredictor import model_names

    assert model_names.label("matchcast") == "MatchCast 1.5"
    assert model_names.all_models()["matchcast"]["what"] == "Each fighter's most likely next opponent"
