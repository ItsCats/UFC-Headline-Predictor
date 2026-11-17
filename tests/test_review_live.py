"""Review regressions: live prediction, event resolution, prediction-log scoring, API error format, insights API."""
from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from helpers import make_world

TODAY = date.today()


def _d(days: int) -> str:
    return (TODAY + timedelta(days=days)).isoformat()


def _events(rows: list[dict]) -> None:
    from ufcpredictor import db

    base = {"location_raw": None, "country": None, "event_number": None, "source": "test"}
    with db.session() as conn:
        db.upsert_many(conn, "events", [{**base, **r} for r in rows], ["event_id"])


# ============================================================================ event resolution
@pytest.fixture()
def schedule(tmp_db):
    _events([
        {"event_id": "espn:far", "name": "UFC Fight Night: Salkilld vs. Saint Denis", "date": _d(90), "status": "scheduled",
         "event_type": "fight_night"},
        {"event_id": "espn:near", "name": "UFC Fight Night: Procházka vs. Stirling", "date": _d(12), "status": "scheduled",
         "event_type": "fight_night"},
        {"event_id": "espn:dallas", "name": "UFC Fight Night: Dallas", "date": _d(40), "status": "scheduled",
         "event_type": "fight_night"},
        {"event_id": "espn:336", "name": "UFC 336: Van vs. Kape", "date": _d(60), "status": "scheduled",
         "event_type": "numbered", "event_number": 336},
        {"event_id": "old235", "name": "UFC 235: Jones vs. Smith", "date": "2019-03-02", "status": "completed",
         "event_type": "numbered", "event_number": 235},
        {"event_id": "old335", "name": "UFC 335: Oliveira vs. Lopes", "date": _d(-30), "status": "completed",
         "event_type": "numbered", "event_number": 335},
    ])


def test_resolve_exact_fight_night_name_is_not_hijacked_by_another_card(schedule):
    # bug: every 'UFC Fight Night: X vs Y' query matched the furthest-future Fight Night (same brand prefix)
    from ufcpredictor.predict import resolve_event

    assert resolve_event("UFC Fight Night: Procházka vs. Stirling")["event_id"] == "espn:near"
    assert resolve_event("UFC Fight Night: Prochazka vs Stirling")["event_id"] == "espn:near"
    assert resolve_event("UFC Fight Night: Dallas")["event_id"] == "espn:dallas"
    assert resolve_event("Procházka vs. Stirling")["event_id"] == "espn:near"          # headliners only
    assert resolve_event("UFC 336")["event_id"] == "espn:336"
    assert resolve_event("espn:far")["event_id"] == "espn:far"


def test_resolve_brand_only_means_next_card_and_unknown_headliners_fail(schedule):
    from ufcpredictor.errors import EventResolutionError
    from ufcpredictor.predict import resolve_event

    ev = resolve_event("UFC Fight Night")
    assert ev["event_id"] == "espn:near" and any("next upcoming" in n for n in ev["notes"])
    with pytest.raises(EventResolutionError):
        resolve_event("UFC Fight Night: Smith vs. Jones")          # not on the schedule (and not UFC 235)
    assert resolve_event("Jones vs Smith")["event_id"] == "old235"
    hyp = resolve_event("UFC 337")
    assert hyp["hypothetical"] and hyp["date_estimated"] and hyp["date"] > _d(60)


def test_resolve_rejects_malformed_dates_as_validation_errors(schedule):
    from ufcpredictor.errors import DataValidationError
    from ufcpredictor.predict import resolve_event

    with pytest.raises(DataValidationError):
        resolve_event("UFC 337", date_override="tomorrow")
    assert resolve_event("UFC 337", date_override=_d(100))["date"] == _d(100)


# ============================================================================ explanation texts
def _fs(name, *, division="Lightweight", rank=None, champ=False, interim=False, elo_rank=None):
    return {"fighter_id": name, "name": name, "division": division, "rank": rank, "is_champion": champ,
            "is_interim_champion": interim, "elo_rank_division": elo_rank, "title_defenses": 2, "ufc_record": "10-1-0",
            "main_events": 3, "booked": None, "days_since_last_fight": 200}


def test_explanation_never_prints_rank_zero_or_none_division():
    from ufcpredictor.predict import _fmt_rank, explain

    # a champion fighting a non-champion outside the title division: not a title fight
    row = pd.Series({"is_title_fight": 0.0, "prior_meetings": 0.0, "champ_superfight": 0.0})
    champ = _fs("Champ", division="Lightweight", rank=0, champ=True)
    other = _fs("Contender", division="Welterweight", rank=3)
    out = explain(row, None, champ, other, {})
    assert "#0" not in out["championship"] and "Non-title" in out["championship"]
    # superfight between two champions of different divisions
    row2 = pd.Series({"is_title_fight": 1.0, "prior_meetings": 0.0, "champ_superfight": 1.0})
    out2 = explain(row2, None, champ, _fs("Champ2", division="Featherweight", rank=0, champ=True), {})
    assert out2["championship"].startswith("Champion-vs-champion superfight")
    # interim champion is not called 'champion'
    row3 = pd.Series({"is_title_fight": 1.0, "prior_meetings": 0.0, "champ_superfight": 0.0})
    out3 = explain(row3, None, _fs("Interim", rank=0, interim=True), _fs("C", rank=2), {})
    assert out3["championship"].startswith("Interim Lightweight title fight") and "(interim champion," in out3["championship"]
    assert _fmt_rank(_fs("X", division=None, rank=4)) == "#4"
    assert _fmt_rank(_fs("X", division=None, elo_rank=7)) == "unranked (Elo #7 in division)"
    assert "#0" not in _fmt_rank(_fs("X", rank=0))


# ============================================================================ prediction log scoring
def _log_prediction(event_id, name, ev_date, matchups, *, estimated=False, etype="fight_night", created=None):
    from ufcpredictor import db

    payload = {"event": {"event_id": event_id, "name": name, "date": ev_date, "date_estimated": estimated,
                         "event_type": etype}, "matchups": matchups}
    with db.session() as conn:
        cur = conn.execute("INSERT INTO predictions(created_at, event_id, event_name, event_date, days_ahead, model_version, "
                           "main_event_announced, top_pair, top_prob, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (created or db.utcnow_iso(), event_id, name, ev_date, 10, "v", 0, "A vs B", 0.3, json.dumps(payload)))
        return cur.lastrowid


def _mu(rank, a, b, p):
    return {"rank": rank, "fighter1": {"fighter_id": a, "name": a}, "fighter2": {"fighter_id": b, "name": b}, "probability": p}


def _main_bout(event_id, a, b):
    from ufcpredictor import db

    with db.session() as conn:
        db.upsert_many(conn, "bouts", [{"bout_id": f"{event_id}-0", "event_id": event_id, "bout_order": 0, "is_main_event": 1,
                                        "fighter1_id": a, "fighter2_id": b, "fighter1_name": a, "fighter2_name": b,
                                        "result": "win", "source": "test"}], ["bout_id"])


def test_scoring_picks_the_predicted_card_not_an_adjacent_one(tmp_db):
    from ufcpredictor import db
    from ufcpredictor.predict import score_logged_predictions

    d = "2026-07-11"
    # the scheduled card's id (espn:...) never becomes 'completed': results arrive under another id. A TUF finale
    # took place the day before (as in 2018: TUF finale 07-06, UFC 226 07-07).
    _events([
        {"event_id": "tuf", "name": "The Ultimate Fighter: Team A vs. Team B Finale", "date": "2026-07-10",
         "status": "completed", "event_type": "tuf_finale"},
        {"event_id": "fn", "name": "UFC Fight Night: Alpha vs. Beta", "date": d, "status": "completed",
         "event_type": "fight_night"},
    ])
    _main_bout("tuf", "t1", "t2")
    _main_bout("fn", "alpha", "beta")
    pid = _log_prediction("espn:1", "UFC Fight Night: Alpha vs. Beta", d, [_mu(1, "x", "y", 0.4), _mu(2, "alpha", "beta", 0.2)],
                          created="2026-07-01T10:00:00Z")
    # same, but the TUF finale is listed first by the DB and the logged date is the finale's neighbour
    pid2 = _log_prediction("espn:2", "UFC Fight Night: Gamma vs. Delta", "2026-07-11", [_mu(1, "alpha", "beta", 0.3)],
                           created="2026-07-01T10:00:00Z")
    score_logged_predictions()
    r = db.query("SELECT * FROM predictions WHERE id=?", (pid,))[0]
    assert r["outcome_pair"] == "alpha vs beta" and r["outcome_rank"] == 2
    r2 = db.query("SELECT * FROM predictions WHERE id=?", (pid2,))[0]
    assert r2["outcome_pair"] == "alpha vs beta"        # same date + same event type; never the TUF finale


def test_scoring_estimated_hypothetical_dates_match_by_number_only(tmp_db):
    from ufcpredictor import db
    from ufcpredictor.predict import score_logged_predictions

    _events([
        {"event_id": "fn9", "name": "UFC Fight Night: Gamma vs. Delta", "date": "2026-03-01", "status": "completed",
         "event_type": "fight_night"},
        {"event_id": "u401", "name": "UFC 401: Alpha vs. Beta", "date": "2026-03-21", "status": "completed",
         "event_type": "numbered", "event_number": 401},
        {"event_id": "fnA", "name": "UFC Fight Night: One vs. Two", "date": "2026-04-04", "status": "completed",
         "event_type": "fight_night"},
        {"event_id": "fnB", "name": "UFC Fight Night: Three vs. Four", "date": "2026-04-04", "status": "completed",
         "event_type": "fight_night"},
    ])
    for e, a, b in (("fn9", "g", "d"), ("u401", "alpha", "beta"), ("fnA", "one", "two"), ("fnB", "three", "four")):
        _main_bout(e, a, b)
    # hypothetical 'UFC 401' whose estimated date (03-01) is three weeks off: must be scored against UFC 401,
    # not the Fight Night that happened on the estimated date
    p_num = _log_prediction(None, "UFC 401", "2026-03-01", [_mu(1, "alpha", "beta", 0.5)], estimated=True, etype="numbered",
                            created="2026-01-01T00:00:00Z")
    # a hypothetical non-numbered event with an estimated date cannot be identified
    p_est = _log_prediction(None, "UFC Fight Night", "2026-03-01", [_mu(1, "g", "d", 0.5)], estimated=True,
                            created="2026-01-01T00:00:00Z")
    # two Fight Nights on the same day and no name match: ambiguous, do not guess
    p_amb = _log_prediction(None, "UFC Fight Night", "2026-04-04", [_mu(1, "one", "two", 0.5)],
                            created="2026-01-01T00:00:00Z")
    score_logged_predictions()
    rows = {r["id"]: r for r in db.query("SELECT * FROM predictions")}
    assert rows[p_num]["outcome_pair"] == "alpha vs beta" and rows[p_num]["outcome_rank"] == 1
    assert rows[p_est]["scored_at"] is None
    assert rows[p_amb]["scored_at"] is None


# ============================================================================ API
@pytest.fixture()
def client(tmp_db):
    from fastapi.testclient import TestClient

    from ufcpredictor.api.app import create_app

    return TestClient(create_app(), raise_server_exceptions=False)


def _is_error(r, status):
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error"}, body
    assert {"type", "component", "message", "hint", "details"} <= set(body["error"])
    return body["error"]


def test_api_request_validation_and_unknown_routes_use_the_error_format(client):
    e = _is_error(client.post("/api/predict", json={}), 422)                    # was FastAPI's {"detail": [...]}
    assert "event" in e["message"]
    _is_error(client.get("/api/insights/countries?since_year=abc"), 422)
    _is_error(client.delete("/api/health"), 405)                               # Starlette's own 405
    e = _is_error(client.post("/api/jobs/bogus"), 404)                          # was a 500 internal error
    assert "bogus" in e["message"]


def test_api_bad_predict_date_is_422_not_500(client, monkeypatch):
    from ufcpredictor import predict

    monkeypatch.setattr(predict, "load_bundle", lambda: {"meta": {}})
    _events([{"event_id": "e1", "name": "UFC 336: Van vs. Kape", "date": _d(60), "status": "scheduled",
              "event_type": "numbered", "event_number": 336}])
    e = _is_error(client.post("/api/predict", json={"event": "UFC 337", "date": "tomorrow"}), 422)
    assert e["type"] == "DataValidationError"


def test_api_insights_invalid_filters_are_422_and_all_filters_are_forwarded(client):
    make_world(n_events=12, fighters_per_div=6)
    e = _is_error(client.get("/api/insights/countries?since_year=1980"), 422)  # was 500
    assert e["component"] == "insights"
    _is_error(client.get("/api/insights/leaders?category=bogus"), 422)
    _is_error(client.get("/api/insights/trends?division=Bogus"), 422)
    # division / until_year / min_fights were silently dropped for most views
    for view in ("overview", "countries", "divisions", "leaders", "methods", "upsets", "trends"):
        r = client.get(f"/api/insights/{view}?division=Lightweight&until_year={TODAY.year}")
        assert r.status_code == 200, (view, r.text)
        f = r.json()["filters"]
        assert f["division"] == "Lightweight" and f["until_year"] == TODAY.year, (view, f)
    lw = client.get("/api/insights/leaders?category=fights&division=Lightweight&limit=50").json()["leaders"]
    assert lw and all(x["division"] == "Lightweight" for x in lw)


def test_prediction_history_summary_ignores_predictions_made_after_the_event(client):
    from ufcpredictor import db

    _log_prediction("a", "UFC 500", "2026-01-10", [], created="2026-01-01T00:00:00Z")      # genuine forecast
    _log_prediction("b", "UFC 501", "2026-02-10", [], created="2026-03-01T00:00:00Z")      # asked after the event
    with db.session() as conn:
        conn.execute("UPDATE predictions SET outcome_pair='A vs B', outcome_rank=CASE event_id WHEN 'a' THEN 5 ELSE 1 END, "
                     "scored_at='x'")
    body = client.get("/api/predictions/history").json()
    assert len(body["predictions"]) == 2
    assert body["summary"]["n_scored"] == 1 and body["summary"]["top1"] == 0.0


# ============================================================================ insights highlights
def test_division_highlights_ignore_open_weight_and_catch_weight(tmp_db):
    from ufcpredictor import db, insights

    make_world(n_events=12, fighters_per_div=6)
    bouts = []
    for k in range(40):   # 1990s-style open-weight tournament bouts: all submissions in round 1
        bouts.append({"bout_id": f"ow{k}", "event_id": "ev000", "bout_order": 50 + k, "is_main_event": 0,
                      "fighter1_id": "li00", "fighter2_id": "we00", "fighter1_name": "A", "fighter2_name": "B",
                      "winner_id": "li00", "result": "win", "method": "SUB", "round": 1, "time_sec": 60,
                      "total_time_sec": 60, "weight_class": "Open Weight", "is_title_bout": 0, "source": "test"})
    with db.session() as conn:
        db.upsert_many(conn, "bouts", bouts, ["bout_id"])
    insights.clear_cache()
    dv = insights.divisions()
    assert any(r["division"] == "Open Weight" for r in dv["divisions"])     # still listed in the table
    assert all(h["division"] != "Open Weight" for h in dv["highlights"])
    ov = insights.overview()
    assert all(h["subject"] != "Open Weight" for h in ov["highlights"])


# ============================================================================ CLI
def test_cli_refresh_scores_the_prediction_log(tmp_db, monkeypatch):
    from ufcpredictor import backtest, cli, predict, training
    from ufcpredictor.ingest import pipeline

    calls = []
    monkeypatch.setattr(pipeline, "update_all", lambda *a, **k: calls.append("update") or {"steps": {}})
    monkeypatch.setattr(predict, "score_logged_predictions", lambda: calls.append("score") or 0)
    monkeypatch.setattr(backtest, "run_backtest", lambda **k: calls.append("backtest") or {"comparison": [], "selected_model": "x"})
    monkeypatch.setattr(training, "train_production", lambda *a, **k: calls.append("train") or {"version": "v", "selected_model": "x"})
    from ufcpredictor import champions_forecast

    monkeypatch.setattr(champions_forecast, "collect_origins", lambda *a, **k: calls.append("origins") or {})
    monkeypatch.setattr(champions_forecast, "forecast", lambda *a, **k: calls.append("forecast") or {})
    assert cli.main(["--data-dir", str(tmp_db), "refresh", "--quick"]) == 0
    # refresh = update -> score -> backtest -> train -> live-accuracy tracking (scores the log again) -> champion forecast
    assert calls == ["update", "score", "backtest", "train", "score", "origins", "forecast"]


# ============================================================================ live prediction on a trained synthetic world
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from ufcpredictor import config, db
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.ingest import validate
    from ufcpredictor.training import train_production

    mp = pytest.MonkeyPatch()
    mp.setattr(validate, "MIN_EVENTS", 50)
    mp.setattr(validate, "MIN_BOUTS", 200)
    data_dir = tmp_path_factory.mktemp("review_live") / "data"
    cfg = ModelConfig(horizons=(30, 60), primary_horizon=60, train_start="2010-01-01", backtest_first_year=TODAY.year - 1,
                      per_division_k=4, per_division_k2=6, cross_k1=2, cross_k2=3, max_pairs=300, train_negatives_per_event=60)

    def activate():
        config.reset_settings()
        config.configure(data_dir=data_dir, offline=True, model=cfg)
        db._initialised.clear()
        db.init_db()

    activate()
    world = make_world(n_events=170, fighters_per_div=12, start=TODAY - timedelta(days=14 * 170))
    train_production(quick=True)
    yield {"activate": activate, "world": world}
    mp.undo()
    config.reset_settings()


@pytest.fixture()
def live(trained):
    from ufcpredictor import db, predict

    trained["activate"]()
    predict._live.clear()
    with db.session() as conn:
        conn.execute("DELETE FROM scheduled_bouts")
        conn.execute("DELETE FROM events WHERE status='scheduled'")
        conn.execute("DELETE FROM predictions")
    return trained


def _finite(o):
    if isinstance(o, float):
        assert math.isfinite(o), o
    elif isinstance(o, dict):
        for v in o.values():
            _finite(v)
    elif isinstance(o, list):
        for v in o:
            _finite(v)


def test_live_prediction_bookkeeping_and_announced_main_event_is_display_only(live):
    from ufcpredictor import db
    from ufcpredictor.predict import predict_event

    _events([{"event_id": "espn:next", "name": "UFC Fight Night: Lightweight Fighter 1 vs. Lightweight Fighter 2",
              "date": _d(35), "status": "scheduled", "event_type": "fight_night"}])
    base = predict_event("UFC Fight Night: Lightweight Fighter 1 vs. Lightweight Fighter 2", top_n=30, log_prediction=False)
    assert base["event"]["event_id"] == "espn:next"
    probs = [m["probability"] for m in base["matchups"]]
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) + base["other_probability"] <= 1 + 1e-6
    assert all(0 <= f["probability"] <= 1 - base["other_probability"] + 1e-6 for f in base["fighters"])
    _finite(base)
    for m in base["matchups"]:
        champ = m["fighter1"]["is_champion"] or m["fighter1"]["is_interim_champion"] or \
            m["fighter2"]["is_champion"] or m["fighter2"]["is_interim_champion"]
        assert m["is_title_fight"] <= bool(champ)                       # 'title fight' only with a champion
        assert "title fight" not in m["explanation"]["championship"].lower() or champ
        assert "#0" not in m["explanation"]["summary"] + m["explanation"]["championship"]
    # the event title names the headliners (announced): reported, but the model's numbers must not change
    assert base["announced_main_event"] is not None
    with db.session() as conn:
        conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name, "
                     "fighter1_id, fighter2_id) VALUES ('espn:next','espn',0,1,'Lightweight Fighter 1','Lightweight Fighter 2',"
                     "'li01','li02')")
    ann = predict_event("UFC Fight Night: Lightweight Fighter 1 vs. Lightweight Fighter 2", top_n=30, log_prediction=False)
    assert ann["announced_main_event"]["source"] == "espn"
    assert [m["probability"] for m in ann["matchups"]] == probs
    assert ann["other_probability"] == base["other_probability"]


def test_live_prediction_with_failing_models_is_a_model_error(live, monkeypatch):
    from ufcpredictor import predict
    from ufcpredictor.errors import ModelError

    monkeypatch.setattr(predict, "score_all", lambda *a, **k: {})
    with pytest.raises(ModelError):          # was a bare StopIteration from next(iter({}))
        predict.predict_event("UFC 9999", date_override=_d(40), log_prediction=False)


def test_current_frame_is_rebuilt_when_the_day_changes(live, monkeypatch):
    from ufcpredictor import predict

    ff1 = predict.current_frame()
    assert predict.current_frame() is ff1
    monkeypatch.setattr(predict, "live_cutoff", lambda: _d(30))
    ff2 = predict.current_frame()
    assert ff2 is not ff1
    common = ff1.index.intersection(ff2.index)
    assert np.allclose(ff2.loc[common, "days_since_last"] - ff1.loc[common, "days_since_last"], 29, atol=1.01)


def test_live_booking_flags_use_the_training_window(live, monkeypatch):
    # training's booking proxy only flags bouts dated up to min(event + 28 d, cutoff + 56 d); live used every
    # scheduled bout (e.g. a champion booked 3 months later counted as 'booked' for next week's card)
    from ufcpredictor import db, predict

    _events([
        {"event_id": "t", "name": "UFC 9001", "date": _d(35), "status": "scheduled", "event_type": "numbered",
         "event_number": 9001},
        {"event_id": "soon", "name": "UFC Fight Night: Soon", "date": _d(40), "status": "scheduled", "event_type": "fight_night"},
        {"event_id": "late", "name": "UFC Fight Night: Late", "date": _d(120), "status": "scheduled", "event_type": "fight_night"},
    ])
    with db.session() as conn:
        for eid, a, b in (("soon", "mi01", "mi02"), ("late", "li00", "li03")):
            conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name, "
                         "fighter1_id, fighter2_id) VALUES (?,?,?,?,?,?,?,?)", (eid, "espn", 0, 1, a, b, a, b))
    seen = {}
    ctx = predict.live_context()
    orig = type(ctx).fighter_frame

    def spy(self, event, cutoff, *, bookings=None, **kw):
        seen["bookings"] = dict(bookings or {})
        return orig(self, event, cutoff, bookings=bookings, **kw)

    monkeypatch.setattr(type(ctx), "fighter_frame", spy)
    res = predict.predict_event("UFC 9001", top_n=30, log_prediction=False)
    assert {"mi01", "mi02"} <= set(seen["bookings"])                 # 40 days out: within the window
    assert not {"li00", "li03"} & set(seen["bookings"])              # 120 days out: not a feature
    shown = {f["fighter"]["fighter_id"]: f["fighter"]["booked"] for f in res["fighters"]}
    if "li00" in shown:                                               # ... but still displayed as a booking
        assert shown["li00"] and shown["li00"]["event"] == "UFC Fight Night: Late"


def test_live_booking_window_covers_cards_just_before_a_distant_event():
    """Regression: a hypothetical numbered event 110 days out ignored the main event of the numbered event four
    weeks before it (the backtest-only 'cards known within 56 days' cap was applied live)."""
    from ufcpredictor.predict import booking_features

    bookings = {"van": {"date": "2027-01-30", "event": "UFC 336"}, "late": {"date": "2027-04-30", "event": "x"},
                "nodate": {"event": "next fight listed"}, "past": {"date": "2026-11-01", "event": "old"}}
    got = booking_features(bookings, event_date="2027-02-27", cutoff="2026-11-10")
    assert set(got) == {"van", "nodate"}


def test_pairings_and_later_bookings_announced_elsewhere_are_left_out(live):
    """A pairing announced for another card cannot headline this one (the announced UFC 336 main event was a top-3
    pick for UFC 335); nor can a fighter whose announced next bout is on a later card, whatever the distance (the
    'booked' feature only reaches 28 days past the event)."""
    from ufcpredictor import db, predict

    _events([
        {"event_id": "t", "name": "UFC 9001", "date": _d(35), "status": "scheduled", "event_type": "numbered",
         "event_number": 9001},
        {"event_id": "before", "name": "UFC Fight Night: Before", "date": _d(15), "status": "scheduled",
         "event_type": "fight_night"},
        {"event_id": "after", "name": "UFC Fight Night: After", "date": _d(90), "status": "scheduled",
         "event_type": "fight_night"},
    ])
    base = predict.predict_event("UFC 9001", top_n=30, log_prediction=False)
    top = base["matchups"][0]
    a, b = top["fighter1"]["fighter_id"], top["fighter2"]["fighter_id"]
    c = next(f for m in base["matchups"][1:] for f in (m["fighter1"]["fighter_id"], m["fighter2"]["fighter_id"])
             if f not in (a, b))
    with db.session() as conn:
        for eid, x, y in (("before", a, b), ("after", c, "nobody")):
            conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, "
                         "fighter2_name, fighter1_id, fighter2_id) VALUES (?,?,?,?,?,?,?,?)", (eid, "espn", 0, 1, x, y, x, y))
    assert predict.announced_elsewhere({"event_id": "t", "date": _d(35)}) == (
        {frozenset((a, b)), frozenset((c, "nobody"))},
        {c: {"event": "UFC Fight Night: After", "date": _d(90)},
         "nobody": {"event": "UFC Fight Night: After", "date": _d(90)}})
    res = predict.predict_event("UFC 9001", top_n=30, log_prediction=False)
    shown = [{m["fighter1"]["fighter_id"], m["fighter2"]["fighter_id"]} for m in res["matchups"]]
    assert {a, b} not in shown                                         # the pairing is taken ...
    assert any(a in s or b in s for s in shown)                        # ... its fighters are not (earlier card)
    assert not any(c in s for s in shown)                              # booked on a later card
    assert c not in {f["fighter"]["fighter_id"] for f in res["fighters"]}
    assert sum(m["probability"] for m in res["matchups"]) + res["other_probability"] <= 1 + 1e-6
    # the 'after' card itself still sees its own announced bout
    own = predict.announced_elsewhere({"event_id": "after", "date": _d(90)})
    assert frozenset((c, "nobody")) not in own[0] and c not in own[1]


def test_joint_scheduling_is_symmetric_and_independent_of_call_order(live, monkeypatch):
    """Two Fight Nights a week apart without announced main events are predicted together: each gives up part of a
    pairing the other also wants, whichever is predicted first (the export predicts them in date order, the API in
    any order). Numbered events are left as scored."""
    from ufcpredictor import predict

    monkeypatch.setattr(predict, "_numbered_cadence", lambda: (None, None, 28.0))   # no hypothetical neighbours
    _events([
        {"event_id": "fa", "name": "UFC Fight Night: A", "date": _d(50), "status": "scheduled", "event_type": "fight_night"},
        {"event_id": "fb", "name": "UFC Fight Night: B", "date": _d(57), "status": "scheduled", "event_type": "fight_night"},
        {"event_id": "nn", "name": "UFC 9002", "date": _d(64), "status": "scheduled", "event_type": "numbered",
         "event_number": 9002},
    ])

    def probs(res):
        return {frozenset((m["fighter1"]["fighter_id"], m["fighter2"]["fighter_id"])): m["probability"]
                for m in res["matchups"]}

    raw_b = probs(predict.predict_event("UFC Fight Night: B", top_n=10, log_prediction=False, joint=False))
    predict._RAW.clear()
    a_first = predict.predict_event("UFC Fight Night: A", top_n=10, log_prediction=False)
    b_second = predict.predict_event("UFC Fight Night: B", top_n=10, log_prediction=False)
    predict._RAW.clear()
    b_first = predict.predict_event("UFC Fight Night: B", top_n=10, log_prediction=False)
    a_second = predict.predict_event("UFC Fight Night: A", top_n=10, log_prediction=False)
    assert probs(b_first) == pytest.approx(probs(b_second)) and probs(a_first) == pytest.approx(probs(a_second))
    shared = set(probs(a_first)) & set(raw_b)
    assert shared                                              # the two cards want the same pairings ...
    top = max(shared, key=lambda k: raw_b[k])
    assert probs(b_first).get(top, 0.0) < raw_b[top]           # ... and B gives up part of its favourite
    assert any("jointly" in w and "UFC Fight Night: A" in w for w in b_first["data_warnings"])
    assert not any("jointly" in w for w in predict.predict_event("UFC 9002", top_n=5, log_prediction=False)["data_warnings"])
