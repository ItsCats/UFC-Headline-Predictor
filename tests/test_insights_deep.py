"""Offline tests for ufcpredictor.insights_deep (deep-dive Insights sections) and the World Bank parser.

A small hand-made database (4 fighters, 5 events incl. a UFC Apex and two high-altitude cards, a rematch,
full bout statistics and round-by-round statistics for two bouts) checks exact values worked out by hand;
the synthetic world from ``helpers.make_world`` (+ ``add_detail_stats``) is a smoke test for every view.
"""
from __future__ import annotations

import json

import pytest

from ufcpredictor import config, db, insights
from ufcpredictor import insights_deep as D
from ufcpredictor.errors import DataValidationError
from ufcpredictor.sources import worldbank

FIGHTERS = [
    # id, name, nationality, dob, height, reach, stance
    ("A", "Ana Alves", "Brazil", "1990-01-01", 70, 74, "Southpaw"),
    ("B", "Bo Brown", "United States", "1985-01-01", 72, 72, "Orthodox"),
    ("C", "Cy Cole", "United States", "1995-01-01", 68, 70, "Orthodox"),
    ("Dd", "Di Dmitri", "Russia", "1992-01-01", 71, 75, "Orthodox"),
]
NAMES = {f[0]: f[1] for f in FIGHTERS}
EVENTS = [
    # id, date, city, country, type
    ("E1", "2015-01-10", "Las Vegas", "United States", "fight_night"),
    ("E2", "2016-05-01", "Rio de Janeiro", "Brazil", "numbered"),
    ("E3", "2021-02-01", "Las Vegas", "United States", "fight_night"),
    ("E4", "2022-06-01", "Denver", "United States", "numbered"),
    ("E5", "2024-01-01", "Mexico City", "Mexico", "fight_night"),
]
# bout, event, f1, f2, winner, method, round, time_sec, total_sec, details
BOUTS = [
    ("b1", "E1", "A", "B", "A", "KO/TKO", 1, 100, 100, "Punch to Head At Distance"),
    ("b2", "E2", "A", "C", "A", "SUB", 2, 250, 550, "Rear Naked Choke From Back Control"),
    ("b3", "E3", "B", "Dd", "Dd", "DEC_U", 3, 300, 900, None),
    ("b4", "E4", "A", "B", "B", "DEC_S", 3, 300, 900, None),
    ("b5", "E5", "C", "Dd", "Dd", "SUB", 1, 60, 60, "Armbar From Bottom Guard"),
]
# bout, fighter, sig_landed, sig_attempted, ctrl_sec
STATS = [("b3", "B", 30, 60, 200), ("b3", "Dd", 50, 80, 100), ("b4", "A", 40, 90, 50), ("b4", "B", 35, 70, 300)]
# round stats for b3: (fighter, round, sig_landed)
ROUNDS = [("B", 1, 10), ("B", 2, 10), ("B", 3, 10), ("Dd", 1, 20), ("Dd", 2, 15), ("Dd", 3, 15)]


def _insert() -> None:
    with db.session() as conn:
        db.upsert_many(conn, "fighters", [
            {"fighter_id": f, "name": n, "name_norm": n.lower(), "nationality": nat, "dob": dob, "height_in": h,
             "reach_in": r, "stance": st} for f, n, nat, dob, h, r, st in FIGHTERS], ["fighter_id"])
        db.upsert_many(conn, "events", [
            {"event_id": e, "name": f"UFC {e}", "date": d, "city": c, "country": k, "event_type": t,
             "status": "completed"} for e, d, c, k, t in EVENTS], ["event_id"])
        db.upsert_many(conn, "bouts", [
            {"bout_id": b, "event_id": e, "bout_order": 0, "is_main_event": 1, "fighter1_id": f1, "fighter2_id": f2,
             "fighter1_name": NAMES[f1], "fighter2_name": NAMES[f2], "winner_id": w, "result": "win", "method": m,
             "round": rd, "time_sec": ts, "total_time_sec": tot, "scheduled_rounds": 3, "time_format": "3 Rnd (5-5-5)",
             "weight_class": "Lightweight", "is_title_bout": 0, "is_interim_title": 0, "is_womens": 0, "details": det,
             "referee": "Ref X"} for b, e, f1, f2, w, m, rd, ts, tot, det in BOUTS], ["bout_id"])
        db.upsert_many(conn, "bout_stats", [
            {"bout_id": b, "fighter_id": f, "kd": 0, "sig_landed": s, "sig_attempted": sa, "td_landed": 0,
             "td_attempted": 0, "sub_att": 0, "rev": 0, "ctrl_sec": c, "head_landed": s, "body_landed": 0,
             "leg_landed": 0, "distance_landed": s, "clinch_landed": 0, "ground_landed": 0}
            for b, f, s, sa, c in STATS], ["bout_id", "fighter_id"])
        db.upsert_many(conn, "bout_round_stats", [
            {"bout_id": "b3", "fighter_id": f, "round": r, "kd": 0, "sig_landed": s, "sig_attempted": 2 * s,
             "td_landed": 0, "td_attempted": 0, "sub_att": 0, "rev": 0, "ctrl_sec": 10, "head_landed": s,
             "body_landed": 0, "leg_landed": 0, "distance_landed": s, "clinch_landed": 0, "ground_landed": 0,
             "total_landed": s, "total_attempted": 2 * s} for f, r, s in ROUNDS], ["bout_id", "fighter_id", "round"])


@pytest.fixture()
def empty(tmp_path, monkeypatch):
    config.reset_settings()
    config.configure(data_dir=tmp_path / "data", offline=True)
    db._initialised.clear()
    db.init_db()
    insights.clear_cache()
    D.clear_cache()
    monkeypatch.setattr(D, "_population", lambda: ({"United States": {"population": 2_000_000, "year": "2024"}}, None))
    yield
    insights.clear_cache()
    D.clear_cache()
    config.reset_settings()


@pytest.fixture()
def deep_db(empty):
    _insert()


def _json_ok(o) -> None:
    json.dumps(o, allow_nan=False)


def test_empty_database_all_views(empty):
    for name, fn in D.VIEWS.items():
        o = fn()
        _json_ok(o)
        assert o["note"] and o["data_as_of"] is None, name
        assert "definitions" in o


def test_filter_validation(deep_db):
    with pytest.raises(DataValidationError):
        D.striking(since_year=2030, until_year=2020)
    with pytest.raises(DataValidationError):
        D.physical(division="Banana")
    o = D.rounds(since_year=2030)
    assert o["note"]


def test_fighter_stats(deep_db):
    o = D.fighter_stats(min_fights=1)
    _json_ok(o)
    m = {x["key"]: x for x in o["metrics"]}
    slpm = {r["fighter_id"]: r["value"] for r in m["slpm"]["leaders"]}
    assert slpm["Dd"] == pytest.approx(50 / 15, abs=1e-4)
    assert slpm["B"] == pytest.approx(65 / 30, abs=1e-4)
    assert m["slpm"]["leaders"][0]["fighter_id"] == "Dd"
    # shortest average fight time ranks ascending: C (9.17 + 1 min) / 2
    fast = m["avg_fight_minutes"]["leaders"]
    assert fast[0]["fighter_id"] == "C" and fast[0]["value"] == pytest.approx((550 + 60) / 120, abs=1e-4)
    assert [r["fighter_id"] for r in fast] == ["C", "Dd", "A", "B"]
    # sub conversion needs >= 8 attempts: nobody qualifies
    assert m["sub_conversion"]["leaders"] == [] and m["sub_conversion"]["qualified"] == 0
    assert o["fastest_finishes"][0]["winner_id"] == "Dd" and o["fastest_finishes"][0]["seconds"] == 60
    # minimum: with 2 bouts with stats only B qualifies for per-minute striking
    o2 = D.fighter_stats(min_fights=2)
    assert [r["fighter_id"] for r in {x["key"]: x for x in o2["metrics"]}["slpm"]["leaders"]] == ["B"]


def test_geography_home_and_population(deep_db):
    o = D.geography(min_fighters=1)
    _json_ok(o)
    us = next(r for r in o["countries"] if r["country"] == "United States")
    assert (us["home_wins"], us["home_losses"]) == (1, 2)      # b1 L, b3 L, b4 W
    assert (us["away_wins"], us["away_losses"]) == (0, 2)      # b2 L in Brazil, b5 L in Mexico
    assert us["fighters_per_million"] == pytest.approx(1.0)
    assert us["foreign_n"] == 5 and us["foreign_win_rate"] == pytest.approx(0.2)
    home = o["home_advantage"]
    assert home["overall"]["n"] == 4 and home["overall"]["wins"] == 2
    by = {r["method"]: (r["n"], r["wins"]) for r in home["by_method"]}
    assert by["Split decision"] == (1, 1) and by["KO/TKO"] == (1, 0)
    brazil = next(r for r in o["countries"] if r["country"] == "Brazil")
    assert brazil["sub_share"] == pytest.approx(1 / 2) and brazil["debut_win_rate"] == 1.0


def test_striking_and_grappling(deep_db):
    s = D.striking()
    _json_ok(s)
    diff = {r["margin"]: r for r in s["differential"]}
    assert diff["20-39"]["n"] == 1 and diff["20-39"]["win_rate"] == 1.0     # b3: Dd +20, won
    assert diff["1-9"]["n"] == 1 and diff["1-9"]["win_rate"] == 0.0         # b4: A +5, lost
    ko = s["ko_techniques"]
    assert ko["n"] == 1 and ko["strike"][0]["label"] == "Punch"
    g = D.grappling()
    cd = g["control_decisions"]
    assert cd["more_control_fewer_strikes"]["n"] == 2 and cd["more_control_fewer_strikes"]["wins"] == 1
    fam = {r["label"]: r["count"] for r in g["submissions"]["family"]}
    assert fam == {"Choke": 1, "Joint lock": 1}
    assert {t["technique"] for t in g["submissions"]["techniques"]} == {"Rear Naked Choke", "Armbar"}


def test_rounds(deep_db):
    o = D.rounds()
    _json_ok(o)
    late = o["late_finishes"]
    assert late["n"] == 3
    assert [r["finishes"] for r in late["by_minute"]] == [1, 1, 0, 0, 1]
    assert late["last_minute_share"] == pytest.approx(1 / 3, abs=1e-4)
    coast = o["coasting"]
    assert coast["leaders"]["n"] == 1 and coast["leaders"]["won_r3"] == 1.0 and coast["leaders"]["win_rate"] == 1.0
    assert coast["leaders"]["r3_output_change"] == pytest.approx(15 / 5 / (35 / 10) - 1, abs=1e-3)
    prof = o["round_profile"]["3"]["decisions"]
    assert prof == []   # fewer than 20 fighter-rounds per round


def test_events(deep_db):
    o = D.events()
    _json_ok(o)
    apex = {r["group"]: r["bouts"] for r in o["apex"]}
    assert apex == {"UFC Apex (Las Vegas)": 1, "Other venues since mid-2020": 2, "Las Vegas arenas before mid-2020": 1}
    alt = {r["group"]: r["bouts"] for r in o["altitude"]}
    assert alt["High altitude (>= 1,500 m)"] == 2
    assert {c["city"] for c in o["altitude_cities"]} == {"Denver", "Mexico City"}
    turn = {r["gap"]: r["n"] for r in o["turnaround"]}
    assert turn["12-18 months"] >= 1          # A: 2015-01-10 -> 2016-05-01 = 477 days
    rm = o["rematches"]
    assert rm["rematch_bouts"] == 1 and rm["summary"]["n"] == 1 and rm["summary"]["prev_winner_win_rate"] == 0.0


def test_physical_and_judging(deep_db):
    p = D.physical()
    _json_ok(p)
    bins = {r["advantage"]: (r["n"], r["wins"]) for r in p["reach"]["bins"]}
    assert bins["Any"] == (5, 4)
    assert bins['1-2"'] == (2, 1) and bins['3-4"'] == (2, 2) and bins['5-6"'] == (1, 1)
    mu = {r["matchup"]: (r["n"], r["wins"]) for r in p["stance"]["matchups"]}
    assert mu["Southpaw vs Orthodox"] == (3, 2)
    j = D.judging()
    _json_ok(j)
    allrow = next(r for r in j["decisions_by_division"] if r["division"] == "All")
    assert allrow["decisions"] == 2 and allrow["split_share"] == 0.5
    assert j["not_available"] and j["referees"] == []      # one referee with 5 bouts < minimum


def test_population_failure_is_a_warning(deep_db, monkeypatch):
    monkeypatch.setattr(D, "_population", lambda: (None, "Population data unavailable"))
    o = D.geography(min_fighters=1)
    assert "Population data unavailable" in o["warnings"]
    assert all("fighters_per_million" not in r for r in o["countries"])


def test_worldbank_parser():
    payload = [{"page": 1}, [
        {"country": {"value": "Korea, Rep."}, "countryiso3code": "KOR", "date": "2024", "value": 51_700_000},
        {"country": {"value": "Brazil"}, "countryiso3code": "BRA", "date": "2024", "value": 211_000_000},
        {"country": {"value": "Africa Eastern and Southern"}, "countryiso3code": "AFE", "date": "2024", "value": 7},
        {"country": {"value": "Russian Federation"}, "countryiso3code": "RUS", "date": "2024", "value": None},
    ]]
    out = worldbank.parse_population(payload)
    assert out["South Korea"]["population"] == 51_700_000 and out["Brazil"]["year"] == "2024"
    assert "Russia" not in out and len(out) == 2
    assert worldbank.parse_population({"message": "bad"}) == {}


def test_synthetic_world_all_views_and_api(tmp_db, monkeypatch):
    from fastapi.testclient import TestClient

    from helpers import add_detail_stats, make_world
    from ufcpredictor.api.app import create_app

    insights.clear_cache()
    D.clear_cache()
    monkeypatch.setattr(D, "_population", lambda: (None, None))
    make_world(n_events=40, fighters_per_div=10)
    add_detail_stats()
    for name, fn in D.VIEWS.items():
        if name == "withdrawals":      # built from roster-history notes, which the synthetic world has none of
            continue
        for kw in ({}, {"division": "Lightweight"}, {"since_year": 2016}):
            o = fn(**kw, **({"min_fighters": 1} if name == "geography" else {}))
            _json_ok(o)
            assert o["note"] is None, (name, kw)
    st = D.striking()
    assert st["leg_kicks"]["baseline"]["n"] > 0 and st["by_division"]
    r = D.rounds()
    assert r["round_profile"]["3"]["all"] and r["late_finishes"]["n"] > 0
    client = TestClient(create_app(), raise_server_exceptions=False)
    for kind in D.VIEWS:
        resp = client.get(f"/api/insights/{kind}", params={"division": "Welterweight"})
        assert resp.status_code == 200, (kind, resp.text[:300])
    assert client.get("/api/insights/nope").status_code == 404
    insights.clear_cache()
    D.clear_cache()
