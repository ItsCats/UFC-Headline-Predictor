"""Offline tests for ufcpredictor.insights (stats explorer).

A small hand-made database (3 countries + 1 unknown nationality, 2 divisions, 12 bouts incl. a
draw, two no contests, title bouts and every method) is built in a temporary directory; the
expected numbers below were worked out by hand from that dataset.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from ufcpredictor import config, db, insights
from ufcpredictor.errors import DataValidationError
from ufcpredictor.features.elo import compute_elo

# --------------------------------------------------------------------------- dataset
FIGHTERS = [
    # id, name, nationality
    ("A", "Alpha Silva", "Brazil"),
    ("B", "Bravo Santos", "Brazil"),
    ("C", "Charlie Souza", "Brazil"),
    ("D", "Delta Jones", "United States"),
    ("E", "Echo Smith", "United States"),
    ("F", "Foxtrot Brown", "United States"),
    ("G", "Golf Murphy", "Ireland"),
    ("H", "Hotel Unknown", None),
]
NAMES = {f[0]: f[1] for f in FIGHTERS}

EVENTS = [
    # id, name, date, country
    ("E1", "UFC 1001", "2015-03-01", "United States"),
    ("E2", "UFC Fight Night Rio", "2016-06-01", "Brazil"),
    ("E3", "UFC 1002", "2020-01-15", "United States"),
    ("E4", "UFC Fight Night Dublin", "2022-05-01", "Ireland"),
    ("E5", "UFC 1003", "2025-02-01", "United States"),
]
EVENT_DATE = {e[0]: e[2] for e in EVENTS}

# bout_id, event, order, division, f1, f2, winner, result, method, round, time_sec, total_sec, title, interim
BOUTS = [
    ("b1", "E1", 0, "Lightweight", "A", "D", "A", "win", "KO/TKO", 1, 120, 120, 1, 0),
    ("b2", "E1", 1, "Heavyweight", "C", "E", "E", "win", "DEC_U", 3, 300, 900, 0, 0),
    ("b3", "E2", 0, "Lightweight", "A", "G", "G", "win", "SUB", 2, 60, 360, 0, 0),
    ("b4", "E2", 1, "Heavyweight", "F", "H", None, "draw", "DEC_S", 3, 300, 900, 0, 0),
    ("b5", "E3", 0, "Heavyweight", "E", "C", "E", "win", "KO/TKO", 1, 30, 30, 1, 1),
    ("b6", "E3", 1, "Lightweight", "B", "D", None, "nc", "CNC", 1, 45, 45, 0, 0),
    ("b7", "E3", 2, "Lightweight", "B", "G", "B", "win", "DEC_S", 3, 300, 900, 0, 0),
    ("b8", "E4", 0, "Lightweight", "G", "D", "G", "win", "KO/TKO", 2, 100, 400, 0, 0),
    ("b9", "E4", 1, "Heavyweight", "H", "F", "H", "win", "SUB", 1, 200, 200, 0, 0),
    ("b10", "E5", 0, "Lightweight", "A", "B", "A", "win", "DEC_U", 3, 300, 900, 1, 0),
    ("b11", "E5", 1, "Heavyweight", "E", "F", "F", "win", "DQ", 2, 120, 420, 0, 0),
    ("b12", "E5", 2, "Heavyweight", "C", "H", None, "nc", "OVERTURNED", 1, 100, 100, 0, 0),
]

# bout_id, fighter, kd, sig_landed, td_landed
STATS = [
    ("b1", "A", 1, 20, 0), ("b1", "D", 0, 5, 1),
    ("b2", "C", 0, 30, 2), ("b2", "E", 1, 40, 1),
    ("b3", "A", 0, 10, 2), ("b3", "G", 0, 15, 1),
    ("b6", "B", 0, 3, 0), ("b6", "D", 0, 2, 0),
    ("b7", "B", 0, 40, 3), ("b7", "G", 0, 35, 0),
    ("b8", "G", 2, 30, 0), ("b8", "D", 0, 10, 1),
    ("b10", "A", None, 50, 4), ("b10", "B", None, 45, 2),
]


def _insert_dataset() -> None:
    with db.session() as conn:
        db.upsert_many(conn, "fighters", [
            {"fighter_id": f, "name": n, "name_norm": n.lower(), "nationality": nat} for f, n, nat in FIGHTERS
        ], ["fighter_id"])
        db.upsert_many(conn, "events", [
            {"event_id": e, "name": n, "date": d, "country": c, "status": "completed",
             "event_type": "numbered" if n.startswith("UFC 1") else "fight_night"} for e, n, d, c in EVENTS
        ], ["event_id"])
        rows = []
        for (bid, ev, order, div, f1, f2, win, res, meth, rnd, tsec, tot, title, interim) in BOUTS:
            rows.append({
                "bout_id": bid, "event_id": ev, "bout_order": order, "is_main_event": int(order == 0),
                "fighter1_id": f1, "fighter2_id": f2, "fighter1_name": NAMES[f1], "fighter2_name": NAMES[f2],
                "winner_id": win, "result": res, "method": meth, "round": rnd, "time_sec": tsec,
                "total_time_sec": tot, "scheduled_rounds": 5 if title or order == 0 else 3, "weight_class": div,
                "is_title_bout": title, "is_interim_title": interim, "is_womens": 0,
            })
        db.upsert_many(conn, "bouts", rows, ["bout_id"])
        db.upsert_many(conn, "bout_stats", [
            {"bout_id": b, "fighter_id": f, "kd": kd, "sig_landed": sig, "td_landed": td}
            for b, f, kd, sig, td in STATS
        ], ["bout_id", "fighter_id"])


def _insert_snapshot(source: str, published_at: str, system: str | None, entries: list[tuple]) -> None:
    """entries: (division, rank, is_champion, is_interim, fighter_name, fighter_id, nationality)."""
    with db.session() as conn:
        cur = conn.execute(
            "INSERT INTO rankings_snapshots(source, published_at, revision_id, system, n_entries) VALUES (?,?,?,?,?)",
            (source, published_at, f"{source}-{published_at}", system, len(entries)))
        sid = cur.lastrowid
        db.upsert_many(conn, "ranking_entries", [
            {"snapshot_id": sid, "division": d, "rank": r, "is_champion": c, "is_interim": i,
             "fighter_name": n, "fighter_id": fid, "nationality": nat}
            for d, r, c, i, n, fid, nat in entries
        ], ["snapshot_id", "division", "rank", "fighter_name"])


def _insert_rankings() -> None:
    # ufc.com snapshot carrying both systems, before the Meta switch -> media entries must be used
    _insert_snapshot("ufc.com", "2025-02-10T12:00:00Z", "media,meta", [
        ("media:Lightweight", 0, 1, 0, "Alpha Silva", "A", None),
        ("media:Lightweight", 1, 0, 0, "Bravo Santos", "B", None),
        ("media:Lightweight", 2, 0, 0, "Delta Jones", "D", None),
        ("media:Lightweight", 3, 0, 0, "Irish Prospect", None, "Ireland"),
        ("media:Heavyweight", 0, 0, 1, "Echo Smith", "E", None),
        ("Lightweight", 0, 1, 0, "Bravo Santos", "B", None),       # meta (ignored before 2026-06-20)
        ("Heavyweight", 0, 1, 0, "Foxtrot Brown", "F", None),
        ("P4P", 1, 0, 0, "Alpha Silva", "A", None),
    ])
    # a slightly newer Wikipedia snapshot: ufc.com still wins on source preference
    _insert_snapshot("wikipedia", "2025-02-12T08:00:00Z", "media", [
        ("Lightweight", 0, 1, 0, "Golf Murphy", "G", None),
    ])


@pytest.fixture()
def empty_db(tmp_path):
    config.reset_settings()
    config.configure(data_dir=tmp_path / "data")
    db._initialised.clear()
    db.init_db()
    insights.clear_cache()
    yield tmp_path / "data"
    insights.clear_cache()
    config.reset_settings()


@pytest.fixture()
def stats_db(empty_db, monkeypatch):
    _insert_dataset()
    _insert_rankings()
    monkeypatch.setattr(insights, "MIN_STAT_BOUTS", 1)
    return empty_db


def _elo_rows() -> pd.DataFrame:
    """Independent Elo computation from the raw dataset (no DB)."""
    df = pd.DataFrame([{
        "bout_id": b[0], "event_id": b[1], "date": EVENT_DATE[b[1]], "bout_order": b[2], "fighter1_id": b[4],
        "fighter2_id": b[5], "winner_id": b[6], "result": b[7], "method": b[8], "is_title_bout": b[12],
    } for b in BOUTS])
    return compute_elo(df)


def _elo_after(cutoff: str | None = None) -> dict[str, float]:
    r = _elo_rows()
    if cutoff:
        r = r[r["date"] <= cutoff]
    return r.groupby("fighter_id")["post_elo"].last().to_dict()


def _assert_json_safe(obj) -> None:
    json.dumps(obj, allow_nan=False)


# --------------------------------------------------------------------------- overview
def test_overview_totals(stats_db):
    o = insights.overview()
    _assert_json_safe(o)
    t = o["totals"]
    assert t["events"] == 5
    assert t["bouts"] == 12
    assert t["decisive_bouts"] == 9
    assert t["draws"] == 1
    assert t["no_contests"] == 2
    assert t["fighters"] == 8
    assert t["countries"] == 3
    assert t["host_countries"] == 3
    assert t["nationality_coverage"] == pytest.approx(0.875)
    assert t["title_bouts"] == 3
    assert o["finish_rate"] == pytest.approx(round(5 / 9, 4))
    assert t["ko_tko_rate"] == pytest.approx(round(3 / 9, 4))
    assert t["avg_fight_minutes"] == pytest.approx(8.55)   # 5130 s over 10 scored bouts
    assert o["date_range"] == {"start": "2015-03-01", "end": "2025-02-01"}
    split = {m["method"]: m["count"] for m in o["method_split"]}
    assert split == {"KO/TKO": 3, "SUB": 2, "DEC_U": 2, "DEC_S": 1, "DQ": 1, "DRAW": 1, "NC": 2}
    assert sum(split.values()) == 12
    assert "finish_rate" in o["definitions"]
    keys = {h["key"] for h in o["highlights"]}
    assert "best_country" in keys and "most_wins_fighter" in keys
    assert o["data_as_of"] == "2025-02-01"


# --------------------------------------------------------------------------- divisions
def test_divisions_exact_values(stats_db):
    d = insights.divisions()
    _assert_json_safe(d)
    rows = {r["division"]: r for r in d["divisions"]}
    assert list(rows) == ["Heavyweight", "Lightweight"]          # canonical order
    lw, hw = rows["Lightweight"], rows["Heavyweight"]

    assert lw["bouts"] == 6 and lw["decisive_bouts"] == 5 and lw["no_contests"] == 1
    assert lw["ko_tko_rate"] == pytest.approx(0.4)
    assert lw["sub_rate"] == pytest.approx(0.2)
    assert lw["decision_rate"] == pytest.approx(0.4)
    assert lw["finish_rate"] == pytest.approx(0.6)
    assert lw["first_round_finish_rate"] == pytest.approx(0.2)
    assert lw["avg_fight_minutes"] == pytest.approx(8.93)          # 2680 s / 5 bouts
    assert lw["title_bouts"] == 2
    # 260 sig strikes over 44.667 fight minutes, per fighter
    assert lw["sig_strikes_landed_per_min"] == pytest.approx(round(260 / (2 * 2680 / 60), 3))
    assert lw["takedowns_per_15"] == pytest.approx(round(14 / (2 * 2680 / 60) * 15, 3))
    assert lw["knockdowns_per_fight"] == pytest.approx(0.75)      # b10 has no kd data -> 3 kd / 4 bouts
    assert lw["bouts_with_knockdown_stats"] == 4
    assert lw["bouts_with_strike_stats"] == 5
    assert lw["fighters"] == 4
    assert lw["current_champion"]["fighter_id"] == "A"            # media list (pre Meta switch), ufc.com
    assert lw["interim_champion"] is None

    assert hw["bouts"] == 6 and hw["decisive_bouts"] == 4 and hw["draws"] == 1 and hw["no_contests"] == 1
    assert hw["ko_tko_rate"] == pytest.approx(0.25)
    assert hw["sub_rate"] == pytest.approx(0.25)
    assert hw["decision_rate"] == pytest.approx(0.25)
    assert hw["finish_rate"] == pytest.approx(0.5)
    assert hw["first_round_finish_rate"] == pytest.approx(0.5)
    assert hw["avg_fight_minutes"] == pytest.approx(8.17)          # 2450 s / 5 bouts
    assert hw["sig_strikes_landed_per_min"] == pytest.approx(round(70 / 30, 3))
    assert hw["takedowns_per_15"] == pytest.approx(1.5)
    assert hw["knockdowns_per_fight"] == pytest.approx(1.0)
    assert hw["current_champion"] is None
    assert hw["interim_champion"]["fighter_id"] == "E"
    assert d["rankings"]["source"] == "ufc.com" and d["rankings"]["system"] == "media"

    hl = {h["metric"]: h["division"] for h in d["highlights"]}
    assert hl == {}   # no division has >= 30 decisive bouts in this tiny dataset


def test_divisions_filters_and_stat_minimum(stats_db, monkeypatch):
    d = insights.divisions(since_year=2020)
    lw = {r["division"]: r for r in d["divisions"]}["Lightweight"]
    assert lw["bouts"] == 4 and lw["decisive_bouts"] == 3
    assert lw["ko_tko_rate"] == pytest.approx(round(1 / 3, 4))
    only = insights.divisions(division="heavyweight")["divisions"]
    assert [r["division"] for r in only] == ["Heavyweight"]
    monkeypatch.setattr(insights, "MIN_STAT_BOUTS", 10)
    lw = {r["division"]: r for r in insights.divisions()["divisions"]}["Lightweight"]
    assert lw["sig_strikes_landed_per_min"] is None and lw["knockdowns_per_fight"] is None
    assert lw["ko_tko_rate"] == pytest.approx(0.4)


# --------------------------------------------------------------------------- countries
def test_countries_exact_values(stats_db):
    c = insights.countries()
    _assert_json_safe(c)
    rows = {r["country"]: r for r in c["countries"]}
    assert set(rows) == {"Brazil", "United States"}               # Ireland has 1 fighter < min_fighters=3
    assert c["excluded"]["count"] == 1 and c["excluded"]["countries"][0]["country"] == "Ireland"
    assert c["unknown_nationality"] == {"fighters": 1, "ufc_bouts": 3}
    p0 = 8 / 17
    assert c["prior_win_rate"] == pytest.approx(round(p0, 4))

    br, us = rows["Brazil"], rows["United States"]
    assert (br["fighters"], br["ufc_bouts"], br["wins"], br["losses"], br["draws"], br["no_contests"]) == (3, 9, 3, 4, 0, 2)
    assert br["win_rate"] == pytest.approx(round(3 / 7, 4))
    assert br["win_rate_shrunk"] == pytest.approx(round((3 + 20 * p0) / (7 + 20), 4))
    assert br["finish_rate"] == pytest.approx(round(1 / 3, 4))
    assert br["ko_rate"] == pytest.approx(round(1 / 3, 4))
    assert br["sub_rate"] == 0.0
    assert br["champions_ever"] == 1 and br["undisputed_champions_ever"] == 1
    assert br["title_fight_wins"] == 2
    assert br["main_event_appearances"] == 5
    assert br["active_fighters"] == 3
    assert br["ranked_now"] == 2 and br["champions_now"] == 1

    assert (us["fighters"], us["ufc_bouts"], us["wins"], us["losses"], us["draws"], us["no_contests"]) == (3, 9, 3, 4, 1, 1)
    assert us["champions_ever"] == 1 and us["undisputed_champions_ever"] == 0   # E won an interim title
    assert us["title_fight_wins"] == 1
    assert us["active_fighters"] == 2                                          # D last fought 2022-05-01
    assert us["ranked_now"] == 2 and us["champions_now"] == 1

    elo = _elo_after()
    exp_br = (elo["A"] + elo["B"] + elo["C"] + 2 * 1500) / 5
    exp_us = (elo["E"] + elo["F"] + 3 * 1500) / 5
    assert br["score"] == pytest.approx(round(exp_br, 1))
    assert us["score"] == pytest.approx(round(exp_us, 1))
    assert us["mean_elo_active"] == pytest.approx(round((elo["E"] + elo["F"]) / 2, 1))
    assert [x["fighter_id"] for x in br["top_fighters"]] == sorted("ABC", key=lambda f: -elo[f])
    assert br["top_fighters"][0]["elo"] == pytest.approx(round(elo[br["top_fighters"][0]["fighter_id"]], 1))
    order = [r["country"] for r in c["countries"]]
    assert order == sorted(order, key=lambda k: -rows[k]["score"])
    assert [r["rank"] for r in c["countries"]] == [1, 2]
    assert "score" in c["definitions"] and "win_rate_shrunk" in c["definitions"]


def test_countries_thresholds_and_windows(stats_db):
    c = insights.countries(min_fighters=1)
    ie = {r["country"]: r for r in c["countries"]}["Ireland"]
    assert (ie["fighters"], ie["wins"], ie["losses"]) == (1, 2, 1)
    assert ie["finish_rate"] == 1.0
    assert ie["active_fighters"] == 0 and ie["score"] == 1500.0          # no active fighter -> baseline
    assert ie["ranked_now"] == 1                                         # unresolved entry, entry nationality
    scores = [r["score"] for r in c["countries"]]
    assert scores == sorted(scores, reverse=True)

    # min_fights: only fighters with >= 3 bouts count (all 8 have exactly 3)
    assert {r["country"] for r in insights.countries(min_fights=4)["countries"]} == set()

    # historical window: reference date = 2016-06-01; Elo as of then; B not in window
    h = insights.countries(until_year=2016, min_fighters=1)
    assert h["reference_date"] == "2016-06-01"
    br = {r["country"]: r for r in h["countries"]}["Brazil"]
    elo = _elo_after("2016-06-01")
    assert br["fighters"] == 2
    assert br["score"] == pytest.approx(round((elo["A"] + elo["C"] + 3 * 1500) / 5, 1))

    lw = insights.countries(division="Lightweight", min_fighters=1)
    rows = {r["country"]: r for r in lw["countries"]}
    assert rows["Brazil"]["fighters"] == 2 and rows["Brazil"]["ranked_now"] == 2


def test_countries_without_nationalities(empty_db):
    _insert_dataset()
    with db.session() as conn:
        conn.execute("UPDATE fighters SET nationality = NULL")
    c = insights.countries()
    assert c["countries"] == []
    assert c["note"]
    assert c["unknown_nationality"]["fighters"] == 8
    assert any("nationalit" in w for w in c["warnings"])


# --------------------------------------------------------------------------- trends
def test_trends_per_year(stats_db):
    t = insights.trends()
    _assert_json_safe(t)
    years = {y["year"]: y for y in t["years"]}
    assert sorted(years) == [2015, 2016, 2020, 2022, 2025]
    assert years[2015]["bouts"] == 2 and years[2015]["events"] == 1
    assert years[2015]["finish_rate"] == pytest.approx(0.5)
    assert years[2015]["share_events_outside_usa"] == 0.0
    assert years[2016]["finish_rate"] == 1.0 and years[2016]["draws"] == 1
    assert years[2016]["share_events_outside_usa"] == 1.0
    assert years[2020]["bouts"] == 3 and years[2020]["decisive_bouts"] == 2
    assert years[2025]["finish_rate"] == 0.0 and years[2025]["decision_rate"] == pytest.approx(0.5)
    assert years[2025]["ko_rate"] == years[2025]["ko_tko_rate"] == 0.0
    assert years[2022]["countries_represented"] == 2        # G Ireland, D + F USA, H unknown
    lw = {y["year"]: y for y in insights.trends(division="Lightweight")["years"]}
    assert lw[2015]["ko_tko_rate"] == 1.0 and lw[2015]["bouts"] == 1
    assert sorted(lw) == [2015, 2016, 2020, 2022, 2025]


# --------------------------------------------------------------------------- leaders
def test_leaders_counts_and_ties(stats_db):
    w = insights.leaders("wins")
    _assert_json_safe(w)
    top = [(r["rank"], r["fighter_id"], r["value"]) for r in w["leaders"]]
    assert top[:3] == [(1, "A", 2), (1, "E", 2), (1, "G", 2)]
    assert [r["rank"] for r in w["leaders"][3:]] == [4, 4, 4]
    assert {r["fighter_id"] for r in w["leaders"][3:]} == {"B", "F", "H"}
    assert w["leaders"][0]["record"] == "2-1-0" and w["leaders"][0]["nationality"] == "Brazil"
    assert w["category"] == "wins" and "win_streak" in w["categories"]

    assert [r["fighter_id"] for r in insights.leaders("title_fight_wins")["leaders"]] == ["A", "E"]
    me = {r["fighter_id"]: r["value"] for r in insights.leaders("main_events")["leaders"]}
    assert me == {"A": 3, "D": 2, "G": 2, "B": 1, "C": 1, "E": 1}
    sig = insights.leaders("sig_strikes_landed")["leaders"]
    assert [(r["rank"], r["fighter_id"], r["value"]) for r in sig[:3]] == [(1, "B", 88), (2, "A", 80), (2, "G", 80)]
    kd = {r["fighter_id"]: r["value"] for r in insights.leaders("knockdowns")["leaders"]}
    assert kd == {"G": 2, "A": 1, "E": 1}
    assert len(insights.leaders("fights", limit=2)["leaders"]) == 2


def test_leaders_streak_elo_finish(stats_db):
    s = insights.leaders("win_streak")["leaders"]
    assert s[0]["fighter_id"] == "E" and s[0]["value"] == 2
    assert s[0]["info"] == {"start": "2015-03-01", "end": "2020-01-15", "ongoing": False}
    h = {r["fighter_id"]: r for r in s}["H"]     # draw, win, NC -> streak 1, still ongoing (NC skipped)
    assert h["value"] == 1 and h["info"]["ongoing"] is True

    elo_rows = _elo_rows()
    peak = elo_rows.groupby("fighter_id")["post_elo"].max()
    p = insights.leaders("elo_peak")["leaders"]
    assert p[0]["fighter_id"] == peak.idxmax()
    assert p[0]["value"] == pytest.approx(round(peak.max(), 1))

    cur = insights.leaders("elo_current", limit=50)["leaders"]
    assert {r["fighter_id"] for r in cur} == {"A", "B", "C", "E", "F", "H"}   # D, G inactive

    f = insights.leaders("finish_rate")
    assert f["leaders"] == [] and f["note"] and f["filters"]["min_fights"] == 8

    sw = insights.leaders("wins", since_year=2020, division="Heavyweight")["leaders"]
    assert {r["fighter_id"]: r["value"] for r in sw} == {"E": 1, "H": 1, "F": 1}


def test_leaders_invalid_category(stats_db):
    with pytest.raises(DataValidationError) as ei:
        insights.leaders("most_hugs")
    assert ei.value.component == "insights" and "wins" in ei.value.hint


# --------------------------------------------------------------------------- methods / upsets
def test_methods_by_round(stats_db):
    m = insights.methods_by_round()
    _assert_json_safe(m)
    assert m["rounds"] == [1, 2, 3]
    assert m["methods"] == ["KO/TKO", "SUB", "DEC_U", "DEC_S", "DQ", "CNC", "OVERTURNED"]
    assert m["matrix"] == [[2, 1, 0], [1, 1, 0], [0, 0, 2], [0, 0, 2], [0, 1, 0], [1, 0, 0], [1, 0, 0]]
    assert m["totals_by_round"] == [5, 3, 4]
    fbr = {r["round"]: r for r in m["finishes_by_round"]}
    assert (fbr[1]["ko_tko"], fbr[1]["submissions"], fbr[1]["finishes"]) == (2, 1, 3)
    assert fbr[1]["share_of_finishes"] == pytest.approx(0.6)
    assert fbr[1]["bouts_reaching_round"] == 10 and fbr[1]["finish_hazard"] == pytest.approx(0.3)
    assert fbr[2]["finish_hazard"] == pytest.approx(round(2 / 7, 4))
    assert fbr[3]["finishes"] == 0 and fbr[3]["bouts_reaching_round"] == 4
    minutes = {r["minute"]: r["finishes"] for r in m["finish_minute"]}
    assert minutes == {"1": 2, "2": 2, "3": 0, "4": 1, "5": 0}   # 30,60 s | 100,120 s | 200 s
    hw = insights.methods_by_round(division="Heavyweight")
    assert hw["methods"] == ["KO/TKO", "SUB", "DEC_U", "DEC_S", "DQ", "OVERTURNED"]


def test_upsets(stats_db):
    u = insights.upsets(limit=3)
    _assert_json_safe(u)
    rows = _elo_rows()
    winners = rows.merge(pd.DataFrame([(b[0], b[6]) for b in BOUTS if b[7] == "win"],
                                      columns=["bout_id", "fighter_id"]), on=["bout_id", "fighter_id"])
    winners = winners.sort_values("expected", kind="mergesort")
    assert len(u["upsets"]) == 3
    first = u["upsets"][0]
    assert first["winner_win_prob"] == pytest.approx(round(winners["expected"].iloc[0], 4))
    assert first["winner_id"] == winners["fighter_id"].iloc[0]
    probs = [r["winner_win_prob"] for r in u["upsets"]]
    assert probs == sorted(probs)
    assert first["winner_elo"] < first["loser_elo"]
    assert u["summary"]["eligible_bouts"] == 9
    assert insights.upsets(min_fights=3)["upsets"] == []        # nobody had 3 prior bouts when winning/losing


# --------------------------------------------------------------------------- rankings selection
def test_rankings_meta_after_switch(stats_db):
    _insert_snapshot("ufc.com", "2026-07-01T00:00:00Z", "media,meta", [
        ("media:Lightweight", 0, 1, 0, "Alpha Silva", "A", None),
        ("Lightweight", 0, 1, 0, "Bravo Santos", "B", None),
    ])
    d = insights.divisions()
    lw = {r["division"]: r for r in d["divisions"]}["Lightweight"]
    assert lw["current_champion"]["fighter_id"] == "B"
    assert d["rankings"]["system"] == "meta" and d["rankings"]["published_at"].startswith("2026-07-01")


# --------------------------------------------------------------------------- caching / validation / empty
def test_cache_reused_and_invalidated(stats_db):
    insights.overview()
    first = insights._cache
    insights.divisions()
    assert insights._cache is first                     # same DB state -> same cached tables
    with db.session() as conn:
        conn.execute("UPDATE fighters SET nationality='Ireland' WHERE fighter_id='H'")
    c = insights.countries(min_fighters=1)
    assert insights._cache is not first
    assert {r["country"]: r for r in c["countries"]}["Ireland"]["fighters"] == 2


def test_filter_validation(stats_db):
    with pytest.raises(DataValidationError):
        insights.divisions(since_year=2020, until_year=2010)
    with pytest.raises(DataValidationError):
        insights.trends(division="Cruiserweight")
    with pytest.raises(DataValidationError):
        insights.countries(since_year="abc")
    with pytest.raises(DataValidationError):
        insights.leaders("wins", limit=0)
    assert insights.divisions(since_year=2030)["divisions"]  # champions still listed, zero bouts
    assert insights.trends(since_year=2030)["years"] == []


def test_empty_database(empty_db):
    outs = {
        "overview": insights.overview(),
        "countries": insights.countries(),
        "divisions": insights.divisions(),
        "trends": insights.trends(),
        "leaders": insights.leaders("wins"),
        "methods": insights.methods_by_round(),
        "upsets": insights.upsets(),
    }
    for name, o in outs.items():
        _assert_json_safe(o)
        assert o["note"], name
        assert "definitions" in o and o["data_as_of"] is None
    assert outs["overview"]["method_split"] == [] and outs["overview"]["totals"] == {}
    assert outs["countries"]["countries"] == []
    assert outs["divisions"]["divisions"] == []
    assert outs["trends"]["years"] == []
    assert outs["leaders"]["leaders"] == []
    assert outs["methods"]["matrix"] == []
    assert outs["upsets"]["upsets"] == []
    for cat in insights.LEADER_CATEGORIES:
        assert insights.leaders(cat)["leaders"] == []


# --------------------------------------------------------------------------- review regressions
def _add_event(event_id: str, date: str, bouts: list[dict]) -> None:
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": event_id, "name": f"UFC {event_id}", "date": date,
                                         "country": "United States", "status": "completed"}], ["event_id"])
        rows = []
        for i, b in enumerate(bouts):
            row = {"bout_id": b["bout_id"], "event_id": event_id, "bout_order": i, "is_main_event": int(i == 0),
                   "fighter1_id": b["f1"], "fighter2_id": b["f2"], "fighter1_name": NAMES[b["f1"]],
                   "fighter2_name": NAMES[b["f2"]], "winner_id": b.get("winner"), "result": b.get("result"),
                   "method": b.get("method"), "round": b.get("round"), "time_sec": b.get("time_sec"),
                   "total_time_sec": b.get("time_sec"), "weight_class": b.get("division", "Lightweight"),
                   "is_title_bout": 0, "is_interim_title": 0, "is_womens": 0}
            rows.append(row)
        db.upsert_many(conn, "bouts", rows, ["bout_id"])


def test_unparseable_rankings_snapshot_does_not_break_views(stats_db):
    # a snapshot with a junk publication date used to crash every view (pd.Timestamp('garbage'))
    _insert_snapshot("octagon", "garbage", "media", [("Lightweight", 0, 1, 0, "Golf Murphy", "G", None)])
    d = insights.divisions()
    lw = {r["division"]: r for r in d["divisions"]}["Lightweight"]
    assert lw["current_champion"]["fighter_id"] == "A"          # the valid ufc.com snapshot is still used
    assert insights.overview()["totals"]["bouts"] == 12
    with db.session() as conn:
        conn.execute("UPDATE rankings_snapshots SET published_at = 'n/a'")
    d = insights.divisions()
    assert d["rankings"] is None
    assert all(r["current_champion"] is None for r in d["divisions"])


def test_invalid_event_dates_are_ignored(stats_db):
    _add_event("EX", "TBD", [{"bout_id": "bx", "f1": "A", "f2": "B", "winner": "A", "result": "win",
                              "method": "KO/TKO", "round": 1, "time_sec": 10}])
    o = insights.overview()
    assert o["totals"]["bouts"] == 12 and o["data_as_of"] == "2025-02-01"
    c = insights.countries()
    assert c["reference_date"] == "2025-02-01"
    assert insights.leaders("elo_current")["leaders"]


def test_cache_invalidated_by_in_place_stat_backfill(stats_db):
    before = {r["division"]: r for r in insights.divisions()["divisions"]}["Lightweight"]
    assert before["bouts_with_knockdown_stats"] == 4
    with db.session() as conn:   # same row count, no retrieved_at change: only the kd values change
        conn.execute("UPDATE bout_stats SET kd = 1 WHERE bout_id = 'b10'")
    after = {r["division"]: r for r in insights.divisions()["divisions"]}["Lightweight"]
    assert after["bouts_with_knockdown_stats"] == 5
    assert after["knockdowns_per_fight"] == pytest.approx(1.0)        # (3 + 2) kd / 5 bouts


def test_finish_minute_end_of_round_stoppage(stats_db):
    _add_event("E6", "2025-06-01", [
        {"bout_id": "b13", "f1": "C", "f2": "E", "winner": "C", "result": "win", "method": "KO/TKO",
         "round": 1, "time_sec": 300, "division": "Heavyweight"},
        {"bout_id": "b14", "f1": "F", "f2": "H", "winner": "F", "result": "win", "method": "SUB",
         "round": 1, "time_sec": 301, "division": "Heavyweight"},
    ])
    minutes = {r["minute"]: r["finishes"] for r in insights.methods_by_round()["finish_minute"]}
    assert minutes == {"1": 2, "2": 2, "3": 0, "4": 1, "5": 1, "6+": 1}


def test_win_streak_division_filter_broken_by_loss_elsewhere(stats_db):
    # A: LW win (2025-02), WW loss, LW win -> the LW-only streak is 1, not 2
    _add_event("E6", "2025-06-01", [{"bout_id": "b13", "f1": "A", "f2": "G", "winner": "G", "result": "win",
                                     "method": "DEC_U", "round": 3, "time_sec": 300, "division": "Welterweight"}])
    _add_event("E7", "2025-09-01", [{"bout_id": "b14", "f1": "A", "f2": "D", "winner": "A", "result": "win",
                                     "method": "DEC_U", "round": 3, "time_sec": 300}])
    lw = {r["fighter_id"]: r for r in insights.leaders("win_streak", division="Lightweight")["leaders"]}
    assert lw["A"]["value"] == 1 and lw["A"]["info"]["ongoing"] is True
    # wins in other divisions do not break a division streak, but are not counted either
    _add_event("E8", "2025-10-01", [{"bout_id": "b15", "f1": "A", "f2": "E", "winner": "A", "result": "win",
                                     "method": "KO/TKO", "round": 1, "time_sec": 50, "division": "Heavyweight"}])
    _add_event("E9", "2025-11-01", [{"bout_id": "b16", "f1": "A", "f2": "B", "winner": "A", "result": "win",
                                     "method": "SUB", "round": 1, "time_sec": 50}])
    lw = {r["fighter_id"]: r for r in insights.leaders("win_streak", division="Lightweight")["leaders"]}
    assert lw["A"]["value"] == 2 and lw["A"]["info"]["start"] == "2025-09-01"
    overall = {r["fighter_id"]: r for r in insights.leaders("win_streak")["leaders"]}
    assert overall["A"]["value"] == 3


def test_unknown_result_does_not_move_elo(stats_db):
    _add_event("E6", "2025-06-01", [{"bout_id": "b13", "f1": "A", "f2": "H", "winner": None, "result": None,
                                     "method": None}])
    apps = insights._get_data().apps
    rows = apps[apps["bout_id"] == "b13"]
    assert len(rows) == 2
    assert (rows["pre_elo"] == rows["post_elo"]).all()


def test_rankings_division_missing_from_preferred_system_falls_back(stats_db):
    # post-switch snapshot: Meta has Lightweight only; Heavyweight exists only in the media list
    _insert_snapshot("ufc.com", "2026-07-01T00:00:00Z", "media,meta", [
        ("Lightweight", 0, 1, 0, "Bravo Santos", "B", None),
        ("media:Lightweight", 0, 1, 0, "Alpha Silva", "A", None),
        ("media:Heavyweight", 0, 1, 0, "Foxtrot Brown", "F", None),
    ])
    rows = {r["division"]: r for r in insights.divisions()["divisions"]}
    assert rows["Lightweight"]["current_champion"]["fighter_id"] == "B"
    assert rows["Heavyweight"]["current_champion"]["fighter_id"] == "F"
