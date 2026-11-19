"""Offline tests for ufcpredictor.sources.espn_odds (payloads shaped like ESPN's core API, checked 2026-11-16)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from ufcpredictor import db
from ufcpredictor.errors import SourceUnavailableError
from ufcpredictor.http import FetchResult
from ufcpredictor.sources import espn
from ufcpredictor.sources import espn_odds as O

CORE = "http://sports.core.api.espn.com/v2/sports/mma"


class FakeHttp:
    """Routes exact URLs to payloads; anything else is a 404 (like ESPN for unknown ids)."""

    def __init__(self, routes: dict):
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, **kw):
        self.calls.append((url, kw))
        if url in self.routes:
            p = self.routes[url]
            if isinstance(p, Exception):
                raise p
            return FetchResult(url=url, status=200, content=json.dumps(p).encode(), headers={},
                               fetched_at="2026-11-16T03:00:00Z")
        raise SourceUnavailableError(f"HTTP 404 from {url}", component="test", details={"url": url, "status": 404})


def side(athlete, ml=None, dec=None, favorite=None):
    s = {"favorite": favorite, "athlete": {"$ref": f"{CORE}/athletes/{athlete}?lang=en&region=us"}}
    if ml is not None:
        s["moneyLine"] = ml
    if dec is not None:
        s["current"] = {"moneyLine": {"decimal": dec, "american": f"{ml:+d}" if ml else None}}
    s["open"] = {"moneyLine": {"decimal": 9.9}}         # opening prices are never used
    return s


def item(home, away, prio=0, name="Book", pid="1"):
    return {"provider": {"id": pid, "name": name, "priority": prio}, "details": "X -150",
            "homeAthleteOdds": home, "awayAthleteOdds": away,
            "links": [{"href": "https://sportsbook.example/promo"}]}


def odds_payload(*items):
    return {"count": len(items), "items": list(items)}


def comp(cid, date, a, b, seg, match, odds=True):
    c = {"id": cid, "date": date, "matchNumber": match,
         "cardSegment": {"id": "1", "name": seg, "description": seg.title()} if seg else None,
         "competitors": [{"id": a, "order": 1, "athlete": {"$ref": f"{CORE}/athletes/{a}"}},
                         {"id": b, "order": 2, "athlete": {"$ref": f"{CORE}/athletes/{b}"}}]}
    if odds:
        c["odds"] = {"$ref": f"{CORE}/leagues/ufc/events/x/competitions/{cid}/odds"}
    return c


def ev_url(eid):
    return O.CORE_EVENT_URL.format(event_id=eid)


def odds_url(eid, cid):
    return O.ODDS_URL.format(event_id=eid, competition_id=cid)


# ------------------------------------------------------------------------------------------- parsing
def test_american_to_decimal():
    assert O.american_to_decimal(-200) == pytest.approx(1.5)
    assert O.american_to_decimal(150) == pytest.approx(2.5)
    assert O.american_to_decimal("+100") == pytest.approx(2.0)
    assert O.american_to_decimal(50) is None and O.american_to_decimal(None) is None
    assert O.american_to_decimal(True) is None and O.american_to_decimal("EVEN") is None


def test_parse_odds_priority_one_and_no_vig():
    p = odds_payload(
        item(side("1", -300, 1.33), side("2", 250, 3.5), prio=0, name="Other"),
        item(side("1", -148, 1.67, True), side("2", 124, 2.24, False), prio=1, name="Featured"),
    )
    r = O.parse_odds(p)
    imp_a, imp_b = 1 / 1.67, 1 / 2.24
    assert r["favourite_espn_id"] == "1"
    assert r["p_favourite"] == pytest.approx(imp_a / (imp_a + imp_b), abs=1e-4)
    assert r["athletes"] == ("1", "2") and sum(r["p"]) == pytest.approx(1.0, abs=1e-3)
    # nothing about the provider, its links or the raw moneyline is returned
    assert set(r) == {"athletes", "p", "favourite_espn_id", "p_favourite"}


def test_parse_odds_skips_live_lines_prefers_consensus_and_uses_american_when_no_decimal():
    p = odds_payload(
        item(side("7", -2500), side("8", 650), name="ESPN Bet - Live Odds"),       # in-play: never used
        item(side("7", 140), side("8", -165), name="Bet365"),
        item(side("7", 150), side("8", -180), name="Consensus"),
    )
    r = O.parse_odds(p)
    assert r["favourite_espn_id"] == "8"
    d7, d8 = 2.5, 1 + 100 / 180
    assert r["p_favourite"] == pytest.approx((1 / d8) / (1 / d7 + 1 / d8), abs=1e-4)
    assert O.parse_odds(odds_payload(item(side("7", -2500), side("8", 650), name="Live Odds"))) is None


def test_parse_odds_rejects_garbage_and_handles_pickem():
    assert O.parse_odds({"count": 0, "items": []}) is None
    assert O.parse_odds(None) is None
    assert O.parse_odds(odds_payload(item(side("1", -1000), side("2", -1000)))) is None   # 182% book: garbage
    assert O.parse_odds(odds_payload(item(side("1", -110), side("1", -110)))) is None      # same athlete twice
    r = O.parse_odds(odds_payload(item(side("1", -110, favorite=True), side("2", -110, favorite=False))))
    assert r["favourite_espn_id"] == "1" and r["p_favourite"] == 0.5
    r = O.parse_odds(odds_payload(item(side("1", -110), side("2", -110))))
    assert r["favourite_espn_id"] is None and r["p_favourite"] == 0.5


def test_parse_core_event_segments_and_main_event():
    payload = {"competitions": [
        comp("c1", "2026-12-12T22:00Z", "11", "12", "prelims2", 3, odds=False),
        comp("c2", "2026-12-13T00:00Z", "13", "14", "prelims1", 2),
        {"id": "c3", "date": "2026-12-13T02:00Z", "competitors": [{"id": "16", "order": 2}, {"id": "15", "order": 1}]},
    ]}
    cs = O.parse_core_event(payload)
    assert [c["competition_id"] for c in cs] == ["c1", "c2", "c3"]
    assert cs[0]["card_segment"] == "prelims2" and cs[0]["has_odds"] is False and cs[1]["has_odds"] is True
    assert cs[2]["athletes"] == ("15", "16")                  # ESPN 'order' respected
    assert cs[2]["match_number"] == 1                          # no matchNumber: the last competition is the main event
    assert cs[2]["card_segment"] is None and cs[2]["start_utc"] == "2026-12-13T02:00Z"
    assert O.parse_core_event(None) == []


# ------------------------------------------------------------------------------------------- storage
def _seed_upcoming():
    with db.session() as conn:
        for fid, eid in (("fA", "101"), ("fB", "102"), ("fC", "103"), ("fD", "104"), ("fE", "105")):
            conn.execute("INSERT INTO fighters(fighter_id, name, name_norm, espn_id) VALUES (?,?,?,?)",
                         (fid, fid, fid.lower(), eid))
        conn.execute("INSERT INTO fighters(fighter_id, name, name_norm) VALUES ('fF','Debut Guy','debut guy')")
        conn.execute("INSERT INTO events(event_id, name, date, status, espn_id) "
                     "VALUES ('espn:900', 'UFC 999', '2026-12-12', 'scheduled', '900')")
        for order, main, n1, n2, i1, i2 in ((0, 1, "A", "B", "fA", "fB"), (1, 0, "C", "D", "fC", "fD"),
                                            (2, 0, "E", "Debut Guy", "fE", "fF")):
            conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, "
                         "fighter2_name, fighter1_id, fighter2_id) VALUES ('espn:900','espn',?,?,?,?,?,?)",
                         (order, main, n1, n2, i1, i2))


def _upcoming_routes(main_line=(-200, 170)):
    event = {"competitions": [
        comp("c3", "2026-12-12T22:00Z", "105", "199", "prelims1", 3),       # 199 = debutant without espn_id
        comp("c2", "2026-12-13T01:00Z", "103", "104", "main", 2, odds=False),
        comp("c1", "2026-12-13T01:00Z", "101", "102", "main", 1),
    ]}
    return {
        ev_url("900"): event,
        odds_url("900", "c1"): odds_payload(item(side("101", main_line[0]), side("102", main_line[1]), prio=1)),
        odds_url("900", "c3"): odds_payload(item(side("105", 130), side("199", -150), prio=1)),
    }


NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


def test_upcoming_lines_and_start_times(tmp_db):
    _seed_upcoming()
    http = FakeHttp(_upcoming_routes())
    res = O.update_upcoming(http=http, now=NOW)
    assert res["events"] == 1 and res["bouts"] == 3 and res["with_line"] == 2 and res["failed"] == 0
    fav, p = O.upcoming_favourite("espn:900", "fB", "fA")         # order of the pair does not matter
    assert fav == "fA" and p == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 2.7), abs=1e-4)
    # the debutant has no fighters.espn_id: linked as the opponent of the mapped fighter on our card
    assert O.upcoming_favourite("espn:900", "fE", "fF")[0] == "fF"
    assert O.upcoming_favourite("espn:900", "fC", "fD") is None     # no line yet
    assert O.event_start_times("espn:900") == {"first_bout_utc": "2026-12-12T22:00Z",
                                               "main_card_utc": "2026-12-13T01:00Z",
                                               "main_event_utc": "2026-12-13T01:00Z"}
    assert O.bout_start_utc("espn:900", "fD", "fC") == "2026-12-13T01:00Z"
    assert O.event_start_times("nope") == {"first_bout_utc": None, "main_card_utc": None, "main_event_utc": None}
    # odds are only requested for competitions ESPN marks as having lines
    assert odds_url("900", "c2") not in [u for u, _ in http.calls]
    rows = db.query("SELECT * FROM bout_favourites")
    assert {r["capture"] for r in rows} == {"pre_fight"} and {r["is_final"] for r in rows} == {0}
    # no sportsbook / moneyline data anywhere in the stored rows
    dump = json.dumps(rows)
    assert "Book" not in dump and "sportsbook" not in dump and "-200" not in dump and "170" not in dump


def test_refresh_updates_until_start_then_freezes(tmp_db):
    _seed_upcoming()
    O.update_upcoming(http=FakeHttp(_upcoming_routes((-200, 170))), now=NOW)
    O.update_upcoming(http=FakeHttp(_upcoming_routes((150, -180))), now=NOW)       # line moved: latest kept
    assert O.upcoming_favourite("espn:900", "fA", "fB")[0] == "fB"
    # the prelims have started (22:00Z), the main card not yet: the prelim line is frozen, the main event still moves
    during = datetime(2026, 12, 12, 23, tzinfo=timezone.utc)
    http = FakeHttp(_upcoming_routes((-300, 250)))
    res = O.update_upcoming(http=http, now=during)
    assert res["frozen"] == 1
    assert odds_url("900", "c3") not in [u for u, _ in http.calls]   # started bouts' (in-play) lines never read
    assert O.upcoming_favourite("espn:900", "fA", "fB")[0] == "fA"
    after = datetime(2026, 12, 13, 3, tzinfo=timezone.utc)
    O.update_upcoming(http=FakeHttp(_upcoming_routes((900, -1500))), now=after)
    assert O.upcoming_favourite("espn:900", "fA", "fB")[0] == "fA"   # frozen at the last pre-fight capture
    assert {r["is_final"] for r in db.query("SELECT is_final FROM bout_favourites")} == {1}


def test_dropped_bout_is_pruned_before_the_event(tmp_db):
    _seed_upcoming()
    O.update_upcoming(http=FakeHttp(_upcoming_routes()), now=NOW)
    routes = _upcoming_routes()
    routes[ev_url("900")]["competitions"] = routes[ev_url("900")]["competitions"][1:]     # c3 cancelled
    O.update_upcoming(http=FakeHttp(routes), now=NOW)
    assert O.upcoming_favourite("espn:900", "fE", "fF") is None
    assert db.query("SELECT COUNT(*) AS n FROM bout_start_times")[0]["n"] == 2


def test_results_link_bout_id_and_favourites_by_bout(tmp_db):
    _seed_upcoming()
    O.update_upcoming(http=FakeHttp(_upcoming_routes()), now=NOW)
    assert O.favourites_by_bout() == {}
    with db.session() as conn:     # results arrive: the UFCStats event supersedes the placeholder
        conn.execute("INSERT INTO events(event_id, name, date, status, espn_id) "
                     "VALUES ('u900', 'UFC 999', '2026-12-12', 'completed', '900')")
        conn.execute("UPDATE events SET status='cancelled' WHERE event_id='espn:900'")
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, "
                     "fighter2_name, winner_id) VALUES ('b1','u900',0,'fB','fA','B','A','fB')")
    assert O.relink()["relinked"] >= 1
    fav = O.favourites_by_bout()
    assert set(fav) == {"b1"} and fav["b1"][0] == "fA" and fav["b1"][1] > 0.5
    assert O.event_start_times("u900")["main_event_utc"] == "2026-12-13T01:00Z"


def _seed_completed():
    with db.session() as conn:
        for fid, eid in (("g1", "201"), ("g2", "202"), ("g3", "203"), ("g4", "204")):
            conn.execute("INSERT INTO fighters(fighter_id, name, name_norm, espn_id) VALUES (?,?,?,?)",
                         (fid, fid, fid, eid))
        conn.execute("INSERT INTO fighters(fighter_id, name, name_norm) VALUES ('g5','Jan Nowak','jan nowak')")
        conn.execute("INSERT INTO fighters(fighter_id, name, name_norm) VALUES ('g6','Old Timer','old timer')")
        for eid, espn_id, d in (("e1", "800", "2024-03-30"), ("e0", "700", "2016-04-23"), ("eold", "600", "2012-01-01")):
            conn.execute("INSERT INTO events(event_id, name, date, status, espn_id) VALUES (?,?,?,'completed',?)",
                         (eid, eid, d, espn_id))
        for bid, eid, o, f1, f2, n1, n2, w in (("b1", "e1", 0, "g1", "g2", "g1", "g2", "g2"),
                                              ("b2", "e1", 1, "g3", "g5", "g3", "Jan Nowak", "g3"),
                                              ("b0", "e0", 0, "g4", "g6", "g4", "Old Timer", "g4")):
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, "
                         "fighter2_name, winner_id) VALUES (?,?,?,?,?,?,?,?)", (bid, eid, o, f1, f2, n1, n2, w))


def _completed_routes():
    return {
        ev_url("800"): {"competitions": [comp("k2", "2024-03-30T23:00Z", "298", "299", "prelims1", 2),
                                         comp("k1", "2024-03-31T02:00Z", "202", "201", "main", 1)]},
        odds_url("800", "k1"): odds_payload(item(side("202", 170), side("201", -200)),
                                            item(side("202", -900), side("201", 600), name="Live Odds")),
        # neither athlete of k2 has a fighters.espn_id: their ESPN names are matched against our card of the event
        odds_url("800", "k2"): odds_payload(item(side("298", -120), side("299", 100))),
        espn.ATHLETE_URL.format(athlete_id="298"): {"id": "298", "displayName": "G3"},
        espn.ATHLETE_URL.format(athlete_id="299"): {"id": "299", "displayName": "Jan Nowák"},
        ev_url("700"): {"competitions": [comp("j1", "2016-04-24T02:00Z", "204", "206", "main", 1, odds=False)]},
    }


def test_backfill_archive_lines_resumable_and_budgeted(tmp_db):
    _seed_completed()
    now = datetime(2026, 11, 16, tzinfo=timezone.utc)
    assert O.backfill(max_minutes=0, http=FakeHttp(_completed_routes()), now=now)["stopped_early"] is True
    http = FakeHttp(_completed_routes())
    res = O.backfill(max_minutes=5, http=http, now=now)
    assert res["todo"] == 2 and res["events"] == 2 and res["with_line"] == 2 and res["remaining"] == 0
    assert all(kw.get("cache_ttl", 0) is None for u, kw in http.calls if "/odds" in u)   # bulk: not cached
    fav = O.favourites_by_bout()
    assert fav["b1"][0] == "g1" and fav["b1"][1] == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 2.7), abs=1e-4)
    assert fav["b2"][0] == "g3"                 # linked by name (298 -> g3, 299 -> g5)
    assert "b0" not in fav                      # ESPN has no lines for that event: start time only
    assert O.event_start_times("e0")["main_event_utc"] == "2016-04-24T02:00Z"
    rows = db.query("SELECT capture, is_final FROM bout_favourites")
    assert rows and all(r["capture"] == "archive" and r["is_final"] == 1 for r in rows)
    # resumable: a second run has nothing left to do (the 2012 event is before the backfill period)
    again = FakeHttp(_completed_routes())
    assert O.backfill(max_minutes=5, http=again, now=now)["todo"] == 0 and again.calls == []
    cov = O.coverage()
    by_year = {r["year"]: r for r in cov["by_year"]}
    assert by_year["2024"]["with_favourite"] == 2 and by_year["2024"]["favourite_won"] == 1
    assert by_year["2016"]["with_favourite"] == 0 and cov["first_event_with_line"] == "2024-03-30"


def test_backfill_never_replaces_a_pre_fight_capture(tmp_db):
    _seed_completed()
    with db.session() as conn:
        conn.execute("INSERT INTO bout_start_times(espn_competition_id, espn_event_id, event_id, start_utc) "
                     "VALUES ('k1','800','e1','2024-03-31T02:00Z')")
        conn.execute("INSERT INTO bout_favourites(espn_competition_id, espn_event_id, event_id, fighter1_espn_id, "
                     "fighter2_espn_id, favourite_espn_id, favourite_id, p_favourite, fetched_at, is_final, capture) "
                     "VALUES ('k1','800','e1','202','201','202','g2',0.55,'2024-03-30T10:00Z',0,'pre_fight')")
    O.backfill(max_minutes=5, http=FakeHttp(_completed_routes()), now=datetime(2026, 11, 16, tzinfo=timezone.utc))
    r = db.query("SELECT * FROM bout_favourites WHERE espn_competition_id='k1'")[0]
    assert (r["favourite_id"], r["p_favourite"], r["capture"], r["is_final"]) == ("g2", 0.55, "pre_fight", 1)
    assert r["bout_id"] == "b1"


def test_failed_event_is_isolated(tmp_db):
    _seed_upcoming()
    routes = _upcoming_routes()
    routes[ev_url("900")] = SourceUnavailableError("HTTP 500", component="test", details={"status": 500})
    res = O.update_upcoming(http=FakeHttp(routes), now=NOW)
    assert res["failed"] == 1 and res["events"] == 0


def test_pipeline_step_registered():
    from ufcpredictor.ingest import pipeline

    assert "espn_odds" in pipeline.STEP_ORDER and pipeline.STEPS["espn_odds"] is pipeline.step_espn_odds
    assert pipeline.STEP_ORDER.index("espn_odds") < pipeline.STEP_ORDER.index("finalize")


# ------------------------------------------------------------------------------------------- v2: props
def _vm(ko, sub, dec):
    return {"victoryMethod": {"koTkoDq": {"decimal": ko}, "submission": {"decimal": sub}, "points": {"decimal": dec}}}


def _props_payload(a1="1", a2="2"):
    with_total = item(side(a1, -200), side(a2, 170), name="Consensus")
    with_total.update(overUnder=2.5, overOdds=-150, underOdds=120)
    second = item(side(a1, -210), side(a2, 175), name="BookB")
    second.update(overUnder=2.5, overOdds=-160, underOdds=130)
    other_line = item(side(a1, -205), side(a2, 172), name="BookC")
    other_line.update(overUnder=1.5, overOdds=-400, underOdds=280)
    live = item(side(a1, -900), side(a2, 600), name="ESPN Bet - Live Odds")
    live.update(overUnder=0.5, overOdds=-110, underOdds=-110)
    # ESPN BET-like: opening and closing moneylines and the method of victory (home = athlete a2 here)
    h = {"athlete": side(a2)["athlete"], "moneyLine": 170, "open": {"moneyLine": {"decimal": 2.4}},
         "close": {"moneyLine": {"decimal": 2.7}, **_vm(6.0, 11.0, 5.0)}}
    w = {"athlete": side(a1)["athlete"], "moneyLine": -200, "open": {"moneyLine": {"decimal": 1.6}},
         "close": {"moneyLine": {"decimal": 1.5}, **_vm(3.0, 6.0, 3.5)}}
    espn_bet = item(h, w, name="ESPN BET")
    return odds_payload(live, with_total, second, other_line, espn_bet)


def test_parse_props_total_method_and_opening_line():
    r = O.parse_props(_props_payload(), athletes=("1", "2"))
    # the line most books quote (2.5, two books; the live feed is skipped), P(over) averaged over those books
    p1 = (1 / (1 + 100 / 150)) / (1 / (1 + 100 / 150) + 1 / 2.2)
    p2 = (1 / (1 + 100 / 160)) / (1 / (1 + 100 / 160) + 1 / 2.3)
    assert r["total_rounds"] == 2.5 and r["n_total_books"] == 2
    assert r["p_over"] == pytest.approx((p1 + p2) / 2, abs=1e-3)
    # method of victory in card order (athlete 1 first although ESPN lists it as away), six-way no-vig
    inv = [1 / 3.0, 1 / 6.0, 1 / 3.5, 1 / 6.0, 1 / 11.0, 1 / 5.0]
    assert r["method"] == pytest.approx(tuple(v / sum(inv) for v in inv), abs=1e-3)
    # opening vs closing P(athlete 1 wins) of the same book
    assert r["p1_open"] == pytest.approx((1 / 1.6) / (1 / 1.6 + 1 / 2.4), abs=1e-3)
    assert r["p1_close"] == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 2.7), abs=1e-3)
    # only probabilities: no prices, books or links
    assert set(r) == {"athletes", "total_rounds", "p_over", "n_total_books", "method", "p1_open", "p1_close"}
    # the other order mirrors the per-fighter values
    q = O.parse_props(_props_payload(), athletes=("2", "1"))
    assert q["method"][:3] == r["method"][3:] and q["p1_open"] == pytest.approx(1 - r["p1_open"], abs=1e-3)
    # nothing usable: None; a moneyline-only payload (the other tests' books) has no props
    assert O.parse_props(None) is None and O.parse_props(odds_payload(item(side("1", -150), side("2", 130)))) is None


def test_backfill_stores_props_and_props_by_bout(tmp_db):
    _seed_completed()
    routes = _completed_routes()
    routes[odds_url("800", "k1")] = _props_payload("202", "201")      # k1: 202 (g2) vs 201 (g1)
    O.backfill(max_minutes=5, http=FakeHttp(routes), now=datetime(2026, 11, 16, tzinfo=timezone.utc))
    rows = db.query("SELECT * FROM bout_props")
    assert len(rows) == 1 and rows[0]["capture"] == "archive" and rows[0]["is_final"] == 1
    pr = O.props_by_bout()
    assert set(pr) == {"b1"}
    v = pr["b1"]
    assert v["total_rounds"] == 2.5 and set(v["method"]) == {"g1", "g2"}
    assert v["method"]["g2"][0] > v["method"]["g1"][0]          # 202 (g2) is the likelier KO winner
    assert v["open"]["g2"] + v["open"]["g1"] == pytest.approx(1.0) and v["close"]["g2"] > v["open"]["g2"]
    assert O.upcoming_props("e1", "g1", "g2")["total_rounds"] == 2.5
    cov = {r["year"]: r for r in O.props_coverage()}
    assert cov["2024"]["with_total"] == 1 and cov["2024"]["with_method"] == 1 and cov["2024"]["with_open"] == 1
    # the favourites are stored exactly as before (g2 = 202 is the -200 favourite of every book)
    assert O.favourites_by_bout()["b1"][0] == "g2"
