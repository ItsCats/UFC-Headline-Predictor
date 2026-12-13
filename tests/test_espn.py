"""Offline tests for ufcpredictor.sources.espn (fixtures captured from the live API on 2026-11-09)."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from ufcpredictor import config
from ufcpredictor.errors import NetworkError, ParseError, SourceUnavailableError
from ufcpredictor.http import FOREVER, FetchResult, HttpClient
from ufcpredictor.sources import espn

FIX = Path(__file__).parent / "fixtures" / "espn"


def load(name: str):
    with open(FIX / name, encoding="utf-8") as f:
        return json.load(f)


class FakeHttp:
    """Minimal stand-in for HttpClient: routes (url, params) to payloads or exceptions."""

    def __init__(self, routes):
        self.routes = routes          # list of (predicate(url, params) -> bool, payload | Exception)
        self.calls: list[tuple[str, dict, dict]] = []

    def get(self, url, params=None, **kw):
        params = dict(params or {})
        self.calls.append((url, params, kw))
        for pred, payload in self.routes:
            if pred(url, params):
                if isinstance(payload, Exception):
                    raise payload
                body = payload if isinstance(payload, (bytes, str)) else json.dumps(payload)
                body = body.encode("utf-8") if isinstance(body, str) else body
                return FetchResult(url=url, status=200, content=body, headers={"content-type": "application/json"},
                                   fetched_at="2026-11-09T03:00:00Z", from_cache=False)
        raise SourceUnavailableError(f"HTTP 404 from {url}", component="test", details={"url": url, "status": 404})


def is_scoreboard(dates=None):
    def pred(url, params):
        return url == espn.SCOREBOARD_URL and (dates is None or params.get("dates") == dates)
    return pred


def is_fightcenter(event_id):
    return lambda url, params: url == espn.FIGHTCENTER_URL.format(event_id=event_id)


# ----------------------------------------------------------------------------------- parsing
def test_last_competition_is_main_event_ufc200_scoreboard_only():
    ev = load("scoreboard_2016-07-09_ufc200.json")["events"][0]
    card = espn.parse_event(ev)
    assert card["name"] == "UFC 200: Tate vs. Nunes"
    assert card["date"] == "2016-07-09"            # 02:00Z on the 10th = 9 July in Las Vegas
    assert card["country"] == "United States" and card["city"] == "Las Vegas"
    main = card["bouts"][0]
    assert main["bout_order"] == 0 and main["is_main_event"] is True
    assert {main["fighter1_name"], main["fighter2_name"]} == {"Miesha Tate", "Amanda Nunes"}
    assert main["winner_name"] == "Amanda Nunes"
    assert main["scheduled_rounds"] == 5
    assert main["weight_class"] == "Women's Bantamweight"
    assert main["fighter2_ref"] == {"espn_id": "2516131", "nationality": "Brazil", "record": "23-5-0"}
    assert sum(b["is_main_event"] for b in card["bouts"]) == 1
    assert [b["bout_order"] for b in card["bouts"]] == list(range(12))
    # without fightcenter the method / title are unknown, never guessed
    assert main["method"] is None and main["is_title_bout"] is None
    assert card["enriched"] is False


def test_fightcenter_enrichment_ufc200():
    ev = load("scoreboard_2016-07-09_ufc200.json")["events"][0]
    fc = espn.parse_fightcenter(load("fightcenter_400818923_ufc200.json"), "400818923")
    card = espn.parse_event(ev, fc)
    assert card["enriched"] and card["warnings"] == []
    b = card["bouts"]
    # fightcenter matchNumber order == reversed scoreboard order
    assert [x["espn_competition_id"] for x in b] == [str(c["id"]) for c in reversed(ev["competitions"])]
    assert b[0]["method"] == "SUB" and b[0]["method_detail"] == "Rear Naked Choke"
    assert b[0]["round"] == 1 and b[0]["time_sec"] == 196
    assert b[0]["is_title_bout"] is True and b[0]["is_interim_title"] is False
    lesnar = next(x for x in b if "Brock Lesnar" in (x["fighter1_name"], x["fighter2_name"]))
    assert lesnar["winner_name"] is None and lesnar["result"] == "nc" and lesnar["method"] is None
    aldo = next(x for x in b if "José Aldo" in (x["fighter1_name"], x["fighter2_name"]))
    assert aldo["is_title_bout"] and aldo["is_interim_title"] and aldo["method"] == "DEC_U"
    assert aldo["title_raw"] == "UFC Interim Featherweight Title"
    velasquez = next(x for x in b if "Cain Velasquez" in (x["fighter1_name"], x["fighter2_name"]))
    assert velasquez["method"] == "KO/TKO" and velasquez["round"] == 1


def test_order_and_methods_2026_11_07():
    ev = load("scoreboard_2026-11-07.json")["events"][0]
    fc = espn.parse_fightcenter(load("fightcenter_600061268.json"), "600061268")
    card = espn.parse_event(ev, fc)
    assert len(card["bouts"]) == 14
    main = card["bouts"][0]
    assert {main["fighter1_name"], main["fighter2_name"]} == {"Johnny Walker", "Waldo Cortes Acosta"}
    assert main["winner_name"] == "Johnny Walker"
    assert main["method"] == "KO/TKO" and main["round"] == 3 and main["time_sec"] == 147
    assert main["is_title_bout"] is False and main["scheduled_rounds"] == 5
    # scoreboard-only: method from the "Unofficial Winner ..." detail; decision type unknown -> None
    plain = espn.parse_event(ev)
    assert plain["bouts"][0]["method"] == "KO/TKO" and plain["bouts"][0]["method_raw"] == "Kotko"
    suarez = next(x for x in plain["bouts"] if "Tatiana Suarez" in (x["fighter1_name"], x["fighter2_name"]))
    assert suarez["method"] is None and suarez["method_raw"] == "Decision"
    assert [x["espn_competition_id"] for x in plain["bouts"]] == [x["espn_competition_id"] for x in card["bouts"]]


def test_tba_placeholders_are_flagged_not_resolved():
    ev = load("scoreboard_2027-01-16_tba.json")["events"][0]
    fc = espn.parse_fightcenter(load("fightcenter_600062421_tba.json"), "600062421")
    card = espn.parse_event(ev, fc)
    assert card["name"] == "UFC Fight Night: Dallas" and card["status"] == "pre"
    assert len(card["bouts"]) == 2 and all(b["is_tba"] for b in card["bouts"])
    main = card["bouts"][0]
    assert main["is_main_event"] and main["scheduled_rounds"] == 5
    assert main["fighter1_ref"]["espn_id"] is None and main["fighter1_ref"]["placeholder"] is True
    assert main["fighter1_ref"]["nationality"] is None
    assert main["winner_name"] is None and main["method"] is None
    assert espn.is_tba_name("Opponent TBA") and espn.is_tba_name("TBA") and not espn.is_tba_name("Tabatha Ricci")


def test_scheduled_title_bouts_ufc334():
    fc = espn.parse_fightcenter(load("fightcenter_600061400_ufc334.json"), "600061400")
    main = next(v for v in fc.values() if v["match_number"] == 1)
    assert main["is_main_event_note"] and main["is_title_bout"] and main["title_raw"] == "UFC Heavyweight Title"
    assert main["method"] is None and main["result_name"] is None


def test_local_date_uses_venue_time_zone():
    ev = load("scoreboard_2026-01-31_ufc325_sydney.json")["events"][0]
    assert ev["date"].startswith("2026-01-31T22:00")
    assert espn.parse_event(ev)["date"] == "2026-02-01"
    assert espn.local_event_date("2016-07-10T02:00Z", {"city": "Las Vegas", "state": "NV", "country": "USA"}) == "2016-07-09"
    assert espn.local_event_date("2026-05-02T08:00Z", {"city": "Perth", "state": "WA", "country": "Australia"}) == "2026-05-02"
    assert espn.local_event_date("2010-01-12T02:00Z", {"city": "Fairfax", "state": "VA"}) == "2010-01-11"
    assert espn.local_event_date("2026-01-01T12:00Z", {"country": "Atlantis"}) == "2026-01-01"  # unknown -> UTC
    assert espn.local_event_date("garbage") is None


@pytest.mark.parametrize("name,cat", [
    ("UFC 200: Tate vs. Nunes", espn.CAT_UFC),
    ("UFC Fight Night: Dallas", espn.CAT_UFC),
    ("Noche UFC: Silva vs. Delgado", espn.CAT_UFC),
    ("The Ultimate Fighter 24 Finale", espn.CAT_UFC),
    ("The Ultimate Fighter 30 Semifinal: Nunes vs. Peña", espn.CAT_TUF_EPISODE),
    ("Dana White's Contender Series: Season 10, Week 1", espn.CAT_DWCS),
    ("Road to UFC Season 3: Episode 1", espn.CAT_ROAD_TO_UFC),
    ("PFL World Tournament 2026", espn.CAT_NON_UFC),
])
def test_classify_event_name(name, cat):
    assert espn.classify_event_name(name) == cat


def test_parse_calendar_flags_exclusions_2022():
    rows = espn.parse_calendar(load("scoreboard_year_2022_trimmed.json"))
    assert len(rows) == 56
    dwcs = [r for r in rows if r["category"] == espn.CAT_DWCS]
    tuf = [r for r in rows if r["category"] == espn.CAT_TUF_EPISODE]
    assert len(dwcs) == 10 and len(tuf) == 4
    assert all(r["excluded"] and r["exclude_reason"] for r in dwcs + tuf)
    kept = [r for r in rows if not r["excluded"]]
    assert len(kept) == 42 and all(r["is_ufc_numbered_or_fn"] for r in kept)
    assert [r["start_iso"] for r in rows] == sorted(r["start_iso"] for r in rows)
    ufc273 = next(r for r in rows if r["espn_id"] == "600016207")
    assert ufc273["name"].startswith("UFC 273") and ufc273["date"] == "2022-04-09" and ufc273["country"] == "United States"


def test_parse_calendar_default_scoreboard_estimates_dates():
    rows = espn.parse_calendar(load("scoreboard_2026-11-07.json"))
    assert len(rows) == 53
    ufc334 = next(r for r in rows if r["espn_id"] == "600061400")
    # calendar startDate is the main-card start (01:00Z on the 15th) -> US Eastern estimate
    assert ufc334["date"] == "2026-11-14" and ufc334["date_is_estimate"] is True
    exact = next(r for r in rows if r["espn_id"] == "600061268")
    assert exact["date"] == "2026-11-07" and exact["date_is_estimate"] is False
    noche = next(r for r in rows if r["name"].startswith("Noche UFC"))
    assert not noche["excluded"]
    assert noche["is_ufc_numbered_or_fn"] == (noche["event_type"] in ("numbered", "fight_night"))


def test_parse_athlete():
    a = espn.parse_athlete(load("athlete_2516131.json"))
    assert a == {"espn_id": "2516131", "name": "Amanda Nunes", "nationality": "Brazil",
                 "nationality_raw": "Brazil", "dob": "1988-05-30"}
    assert espn.parse_athlete(load("athlete_2431356_tba.json")) is None


@pytest.mark.parametrize("payload", [None, [], {"foo": 1}, {"leagues": [], "events": "x"}])
def test_scoreboard_garbage_raises_parse_error(payload):
    with pytest.raises(ParseError):
        espn.parse_calendar(payload)


def test_implausible_date_raises():
    ev = load("scoreboard_2027-01-16_tba.json")["events"][0]
    bad = dict(ev, date="1900-01-01T00:00Z")
    with pytest.raises(ParseError):
        espn.parse_event(bad)


def test_unparseable_card_raises():
    ev = dict(load("scoreboard_2027-01-16_tba.json")["events"][0])
    ev["competitions"] = [{"id": "1", "competitors": [{"id": "x"}]}]
    with pytest.raises(ParseError):
        espn.parse_event(ev)


def test_fightcenter_wrong_event_raises():
    with pytest.raises(ParseError):
        espn.parse_fightcenter(load("fightcenter_600061268.json"), "400818923")


# ----------------------------------------------------------------------------------- rankings
def test_rankings_staleness_detected():
    recent = espn.bouts_from_scoreboard(load("scoreboard_recent_2025-11-10_2026-11-09_ranked_only.json"))
    verdict = espn.assess_rankings_staleness(load("rankings_stale.json"), recent, "2026-11-09")
    assert verdict["status"] == "stale"
    by_div = {d["division"]: d for d in verdict["champions"]}
    assert by_div["Heavyweight"]["champion"] == "Francis Ngannou" and by_div["Heavyweight"]["verdict"] == "inactive"
    assert by_div["Middleweight"]["verdict"] == "contradicted"
    assert verdict["n_contradicted"] + verdict["n_inactive"] >= 6
    assert "stale" in verdict["message"]


def test_rankings_fresh_when_champions_keep_winning():
    rk = load("rankings_stale.json")
    champs = [(r["weightClass"]["text"], x["athlete"]["id"]) for r in rk["rankings"]
              if r["type"].endswith("-champions") for x in r["ranks"]]
    from ufcpredictor.ingest.normalize import canonical_division
    recent = [{"date": "2026-06-01", "event_name": "UFC X", "status": "post",
               "weight_class": canonical_division(div), "scheduled_rounds": 5,
               "fighter_ids": [cid, "999"], "fighter_names": ["Champ", "Challenger"], "winner_id": cid}
              for div, cid in champs]
    verdict = espn.assess_rankings_staleness(rk, recent, "2026-11-09")
    assert verdict["status"] == "ok" and verdict["n_verified"] == verdict["n_champions"]


# ----------------------------------------------------------------------------------- fetchers
def test_list_events_excludes_flagged_entries():
    http = FakeHttp([(is_scoreboard("2022"), load("scoreboard_year_2022_trimmed.json"))])
    rows = espn.list_events(2022, http=http)
    assert len(rows) == 42 and not any(r["excluded"] for r in rows)
    assert set(rows[0]) >= {"espn_id", "name", "start_iso", "date", "is_ufc_numbered_or_fn"}
    assert len(espn.list_events(2022, http=http, include_excluded=True)) == 56
    assert http.calls[0][2]["cache_ttl"] == espn.THIRTY_DAYS     # past years cached long


def test_event_card_completed_uses_window_and_forever_cache():
    payload = load("scoreboard_2016-07-09_ufc200.json")
    http = FakeHttp([(is_scoreboard("20160708-20160712"), payload),
                     (is_fightcenter("400818923"), load("fightcenter_400818923_ufc200.json"))])
    card = espn.event_card("400818923", "2016-07-10T02:00Z", http=http)
    assert card["bouts"][0]["method"] == "SUB" and card["status"] == "post"
    sb_call = http.calls[0]
    assert sb_call[1] == {"dates": "20160708-20160712"} and sb_call[2]["cache_ttl"] == FOREVER
    assert http.calls[1][2]["cache_ttl"] == FOREVER


def test_event_card_future_event_short_cache_and_fc_failure_warning():
    http = FakeHttp([(is_scoreboard(), load("scoreboard_2027-01-16_tba.json"))])  # no fightcenter route -> 404
    card = espn.event_card("600062421", "2027-01-16T22:00Z", http=http)
    assert card["name"] == "UFC Fight Night: Dallas"
    assert http.calls[0][2]["cache_ttl"] == espn.SIX_HOURS
    assert any("fightcenter enrichment unavailable" in w for w in card["warnings"])
    assert card["bouts"][0]["is_tba"]


def test_event_card_not_found():
    http = FakeHttp([(is_scoreboard(), {"leagues": [{}], "events": []})])
    with pytest.raises(SourceUnavailableError):
        espn.event_card("123", "2026-03-01", http=http)
    assert len([c for c in http.calls if c[0] == espn.SCOREBOARD_URL]) == 2   # +-2 then +-10 days


def test_event_card_bad_start_iso():
    with pytest.raises(ParseError):
        espn.event_card("1", "not a date", http=FakeHttp([]))


def test_upcoming_events():
    http = FakeHttp([
        (is_scoreboard("20261108-20261231"), load("scoreboard_upcoming_2026-11-09_2026-12-31.json")),
        (is_scoreboard("2027"), load("scoreboard_year_2027.json")),
        (is_fightcenter("600061400"), load("fightcenter_600061400_ufc334.json")),
        (is_fightcenter("600062421"), load("fightcenter_600062421_tba.json")),
    ])
    cards = espn.upcoming_events("2026-11-09", http=http)
    names = [c["name"] for c in cards]
    assert names[0] == "UFC 334: Gane vs. Hokit" and "UFC Fight Night: Dallas" in names
    assert len(cards) == 7 and all(c["date"] >= "2026-11-09" for c in cards)
    assert [c["date"] for c in cards] == sorted(c["date"] for c in cards)
    ufc334 = cards[0]
    assert ufc334["enriched"] and ufc334["bouts"][0]["is_title_bout"]
    assert {ufc334["bouts"][0]["fighter1_name"], ufc334["bouts"][0]["fighter2_name"]} == {"Ciryl Gane", "Josh Hokit"}
    unenriched = [c for c in cards if not c["enriched"] and c["bouts"]]
    assert unenriched and all(c["warnings"] for c in unenriched)


def test_completed_bouts_for_year():
    http = FakeHttp([(is_scoreboard("2016"), load("scoreboard_2016-07-09_ufc200.json")),
                     (is_fightcenter("400818923"), load("fightcenter_400818923_ufc200.json"))])
    seen = []
    bouts = espn.completed_bouts_for_year(2016, http=http, progress=lambda i, n: seen.append((i, n)))
    assert len(bouts) == 12 and seen == [(1, 1)]
    main = bouts[0]
    assert main["event_name"] == "UFC 200: Tate vs. Nunes" and main["event_date"] == "2016-07-09"
    assert main["bout_order"] == 0 and main["is_main_event"] and main["is_title_bout"]
    assert main["method"] == "SUB" and main["round"] == 1 and main["winner_name"] == "Amanda Nunes"
    assert main["nationalities"] == ["United States", "Brazil"]
    nc = next(b for b in bouts if b["result"] == "nc")
    assert nc["winner_name"] is None
    assert sum(b["is_title_bout"] for b in bouts) == 2


def test_athlete_fetch_and_404():
    http = FakeHttp([(lambda u, p: u.endswith("/athletes/2516131"), load("athlete_2516131.json"))])
    assert espn.athlete("2516131", http=http)["dob"] == "1988-05-30"
    assert espn.athlete("777", http=http) is None            # 404 -> None
    assert espn.athlete("2431356", http=http) is None         # placeholder: no request
    assert len(http.calls) == 2


def test_health_check_ok_and_failures():
    ok = espn.health_check(http=FakeHttp([(is_scoreboard(), load("scoreboard_2026-11-07.json"))]))
    assert ok.status == "ok" and "calendar entries" in ok.message
    down = espn.health_check(http=FakeHttp([(is_scoreboard(), NetworkError("boom", component="espn"))]))
    assert down.status == "down"
    garbage = espn.health_check(http=FakeHttp([(is_scoreboard(), "<html>oops</html>")]))
    assert garbage.status == "degraded"


def test_rankings_health_reports_stale():
    http = FakeHttp([
        (lambda u, p: u == espn.RANKINGS_URL, load("rankings_stale.json")),
        (is_scoreboard("20251110-20261109"), load("scoreboard_recent_2025-11-10_2026-11-09_ranked_only.json")),
    ])
    h = espn.rankings_health(http=http, today="2026-11-09")
    assert h.source == "espn_rankings" and h.status == "stale"
    assert h.details["n_champions"] == 11
    broken = espn.rankings_health(http=FakeHttp([]), today="2026-11-09")
    assert broken.status in ("down", "degraded", "blocked")   # never raises


# ------------------------------------------------------------------- integration with HttpClient
# ----------------------------------------------------------------------------------- review fixes
def _ufc200():
    import copy
    return copy.deepcopy(load("scoreboard_2016-07-09_ufc200.json")["events"][0])


def test_malformed_nested_items_are_skipped_not_crashing():
    ev = _ufc200()
    ev["competitions"].insert(0, None)                       # null competition
    ev["competitions"][1]["competitors"].append(None)        # null competitor -> still 2 valid sides
    ev["venues"] = ["Las Vegas"]                             # venue not an object
    card = espn.parse_event(ev)
    assert len(card["bouts"]) == 12 and card["bouts"][0]["fighter1_name"] in ("Amanda Nunes", "Miesha Tate")
    assert card["venue"] == "T-Mobile Arena"                  # falls back to the main-event competition venue


def test_fightcenter_malformed_items_are_skipped():
    fc = espn.parse_fightcenter({"event": {"id": "1"}, "cards": {"main": {"competitions": [
        None, "x", {"id": "5", "types": [None, {"text": "UFC Heavyweight Title"}], "status": {"result": None},
                    "competitors": [None, {"id": "9", "athlete": None}]}]}, "prelims": None}})
    assert list(fc) == ["5"] and fc["5"]["is_title_bout"] and fc["5"]["method"] is None
    assert fc["5"]["nationalities"] == {"9": None}


def test_rankings_malformed_items_skipped():
    rk = load("rankings_stale.json")
    rk["rankings"].insert(0, None)
    rk["rankings"][1]["ranks"].insert(0, None)
    assert espn.parse_rankings(rk) == espn.parse_rankings(load("rankings_stale.json"))


def test_bool_period_is_not_a_round_and_invalid_dates_are_none():
    ev = _ufc200()
    ev["competitions"][-1]["status"]["period"] = True
    ev["competitions"][-1]["format"] = {"regulation": {"periods": True}}
    main = espn.parse_event(ev)["bouts"][0]
    assert main["round"] is None and main["scheduled_rounds"] is None
    assert espn.local_event_date("2026-13-45T25:00Z") is None
    assert espn._parse_utc("2026-02-30T10:00") is None
    rec = espn.parse_athlete({"id": "5", "displayName": "A B", "dateOfBirth": "1990-13-45T08:00Z"})
    assert rec["dob"] is None


def test_cancelled_top_bout_is_not_the_main_event():
    ev = _ufc200()
    ev["competitions"][-1]["status"]["type"]["name"] = "STATUS_CANCELED"
    card = espn.parse_event(ev)
    assert card["bouts"][0]["is_main_event"] and not card["bouts"][0]["cancelled"]
    assert sum(b["is_main_event"] for b in card["bouts"]) == 1
    assert [b["bout_order"] for b in card["bouts"]] == list(range(len(card["bouts"])))
    assert any("cancelled" in w for w in card["warnings"])


def test_rankings_staleness_accepts_date_and_datetime():
    from datetime import date, datetime
    recent = espn.bouts_from_scoreboard(load("scoreboard_recent_2025-11-10_2026-11-09_ranked_only.json"))
    a = espn.assess_rankings_staleness(load("rankings_stale.json"), recent, "2026-11-09")
    b = espn.assess_rankings_staleness(load("rankings_stale.json"), recent, date(2026, 11, 9))
    c = espn.assess_rankings_staleness(load("rankings_stale.json"), recent, datetime(2026, 11, 9, 15, 0))
    assert a == b == c


def test_completed_bouts_for_year_skips_one_broken_event():
    good = load("scoreboard_2016-07-09_ufc200.json")
    broken = dict(good["events"][0], id="999", name="UFC 201: Broken",
                  competitions=[{"id": "1", "competitors": [{"id": "x"}]}])   # unparseable card
    payload = dict(good, events=[broken] + good["events"])
    http = FakeHttp([(is_scoreboard("2016"), payload),
                     (is_fightcenter("400818923"), load("fightcenter_400818923_ufc200.json"))])
    bouts = espn.completed_bouts_for_year(2016, http=http)
    assert len(bouts) == 12 and {b["event_name"] for b in bouts} == {"UFC 200: Tate vs. Nunes"}


def test_upcoming_events_skips_one_broken_event():
    up = load("scoreboard_upcoming_2026-11-09_2026-12-31.json")
    bad = dict(up["events"][0], id="777", name="UFC 999: Broken", date="1900-01-01T00:00Z")  # implausible date
    up = dict(up, events=[bad] + up["events"])
    http = FakeHttp([(is_scoreboard("20261108-20261231"), up), (is_scoreboard("2027"), load("scoreboard_year_2027.json"))])
    cards = espn.upcoming_events("2026-11-09", http=http, enrich=False)
    assert len(cards) == 7 and "UFC 999: Broken" not in [c["name"] for c in cards]


def test_event_card_refreshes_cached_window_missing_the_event():
    payload = load("scoreboard_2016-07-09_ufc200.json")
    calls = []

    class CachedHttp(FakeHttp):
        def get(self, url, params=None, **kw):
            calls.append(kw)
            if url == espn.SCOREBOARD_URL and not kw.get("force_refresh"):
                body = json.dumps({"leagues": [{}], "events": []}).encode("utf-8")    # stale cached window
                return FetchResult(url=url, status=200, content=body, from_cache=True)
            return super().get(url, params, **kw)

    http = CachedHttp([(is_scoreboard("20160708-20160712"), payload),
                       (is_fightcenter("400818923"), load("fightcenter_400818923_ufc200.json"))])
    card = espn.event_card("400818923", "2016-07-10T02:00Z", http=http)
    assert card["name"] == "UFC 200: Tate vs. Nunes"
    assert any(kw.get("force_refresh") for kw in calls)


@pytest.fixture()
def tmp_settings(tmp_path):
    old = config.get_settings()
    config.configure(data_dir=tmp_path)
    yield tmp_path
    config.configure(data_dir=old.data_dir)


def test_list_events_through_real_http_client(tmp_settings):
    body = (FIX / "scoreboard_year_2022_trimmed.json").read_bytes()
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/robots.txt":
            return httpx.Response(403, text="Access Denied")
        assert request.url.params["dates"] == "2022"
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    http = HttpClient("espn", min_interval=0, transport=httpx.MockTransport(handler))
    rows = espn.list_events(2022, http=http)
    assert len(rows) == 42
    rows2 = espn.list_events(2022, http=http)      # served from the cache
    assert rows2 == rows
    assert sum(1 for u in seen if "scoreboard" in u) == 1


# ------------------------------------------------------------------- live (opt-in) tests
_LIVE = pytest.mark.skipif(__import__("os").environ.get("UFCP_NETWORK_TESTS") != "1",
                           reason="live network test; set UFCP_NETWORK_TESTS=1 to run")


@pytest.mark.network
@_LIVE
def test_live_espn_main_event_is_last_competition(tmp_settings):
    """Live re-check of the card-ordering assumption on one completed event per sampled year."""
    http = HttpClient("espn", min_interval=0.25)
    for year in (2010, 2016, 2022):
        rows = espn.list_events(year, http=http)
        assert rows, f"no ESPN events for {year}"
        ev = rows[len(rows) // 2]
        card = espn.event_card(ev["espn_id"], ev["start_iso"], http=http)
        assert card["status"] == "post" and card["enriched"], card["warnings"]
        assert not any("differs from fightcenter" in w for w in card["warnings"]), card["warnings"]
        assert card["bouts"][0]["is_main_event"] and card["bouts"][0]["winner_name"] is not None
    h = espn.health_check(http=http)
    assert h.status == "ok", h.message


def test_build_card_refetches_fightcenter_without_methods(monkeypatch):
    """ESPN posts a winner before the method: a fightcenter copy taken then must be fetched again, not kept forever."""
    from ufcpredictor.sources import espn as E

    calls = []

    def fc(eid, http=None, cache_ttl=None, **kw):
        calls.append(kw.get("force_refresh", False))
        return {"m": "KO/TKO" if kw.get("force_refresh") else None}

    monkeypatch.setattr(E, "fetch_fightcenter", fc)
    monkeypatch.setattr(E, "parse_event", lambda ev, f: {"bouts": [{"status": "post", "result": "win", "method": (f or {}).get("m")}],
                                                          "warnings": []})
    monkeypatch.setattr(E, "_status_of", lambda st: ("post", None, None))
    card = E._build_card({"id": "1", "competitions": [{}]}, http=object(), enrich=True)
    assert calls == [False, True] and card["bouts"][0]["method"] == "KO/TKO"
    calls.clear()
    monkeypatch.setattr(E, "fetch_fightcenter", lambda *a, **k: (calls.append(k.get("force_refresh", False)), {"m": "SUB"})[1])
    E._build_card({"id": "1", "competitions": [{}]}, http=object(), enrich=True)   # complete copy: no refetch
    assert calls == [False]


def test_event_card_refreshes_copy_taken_while_the_card_was_on():
    """A fight-night refresh must not reuse the scoreboard copy the previous refresh took mid-card (kept 6 h)."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=5)
    payload = load("scoreboard_2016-07-09_ufc200.json")
    fresh = json.loads(json.dumps(payload))
    ev = fresh["events"][0]
    ev["date"] = start.strftime("%Y-%m-%dT%H:%MZ")
    live = json.loads(json.dumps(fresh))
    live["events"][0]["status"] = {"type": {"state": "in", "completed": False, "name": "STATUS_IN_PROGRESS"}}
    window = f"{(start - timedelta(days=2)).strftime('%Y%m%d')}-{(start + timedelta(days=2)).strftime('%Y%m%d')}"
    calls = []

    class CachedHttp(FakeHttp):
        def get(self, url, params=None, **kw):
            calls.append(kw)
            if url == espn.SCOREBOARD_URL and not kw.get("force_refresh"):
                old = (now - timedelta(hours=4, minutes=30)).isoformat()
                return FetchResult(url=url, status=200, content=json.dumps(live).encode("utf-8"), from_cache=True, fetched_at=old)
            return super().get(url, params, **kw)

    http = CachedHttp([(is_scoreboard(window), fresh)])
    card = espn.event_card(ev["id"], start.isoformat(), http=http, enrich=False)
    assert card["status"] == "post"
    assert any(kw.get("force_refresh") for kw in calls)
