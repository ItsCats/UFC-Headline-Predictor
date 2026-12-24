"""Core infrastructure: normalisation, entity resolution, HTTP client behaviour, DB, validation."""
import httpx
import pytest

from ufcpredictor.ingest import normalize as N
from ufcpredictor.ingest.resolve import FighterIndex


# ------------------------------------------------------------------ normalisation
@pytest.mark.parametrize("raw,expected", [
    ("José Aldo Jr.", "jose aldo"), ("Waldo Cortes-Acosta", "waldo cortes acosta"), ("Jan Błachowicz", "jan blachowicz"),
    ("Alexander Volkov (fighter)", "alexander volkov"), ("Sean O'Malley", "sean omalley"), ("  ", ""),
])
def test_normalize_name(raw, expected):
    assert N.normalize_name(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("UFC Women's Strawweight Title Bout", "Women's Strawweight"), ("Light Heavyweight Bout", "Light Heavyweight"),
    ("Light heavyweight", "Light Heavyweight"), ("Catch Weight Bout", "Catch Weight"), ("W Bantamweight", "Women's Bantamweight"),
    ("Men's pound-for-pound", "P4P"), ("nonsense", None),
])
def test_canonical_division(raw, expected):
    assert N.canonical_division(raw) == expected


def test_title_bout_parsing():
    assert N.parse_title_bout("UFC Interim Lightweight Title Bout") == (True, True)
    assert N.parse_title_bout("UFC Heavyweight Title Bout") == (True, False)
    assert N.parse_title_bout("Ultimate Fighter 33 Welterweight Tournament Title Bout") == (False, False)
    assert N.parse_title_bout("Road to UFC 3 Flyweight Tournament TitleBout") == (False, False)
    # the symbolic BMF belt is not a divisional championship (UFC 335, December 2026)
    assert N.parse_title_bout("UFC BMF Title Bout") == (False, False)


def test_locations_and_countries():
    assert N.parse_location("Las Vegas, Nevada, USA")["country"] == "United States"
    assert N.parse_location("London, England, United Kingdom")["country"] == "United Kingdom"
    assert N.parse_location("Abu Dhabi, Abu Dhabi, United Arab Emirates")["country"] == "United Arab Emirates"
    assert N.canonical_country("IRE") == "Ireland" and N.canonical_country("ENG") == "United Kingdom"
    assert N.canonical_country("Atlantis") is None


def test_event_type_never_uses_headliners():
    assert N.event_type("UFC 334: Gane vs. Hokit") == "numbered"
    assert N.event_type("UFC Fight Night: Cortes Acosta vs. Walker") == "fight_night"
    assert N.event_type("UFC on ESPN 12: Poirier vs. Hooker") == "fight_night"
    assert N.event_type("Noche UFC: Lopes vs. Silva") == "fight_night"
    assert N.event_type("The Ultimate Fighter: Team Jones vs. Team Sonnen Finale") == "tuf_finale"
    assert N.event_type("UFC - Road to UFC 4.6") == "other"
    assert N.strip_headliners("UFC 334: Gane vs. Hokit") == "UFC 334"
    assert N.headliners_from_event_name("UFC 336: Van vs. Kape") == ("Van", "Kape")
    assert N.headliners_from_event_name("The Ultimate Fighter: Team A vs. Team B Finale") is None


def test_time_helpers():
    assert N.total_fight_seconds(3, 150, "3 Rnd (5-5-5)") == 750
    assert N.parse_time_format("5 Rnd (5-5-5-5-5)") == 5
    assert N.parse_landed_of("20 of 47") == (20, 47)
    assert N.parse_date("November 07, 2026") == "2026-11-07"
    assert N.parse_date("not a date") is None


# ------------------------------------------------------------------ entity resolution
def _index():
    fighters = [
        {"fighter_id": "a", "name": "Bruno Silva", "dob": "1989-07-13", "weight_lbs": 185},
        {"fighter_id": "b", "name": "Bruno Silva", "dob": "1990-03-16", "weight_lbs": 125},
        {"fighter_id": "c", "name": "Zhang Weili", "dob": "1989-08-13", "weight_lbs": 115},
        {"fighter_id": "d", "name": "Jon Jones", "dob": "1987-07-19", "weight_lbs": 248},
        {"fighter_id": "e", "name": "Jon Tuck", "dob": "1984-04-11", "weight_lbs": 155},
    ]
    act = {"a": {"first": "2021-01-01", "last": "2025-01-01", "divisions": {"Middleweight"}},
           "b": {"first": "2021-01-01", "last": "2025-01-01", "divisions": {"Flyweight"}}}
    return FighterIndex(fighters, act)


def test_resolve_exact_and_duplicates():
    idx = _index()
    assert idx.resolve("Bruno Silva", on_date="2023-01-01", division="Flyweight").fighter_id == "b"
    assert idx.resolve("Bruno Silva", on_date="2023-01-01", division="Middleweight").fighter_id == "a"
    assert idx.resolve("Bruno Silva").fighter_id is None          # ambiguous without context -> no guess


def test_resolve_variants_and_rejections():
    idx = _index()
    assert idx.resolve("Weili Zhang").fighter_id == "c"            # surname-first order
    assert idx.resolve("Jon Jone").fighter_id == "d"               # small typo
    assert idx.resolve("Jon Smith").fighter_id is None             # different surname: rejected
    assert idx.resolve("TBA").fighter_id is None


# ------------------------------------------------------------------ http client
def _client(tmp_db, handler, **kw):
    from ufcpredictor.http import HttpClient

    return HttpClient("test", min_interval=0.0, transport=httpx.MockTransport(handler), max_retries=2, **kw)


def test_http_conditional_cache(tmp_db):
    calls = []

    def handler(req):
        calls.append(req)
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(200, content=b"hello", headers={"etag": '"v1"'})

    c = _client(tmp_db, handler)
    r1 = c.get("https://example.test/data.csv")
    r2 = c.get("https://example.test/data.csv")
    assert r1.content == b"hello" and not r1.from_cache
    assert r2.content == b"hello" and r2.not_modified and r2.from_cache


def test_http_retry_after_then_success(tmp_db, monkeypatch):
    import ufcpredictor.http as H

    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    state = {"n": 0}

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, content=b"ok")

    assert _client(tmp_db, handler).get("https://example.test/x").content == b"ok"
    assert state["n"] == 2


def test_http_challenge_is_blocked_not_bypassed(tmp_db):
    from tests.conftest import FIXTURES
    from ufcpredictor.errors import BlockedError

    page = (FIXTURES / "ufcstats" / "challenge_page.html").read_bytes()

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=page)

    with pytest.raises(BlockedError):
        _client(tmp_db, handler).get("https://example.test/page", allow_stale_on_error=False)


def test_http_robots_disallow(tmp_db):
    from ufcpredictor.errors import BlockedError
    from ufcpredictor.http import _Robots

    _Robots.clear()

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        return httpx.Response(200, content=b"secret")

    c = _client(tmp_db, handler)
    with pytest.raises(BlockedError):
        c.get("https://robots.test/private/x")
    assert c.get("https://robots.test/public").content == b"secret"
    _Robots.clear()


def test_http_stale_cache_on_network_failure(tmp_db, monkeypatch):
    import ufcpredictor.http as H

    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    state = {"down": False}

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if state["down"]:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, content=b"v1")

    c = _client(tmp_db, handler)
    c.get("https://stale.test/d")
    state["down"] = True
    r = c.get("https://stale.test/d")
    assert r.stale and r.content == b"v1"
    with pytest.raises(H.NetworkError):
        c.get("https://stale.test/other", allow_stale_on_error=True)


def test_fetch_log_written(tmp_db):
    from ufcpredictor import db

    def handler(req):
        return httpx.Response(404) if req.url.path == "/robots.txt" else httpx.Response(200, content=b"x")

    _client(tmp_db, handler).get("https://log.test/a")
    assert db.query("SELECT COUNT(*) n FROM fetch_log WHERE outcome='ok'")[0]["n"] >= 1


# ------------------------------------------------------------------ validation
def test_validation_refuses_empty_dataset(tmp_db):
    from ufcpredictor.errors import InsufficientDataError
    from ufcpredictor.ingest.validate import assert_trainable

    with pytest.raises(InsufficientDataError) as ei:
        assert_trainable()
    assert "events" in str(ei.value) and "bouts" in str(ei.value)
