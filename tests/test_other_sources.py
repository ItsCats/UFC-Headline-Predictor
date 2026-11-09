"""Offline tests for the Octagon, UFC.com, Sherdog and UFCStats-direct source adapters."""
from __future__ import annotations

import json
import socket
from collections import Counter
from pathlib import Path

import httpx
import pytest

from ufcpredictor import config, db
from ufcpredictor.errors import BlockedError, ParseError, SourceUnavailableError
from ufcpredictor.http import FetchResult, HttpClient
from ufcpredictor.sources import octagon, sherdog, ufc_com, ufcstats_direct

FIX = Path(__file__).parent / "fixtures"


def text(rel: str) -> str:
    with open(FIX / rel, encoding="utf-8") as f:
        return f.read()


def load(rel: str):
    return json.loads(text(rel))


class FakeHttp:
    """Routes URLs (+params) to bodies or exceptions; records calls."""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, **kw):
        params = dict(params or {})
        self.calls.append((url, params))
        for pred, body in self.routes:
            if pred(url, params):
                if isinstance(body, Exception):
                    raise body
                if not isinstance(body, (str, bytes)):
                    body = json.dumps(body)
                data = body.encode("utf-8") if isinstance(body, str) else body
                return FetchResult(url=url, status=200, content=data,
                                   headers={"content-type": "text/html; charset=UTF-8"},
                                   fetched_at="2026-11-09T03:00:00Z")
        raise SourceUnavailableError(f"HTTP 404 from {url}", component="test", details={"status": 404})


@pytest.fixture()
def tmp_settings(tmp_path):
    old = config.get_settings()
    config.configure(data_dir=tmp_path)
    db.init_db()
    yield tmp_path
    config.configure(data_dir=old.data_dir)


def mock_client(source: str, handler) -> HttpClient:
    return HttpClient(source, min_interval=0, max_retries=0, transport=httpx.MockTransport(handler))


# ===================================================================================== Octagon
def test_octagon_parse_rankings():
    snap = octagon.build_snapshot(load("octagon/rankings.json"), "2026-11-09T03:00:00.500000+00:00")
    assert snap["source"] == "octagon" and snap["as_of_label"] is None and snap["system"] is None
    assert snap["published_at"] == "2026-11-09T03:00:00Z"
    e = snap["entries"]
    divs = Counter(x["division"] for x in e)
    assert len([d for d in divs if d not in ("P4P", "Women's P4P")]) == 11
    assert divs["Flyweight"] == 16 and divs["P4P"] == 15          # champion + 15 / P4P has no champion
    fly = sorted((x for x in e if x["division"] == "Flyweight"), key=lambda x: x["rank"])
    assert fly[0]["rank"] == 0 and fly[0]["is_champion"] and fly[0]["fighter_name"] == "Alexandre Pantoja"
    assert [x["rank"] for x in fly[1:]] == list(range(1, 16))
    assert not any(x["is_champion"] for x in e if x["division"] == "P4P")
    assert all(x["nationality"] is None for x in e)               # Octagon carries none: never invented
    assert snap["revision_id"] == octagon.build_snapshot(load("octagon/rankings.json"))["revision_id"]


@pytest.mark.parametrize("payload", [None, {}, [], [{"id": "flyweight"}], [{"id": "x", "categoryName": "Flyweight", "fighters": []}]])
def test_octagon_bad_payload(payload):
    with pytest.raises(ParseError):
        octagon.parse_rankings(payload)


def test_octagon_compare_with():
    snap = octagon.build_snapshot(load("octagon/rankings.json"))
    assert octagon.compare_with(snap, snap) == 1.0
    real = ufc_com.build_snapshot(text("ufc_com/rankings_2026-11-09.html"))
    # Octagon lags the official page: only 2 of 11 champions agree (Volkanovski, Harrison)
    assert octagon.compare_with(real, snap) == pytest.approx(2 / 11)
    assert octagon.compare_with({"entries": []}, snap) == 0.0


def test_octagon_health_check(tmp_settings):
    payload = load("octagon/rankings.json")
    http = FakeHttp([(lambda u, p: u == octagon.RANKINGS_URL, payload)])
    h = octagon.health_check(http=http)                          # empty DB -> no reference
    assert h.status == "stale" and "freshness unverifiable" in h.message
    agree = octagon.health_check(http=http, reference=octagon.build_snapshot(payload))
    assert agree.status == "ok" and agree.details["champion_agreement"] == 1.0
    real = ufc_com.build_snapshot(text("ufc_com/rankings_2026-11-09.html"))
    disagree = octagon.health_check(http=http, reference=real)
    assert disagree.status == "stale" and "freshness unverifiable" in disagree.message
    down = octagon.health_check(http=FakeHttp([]))
    assert down.status == "down"


def test_octagon_uses_latest_stored_wikipedia_snapshot(tmp_settings):
    snap = octagon.build_snapshot(load("octagon/rankings.json"))
    with db.session() as conn:
        conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, n_entries) "
                     "VALUES ('wikipedia', '2026-11-01T00:00:00Z', '111', 1)")
        sid = conn.execute("SELECT snapshot_id FROM rankings_snapshots WHERE revision_id='111'").fetchone()[0]
        for e in snap["entries"]:
            if e["is_champion"]:
                conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, "
                             "fighter_name) VALUES (?,?,?,?,?,?)", (sid, e["division"], 0, 1, 0, e["fighter_name"]))
    ref = octagon.latest_wikipedia_snapshot()
    assert ref["revision_id"] == "111" and len(ref["entries"]) == 11
    h = octagon.health_check(http=FakeHttp([(lambda u, p: True, load("octagon/rankings.json"))]))
    assert h.status == "ok"


# ===================================================================================== UFC.com
def test_ufc_com_real_capture_two_systems():
    snap = ufc_com.build_snapshot(text("ufc_com/rankings_2026-11-09.html"), "2026-11-09T03:12:00Z")
    e = snap["entries"]
    assert snap["source"] == "ufc.com" and snap["as_of_label"] is None and snap["system"] is None
    lists = Counter((x["system"], x["division"]) for x in e)
    assert len([k for k in lists if k[0] == "media"]) == 13 and len([k for k in lists if k[0] == "meta"]) == 11
    for system in ("media", "meta"):
        fly = sorted((x for x in e if x["system"] == system and x["division"] == "Flyweight"), key=lambda x: x["rank"])
        assert fly[0]["rank"] == 0 and fly[0]["is_champion"] and fly[0]["fighter_name"] == "Joshua Van"
        assert fly[0]["ufc_slug"] == "joshua-van" and len(fly) == 16
    media_fly = [x["fighter_name"] for x in sorted(e, key=lambda x: x["rank"])
                 if x["system"] == "media" and x["division"] == "Flyweight"]
    meta_fly = [x["fighter_name"] for x in sorted(e, key=lambda x: x["rank"])
                if x["system"] == "meta" and x["division"] == "Flyweight"]
    assert media_fly[1:3] == ["Alexandre Pantoja", "Manel Kape"] and meta_fly[1:3] == ["Manel Kape", "Alexandre Pantoja"]
    p4p = sorted((x for x in e if x["division"] == "P4P"), key=lambda x: x["rank"])
    assert p4p[0]["fighter_name"] == "Islam Makhachev" and len(p4p) == 15
    # the live page contains real ties (e.g. two fighters ranked #11 P4P): both are kept
    assert [x["rank"] for x in p4p][10:13] == [11, 11, 13]
    assert {x["fighter_name"] for x in p4p if x["rank"] == 11} == {"Khamzat Chimaev", "Ciryl Gane"}
    assert not any(x["is_champion"] for x in p4p)


def test_ufc_com_handmade_single_block_fixture():
    html = text("ufc_com/rankings_handmade.html")
    snap = ufc_com.build_snapshot(html)
    assert snap["as_of_label"] == "Last updated: Tuesday, Nov. 4, 2026"
    assert len(snap["entries"]) == 206 and {x["system"] for x in snap["entries"]} == {None}


def _group(header: str, champion: str | None, rows: list[tuple[str, str]], label: str = "Champion") -> str:
    cap = (f'<caption><div class="rankings--athlete--champion"><div class="info"><h5><a href="/athlete/x">{champion}'
           f'</a></h5><h6><span class="text">{label}</span></h6></div></div></caption>') if champion else ""
    trs = "".join(f'<tr><td class="views-field views-field-weight-class-rank">{r}</td>'
                  f'<td class="views-field views-field-title"><a href="/athlete/{n.lower().replace(" ", "-")}">{n}</a></td></tr>'
                  for r, n in rows)
    return (f'<div class="view-grouping"><div class="view-grouping-header">{header}</div>'
            f'<div class="view-grouping-content"><table>{cap}<tbody>{trs}</tbody></table></div></div>')


DIVS = ["Flyweight", "Bantamweight", "Featherweight", "Lightweight", "Welterweight", "Middleweight",
        "Light Heavyweight", "Heavyweight", "Women's Strawweight", "Women's Flyweight", "Women's Bantamweight"]


def _page(groups: list[str]) -> str:
    return "<html><body>" + "".join(groups) + "</body></html>"


def _rows(div: str, n: int = 15):
    return [(str(i), f"{div} Fighter {i}") for i in range(1, n + 1)]


def test_ufc_com_ties_and_interim_synthetic():
    groups = [_group(d, f"{d} Champ", _rows(d)) for d in DIVS[1:]]
    fly_rows = [("1", "Kai Kara (Interim Champion)")] + [(str(i), f"Fly {i}") for i in range(1, 15)] + [("14", "Fly Tied")]
    groups.insert(0, _group("Flyweight", "Fly Champ", fly_rows))
    entries = ufc_com.parse_rankings_html(_page(groups))
    fly = [x for x in entries if x["division"] == "Flyweight"]
    interim = [x for x in fly if x["is_interim"]]
    assert len(interim) == 1 and interim[0]["rank"] == 0 and interim[0]["fighter_name"] == "Kai Kara"
    assert sum(1 for x in fly if x["rank"] == 14) == 2           # tie kept


def test_ufc_com_strict_validation():
    few = _page([_group(d, f"{d} Champ", _rows(d)) for d in DIVS[:5]])
    with pytest.raises(ParseError, match="only 5 weight classes"):
        ufc_com.parse_rankings_html(few)
    short = _page([_group(d, f"{d} Champ", _rows(d, 5)) for d in DIVS])
    with pytest.raises(ParseError):
        ufc_com.parse_rankings_html(short)
    bad_rank = _page([_group(d, f"{d} Champ", _rows(d)) for d in DIVS[1:]] + [_group("Flyweight", "C", [("NR", "X")] + _rows("F"))])
    with pytest.raises(ParseError, match="non-numeric rank"):
        ufc_com.parse_rankings_html(bad_rank)
    dup = _page([_group(d, f"{d} Champ", _rows(d)) for d in DIVS] + [_group("Flyweight", "Again", _rows("F"))])
    with pytest.raises(ParseError, match="appears twice"):
        ufc_com.parse_rankings_html(dup)
    with pytest.raises(ParseError):
        ufc_com.parse_rankings_html("<html><body>Access denied</body></html>")


def test_ufc_com_health_blocked_on_403(tmp_settings):
    def handler(request):
        return httpx.Response(403, text="<html><body>Access Denied</body></html>")

    h = ufc_com.health_check(http=mock_client("ufc.com", handler))
    assert h.status == "blocked" and "not bypassed" in h.message
    with pytest.raises(BlockedError):
        ufc_com.fetch_rankings(http=mock_client("ufc.com", handler))


def test_ufc_com_health_ok(tmp_settings):
    body = (FIX / "ufc_com" / "rankings_2026-11-09.html").read_bytes()

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-type": "text/html; charset=UTF-8"})

    h = ufc_com.health_check(http=mock_client("ufc.com", handler))
    assert h.status == "ok" and "382 entries" in h.message


# ===================================================================================== Sherdog
def test_sherdog_parse_fighter():
    rec = sherdog.parse_fighter_html(text("sherdog/fighter_jon_jones.html"))
    assert rec == {"name": "Jon Jones", "nationality": "United States", "nationality_raw": "United States",
                   "dob": "1987-07-19", "birthplace": "Rochester, New York", "nickname": "Bones"}
    with pytest.raises(ParseError):
        sherdog.parse_fighter_html("<html><body>nothing here</body></html>")


def test_sherdog_parse_search():
    res = sherdog.parse_search_html(text("sherdog/search_alex_pereira.html"))
    assert res["has_next"] is False and len(res["results"]) == 14
    first = res["results"][0]
    assert first["name"] == "Alex Pereira" and first["url"] == "https://www.sherdog.com/fighter/Alex-Pereira-224511"
    assert first["sherdog_id"] == "224511" and first["nickname"] == "Poatan"
    assert res["results"][1]["name"] == "Alex Pereira"          # whitespace collapsed
    assert res["results"][2]["height"] is None                  # 0'0" = unknown
    p2 = sherdog.parse_search_html(text("sherdog/search_jon_jones_page2.html"))
    assert p2["has_next"] is True and len(p2["results"]) == 20
    assert sherdog.parse_search_html('<input id="SearchTxt">')["results"] == []
    with pytest.raises(ParseError):
        sherdog.parse_search_html("<html><body>unrelated</body></html>")


def _sherdog_routes(extra=()):
    return [(lambda u, p: u == sherdog.SEARCH_URL and p.get("SearchTxt") in ("Alex Pereira", "Alexander Pereira"),
             text("sherdog/search_alex_pereira.html"))] + list(extra)


def _fighter_page(name: str, nationality: str, dob: str) -> str:
    return (f'<html><body><strong itemprop="nationality">{nationality}</strong>'
            f'<h1 itemprop="name"><span class="fn">{name}</span></h1>'
            f'<span itemprop="birthDate">{dob}</span></body></html>')


def test_sherdog_lookup_ambiguous_without_dob_returns_none():
    http = FakeHttp(_sherdog_routes())
    assert sherdog.lookup_nationality("Alex Pereira", http=http) is None
    assert len(http.calls) == 1                                   # no fighter pages fetched


def test_sherdog_lookup_disambiguates_by_dob():
    pages = [
        (lambda u, p: u.endswith("Alex-Pereira-224511"), _fighter_page("Alex Pereira", "Brazil", "Jul 7, 1987")),
        (lambda u, p: u.endswith("Alex-Pereira-442032"), _fighter_page("Alex Pereira", "Brazil", "Jan 2, 1999")),
        (lambda u, p: u.endswith("Alex-Pereira-231743"), _fighter_page("Alex Pereira", "Portugal", "N/A")),
    ]
    http = FakeHttp(_sherdog_routes(pages))
    rec = sherdog.lookup_nationality("Alex Pereira", dob="1999-01-02", http=http)
    assert rec["url"].endswith("442032") and rec["matched_by"] == "name+dob" and rec["nationality"] == "Brazil"
    assert sherdog.lookup_nationality("Alex Pereira", dob="1950-01-01", http=FakeHttp(_sherdog_routes(pages))) is None


def test_sherdog_lookup_unique_name_and_dob_conflict():
    page = [(lambda u, p: u.endswith("Alexander-Pereira-384315"), _fighter_page("Alexander Pereira", "Brazil", "Mar 3, 1990"))]
    rec = sherdog.lookup_nationality("Alexander Pereira", http=FakeHttp(_sherdog_routes(page)))
    assert rec["nationality"] == "Brazil" and rec["matched_by"] == "unique_name" and rec["source"] == "sherdog"
    assert sherdog.lookup_nationality("Alexander Pereira", dob="1980-05-05",
                                      http=FakeHttp(_sherdog_routes(page))) is None
    wrong = [(lambda u, p: u.endswith("Alexander-Pereira-384315"), _fighter_page("Somebody Else", "Brazil", "Mar 3, 1990"))]
    assert sherdog.lookup_nationality("Alexander Pereira", http=FakeHttp(_sherdog_routes(wrong))) is None
    assert sherdog.lookup_nationality("Nobody Pereira", http=FakeHttp([(lambda u, p: True, text("sherdog/search_alex_pereira.html"))])) is None


def test_sherdog_search_pagination_and_early_stop():
    p1 = text("sherdog/search_jon_jones_page1.html")
    p2 = text("sherdog/search_jon_jones_page2.html")
    routes = [(lambda u, p: p.get("page") == 2, p2), (lambda u, p: "page" not in p, p1)]
    http = FakeHttp(routes)
    res = sherdog.search_fighter("Jon Jones", http=http, max_pages=2)
    assert len(res) == 40 and len(http.calls) == 2
    assert http.calls[1][1] == {"association": "", "weightclass": "", "SearchTxt": "Jon Jones", "page": 2}
    http2 = FakeHttp(routes)
    res2 = sherdog.search_fighter("Aaron Jones", http=http2, max_pages=3)   # page 1 already past 'aaron'
    assert len(http2.calls) == 1 and sum(r["name"] == "Aaron Jones" for r in res2) == 2
    assert sherdog.search_fighter("  ", http=http2) == []


def test_sherdog_health_check():
    ok = sherdog.health_check(http=FakeHttp(_sherdog_routes()))
    assert ok.status == "ok"
    down = sherdog.health_check(http=FakeHttp([]))
    assert down.status == "down"


# ============================================================================ UFCStats direct
def test_ufcstats_challenge_detected_not_bypassed():
    html = text("ufcstats/challenge_page.html")
    assert ufcstats_direct.is_challenge_page(html) and ufcstats_direct.is_challenge_page(html.encode("utf-8"))
    with pytest.raises(BlockedError, match="intentionally NOT bypassed"):
        ufcstats_direct.parse_upcoming_events_html(html)
    assert not ufcstats_direct.is_challenge_page(text("ufcstats/direct_upcoming_events.html"))


def test_ufcstats_parse_upcoming():
    events = ufcstats_direct.parse_upcoming_events_html(text("ufcstats/direct_upcoming_events.html"))
    assert [e["name"] for e in events][:2] == ["UFC 334: Gane vs. Hokit", "UFC Fight Night: Procházka vs. Stirling"]
    first = events[0]
    assert first["date"] == "2026-11-14" and first["status"] == "scheduled" and first["source"] == "ufcstats"
    assert first["country"] == "United States" and first["city"] == "New York"
    assert events[1]["country"] == "Qatar" and events[3]["region"] == "Nevada"
    assert all(e["ufcstats_id"] for e in events)
    with pytest.raises(ParseError):
        ufcstats_direct.parse_upcoming_events_html("<html>nothing</html>")
    with pytest.raises(ParseError):
        ufcstats_direct.parse_upcoming_events_html('<table class="b-statistics__table"><tr class="b-statistics__table-row"><td>x</td></tr></table>')


def test_ufcstats_health_blocked_by_challenge(tmp_settings):
    body = (FIX / "ufcstats" / "challenge_page.html").read_bytes()

    def handler(request):
        return httpx.Response(200, content=body, headers={"content-type": "text/html"})

    h = ufcstats_direct.health_check(http=mock_client("ufcstats_direct", handler))
    assert h.status == "blocked" and h.details["challenge"] is True
    assert "intentionally NOT bypassed" in h.message


def test_ufcstats_health_dns_failure(tmp_settings, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("[Errno -2] Name or service not known", request=request)

    def no_dns(*a, **kw):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(ufcstats_direct.socket, "getaddrinfo", no_dns)
    h = ufcstats_direct.health_check(http=mock_client("ufcstats_direct", handler))
    assert h.status == "down" and "DNS lookup for ufcstats.com failed" in h.message
    assert h.details["dns_ok"] is False


def test_ufcstats_health_ok_with_real_page(tmp_settings):
    body = (FIX / "ufcstats" / "direct_upcoming_events.html").read_bytes()

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-type": "text/html"})

    h = ufcstats_direct.health_check(http=mock_client("ufcstats_direct", handler))
    assert h.status == "ok" and h.details["events"] == 4


# ===================================================================================== review fixes
@pytest.mark.parametrize("payload", [
    [{"id": 5, "categoryName": "Flyweight", "fighters": []}],                      # non-string id
    [{"id": "flyweight", "categoryName": "Flyweight", "champion": "x", "fighters": []}],
    [{"id": "flyweight", "categoryName": "Flyweight", "fighters": ["Joshua Van"]}],  # fighter not an object
    [{"id": "flyweight", "categoryName": "Flyweight", "fighters": None}],
])
def test_octagon_malformed_items_raise_parse_error(payload):
    with pytest.raises(ParseError):
        octagon.parse_rankings(payload)


def test_ufcstats_duplicate_rows_are_dropped():
    html = text("ufcstats/direct_upcoming_events.html")
    first_row = html[html.index('<tr class="b-statistics__table-row">\n      <td'):html.index("</tr>", html.index("UFC 334")) + 5]
    doubled = html.replace(first_row, first_row + first_row, 1)
    assert doubled.count("UFC 334: Gane vs. Hokit") == 2
    events = ufcstats_direct.parse_upcoming_events_html(doubled)
    assert [e["name"] for e in events].count("UFC 334: Gane vs. Hokit") == 1 and len(events) == 4


def _first_names_listing(n_pages: int, per_page: int = 20, surname: str = "Jones", inject=None):
    """Synthetic fight-finder listing sorted by first name, as Sherdog serves it."""
    names = sorted(f"{a}{b}{c} {surname}".capitalize() for a in "abcdefghijklmnopqrstuvwxyz"
                   for b in "aeiou" for c in "lnr")
    if inject:
        names = sorted(names + list(inject), key=lambda x: sherdog._sort_key(x))
    names = names[: n_pages * per_page]
    pages = [names[i:i + per_page] for i in range(0, len(names), per_page)]

    def page_html(i: int) -> str:
        rows = "".join('<tr><td><img/></td><td><a href="/fighter/%s-%d">%s</a></td>'
                       "<td></td><td></td><td></td><td></td></tr>" % (nm.replace(" ", "-"), i * 100 + k, nm)
                       for k, nm in enumerate(pages[i - 1]))
        nxt = '<a href="fightfinder?page=x">Next &raquo;</a>' if i < len(pages) else ""
        return (f'<html><body><input id="SearchTxt" value="q"/><table class="fightfinder_result">'
                f'<tr class="table_head"><td>Name</td></tr>{rows}</table>'
                f'<span class="pagination">{nxt}</span></body></html>')

    class Listing(FakeHttp):
        def get(self, url, params=None, **kw):
            params = dict(params or {})
            self.calls.append((url, params))
            page = int(params.get("page", 1))
            body = page_html(page) if 1 <= page <= len(pages) else \
                '<html><body><input id="SearchTxt" value="q"/></body></html>'   # past the end: no table
            return FetchResult(url=url, status=200, content=body.encode("utf-8"),
                               headers={"content-type": "text/html; charset=UTF-8"}, fetched_at="2026-11-09T03:00:00Z")

    return Listing([]), pages


def test_sherdog_search_reaches_late_first_names_on_common_surnames():
    # 'Jon Jones' sits on page 8 of 16; the old linear scan (3 pages) never got past 'C...'
    http, pages = _first_names_listing(16, inject=["Jon Jones"])
    target_page = next(i + 1 for i, p in enumerate(pages) if "Jon Jones" in p)
    assert target_page > 3
    res = sherdog.search_fighter("Jon Jones", http=http)
    assert "Jon Jones" in [r["name"] for r in res]
    assert len(http.calls) <= sherdog.MAX_SEARCH_PAGES
    # the first name is fully covered even if it spans a page boundary
    jon = [r for r in res if sherdog._sort_key(r["name"]) == "jon"]
    assert len(jon) == sum(sherdog._sort_key(n) == "jon" for p in pages for n in p)


def test_sherdog_search_absent_name_and_short_listing():
    http, pages = _first_names_listing(16)
    res = sherdog.search_fighter("Jzzz Jones", http=http)      # between pages, not listed
    assert not any(r["name"] == "Jzzz Jones" for r in res) and len(http.calls) <= sherdog.MAX_SEARCH_PAGES
    http2, _ = _first_names_listing(3)
    sherdog.search_fighter("Zuzu Jones", http=http2)            # past the end of a 3-page listing
    assert [c[1].get("page", 1) for c in http2.calls] == [1, 2, 4, 3]   # probe, overshoot, bisect


def test_sherdog_sort_key_matches_observed_order():
    observed = [r["name"] for r in sherdog.parse_search_html(text("sherdog/search_jon_jones_page1.html"))["results"]]
    keys = [sherdog._sort_key(n) for n in observed]
    assert keys == sorted(keys)


def test_sherdog_lookup_accepts_timestamp_dob():
    pages = [
        (lambda u, p: u.endswith("Alex-Pereira-224511"), _fighter_page("Alex Pereira", "Brazil", "Jul 7, 1987")),
        (lambda u, p: u.endswith("Alex-Pereira-442032"), _fighter_page("Alex Pereira", "Brazil", "Jan 2, 1999")),
        (lambda u, p: u.endswith("Alex-Pereira-231743"), _fighter_page("Alex Pereira", "Portugal", "N/A")),
    ]
    rec = sherdog.lookup_nationality("Alex Pereira", dob="1987-07-07T00:00:00", http=FakeHttp(_sherdog_routes(pages)))
    assert rec is not None and rec["url"].endswith("224511") and rec["matched_by"] == "name+dob"


# ===================================================================================== live (opt-in)
_LIVE = pytest.mark.skipif(__import__("os").environ.get("UFCP_NETWORK_TESTS") != "1",
                           reason="live network test; set UFCP_NETWORK_TESTS=1 to run")


@pytest.mark.network
@_LIVE
def test_live_health_checks_never_raise(tmp_settings):
    """Each adapter answers its health check with a status from the shared vocabulary.

    Expected from the development sandbox (2026-11-09): octagon 'stale' (no stored Wikipedia
    snapshot), ufc.com 'ok' or 'blocked' (CDN 403 varies by network), sherdog 'ok',
    ufcstats_direct 'down' (DNS) or 'blocked' (proof-of-work challenge).
    """
    allowed = {"ok", "degraded", "stale", "blocked", "down"}
    for mod in (octagon, ufc_com, sherdog, ufcstats_direct):
        h = mod.health_check()
        assert h.status in allowed, (mod.__name__, h.status, h.message)
        assert h.message
    h = ufcstats_direct.health_check()
    assert h.status in ("down", "blocked", "ok")
    if h.status == "blocked":
        assert "not bypassed" in h.message.lower()
