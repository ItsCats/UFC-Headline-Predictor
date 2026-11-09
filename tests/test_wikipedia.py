"""Offline tests for the Wikipedia source (``sources/wikipedia.py`` + ``sources/wiki_parsers.py``).

Fixtures are real wikitext revisions / API responses captured from en.wikipedia.org and
wikimedia.org (Nov 2026). Network calls are simulated with ``httpx.MockTransport`` so the
real :class:`~ufcpredictor.http.HttpClient` (cache, error handling) is exercised.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import httpx
import pytest

from ufcpredictor import config, db
from ufcpredictor.errors import ParseError
from ufcpredictor.http import HttpClient
from ufcpredictor.ingest.normalize import DIVISIONS
from ufcpredictor.sources import wiki_parsers as P
from ufcpredictor.sources import wikipedia as W

FIX = Path(__file__).parent / "fixtures" / "wikipedia"


def text(rel: str) -> str:
    with open(FIX / rel, encoding="utf-8") as f:
        return f.read()


RANKING_FIXTURES = sorted(
    [p.relative_to(FIX).as_posix() for p in FIX.glob("rankings_*.wikitext")]
    + [p.relative_to(FIX).as_posix() for p in (FIX / "history").glob("rankings_*.wikitext")]
)
_PARSED: dict[str, list[dict]] = {}


def ranks(rel: str) -> list[dict]:
    if rel not in _PARSED:
        _PARSED[rel] = P.parse_rankings_wikitext(text(rel))
    return _PARSED[rel]


def champions(entries, system=None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for e in entries:
        if e["rank"] == 0 and e.get("system") == system:
            out.setdefault(e["division"], []).append(("interim:" if e["is_interim"] else "") + e["fighter_name"])
    return out


def find(entries, name, division=None, system="any"):
    hits = [e for e in entries if e["fighter_name"] == name and (division is None or e["division"] == division)
            and (system == "any" or e.get("system") == system)]
    assert hits, f"{name} not found"
    return hits[0]


# ============================================================================ rankings parser
def test_have_enough_historical_fixtures():
    assert len(RANKING_FIXTURES) >= 15


@pytest.mark.parametrize("rel", RANKING_FIXTURES)
def test_every_historical_layout_parses_and_validates(rel):
    entries = ranks(rel)
    assert P.validate_rankings(entries) == [], rel
    keys = {"division", "rank", "is_champion", "is_interim", "fighter_name", "wiki_title", "nationality",
            "record_text", "next_fight_event", "next_fight_opponent", "note", "system"}
    for e in entries:
        assert keys <= set(e)
        assert e["division"] in DIVISIONS or e["division"] in ("P4P", "Women's P4P")
        assert 0 <= e["rank"] <= 15
        assert e["is_champion"] == (e["rank"] == 0)
        assert not e["is_interim"] or e["is_champion"]
        assert e["fighter_name"] and not any(c in e["fighter_name"] for c in "[]{}|<>=")
    by_div = Counter((e["system"], e["division"]) for e in entries)
    weight = {k: v for k, v in by_div.items() if k[1] in DIVISIONS}
    assert len({d for _, d in weight}) >= 10
    # every men's division is a full 15-man list (+ champion) in all eras except the 2019 flyweight wind-down
    full = [k for k, v in weight.items() if v >= 15]
    assert len(full) >= len(weight) - 2, (rel, weight)


def test_2018_03_champions_match_history():
    e = ranks("history/rankings_2018-03-15_rev830069556.wikitext")
    assert champions(e) == {
        "Heavyweight": ["Stipe Miocic"],
        "Light Heavyweight": ["Daniel Cormier"],
        "Middleweight": ["Robert Whittaker"],          # GSP had vacated
        "Welterweight": ["Tyron Woodley"],
        "Lightweight": ["Conor McGregor", "interim:Tony Ferguson"],   # Khabib not champion yet
        "Featherweight": ["Max Holloway"],
        "Bantamweight": ["T.J. Dillashaw"],
        "Flyweight": ["Demetrious Johnson"],
        "Women's Featherweight": ["Cris Cyborg"],
        "Women's Bantamweight": ["Amanda Nunes"],
        "Women's Flyweight": ["Nicco Montaño"],
        "Women's Strawweight": ["Rose Namajunas"],
    }
    assert "Khabib Nurmagomedov" in {x["fighter_name"] for x in e if x["division"] == "Lightweight" and x["rank"] > 0}


def test_2017_layout_champion_line_and_unflagged_rows():
    e = ranks("history/rankings_2017-09-15_rev800742843.wikitext")
    ch = champions(e)
    assert ch["Middleweight"] == ["Michael Bisping"] and ch["Lightweight"] == ["Conor McGregor"]
    cormier = find(e, "Daniel Cormier", "Light Heavyweight")
    assert cormier["rank"] == 0 and cormier["record_text"] == "19–1 (1)"
    # this revision has no flag icons at all -> nationality unknown, never guessed
    assert all(x["nationality"] is None for x in e)
    # LHW #15 is "{{n/a}}" in the source: 14 contenders, not a fabricated 15th
    assert max(x["rank"] for x in e if x["division"] == "Light Heavyweight") == 14


def test_interim_champions_and_vacancies():
    assert champions(ranks("history/rankings_2022-01-15_rev1065913373.wikitext"))["Heavyweight"] == [
        "Francis Ngannou", "interim:Ciryl Gane"]
    assert champions(ranks("history/rankings_2022-01-15_rev1065913373.wikitext"))["Bantamweight"] == [
        "Aljamain Sterling", "interim:Petr Yan"]
    assert champions(ranks("history/rankings_2024-06-15_rev1229205533.wikitext"))["Heavyweight"] == [
        "Jon Jones", "interim:Tom Aspinall"]
    # May 2020: Cejudo retired -> both of his divisions vacant
    ch2020 = champions(ranks("rankings_2020.wikitext"))
    assert "Bantamweight" not in ch2020 and "Flyweight" not in ch2020
    # Sept 2022: Oliveira stripped after missing weight -> lightweight vacant
    assert "Lightweight" not in champions(ranks("history/rankings_2022-09-15_rev1110351907.wikitext"))
    for rel in RANKING_FIXTURES:
        for div, names in champions(ranks(rel)).items():
            assert len(names) <= 2 and sum(not n.startswith("interim:") for n in names) <= 1, (rel, div)


def test_ties_are_kept():
    e = [x for x in ranks("rankings_2018.wikitext") if x["division"] == "Light Heavyweight"]
    at2 = sorted(x["fighter_name"] for x in e if x["rank"] == 2)
    assert at2 == ["Glover Teixeira", "Volkan Oezdemir"]
    assert not any(x["rank"] == 3 for x in e)   # tie at 2 -> next is 4
    assert sorted(x["fighter_name"] for x in e if x["rank"] == 8) == ["Corey Anderson", "Ilir Latifi"]
    # rowspan tie in the 2023 layout ("! rowspan=2 | 14")
    wbw = [x for x in ranks("rankings_2023.wikitext") if x["division"] == "Women's Bantamweight" and x["rank"] == 14]
    assert sorted(x["fighter_name"] for x in wbw) == ["Chelsea Chandler", "Josiane Nunes"]


def test_2026_meta_and_media_systems():
    e = ranks("rankings_2026-11.wikitext")
    systems = Counter(x["system"] for x in e)
    assert set(systems) == {"meta", "media"}
    meta, media = champions(e, "meta"), champions(e, "media")
    assert meta["Heavyweight"] == ["Ciryl Gane"] and media["Heavyweight"] == ["Ciryl Gane"]
    assert meta["Women's Flyweight"] == ["Natália Silva"]
    assert len(meta) == 11 and len(media) == 11
    # P4P lists only exist in the media rankings
    assert {x["division"] for x in e if x["system"] == "meta"} <= set(DIVISIONS)
    assert {"P4P", "Women's P4P"} <= {x["division"] for x in e if x["system"] == "media"}
    assert "Women's Featherweight" not in {x["division"] for x in e}


def test_2026_row_details():
    e = ranks("rankings_2026-11.wikitext")
    gane = find(e, "Ciryl Gane", "Heavyweight", "meta")
    assert gane["nationality"] == "France" and gane["wiki_title"] == "Ciryl Gane"
    assert gane["record_text"] == "14–2 (1 NC)"
    assert (gane["next_fight_event"], gane["next_fight_opponent"], gane["note"]) == ("UFC 334", "Josh Hokit", None)
    asp = find(e, "Tom Aspinall", "Heavyweight", "meta")
    assert asp["note"] == "(March 7, 2026) – Eye surgery"
    assert asp["next_fight_event"] is None and asp["next_fight_opponent"] is None
    assert asp["nationality"] == "United Kingdom"
    # event without an article yet (plain text) is still the event, not a note
    pyfer = find(e, "Joe Pyfer", "Middleweight", "meta")
    assert (pyfer["next_fight_event"], pyfer["next_fight_opponent"], pyfer["note"]) == (
        "UFC Fight Night 298", "Bo Nickal", None)
    assert find(e, "Serghei Spivac", "Heavyweight", "meta")["nationality"] == "Moldova"


def test_2021_single_next_fight_column():
    e = ranks("history/rankings_2021-06-15_rev1028759089.wikitext")
    volk = find(e, "Ciryl Gane", "Heavyweight")
    assert (volk["next_fight_event"], volk["next_fight_opponent"]) == ("UFC Fight Night 190", "Alexander Volkov")
    v = find(e, "Alexander Volkanovski", "P4P")
    assert (v["next_fight_event"], v["next_fight_opponent"], v["note"]) == ("UFC 266", "Brian Ortega", None)
    d = find(e, "Mackenzie Dern", "Women's P4P")
    assert (d["next_fight_event"], d["next_fight_opponent"], d["note"]) == (None, "Marina Rodriguez", None)


def test_wiki_title_keeps_disambiguation_but_display_name_does_not():
    e = ranks("rankings_2018.wikitext")
    ca = find(e, "Corey Anderson", "Light Heavyweight")
    assert ca["wiki_title"] == "Corey Anderson (fighter)"


def test_flag_code_mapping(caplog):
    e18 = ranks("history/rankings_2018-03-15_rev830069556.wikitext")
    assert find(e18, "Volkan Oezdemir", "Light Heavyweight")["nationality"] == "Switzerland"   # {{flagicon|SWI}}
    assert find(e18, "Mirsad Bektić")["nationality"] == "Bosnia and Herzegovina"           # [[File:Flag of ...svg]]
    # {{flagicon|}} left empty on purpose by editors -> unknown
    assert find(ranks("rankings_2023.wikitext"), "Nikita Krylov")["nationality"] is None
    # a code we cannot map is None and logged with the raw code (never guessed)
    caplog.set_level(logging.DEBUG, logger="ufcpredictor")
    assert P.nationality_from_flags(["XYZQ"], "Some Fighter") is None
    assert "XYZQ" in caplog.text
    assert P.nationality_from_flags(["IRE"]) == "Ireland"
    assert P.nationality_from_flags(["ENG"]) == "United Kingdom"
    assert P.nationality_from_flags(["NED"]) == "Netherlands"
    assert P.nationality_from_flags(["RSA"]) == "South Africa"
    assert P.nationality_from_flags(["JAP"]) == "Japan"


def test_rankings_labels():
    assert P.parse_rankings_label(text("rankings_2026-11.wikitext")) == "Rankings released on November 3, 2026"
    assert P.parse_rankings_label(text("rankings_2023.wikitext")) == "Rankings updated on May 23, 2023"
    assert P.rankings_label_date(P.parse_rankings_label(text("rankings_2018.wikitext"))) == "2018-01-29"
    assert P.parse_rankings_label("no date here") is None


def test_validate_rankings_rejects_garbage():
    good = ranks("rankings_2023.wikitext")
    assert P.validate_rankings([]) == ["no ranking entries parsed"]
    few = [x for x in good if x["division"] in ("Heavyweight", "Lightweight", "Flyweight")]
    assert any("weight divisions" in p for p in P.validate_rankings(few))
    hw = next(x for x in good if x["division"] == "Heavyweight" and x["rank"] == 3)
    extra = good + [dict(hw, rank=0, is_champion=True, fighter_name=f"Fake {i}") for i in range(2)]
    probs = P.validate_rankings(extra)
    assert any("3 champions" in p for p in probs) and any("undisputed" in p for p in probs)
    p4p = next(x for x in good if x["division"] == "P4P")
    assert any("pound-for-pound" in p for p in P.validate_rankings(good + [dict(p4p, rank=0, is_champion=True)]))
    markup = good + [dict(good[3], fighter_name="[[Broken")]
    assert any("markup" in p for p in P.validate_rankings(markup))
    truncated = text("rankings_2023.wikitext")[:12000]
    assert P.validate_rankings(P.parse_rankings_wikitext(truncated))


@pytest.mark.parametrize("bad", ["", "   ", "Just some prose.\n== History ==\nNothing here."])
def test_parse_rankings_raises_on_pages_without_tables(bad):
    with pytest.raises(ParseError):
        P.parse_rankings_wikitext(bad)


def test_synthetic_layout_variants():
    wt = """
== Heavyweight ==
{| class="wikitable"
! Rank !! ISO !! Fighter !! Record
|-
! style="background:gold" | {{Tooltip|C|Champion}}
| {{flagicon|IRE}} || [[Paddy Example|Paddy]] || 10–0
|-
! {{Tooltip|IC|Interim Champion}}
| {{flagicon|RSA}} || [[Some Body (fighter)]]<ref>ref text [[Not A Fighter]]</ref> || 9–1
|-
! rowspan=2 | 1
| {{flagicon|NED}} || [[A One]] {{fluc|1}} || 8–1
|-
| {{flagicon|SUI}} || [[B One]] {{steady}} || 7–1
|-
! 3
| {{flagicon|ZZZ}} || [[C Three]] || 6–1
|}
"""
    e = P.parse_rankings_wikitext(wt)
    got = [(x["rank"], x["fighter_name"], x["wiki_title"], x["nationality"], x["is_interim"], x["record_text"]) for x in e]
    assert got == [
        (0, "Paddy", "Paddy Example", "Ireland", False, "10–0"),
        (0, "Some Body", "Some Body (fighter)", "South Africa", True, "9–1"),
        (1, "A One", "A One", "Netherlands", False, "8–1"),
        (1, "B One", "B One", "Switzerland", False, "7–1"),
        (3, "C Three", "C Three", None, False, "6–1"),
    ]
    assert all(x["division"] == "Heavyweight" and x["system"] is None for x in e)


def test_render_and_helpers():
    assert P.render_text("{{Tooltip|C|Champion}}") == "C"
    assert P.render_text("[[Jon Jones|Jones]] {{fluc|2}}<ref>x</ref>") == "Jones"
    assert P.render_text(P.strip_refs_and_comments("A<ref name=x/>B<!-- c -->C<ref>[[D]]</ref>")) == "ABC"
    assert P.strict_date("November 14, 2026") == "2026-11-14"
    assert P.strict_date("14 November 2026") == "2026-11-14"
    assert P.strict_date("November 2026") is None          # never fills in a missing day
    assert P.cell_date("{{dts|2027|Feb|7}}") == "2027-02-07"
    assert P._parse_rank("'''C'''") == (0, True, False)
    assert P._parse_rank("IC") == (0, True, True)
    assert P._parse_rank("5 (T)") == (5, False, False)
    assert P._parse_rank("NR")[0] is None


def test_table_grid_expands_rowspan_and_colspan():
    tb = P.parse_tables("{|\n! A !! B !! C\n|-\n| rowspan=2 | x || y || z\n|-\n| colspan=2 | w\n|}")[0]
    g = P.table_grid(tb)
    assert g.labels == ["a", "b", "c"]
    assert [[c.text if c else None for c in r] for r in g.rows] == [["x", "y", "z"], ["x", "w", "w"]]
    assert g.origin == [[True, True, True], [False, True, False]]


# ============================================================================ events list
@pytest.fixture(scope="module")
def events():
    return P.parse_events_list(text("list_of_ufc_events_2026-11.wikitext"))


def test_events_list_scheduled(events):
    sch = events["scheduled"]
    assert len(sch) == 8
    names = [e["name"] for e in sch]
    assert "UFC 334: Gane vs. Hokit" in names and "UFC 336: Van vs. Kape" in names
    u334 = next(e for e in sch if e["name"].startswith("UFC 334"))
    assert u334 == {
        "name": "UFC 334: Gane vs. Hokit", "wiki_title": "UFC 334", "espn_id": None, "date": "2026-11-14",
        "venue": "Madison Square Garden", "location_raw": "New York City, New York, U.S.", "city": "New York City",
        "region": "New York", "country": "United States", "status": "scheduled", "source": "wikipedia",
    }
    fn297 = next(e for e in sch if e["name"] == "UFC Fight Night 297")
    assert fn297["venue"] is None and fn297["country"] is None and fn297["date"] == "2027-01-23"


def test_events_list_past_and_rowspan(events):
    past = events["past"]
    assert len(past) >= 800
    assert past[-1]["name"] == "UFC 1: The Beginning" and past[-1]["date"] == "1993-11-12"
    assert all(e["date"] for e in past)
    dates = [e["date"] for e in past]
    assert dates == sorted(dates, reverse=True)
    # venue + location of the Moicano vs. Nolan row come from the rowspan cell above it
    mn = next(e for e in past if e["name"] == "UFC Fight Night: Moicano vs. Nolan")
    assert mn["venue"] == "Meta Apex" and mn["city"] == "Las Vegas" and mn["country"] == "United States"
    st = Counter(e["status"] for e in past)
    assert st["cancelled"] >= 5 and st["completed"] >= 790
    assert any(e["name"] == "UFC 233: Cejudo vs. Dillashaw" and e["status"] == "cancelled" for e in past)
    assert all(e["country"] for e in past)


def test_events_list_raises_on_unknown_layout():
    with pytest.raises(ParseError):
        P.parse_events_list("== Something ==\nno tables")


# ============================================================================ event cards
def card(name: str):
    rel = next(p for p in (FIX / "events").glob(f"{name}_rev*.wikitext"))
    return P.parse_event_card(text(f"events/{rel.name}"))


def test_card_completed_event_ufc_300():
    b = card("UFC_300")
    assert len(b) == 13
    assert [x["bout_order"] for x in b] == list(range(13))
    main = b[0]
    assert main["is_main_event"] and sum(x["is_main_event"] for x in b) == 1
    assert (main["fighter1_name"], main["fighter2_name"], main["winner_name"]) == (
        "Alex Pereira", "Jamahal Hill", "Alex Pereira")
    assert main["weight_class"] == "Light Heavyweight" and main["is_title_bout"] is True
    assert main["fighter1_ref"]["wiki_title"] == "Alex Pereira" and not main["is_tba"]
    assert b[1]["fighter1_name"] == "Zhang Weili" and b[1]["is_title_bout"] is True
    bmf = b[2]
    assert (bmf["fighter1_name"], bmf["fighter2_name"]) == ("Max Holloway", "Justin Gaethje")
    assert bmf["is_title_bout"] is False      # symbolic BMF belt is not a UFC championship
    assert b[8]["fighter1_ref"]["wiki_title"] == "Diego Lopes (fighter)"


def test_card_scheduled_event_ufc_334():
    b = card("UFC_334")
    assert (b[0]["fighter1_name"], b[0]["fighter2_name"]) == ("Ciryl Gane", "Josh Hokit")
    assert b[0]["is_main_event"] and b[0]["weight_class"] == "Heavyweight" and b[0]["winner_name"] is None
    assert (b[1]["fighter1_name"], b[1]["fighter2_name"]) == ("Kayla Harrison", "Amanda Nunes")
    ann = [x for x in b if x["section"] == "announced"]
    assert [(x["fighter1_name"], x["fighter2_name"]) for x in ann] == [("Juan Díaz", "Alateng Heili")]
    assert ann[0]["bout_order"] == len(b) - 1


def test_card_with_announced_bouts_and_tba():
    b = card("UFC_335")
    assert (b[0]["fighter1_name"], b[0]["fighter2_name"], b[0]["is_main_event"]) == (
        "Charles Oliveira", "Diego Lopes", True)
    tba = [x for x in b if x["is_tba"]]
    assert len(tba) == 1 and tba[0]["fighter1_name"] == "Carli Judice"
    assert len({frozenset((x["fighter1_name"], x["fighter2_name"])) for x in b}) == len(b)  # no duplicates
    b336 = card("UFC_336")
    assert (b336[0]["fighter1_name"], b336[0]["fighter2_name"]) == ("Joshua Van", "Manel Kape")
    assert b336[1]["is_title_bout"] is True   # interim welterweight title


def test_card_not_yet_announced_is_empty():
    assert card("UFC_Fight_Night_296") == []


def test_card_fight_night_completed():
    b = card("UFC_Fight_Night_Cortes_Acosta_vs_Walker")
    assert b[0]["is_main_event"] and {b[0]["fighter1_name"], b[0]["fighter2_name"]} == {
        "Johnny Walker", "Waldo Cortes-Acosta"}
    assert b[0]["winner_name"] == "Johnny Walker"
    assert all(x["winner_name"] in (x["fighter1_name"], x["fighter2_name"]) for x in b)


def test_card_from_background_prose():
    wt = ("{{Infobox MMA event|name=UFC 999}}\n==Background==\n"
          "A lightweight bout between [[Fighter One]] and [[Fighter Two (fighter)|Fighter Two]] is expected to "
          "headline the event.\n==Announced bouts==\n* Bantamweight bout: [[X Y]] vs. Z W\n")
    b = P.parse_event_card(wt)
    assert (b[0]["fighter1_name"], b[0]["fighter2_name"], b[0]["is_main_event"]) == ("Fighter One", "Fighter Two", True)
    assert b[0]["fighter2_ref"]["wiki_title"] == "Fighter Two (fighter)" and b[0]["weight_class"] == "Lightweight"
    assert (b[1]["fighter1_name"], b[1]["fighter2_name"], b[1]["is_main_event"]) == ("X Y", "Z W", False)


# ============================================================================ pageviews parser
def test_parse_pageviews_json():
    data = json.loads(text("api/pageviews_jon_jones_2024H1.json"))
    pv = P.parse_pageviews_json(data)
    assert pv[0] == {"month": "2024-01", "views": 231574} and len(pv) == 6
    with pytest.raises(ParseError):
        P.parse_pageviews_json({"type": "error"})
    with pytest.raises(ParseError):
        P.parse_pageviews_json({"items": [{"timestamp": "2024", "views": -1}]})


# ============================================================================ client (mocked network)
@pytest.fixture()
def tmp_settings(tmp_path):
    old = config.get_settings()
    config.configure(data_dir=tmp_path)
    db.init_db()
    yield tmp_path
    config.configure(data_dir=old.data_dir)


# a fake revision history of "UFC rankings": (timestamp, revid, fixture or raw text)
HISTORY = [
    ("2018-03-12T15:31:43Z", 830069556, "history/rankings_2018-03-15_rev830069556.wikitext"),
    ("2020-01-14T10:00:00Z", 935907865, "history/rankings_2020-01-15_rev935907865.wikitext"),
    ("2021-02-01T00:00:00Z", 999000001, "RAW:== Heavyweight ==\n{|\n! Rank !! Fighter\n|-\n| C || [[Vandal]]\n|}"),
    ("2026-11-05T08:00:00Z", 1384545176, "rankings_2026-11.wikitext"),
]


class FakeWiki:
    """Minimal MediaWiki Action API + pageviews REST API, served through httpx.MockTransport."""

    def __init__(self, history=HISTORY, page_size=2):
        self.history = history
        self.page_size = page_size
        self.requests: list[dict] = []
        self.content_requests: list[str] = []
        self.pageview_paths: list[str] = []

    def _content(self, ref: str) -> str:
        return ref[4:] if ref.startswith("RAW:") else text(ref)

    def _rev(self, ts, revid, ref, content: bool):
        r = {"revid": revid, "parentid": revid - 1, "timestamp": ts}
        if content:
            r["slots"] = {"main": {"contentmodel": "wikitext", "content": self._content(ref)}}
        return r

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = urlsplit(str(request.url))
        if url.netloc == "wikimedia.org":
            self.pageview_paths.append(url.path)
            if "Nonexistent" in url.path:
                return httpx.Response(404, json={"type": "https://mediawiki.org/wiki/HyperSwitch/errors/not_found"})
            return httpx.Response(200, content=text("api/pageviews_jon_jones_2024H1.json").encode("utf-8"),
                                  headers={"content-type": "application/json"})
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        self.requests.append(q)
        assert q["format"] == "json" and q["formatversion"] == "2" and q["maxlag"] == "5"
        if q.get("prop") == "description|pageprops":
            return httpx.Response(200, content=text("api/resolve_titles.json").encode("utf-8"))
        if q.get("prop") != "revisions":
            return httpx.Response(200, json={"error": {"code": "badvalue", "info": "unsupported"}})
        page = {"pageid": 1, "ns": 0, "title": W.RANKINGS_TITLE}
        if "revids" in q:
            self.content_requests.append(q["revids"])
            wanted = set(q["revids"].split("|"))          # the real API accepts several ids per request
            hit = [h for h in self.history if str(h[1]) in wanted]
            page["revisions"] = [self._rev(*h, content=True) for h in hit]
            return httpx.Response(200, json={"query": {"pages": [page]}})
        if q.get("titles") not in (W.RANKINGS_TITLE, W.EVENTS_TITLE):
            return httpx.Response(200, json={"query": {"pages": [{"ns": 0, "title": q.get("titles"), "missing": True}]}})
        content = "content" in q.get("rvprop", "")
        if q.get("rvlimit") == "max":
            revs = [h for h in self.history if not q.get("rvend") or h[0] <= q["rvend"]]
            start = int(q.get("rvcontinue", 0))
            chunk = revs[start:start + self.page_size]
            body = {"query": {"pages": [{**page, "revisions": [self._rev(*h, content=False) for h in chunk]}]}}
            if start + self.page_size < len(revs):
                body["continue"] = {"rvcontinue": str(start + self.page_size), "continue": "||"}
            return httpx.Response(200, json=body)
        if "rvstart" in q:   # latest revision <= rvstart
            older = [h for h in self.history if h[0] <= q["rvstart"]]
            page["revisions"] = [self._rev(*older[-1], content=content)] if older else []
            return httpx.Response(200, json={"query": {"pages": [page]}})
        if q.get("titles") == W.EVENTS_TITLE:
            page = {**page, "title": W.EVENTS_TITLE, "revisions": [
                {"revid": 5, "timestamp": "2026-11-08T00:00:00Z",
                 "slots": {"main": {"content": text("list_of_ufc_events_2026-11.wikitext")}}}]}
            return httpx.Response(200, json={"query": {"pages": [page]}})
        page["revisions"] = [self._rev(*self.history[-1], content=True)]
        return httpx.Response(200, json={"query": {"pages": [page]}})


_N_CACHES = [0]


def mk_http(handler, source="wikipedia", **kw) -> HttpClient:
    """HttpClient on a mock transport with its own (fresh) response cache file."""
    _N_CACHES[0] += 1
    cache = config.get_settings().data_dir / f"http_cache_{_N_CACHES[0]}.sqlite3"
    kw.setdefault("max_retries", 0)
    return HttpClient(source, min_interval=0, respect_robots=False, transport=httpx.MockTransport(handler),
                      cache_path=cache, **kw)


def make_client(fake: FakeWiki) -> W.WikipediaClient:
    return W.WikipediaClient(mk_http(fake.handler), mk_http(fake.handler, "wikimedia_pageviews"))


def test_current_wikitext_and_revision_as_of(tmp_settings):
    fake = FakeWiki()
    c = make_client(fake)
    cur = c.current_wikitext(W.RANKINGS_TITLE)
    assert cur["revid"] == 1384545176 and "Meta rankings" in cur["wikitext"]
    rev = c.revision_as_of(W.RANKINGS_TITLE, "2019-06-01")
    assert rev["revid"] == 830069556 and rev["timestamp"] == "2018-03-12T15:31:43Z"
    assert c.revision_as_of(W.RANKINGS_TITLE, "2010-01-01") is None
    with pytest.raises(Exception) as ei:
        c.current_wikitext("No Such Page")
    assert "does not exist" in str(ei.value)


def test_resolve_titles(tmp_settings):
    fake = FakeWiki()
    c = make_client(fake)
    names = ["Jon Jones", "jon jones", "Stipe Miočić", "Poatan", "Bones Jones", "Nonexistent Fighter Qwxyz",
             "Chris Duncan", "Alex Pereira", "Derrick Lewis", "Khabib", "Josh Hokit", "bad|name"]
    res = c.resolve_titles(names)
    assert res["Jon Jones"] == {"title": "Jon Jones", "description": "American mixed martial artist (born 1987)",
                                "is_mma": True}
    assert res["Stipe Miočić"]["title"] == "Stipe Miocic" and res["Stipe Miočić"]["is_mma"]
    assert res["Poatan"]["title"] == "Alex Pereira" and res["Poatan"]["is_mma"]
    assert res["Bones Jones"]["is_mma"] is False            # redirect to an album
    assert res["Chris Duncan"]["is_mma"] is False           # a baseball player, not the fighter
    assert res["jon jones"] is None                         # case-sensitive title is missing
    assert res["Nonexistent Fighter Qwxyz"] is None and res["bad|name"] is None
    assert res["Khabib"]["is_mma"] is False
    assert len(fake.requests) == 1
    # batching: <= 50 titles per request
    fake2 = FakeWiki()
    make_client(fake2).resolve_titles([f"Fighter {i}" for i in range(120)])
    sizes = [len(r["titles"].split("|")) for r in fake2.requests]
    assert sizes == [50, 50, 20] and all(r["redirects"] == "1" for r in fake2.requests)


def test_resolve_titles_disambiguation(tmp_settings):
    def handler(request):
        return httpx.Response(200, json={"query": {"pages": [
            {"ns": 0, "title": "John Smith", "pageprops": {"disambiguation": ""}, "description": "Topics"}]}})
    api = mk_http(handler)
    assert W.WikipediaClient(api, api).resolve_titles(["John Smith"]) == {"John Smith": None}


def test_pageviews_monthly(tmp_settings):
    fake = FakeWiki()
    c = make_client(fake)
    pv = c.pageviews_monthly("Jiří Procházka", "2024-01", "2024-06")
    assert pv[0] == {"month": "2024-01", "views": 231574} and len(pv) == 6
    assert fake.pageview_paths[-1] == ("/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                                       "Ji%C5%99%C3%AD_Proch%C3%A1zka/monthly/2024010100/2024060100")
    assert c.pageviews_monthly("Nonexistent Fighter", "2024-01", "2024-06") is None
    c.pageviews_monthly("AC/DC (fighter)", "2010-01", "2015-08")
    assert "/AC%2FDC_%28fighter%29/monthly/2015070100/2015080100" in fake.pageview_paths[-1]   # clamped to 2015-07
    assert c.pageviews_monthly("X", "2024-05", "2024-01") == []
    with pytest.raises(ValueError):
        c.pageviews_monthly("X", "May 2024", "2024-06")


def test_fetch_current_rankings_and_split(tmp_settings):
    c = make_client(FakeWiki())
    snap = W.fetch_current_rankings(c)
    assert snap["source"] == "wikipedia" and snap["revision_id"] == "1384545176"
    assert snap["published_at"] == "2026-11-05T08:00:00Z" and snap["system"] == "meta"
    assert snap["as_of_label"] == "Rankings released on November 3, 2026"
    parts = W.split_snapshot_by_system(snap)
    assert [(p["revision_id"], p["system"]) for p in parts] == [("1384545176", "meta"), ("1384545176:media", "media")]
    assert sum(len(p["entries"]) for p in parts) == len(snap["entries"])
    assert all(e["system"] == p["system"] for p in parts for e in p["entries"])


@pytest.mark.parametrize("n_dates", [3, 7])
def test_fetch_rankings_history_dedupes_and_skips_invalid(tmp_settings, n_dates):
    fake = FakeWiki()
    c = make_client(fake)
    dates = ["2018-03-15", "2018-06-01", "2021-03-01"] if n_dates == 3 else [
        "2015-01-01", "2018-03-15", "2018-06-01", "2019-12-31", "2020-02-01", "2021-03-01", "2026-11-09"]
    calls = []
    snaps = W.fetch_rankings_history(dates, client=c, progress=lambda i, n: calls.append((i, n)))
    # 2018-03-15 and 2018-06-01 map to the same revision -> fetched once
    requested = [rid for req in fake.content_requests for rid in req.split("|")]   # batched requests carry several ids
    assert Counter(requested)["830069556"] == 1
    assert "999000001" in requested                     # the vandalised revision was looked at ...
    ids = [s["revision_id"] for s in snaps]
    assert "999000001" not in ids                       # ... but skipped
    assert ids == (["830069556"] if n_dates == 3 else ["830069556", "935907865", "1384545176"])
    assert [s["published_at"] for s in snaps] == sorted(s["published_at"] for s in snaps)
    assert snaps[0]["system"] == "media" and snaps[0]["as_of_label"]
    assert calls[-1][0] == calls[-1][1] and calls[0][0] == 0
    issues = db.query("SELECT code, details FROM data_issues WHERE component='wikipedia'")
    assert [i["code"] for i in issues] == ["rankings_revision_invalid"]
    assert "999000001" in issues[0]["details"]
    if n_dates == 7:   # one revision index walk (paginated) instead of one lookup per date
        assert sum(1 for r in fake.requests if r.get("rvlimit") == "max") == 2
        # only the date before the indexed window (2015-01-01) needs a direct lookup
        assert [r["rvstart"] for r in fake.requests if r.get("rvlimit") == "1"] == ["2015-01-01T23:59:59Z"]


def test_fetch_rankings_history_truncated_index_falls_back(tmp_settings, monkeypatch):
    fake = FakeWiki(page_size=2)
    c = make_client(fake)
    orig = c.revision_index
    monkeypatch.setattr(c, "revision_index", lambda *a, **k: orig(*a, **{**k, "max_requests": 1}))
    dates = ["2018-04-01", "2019-01-01", "2020-06-01", "2022-01-01", "2026-11-09"]
    snaps = W.fetch_rankings_history(dates, client=c)
    assert c.last_index_truncated
    # dates beyond the truncated index are looked up individually -> the newest revision is found
    assert [s["revision_id"] for s in snaps] == ["830069556", "935907865", "1384545176"]
    assert {r["rvstart"][:10] for r in fake.requests if r.get("rvlimit") == "1"} == {
        "2020-06-01", "2022-01-01", "2026-11-09"}


def test_fetch_rankings_history_empty(tmp_settings):
    assert W.fetch_rankings_history([], client=make_client(FakeWiki())) == []


def test_fetch_scheduled_events_and_card(tmp_settings):
    c = make_client(FakeWiki())
    ev = W.fetch_scheduled_events(c)
    assert len(ev) == 8 and all(e["status"] == "scheduled" for e in ev)

    def handler(request):
        q = {k: v[0] for k, v in parse_qs(urlsplit(str(request.url)).query).items()}
        assert q["titles"] == "UFC 334" and q["redirects"] == "1"
        return httpx.Response(200, json={"query": {"pages": [{"title": "UFC 334", "revisions": [
            {"revid": 1384492107, "timestamp": "2026-11-08T00:00:00Z",
             "slots": {"main": {"content": text("events/UFC_334_rev1384492107.wikitext")}}}]}]}})
    bouts = W.fetch_event_card("UFC 334", W.WikipediaClient(mk_http(handler), mk_http(handler)))
    assert bouts[0]["is_main_event"] and bouts[0]["fighter1_name"] == "Ciryl Gane"


def test_api_error_and_maxlag(tmp_settings, monkeypatch):
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(200, json={"error": {"code": "maxlag", "info": "Waiting", "lag": 7}})
        return httpx.Response(200, json={"query": {"pages": [{"title": "T", "revisions": [
            {"revid": 1, "timestamp": "2026-01-01T00:00:00Z", "slots": {"main": {"content": "x"}}}]}]}})
    api = mk_http(handler)
    assert W.WikipediaClient(api, api).current_wikitext("T")["revid"] == 1 and state["n"] == 2

    def bad(request):
        return httpx.Response(200, json={"error": {"code": "readapidenied", "info": "no"}})
    api2 = mk_http(bad)
    with pytest.raises(Exception) as ei:
        W.WikipediaClient(api2, api2).current_wikitext("T")
    assert "readapidenied" in str(ei.value) and getattr(ei.value, "component", "") == "wikipedia"


def test_health_check_ok_and_never_raises(tmp_settings, monkeypatch):
    monkeypatch.setattr("ufcpredictor.http.time.sleep", lambda s: None)
    h = W.health_check(make_client(FakeWiki()))
    assert h.status in ("ok", "stale") and h.details["entries"] == 382 and h.source == "wikipedia"

    def down(request):
        raise httpx.ConnectError("no route to host")
    api = mk_http(down)
    h2 = W.health_check(W.WikipediaClient(api, api))
    assert h2.status == "down" and "no route" in h2.message

    def garbage(request):
        return httpx.Response(200, content=b"<html>oops</html>")
    api3 = mk_http(garbage)
    assert W.health_check(W.WikipediaClient(api3, api3)).status == "degraded"


# ============================================================================ live (opt-in)
@pytest.mark.network
@pytest.mark.skipif(os.environ.get("UFCP_NETWORK_TESTS") != "1", reason="set UFCP_NETWORK_TESTS=1 for live tests")
def test_live_current_rankings(tmp_settings):
    snap = W.fetch_current_rankings()
    assert W.validate_rankings(snap["entries"]) == []


# ============================================================================ review regressions
def test_opponent_flag_is_never_the_fighters_nationality():
    """2021 layout: the "Next fight" cell carries the *opponent's* flag. A ranked fighter whose own
    flag is missing must get nationality None, not the opponent's country."""
    src = text("history/rankings_2021-06-15_rev1028759089.wikitext")
    row = "| {{flagicon|AUS}} [[Alexander Volkanovski]]\n| align=center| 22–1"
    assert src.count(row) == 1
    entries = P.parse_rankings_wikitext(src.replace(row, "| [[Alexander Volkanovski]]\n| align=center| 22–1"))
    volk = find(entries, "Alexander Volkanovski", "P4P")
    assert volk["next_fight_opponent"] == "Brian Ortega"      # the row still parses ...
    assert volk["nationality"] is None                        # ... but Ortega's USA flag is not used
    # a flag in its own cell before the fighter cell is still read
    synthetic = ("== Heavyweight ==\n{|\n! Rank !! !! Fighter !! Next fight\n|-\n| C || {{flagicon|FRA}} || [[Ciryl Gane]] || "
                 "vs. {{flagicon|USA}} [[Josh Hokit]] ([[UFC 334]])\n|-\n| 1 || || [[Tom Aspinall]] || "
                 "vs. {{flagicon|USA}} [[Josh Hokit]] ([[UFC 334]])\n|}")
    got = {e["fighter_name"]: e["nationality"] for e in P.parse_rankings_wikitext(synthetic)}
    assert got == {"Ciryl Gane": "France", "Tom Aspinall": None}


def test_cached_api_error_is_not_reused(tmp_settings):
    """An API error arrives as HTTP 200 and is cached (revisions: forever); it must be re-requested."""
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(200, json={"error": {"code": "internal_api_error_DBQueryError", "info": "db"}})
        return httpx.Response(200, json={"query": {"pages": [{"title": "T", "revisions": [
            {"revid": 7, "timestamp": "2026-01-01T00:00:00Z", "slots": {"main": {"content": "x"}}}]}]}})
    api = mk_http(handler)
    c = W.WikipediaClient(api, api)
    with pytest.raises(Exception) as ei:
        c.revision_by_id(7)
    assert "internal_api_error_DBQueryError" in str(ei.value)
    assert c.revision_by_id(7)["revid"] == 7 and state["n"] == 2
    assert c.revision_by_id(7)["revid"] == 7 and state["n"] == 2       # the good answer is cached

    def not_object(request):
        return httpx.Response(200, json=["not", "an", "object"])
    api2 = mk_http(not_object)
    with pytest.raises(ParseError):
        W.WikipediaClient(api2, api2).current_wikitext("T")


@pytest.mark.parametrize("desc,expected", [
    ("American mixed martial artist (born 1987)", True),
    ("Brazilian MMA fighter", True),
    ("Russian professional fighter", True),
    ("Former UFC commentator", True),
    ("American firefighter and politician", False),
    ("Royal Air Force fighter pilot", False),
    ("Polish resistance fighter (1920–1944)", False),
    ("American baseball player (1981–2019)", False),
    (None, False),
    ("", False),
])
def test_is_mma_description(desc, expected):
    assert W._is_mma_description(desc) is expected


def test_title_batches_respect_url_budget():
    long_names = ["Абдул-Рахман Джанбулатович Магомедов-Хаджимурадов"] * 1 + [f"Ж{'ж' * 60} {i}" for i in range(60)]
    batches = W._title_batches(long_names)
    assert sum(len(b) for b in batches) == len(long_names)
    assert all(len(b) <= W.MAX_TITLES_PER_QUERY for b in batches)
    for b in batches:   # the percent-encoded "titles" value stays within the budget
        assert len(quote("|".join(b), safe="")) <= W.MAX_TITLES_URL_BYTES or len(b) == 1
    assert len(batches) > 2      # 61 names would be 2 batches by count alone
    assert W._title_batches([]) == [] and W._title_batches(["A"] * 120)[0] == ["A"] * 50


def test_pageviews_empty_title_is_none(tmp_settings):
    fake = FakeWiki()
    assert make_client(fake).pageviews_monthly("  ", "2024-01", "2024-02") is None
    assert fake.pageview_paths == []


SEVEN_DATES = ["2015-01-01", "2018-03-15", "2018-06-01", "2019-12-31", "2020-02-01", "2021-03-01", "2026-11-09"]


def _failing_revids(fake: FakeWiki, failure):
    """Wrap FakeWiki so that content requests (``revids=``) fail via ``failure(request)``."""
    def handler(request):
        if "revids=" in str(request.url):
            fake.content_requests.append("x")
            return failure(request)
        return fake.handler(request)
    return W.WikipediaClient(mk_http(handler), mk_http(handler, "wikimedia_pageviews"))


def test_fetch_rankings_history_stops_when_blocked(tmp_settings):
    fake = FakeWiki()
    c = _failing_revids(fake, lambda r: httpx.Response(403, content=b"Forbidden"))
    assert W.fetch_rankings_history(SEVEN_DATES, client=c) == []
    assert len(fake.content_requests) == 1                  # stopped at the first refusal
    codes = [i["code"] for i in db.query("SELECT code FROM data_issues WHERE component='wikipedia'")]
    assert codes == ["rankings_history_aborted"]


def test_fetch_rankings_history_stops_after_consecutive_network_failures(tmp_settings, monkeypatch):
    monkeypatch.setattr("ufcpredictor.http.time.sleep", lambda s: None)
    fake = FakeWiki()

    def down(request):
        raise httpx.ConnectError("connection reset")
    c = _failing_revids(fake, down)
    assert W.fetch_rankings_history(SEVEN_DATES, client=c) == []
    # 1 batched request + 3 individual fallbacks (4 revisions, gave up after 3 consecutive failures)
    assert len(fake.content_requests) == 1 + W.MAX_CONSECUTIVE_NETWORK_FAILURES
    codes = [i["code"] for i in db.query("SELECT code FROM data_issues WHERE component='wikipedia'")]
    assert codes.count("rankings_revision_unavailable") == 3 and codes[-1] == "rankings_history_aborted"


def test_fetch_rankings_history_deleted_revisions_do_not_abort(tmp_settings):
    # revisions 830069556, 935907865 and 999000001 are "deleted" (no revision returned): the backfill
    # must carry on (a missing revision is not an outage) and still return the last one
    keep = [h for h in HISTORY if h[1] == 1384545176]
    fake = FakeWiki()
    fake_content = FakeWiki(history=keep)

    def handler(request):
        if "revids=" in str(request.url):
            return fake_content.handler(request)
        return fake.handler(request)
    c = W.WikipediaClient(mk_http(handler), mk_http(handler))
    snaps = W.fetch_rankings_history(SEVEN_DATES, client=c)
    assert [s["revision_id"] for s in snaps] == ["1384545176"]
    # 1 batched request (returns only the surviving revision) + 3 individual retries of the deleted ones
    assert len(fake_content.content_requests) == 4
    codes = [i["code"] for i in db.query("SELECT code FROM data_issues WHERE component='wikipedia'")]
    assert codes == ["rankings_revision_unavailable"] * 3


def test_history_is_fetched_in_batches(tmp_settings):
    fake = FakeWiki()
    snaps = W.fetch_rankings_history(SEVEN_DATES, client=make_client(fake))
    assert snaps and len(fake.content_requests) == 1          # all distinct revisions in one request


def test_unexpected_parser_crash_degrades_to_parse_error(tmp_settings, monkeypatch):
    def boom(_text):
        raise KeyError("surprise")
    monkeypatch.setattr(W, "parse_rankings_wikitext", boom)
    monkeypatch.setattr(W, "parse_event_card", boom)
    c = make_client(FakeWiki())
    # backfill: every revision is skipped with a data issue, nothing crashes
    assert W.fetch_rankings_history(["2018-03-15", "2020-02-01"], client=c) == []
    codes = [i["code"] for i in db.query("SELECT code FROM data_issues WHERE component='wikipedia'")]
    assert codes == ["rankings_revision_invalid"] * 2
    with pytest.raises(ParseError) as ei:
        W.fetch_current_rankings(c)
    assert "KeyError" in str(ei.value) and ei.value.component == "wikipedia"
    with pytest.raises(ParseError):
        W.fetch_event_card(W.RANKINGS_TITLE, c)
    assert W.health_check(c).status == "degraded"


def test_events_linked_to_a_section_have_no_wiki_title(events):
    """A link to a section of a year / TUF season article is not the event's own article: fetching
    it as the event card would parse a whole season page, and two scheduled events linked into the
    same "20xx in UFC" page would collide on ``wiki:<title>`` ids."""
    by_name = {e["name"]: e for e in events["past"]}
    finale = by_name["The Ultimate Fighter: Heavy Hitters Finale"]
    assert finale["wiki_title"] is None and finale["date"] and finale["venue"] == "Pearl Theatre"
    assert by_name["UFC 300: Pereira vs. Hill"]["wiki_title"] == "UFC 300"
    synthetic = ("== Scheduled events ==\n{| class=wikitable\n! Event !! Date !! Venue !! Location\n|-\n"
                 "| [[2027 in UFC#UFC Fight Night 300|UFC Fight Night 300]] || {{dts|2027|Mar|6}} || TBD || TBD\n|-\n"
                 "| [[2027 in UFC#UFC Fight Night 301|UFC Fight Night 301]] || {{dts|2027|Mar|13}} || TBD || TBD\n|}")
    sched = P.parse_events_list(synthetic)["scheduled"]
    assert [(e["name"], e["wiki_title"], e["date"]) for e in sched] == [
        ("UFC Fight Night 300", None, "2027-03-06"), ("UFC Fight Night 301", None, "2027-03-13")]
    assert P.iter_links("[[2012 in UFC#UFC 149|x]]")[0].fragment == "UFC 149"


def test_fetch_rankings_history_ignores_invalid_dates(tmp_settings):
    fake = FakeWiki()
    snaps = W.fetch_rankings_history(["not a date", "2018-13-45", "", "2018-03-15"], client=make_client(fake))
    assert [s["revision_id"] for s in snaps] == ["830069556"]
