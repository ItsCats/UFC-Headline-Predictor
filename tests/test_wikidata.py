"""Wikidata profiles, multi-language pageviews (polite fetcher) and the point-in-time features built on them."""
from __future__ import annotations

import json
import math
import time

import httpx
import pytest

from ufcpredictor import db
from ufcpredictor.errors import NetworkError
from ufcpredictor.features import wiki_signals as WS
from ufcpredictor.http import HttpClient
from ufcpredictor.sources import wikidata as WD


def _snak(prop, qid, rank="normal", ended=False):
    s = {"mainsnak": {"property": prop, "datavalue": {"value": {"id": qid}}}, "rank": rank}
    if ended:
        s["qualifiers"] = {"P582": [{}]}
    return s


def _item(qid, title, *, mma=True, birth=None, res=(), cit=(), links=("pt", "ru")):
    claims = {"P106": [_snak("P106", WD.MMA_OCCUPATION if mma else "Q937857")]}
    if birth:
        claims["P19"] = [_snak("P19", birth)]
    claims["P551"] = [_snak("P551", q) for q in res]
    claims["P27"] = [_snak("P27", q) for q in cit]
    sl = {"enwiki": {"title": title}, "commonswiki": {"title": "Category:x"}}
    sl.update({f"{lg}wiki": {"title": f"{title} ({lg})"} for lg in links})
    return {"id": qid, "claims": claims, "sitelinks": sl, "labels": {"en": {"value": title}}}


def test_parse_entity_and_place_country():
    e = _item("Q1", "Ana Lima", birth="Q10", res=("Q11",), cit=("Q155",))
    e["claims"]["P27"].insert(0, _snak("P27", "Q34266", rank="deprecated"))
    e["claims"]["P27"].append(_snak("P27", "Q15180", ended=True))
    p = WD.parse_entity(e)
    assert p["qid"] == "Q1" and p["is_mma"] and p["birth_place"] == "Q10"
    assert p["residences"] == ["Q11"]
    assert p["citizenships"] == ["Q155", "Q15180"]          # deprecated dropped, ended statement last
    assert set(p["sitelinks"]) == {"en", "pt", "ru"}           # commons is not a Wikipedia
    assert WD.parse_entity({"id": "Q9", "missing": ""}) is None
    assert not WD.parse_entity(_item("Q2", "Mike Brown", mma=False))["is_mma"]
    city = {"id": "Q10", "claims": {"P17": [_snak("P17", "Q155")]}}
    assert WD.place_country(city) == "Q155"
    country = {"id": "Q155", "claims": {"P31": [_snak("P31", "Q6256")]}}
    assert WD.place_country(country) == "Q155"
    assert WD.country_name("People's Republic of China") == "China" and WD.country_name("Brazil") == "Brazil"


class FakeWikidata:
    def __init__(self, items, places, labels):
        self.items, self.places_, self.labels_ = items, places, labels
        self.calls = []

    def by_titles(self, titles, site="enwiki"):
        self.calls.append(("titles", list(titles)))
        return {t: (WD.parse_entity(self.items[t]) if t in self.items else None) for t in titles}

    def places(self, qids):
        return {q: {"label": q, "country_qid": self.places_[q]} for q in qids if q in self.places_}

    def labels(self, qids):
        return {q: self.labels_.get(q) for q in qids}


def _fighters(rows):
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": "e1", "name": "UFC 300", "date": "2024-04-13", "status": "completed",
                                         "source": "t"}], ["event_id"])
        for i, (fid, name) in enumerate(rows):
            conn.execute("INSERT INTO fighters(fighter_id, name, name_norm, source) VALUES (?,?,?,?)",
                         (fid, name, name.lower(), "t"))
        ids = [r[0] for r in rows]
        for i in range(0, len(ids) - 1, 2):
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, "
                         "fighter2_name) VALUES (?,?,?,?,?,?,?)", (f"b{i}", "e1", i, ids[i], ids[i + 1], rows[i][1], rows[i + 1][1]))


def test_update_profiles_matches_only_safe_items(tmp_db):
    _fighters([("a", "Ana Lima"), ("b", "Mike Brown"), ("c", "Joe Doe"), ("d", "Joe Doe")])
    with db.session() as conn:
        conn.execute("INSERT INTO wiki_titles(fighter_id, wiki_title, resolved_via) VALUES ('a', 'Ana Lima (fighter)', 'name')")
    items = {"Ana Lima (fighter)": _item("Q1", "Ana Lima (fighter)", birth="Q10", res=("Q11",), cit=("Q155",)),
             "Mike Brown": _item("Q2", "Mike Brown", mma=False),            # a namesake: rejected
             "Joe Doe": _item("Q3", "Joe Doe")}                             # two fighters share the name: skipped
    fake = FakeWikidata(items, {"Q10": "Q155", "Q11": "Q30"}, {"Q155": "Brazil", "Q30": "United States of America"})
    res = WD.update_profiles(client=fake)
    assert res["matched"] == 1 and res["rejected_namesakes"] == 1 and res["ambiguous"] == 2
    rows = {r["fighter_id"]: r for r in db.query("SELECT * FROM wikidata_fighters")}
    assert rows["a"]["qid"] == "Q1" and rows["b"]["qid"] is None and rows["c"]["qid"] is None
    links = {(r["fighter_id"], r["lang"]): r["title"] for r in db.query("SELECT * FROM wiki_sitelinks")}
    assert links[("a", "pt")] == "Ana Lima (fighter) (pt)" and ("b", "pt") not in links
    geo = WS.GeoTies()
    assert geo.birth["a"] == "Brazil" and "United States" in geo.others["a"]
    # incremental: nothing is looked up again within ENTITY_RECHECK_DAYS
    fake.calls.clear()
    WD.update_profiles(client=fake)
    assert fake.calls == []


def _mk(handler, **kw):
    return HttpClient("t", min_interval=0.0, max_retries=0, transport=httpx.MockTransport(handler), respect_robots=False, **kw)


def test_polite_fetcher_waits_on_429_and_never_fails_the_title(tmp_db, monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(429, headers={"retry-after": "0"}, text="too many")
        return httpx.Response(200, json={"items": [{"timestamp": "2024010100", "views": 5},
                                                   {"timestamp": "2024020100", "views": 7}]})

    f = WD.PoliteFetcher(_mk(handler), auth={}, base_interval=0.2)
    slept = []
    monkeypatch.setattr(f, "_sleep", lambda s: slept.append(s))
    pv = f.monthly("pt.wikipedia", "Ana Lima", "2024-01", "2024-02")
    assert pv == [{"month": "2024-01", "views": 5}, {"month": "2024-02", "views": 7}]
    assert f.n_429 == 2 and slept == [1.0, 1.0]                      # Retry-After (0 s) + 1 s, twice
    assert f.http.min_interval == pytest.approx(0.2 * 1.25 * 1.25 * 0.9)     # widened twice, then narrowed
    # a budget that has run out stops cleanly instead of waiting
    f2 = WD.PoliteFetcher(_mk(lambda r: httpx.Response(429, headers={"retry-after": "30"})), auth={}, base_interval=0.0,
                          deadline=time.monotonic() + 5)
    with pytest.raises(WD.BudgetExceeded):
        f2.monthly("pt.wikipedia", "Bea Cruz", "2024-01", "2024-02")        # (Ana Lima's series is cached now)
    # 404 = no data; other errors propagate
    assert WD.PoliteFetcher(_mk(lambda r: httpx.Response(404)), auth={}).monthly("pt.wikipedia", "X", "2024-01", "2024-02") is None
    with pytest.raises(NetworkError):
        WD.PoliteFetcher(_mk(lambda r: httpx.Response(503)), auth={}).monthly("pt.wikipedia", "Y", "2024-01", "2024-02")


def test_update_pageviews_and_point_in_time_popularity(tmp_db, monkeypatch):
    _fighters([("a", "Ana Lima"), ("b", "Bea Cruz")])
    with db.session() as conn:
        conn.execute("INSERT INTO wiki_titles VALUES ('a', 'Ana Lima', 'name', 'x'), ('b', 'Bea Cruz', 'name', 'x')")
        conn.execute("INSERT INTO wiki_sitelinks VALUES ('a', 'pt', 'Ana Lima PT', 'Q1'), ('a', 'en', 'Ana Lima', 'Q1')")
        for t in ("Ana Lima", "Bea Cruz"):
            conn.execute("INSERT INTO pageviews_fetch VALUES (?, '2026-10', 'x', 'ok')", (t,))
        conn.executemany("INSERT INTO pageviews VALUES (?,?,?)", [("Ana Lima", "2024-01", 30), ("Ana Lima", "2024-02", 60),
                                                                  ("Ana Lima", "2024-03", 90), ("Ana Lima", "2024-04", 999)])

    class Fake:
        n_429 = n_requests = 0
        deadline = None

        def monthly(self, project, title, start, end):
            assert project == "pt.wikipedia" and title == "Ana Lima PT" and start == WD.FIRST_MONTH
            return [{"month": "2024-02", "views": 300}, {"month": "2024-04", "views": 5000}]

    res = WD.update_pageviews(fetcher=Fake())
    assert res["fetched"] == 1 and res["coverage"] == 1.0
    pv = {(r["fighter_id"], r["lang"], r["month"]): r["views"] for r in db.query("SELECT * FROM fighter_pageviews")}
    assert pv[("a", "pt", "2024-02")] == 300 and pv[("a", "en", "2024-01")] == 30
    ip = WS.IntlPopularity()
    assert ip.enabled
    # cutoff in April 2024: Jan-Mar only (the April views are never used)
    all3, intl3, local3 = ip.features("a", "2024-04-20", "2024-01-05", host_langs=("pt",))
    assert all3 == pytest.approx(math.log1p((30 + 60 + 90 + 300) / 3))
    assert intl3 == pytest.approx(math.log1p(100)) and local3 == pytest.approx(math.log1p(100))
    assert ip.features("a", "2024-04-20", "2024-01-05", host_langs=())[2] == 0.0
    # not as-of: last bout before 2014 or after the cutoff
    assert math.isnan(ip.features("a", "2024-04-20", "2013-01-05")[0])
    assert math.isnan(ip.features("a", "2024-04-20", "2024-05-01")[0])
    # the article existed (views) before the cutoff month
    assert ip.article_existed("a", "2024-03-10") == 1.0 and ip.article_existed("a", "2024-01-10") == 0.0
    assert math.isnan(ip.article_existed("a", "2015-06-01"))


def test_regional_affinity_ties():
    assert {"Russia", "Georgia", "Kazakhstan"} <= WS.affinity("United Arab Emirates")
    assert "New Zealand" in WS.affinity("Australia") and "Brazil" in WS.affinity("Brazil")
    assert "Ireland" in WS.affinity("United Kingdom") and "Cameroon" in WS.affinity("France")
    assert WS.affinity("United States") == {"United States"} and WS.affinity(None) == set()
    g = WS.GeoTies.__new__(WS.GeoTies)
    g.birth, g.others, g.available = {"x": "Nigeria"}, {"x": {"New Zealand"}}, True
    assert g.ties("x", "Australia", None, 1.0) == (0.0, 1.0)            # resident of NZ -> tie to an Australian card
    assert g.ties("x", "New Zealand", None, 1.0) == (1.0, 1.0)
    assert g.ties("x", "Australia", None, 0.0) == (0.0, 0.0)            # article did not exist yet: Wikidata unused
    assert g.ties("x", "Australia", "Australia", 0.0) == (0.0, 1.0)     # the stored nationality always counts
    wd, aff = g.ties("x", "Australia", None, math.nan)
    assert math.isnan(wd) and aff == 0.0
