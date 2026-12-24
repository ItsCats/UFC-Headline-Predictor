"""Regression tests for the data-ingestion review (pipeline integrity, entity resolution, HTTP/DB failure isolation)."""
from __future__ import annotations

import threading
from datetime import date, timedelta

import httpx
import pytest

from ufcpredictor import db
from ufcpredictor.ingest import normalize as N
from ufcpredictor.ingest import pipeline as P
from ufcpredictor.ingest.resolve import FighterIndex


# ------------------------------------------------------------------ helpers
def _fighter(fid, name, dob=None, weight=None):
    return {"fighter_id": fid, "name": name, "name_norm": N.normalize_name(name), "nickname": None, "dob": dob,
            "height_in": None, "reach_in": None, "stance": None, "weight_lbs": weight, "ufcstats_url": None}


def _event(eid, name, d):
    return {"event_id": eid, "name": name, "date": d, "location_raw": None, "city": None, "region": None,
            "country": None, "event_type": N.event_type(name), "event_number": N.event_number(name),
            "status": "completed", "ufcstats_url": None}


def _bout(bid, eid, order, f1, f2, wc, winner=None):
    return {"bout_id": bid, "event_id": eid, "bout_order": order, "is_main_event": int(order == 0),
            "fighter1_name": f1, "fighter2_name": f2, "winner_name": winner or f1, "result": "win", "method": "DEC_U",
            "method_raw": None, "round": 3, "time_sec": 300, "total_time_sec": 900, "scheduled_rounds": 3,
            "time_format": None, "weight_class": wc, "weight_class_raw": wc, "is_title_bout": 0, "is_interim_title": 0,
            "is_womens": 0, "referee": None, "details": None, "_ev_raw": eid, "_bout_txt": f"{f1} vs. {f2}"}


class _File:
    def __init__(self, content: bytes, not_modified=False):
        self.content, self.text, self.stale, self.not_modified = content, content.decode(), False, not_modified


def _install_mirror(monkeypatch, world: dict) -> None:
    """Feed step_ufcstats_mirror from an in-memory world {events, fighters, bouts, stats, version, fail}."""
    from ufcpredictor.sources import ufcstats_mirror as M

    def download():
        v = str(world.get("version", 1)).encode()
        return {k: _File(v + k.encode(), world.get("not_modified", False))
                for k in ("events", "results", "stats", "fighter_details", "fighter_tott")}

    def parse_results(text, events):
        if world.get("fail"):
            raise RuntimeError("simulated failure while storing new files")
        return [dict(b) for b in world["bouts"]], []

    monkeypatch.setattr(M, "download", download)
    monkeypatch.setattr(M, "parse_events", lambda text: [dict(e) for e in world["events"]])
    monkeypatch.setattr(M, "parse_fighters", lambda a, b: [dict(f) for f in world["fighters"]])
    monkeypatch.setattr(M, "parse_results", parse_results)
    monkeypatch.setattr(M, "parse_stats", lambda text: dict(world.get("stats", {})))


def _bout_ids(fid):
    return {r["bout_id"] for r in db.query("SELECT bout_id FROM bouts WHERE ? IN (fighter1_id, fighter2_id)", (fid,))}


# ------------------------------------------------------------------ entity resolution
def test_resolve_korean_initials_and_mononym_variants():
    idx = FighterIndex([_fighter("p", "JunYong Park"), _fighter("t", "TJ Dillashaw"), _fighter("s", "Sumudaerji"),
                        _fighter("y", "JooSang Yoo"), _fighter("o", "Other Park")])
    assert idx.resolve("Park Jun-yong").fighter_id == "p"        # Wikipedia order, hyphenated given name
    assert idx.resolve("Jun-yong Park").fighter_id == "p"
    assert idx.resolve("Yoo Joo-sang").fighter_id == "y"
    assert idx.resolve("T.J. Dillashaw").fighter_id == "t"       # dotted initials
    assert idx.resolve("Su Mudaerji").fighter_id == "s"          # mononym on UFCStats
    assert idx.resolve("Park Min-woo").fighter_id is None        # no such fighter: no guess


# ------------------------------------------------------------------ UFCStats mirror step
def _base_world():
    fighters = [_fighter("js_new", "Jean Silva", "1996-12-27", 145), _fighter("js_old", "Jean Silva", "1977-10-08", 160),
                _fighter("dober", "Drew Dober", "1988-10-19", 155)]
    fighters += [_fighter(f"op{i}", f"Opponent Number{i}", "1990-01-01", 145) for i in range(3)]
    events = [_event(f"e{i}", f"UFC Fight Night: Event {i}", (date(2024, 1, 6) + timedelta(days=60 * i)).isoformat())
              for i in range(4)]
    bouts = [_bout(f"b{i}", f"e{i}", 0, f"Opponent Number{i}", "Jean Silva", "Featherweight", winner="Jean Silva")
             for i in range(3)]
    bouts.append(_bout("b_lw", "e3", 0, "Drew Dober", "Jean Silva", "Lightweight", winner="Jean Silva"))
    return {"events": events, "fighters": fighters, "bouts": bouts}


def test_same_name_fighter_resolved_once_activity_known(tmp_db, monkeypatch):
    """'Jean Silva' x2: his featherweight bouts resolve by weight; the lightweight one ties on weight alone and
    must be resolved from the activity window learned from the others (was left without a fighter id)."""
    _install_mirror(monkeypatch, _base_world())
    res = P.step_ufcstats_mirror()
    assert res["unresolved"] == 0
    assert _bout_ids("js_new") == {"b0", "b1", "b2", "b_lw"}
    assert db.query("SELECT winner_id FROM bouts WHERE bout_id='b_lw'")[0]["winner_id"] == "js_new"


def test_bout_name_variant_linked_to_boutless_profile(tmp_db, monkeypatch):
    world = _base_world()
    world["fighters"].append(_fighter("zr", "Zachary Reese", "1994-03-24", 185))
    world["fighters"].append(_fighter("zr_old", "Zachary Reeves", "1960-01-01", 185))   # not a variant
    world["bouts"].append(_bout("b_zr", "e2", 1, "Zach Reese", "Opponent Number1", "Middleweight"))
    _install_mirror(monkeypatch, world)
    P.step_ufcstats_mirror()
    assert _bout_ids("zr") == {"b_zr"}
    assert not db.query("SELECT 1 FROM fighters WHERE fighter_id LIKE 'prov:%'")


def test_provisional_identity_replaced_and_references_repointed(tmp_db, monkeypatch):
    world = _base_world()
    world["bouts"].append(_bout("b_new", "e3", 1, "Brand Newcomer", "Opponent Number2", "Featherweight"))
    world["stats"] = {("e3", "Brand Newcomer vs. Opponent Number2", "Brand Newcomer"): {"kd": 1, "sig_landed": 10},
                      ("e3", "Brand Newcomer vs. Opponent Number2", "Opponent Number2"): {"kd": 0, "sig_landed": 5}}
    _install_mirror(monkeypatch, world)
    P.step_ufcstats_mirror()
    pid = "prov:brand-newcomer"
    assert _bout_ids(pid) == {"b_new"}
    # other steps attach data to the provisional id
    with db.session() as conn:
        snap = conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id) VALUES ('wikipedia', "
                            "'2026-01-01T00:00:00Z', '1')").lastrowid
        conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, fighter_name, fighter_id) "
                     "VALUES (?, 'Featherweight', 15, 'Brand Newcomer', ?)", (snap, pid))
        conn.execute("INSERT INTO nationality_evidence(fighter_id, source, nationality) VALUES (?, 'espn', 'Brazil')", (pid,))
        conn.execute("INSERT INTO fighter_aliases(alias_norm, fighter_id, source) VALUES ('brand newcomer', ?, 'espn')", (pid,))
        conn.execute("INSERT INTO wiki_titles(fighter_id, wiki_title, resolved_via) VALUES (?, 'Brand Newcomer', 'name')", (pid,))
    # the real profile appears in the next mirror refresh
    world["fighters"].append(_fighter("bn", "Brand Newcomer", "1999-05-05", 145))
    world["version"] = 2
    P.step_ufcstats_mirror()
    assert _bout_ids("bn") == {"b_new"}
    assert not db.query("SELECT 1 FROM fighters WHERE fighter_id=?", (pid,))
    stats = db.query("SELECT fighter_id FROM bout_stats WHERE bout_id='b_new' ORDER BY fighter_id")
    assert [r["fighter_id"] for r in stats] == ["bn", "op2"]                 # no stale third "side"
    assert db.query("SELECT fighter_id FROM ranking_entries")[0]["fighter_id"] == "bn"
    assert db.query("SELECT fighter_id FROM nationality_evidence")[0]["fighter_id"] == "bn"
    assert db.query("SELECT fighter_id FROM fighter_aliases")[0]["fighter_id"] == "bn"
    assert db.query("SELECT fighter_id FROM wiki_titles")[0]["fighter_id"] == "bn"


def test_new_files_reingested_after_a_failed_run(tmp_db, monkeypatch):
    world = _base_world()
    _install_mirror(monkeypatch, world)
    P.step_ufcstats_mirror()
    # new files arrive but storing them fails ...
    world["events"].append(_event("e9", "UFC 999: New vs. Event", "2024-12-14"))
    world["bouts"].append(_bout("b9", "e9", 0, "Opponent Number0", "Opponent Number1", "Featherweight"))
    world["version"], world["fail"] = 2, True
    with pytest.raises(RuntimeError):
        P.step_ufcstats_mirror()
    # ... and the next run gets HTTP 304 for those (already cached) files: they must still be ingested
    world["fail"], world["not_modified"] = False, True
    res = P.step_ufcstats_mirror()
    assert res["status"] != "unchanged"
    assert db.query("SELECT COUNT(*) n FROM events WHERE event_id='e9'")[0]["n"] == 1
    assert P.step_ufcstats_mirror()["status"] == "unchanged"           # truly unchanged now


def test_scheduled_placeholder_superseded_when_event_completes(tmp_db, monkeypatch):
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    month_ago = (date.today() - timedelta(days=30)).isoformat()
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status, espn_id, wiki_title, source) VALUES "
                     "('espn:1', 'UFC 900: Opponent Number0 vs. Opponent Number1', ?, 'scheduled', '1', 'UFC 900', 'espn')",
                     (yesterday,))
        conn.execute("INSERT INTO events(event_id, name, date, status, source) VALUES "
                     "('wiki:UFC Fight Night 1', 'UFC Fight Night 1', ?, 'scheduled', 'wikipedia')", (month_ago,))
        conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name, "
                     "first_seen_at) VALUES ('espn:1', 'espn', 0, 1, 'Opponent Number0', 'Opponent Number1', '2026-01-01')")
        conn.execute("INSERT INTO predictions(created_at, event_id, event_name, event_date) VALUES "
                     "('2026-01-02', 'espn:1', 'UFC 900', ?)", (yesterday,))
    # the day after the event, results are not in yet: the event must not be declared cancelled
    P._store_scheduled([], "espn", FighterIndex([]))
    st = {r["event_id"]: r["status"] for r in db.query("SELECT event_id, status FROM events")}
    assert st == {"espn:1": "scheduled", "wiki:UFC Fight Night 1": "cancelled"}
    # results arrive from the mirror
    world = _base_world()
    world["events"].append(_event("u900", "UFC 900: Opponent Number0 vs. Opponent Number1", yesterday))
    world["bouts"].append(_bout("b900", "u900", 0, "Opponent Number0", "Opponent Number1", "Featherweight"))
    _install_mirror(monkeypatch, world)
    P.step_ufcstats_mirror()
    evs = db.query("SELECT event_id, status, espn_id, wiki_title FROM events WHERE date=?", (yesterday,))
    assert evs == [{"event_id": "u900", "status": "completed", "espn_id": "1", "wiki_title": "UFC 900"}]
    assert db.query("SELECT event_id FROM predictions")[0]["event_id"] == "u900"
    sb = db.query("SELECT event_id, first_seen_at FROM scheduled_bouts")
    assert sb == [{"event_id": "u900", "first_seen_at": "2026-01-01"}]


# ------------------------------------------------------------------ scheduled events (ESPN / Wikipedia merge)
def _card(name, d, source, bouts=(), **kw):
    return {"name": name, "date": d, "source": source, "status": "scheduled",
            "bouts": [{"bout_order": i, "is_main_event": i == 0, "fighter1_name": a, "fighter2_name": b,
                       "weight_class": "Middleweight", "is_tba": False} for i, (a, b) in enumerate(bouts)], **kw}


def _sched_index():
    return FighterIndex([_fighter("ia", "Israel Adesanya", weight=185), _fighter("sm", "Shara Magomedov", weight=185),
                         _fighter("am", "Abus Magomedov", weight=185), _fighter("rm", "Ruslan Magomedov", weight=265)])


def test_first_seen_at_survives_refresh(tmp_db, monkeypatch):
    d = (date.today() + timedelta(days=20)).isoformat()
    card = _card("UFC 901: Adesanya vs. Magomedov", d, "espn", [("Israel Adesanya", "Shara Magomedov")], espn_id="77")
    monkeypatch.setattr(P.db, "utcnow_iso", lambda: "2026-01-01T00:00:00Z")
    P._store_scheduled([card], "espn", _sched_index())
    monkeypatch.setattr(P.db, "utcnow_iso", lambda: "2026-02-01T00:00:00Z")
    P._store_scheduled([card], "espn", _sched_index())
    r = db.query("SELECT first_seen_at, last_seen_at FROM scheduled_bouts")
    assert r == [{"first_seen_at": "2026-01-01T00:00:00Z", "last_seen_at": "2026-02-01T00:00:00Z"}]


def test_postponed_event_keeps_one_row(tmp_db):
    d = (date.today() + timedelta(days=20)).isoformat()
    later = (date.today() + timedelta(days=34)).isoformat()
    idx = _sched_index()
    P._store_scheduled([_card("UFC Fight Night 300", d, "wikipedia", wiki_title="UFC Fight Night 300")], "wikipedia", idx)
    P._store_scheduled([_card("UFC Fight Night: Adesanya vs. Magomedov", d, "espn", espn_id="88")], "espn", idx)
    assert len(db.query("SELECT 1 FROM events")) == 1
    # both sources move the card two weeks later
    P._store_scheduled([_card("UFC Fight Night: Adesanya vs. Magomedov", later, "espn", espn_id="88")], "espn", idx)
    P._store_scheduled([_card("UFC Fight Night 300", later, "wikipedia", wiki_title="UFC Fight Night 300")], "wikipedia", idx)
    rows = db.query("SELECT event_id, date, status FROM events")
    assert rows == [{"event_id": "wiki:UFC Fight Night 300", "date": later, "status": "scheduled"}]


def test_cancelled_espn_card_not_listed_as_upcoming(tmp_db):
    d = (date.today() + timedelta(days=20)).isoformat()
    idx = _sched_index()
    status = lambda: [r["status"] for r in db.query("SELECT status FROM events")]
    P._store_scheduled([_card("UFC 902: A vs. B", d, "espn", espn_id="31", cancelled=True)], "espn", idx)
    assert status() == ["cancelled"]
    # Wikipedia's (not yet updated) list still shows it: it stays cancelled
    P._store_scheduled([_card("UFC 902", d, "wikipedia", wiki_title="UFC 902")], "wikipedia", idx)
    assert status() == ["cancelled"]
    # ESPN lists it as on again
    P._store_scheduled([_card("UFC 902: A vs. B", d, "espn", espn_id="31")], "espn", idx)
    assert status() == ["scheduled"]
    # a row of Wikipedia's scheduled table marked "Cancelled"
    rec = _card("UFC 903", d, "wikipedia", wiki_title="UFC 903")
    rec["status"] = "cancelled"
    d2 = (date.today() + timedelta(days=60)).isoformat()
    rec["date"] = d2
    P._store_scheduled([rec], "wikipedia", idx)
    assert db.query("SELECT status FROM events WHERE date=?", (d2,))[0]["status"] == "cancelled"


def test_adjacent_numbered_events_not_merged(tmp_db):
    d = (date.today() + timedelta(days=20)).isoformat()
    d1 = (date.today() + timedelta(days=21)).isoformat()
    idx = _sched_index()
    P._store_scheduled([_card("UFC 340", d, "wikipedia", wiki_title="UFC 340"),
                        _card("UFC 341", d1, "wikipedia", wiki_title="UFC 341")], "wikipedia", idx)
    assert sorted(r["name"] for r in db.query("SELECT name FROM events")) == ["UFC 340", "UFC 341"]
    assert P._events_compatible("UFC 334: Gane vs. Hokit", "UFC 334")
    assert not P._events_compatible("UFC 334", "UFC Fight Night: Gane vs. Hokit")


def test_unresolved_opponent_filled_from_other_source(tmp_db):
    d = (date.today() + timedelta(days=20)).isoformat()
    idx = _sched_index()
    assert idx.resolve("Sharabutdin Magomedov", on_date=d, division="Middleweight").fighter_id is None
    P._store_scheduled([_card("UFC Fight Night: Adesanya vs. Magomedov", d, "espn",
                              [("Israel Adesanya", "Shara Magomedov")], espn_id="99")], "espn", idx)
    P._store_scheduled([_card("UFC Fight Night 301", d, "wikipedia", [("Israel Adesanya", "Sharabutdin Magomedov")],
                              wiki_title="UFC Fight Night 301")], "wikipedia", idx)
    r = db.query("SELECT fighter1_id, fighter2_id FROM scheduled_bouts WHERE source='wikipedia'")
    assert r == [{"fighter1_id": "ia", "fighter2_id": "sm"}]


# ------------------------------------------------------------------ rankings: linking ranked names
def test_ranked_names_linked_via_wiki_titles_and_redirects(tmp_db):
    with db.session() as conn:
        db.upsert_many(conn, "fighters", [_fighter("abus", "Abus Magomedov", weight=185),
                                          _fighter("kc", "Katlyn Cerminara", weight=125),
                                          _fighter("jake", "Jake Ellenberger", weight=170),
                                          _fighter("joe", "Joe Ellenberger", weight=155)], ["fighter_id"])
        conn.execute("INSERT INTO wiki_titles(fighter_id, wiki_title, resolved_via) VALUES "
                     "('abus', 'Abusupiyan Magomedov', 'name'), ('joe', 'Jake Ellenberger', 'name')")
    # 'Jake Ellenberger' must not become an alias of his twin
    assert ("jake ellenberger", "joe") not in P._db_aliases({"abus", "kc", "jake", "joe"})
    snap = {"source": "wikipedia", "published_at": "2020-01-01T00:00:00Z", "revision_id": "42", "entries": [
        {"division": "Middleweight", "rank": 9, "fighter_name": "Abusupiyan Magomedov", "wiki_title": "Abusupiyan Magomedov"},
        {"division": "Women's Flyweight", "rank": 3, "fighter_name": "Katlyn Chookagian", "wiki_title": "Katlyn Chookagian"},
        {"division": "Welterweight", "rank": 5, "fighter_name": "Jake Ellenberger", "wiki_title": "Jake Ellenberger"}]}
    P._store_snapshot(snap, P.load_index())
    got = {r["fighter_name"]: r["fighter_id"] for r in db.query("SELECT fighter_name, fighter_id FROM ranking_entries")}
    assert got == {"Abusupiyan Magomedov": "abus", "Katlyn Chookagian": None, "Jake Ellenberger": "jake"}

    class FakeWiki:
        def resolve_titles(self, names):
            return {n: ({"title": "Katlyn Cerminara", "is_mma": True} if n == "Katlyn Chookagian" else None) for n in names}

    assert P._resolve_ranked_redirects(FakeWiki()) == 1
    assert P.relink_ranking_entries() == 1
    assert db.query("SELECT fighter_id FROM ranking_entries WHERE fighter_name='Katlyn Chookagian'")[0]["fighter_id"] == "kc"


# ------------------------------------------------------------------ ESPN step bookkeeping
def test_espn_label_checks_and_issues_not_duplicated(tmp_db, monkeypatch):
    from ufcpredictor.errors import UFCPError
    from ufcpredictor.sources import espn

    with db.session() as conn:
        db.upsert_many(conn, "events", [{**_event("e1", "UFC 500: A vs. B", "2020-01-04"), "source": "t"}], ["event_id"])
        db.upsert_many(conn, "fighters", [_fighter("a", "Alpha Fighter"), _fighter("b", "Bravo Fighter")], ["fighter_id"])
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, is_main_event, fighter1_id, fighter2_id, "
                     "fighter1_name, fighter2_name) VALUES ('x', 'e1', 0, 1, 'a', 'b', 'Alpha Fighter', 'Bravo Fighter')")
    monkeypatch.setattr(espn, "list_events", lambda y: [{"espn_id": "5", "name": "UFC 500: A vs. B",
                                                         "start_iso": "2020-01-04T23:00Z", "date": "2020-01-04"}] if y == 2020 else [])
    monkeypatch.setattr(espn, "event_card", lambda i, s: {"bouts": [
        {"fighter1_name": "Alpha Fighter", "fighter2_name": "Bravo Fighter", "fighter1_ref": {}, "fighter2_ref": {},
         "is_main_event": True, "is_tba": False}]})

    def boom(today):
        raise UFCPError("down", component="espn")

    monkeypatch.setattr(espn, "upcoming_events", boom)
    for _ in range(2):
        P.step_espn(full=True)
    import json
    assert json.loads(db.get_meta("espn_label_checks")) == {"agree": 1, "disagree": 0}
    assert db.query("SELECT COUNT(*) n FROM data_issues WHERE code='upcoming_failed'")[0]["n"] == 1


# ------------------------------------------------------------------ HTTP client
def _client(handler, **kw):
    from ufcpredictor.http import HttpClient

    return HttpClient("test", min_interval=0.0, transport=httpx.MockTransport(handler), max_retries=1, **kw)


def test_http_stale_cache_when_host_unreachable_after_restart(tmp_db, monkeypatch):
    import ufcpredictor.http as H

    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    state = {"down": False}

    def handler(req):
        if state["down"]:
            raise httpx.ConnectError("network unreachable")
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=b"cached-v1")

    H._Robots.clear()
    _client(handler).get("https://restart.test/file.csv")
    H._Robots.clear()              # new process: robots.txt is not cached in memory any more
    state["down"] = True
    r = _client(handler).get("https://restart.test/file.csv")
    assert r.stale and r.content == b"cached-v1"
    with pytest.raises(H.SourceUnavailableError):
        _client(handler).get("https://restart.test/never-cached.csv")
    H._Robots.clear()


def test_http_robots_server_error_serves_stale_but_never_fetches(tmp_db, monkeypatch):
    import ufcpredictor.http as H

    monkeypatch.setattr(H.time, "sleep", lambda s: None)
    state = {"robots": 404, "hits": 0}

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(state["robots"])
        state["hits"] += 1
        return httpx.Response(200, content=b"v1")

    H._Robots.clear()
    _client(handler).get("https://r5xx.test/d")
    H._Robots.clear()
    state["robots"] = 503
    r = _client(handler).get("https://r5xx.test/d")
    assert r.stale and r.content == b"v1" and state["hits"] == 1     # served from cache, page not requested
    with pytest.raises(H.BlockedError):
        _client(handler).get("https://r5xx.test/other")
    H._Robots.clear()


def test_http_undecodable_body_is_a_network_error(tmp_db, monkeypatch):
    import ufcpredictor.http as H
    from ufcpredictor.errors import UFCPError

    monkeypatch.setattr(H.time, "sleep", lambda s: None)

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=b"definitely not gzip", headers={"content-encoding": "gzip"})

    H._Robots.clear()
    with pytest.raises(UFCPError):
        _client(handler).get("https://gzip.test/x", allow_stale_on_error=False)
    H._Robots.clear()


# ------------------------------------------------------------------ DB transactions
def test_session_read_then_write_does_not_fail_on_concurrent_commit(tmp_db):
    with db.session() as conn:
        conn.execute("INSERT INTO meta(key, value) VALUES ('a', '0')")
    errors: list[BaseException] = []

    def other_writer():
        try:
            db.set_meta("b", "1")
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    with db.session() as conn:
        conn.execute("SELECT value FROM meta WHERE key='a'").fetchone()
        t = threading.Thread(target=other_writer)
        t.start()
        t.join(0.5)                 # another connection writes while this transaction is open
        conn.execute("UPDATE meta SET value='2' WHERE key='a'")
    t.join(10)
    assert not errors
    assert db.get_meta("a") == "2" and db.get_meta("b") == "1"


# ------------------------------------------------------------------ validation
def test_validation_tolerates_local_date_of_asia_pacific_event(tmp_db):
    from ufcpredictor.ingest.validate import validate_core

    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    later = (date.today() + timedelta(days=3)).isoformat()
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status) VALUES ('syd', 'UFC 999: Sydney', ?, 'completed')",
                     (tomorrow,))
    chk = {c["check"]: c for c in validate_core()["checks"]}
    assert chk["dates"]["ok"]
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status) VALUES ('bad', 'UFC 998', ?, 'completed')", (later,))
    chk = {c["check"]: c for c in validate_core()["checks"]}
    assert not chk["dates"]["ok"] and chk["dates"]["detail"].startswith("1 ")


# ------------------------------------------------------------------ Wikipedia article titles (popularity)
def test_pageviews_titles_reject_other_fighters_and_tuf_pages(tmp_db, monkeypatch):
    from ufcpredictor.sources import wikipedia as W

    with db.session() as conn:
        db.upsert_many(conn, "fighters", [_fighter("joe", "Joe Ellenberger"), _fighter("jake", "Jake Ellenberger"),
                                          _fighter("ty", "Tyler Diamond")], ["fighter_id"])
        db.upsert_many(conn, "events", [{**_event("e1", "UFC 200", "2016-07-09"), "source": "t"}], ["event_id"])
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name) "
                     "VALUES ('x', 'e1', 0, 'joe', 'jake', 'Joe Ellenberger', 'Jake Ellenberger'), "
                     "('y', 'e1', 1, 'ty', 'jake', 'Tyler Diamond', 'Jake Ellenberger')")
        conn.execute("INSERT INTO wiki_titles(fighter_id, wiki_title, resolved_via) VALUES "
                     "('ty', 'The Ultimate Fighter: Undefeated', 'name')")

    class FakeWiki:
        def resolve_titles(self, names):
            return {n: {"title": "Jake Ellenberger", "is_mma": True} if "Ellenberger" in n else None for n in names}

        def pageviews_monthly(self, title, start, end):
            return [{"month": "2016-07", "views": 10}]

    monkeypatch.setattr(W, "WikipediaClient", FakeWiki)
    P.step_wikipedia_pageviews()
    got = {r["fighter_id"]: r["wiki_title"] for r in db.query("SELECT fighter_id, wiki_title FROM wiki_titles")}
    assert got == {"jake": "Jake Ellenberger", "joe": None, "ty": None}


# ------------------------------------------------------------------ results without a division
def _bmf_world(monkeypatch, *announced):
    """A finished main event that UFCStats lists as 'UFC BMF Title Bout' (no division), and what the sources of the
    announced card said about it: (source, first name, second name, division)."""
    world = _base_world()
    bout = {**_bout("b_bmf", "e3", 1, "Opponent Number1", "Opponent Number2", None),
            "weight_class_raw": "UFC BMF Title Bout", "is_title_bout": 1}
    world["bouts"].append(bout)
    _install_mirror(monkeypatch, world)
    P.step_ufcstats_mirror()
    with db.session() as conn:
        db.upsert_many(conn, "scheduled_bouts", [
            {"event_id": "e3", "source": src, "bout_order": 0, "is_main_event": 1, "fighter1_name": a, "fighter2_name": b,
             "fighter1_id": "op" + a[-1], "fighter2_id": "op" + b[-1], "weight_class": wc,
             "first_seen_at": "2024-06-01T00:00:00Z", "last_seen_at": "2024-07-01T00:00:00Z"}
            for src, a, b, wc in announced], ["event_id", "source", "fighter1_name", "fighter2_name"])
    return world


def _stored_bmf():
    return dict(db.query("SELECT weight_class, is_title_bout, is_womens FROM bouts WHERE bout_id='b_bmf'")[0])


def test_division_missing_from_the_result_comes_from_the_announced_card(tmp_db, monkeypatch):
    _bmf_world(monkeypatch, ("espn", "Opponent Number1", "Opponent Number2", "Lightweight"),
               ("wikipedia", "Opponent Number2", "Opponent Number1", "Lightweight"))      # corners the other way round
    P.step_finalize()
    assert _stored_bmf() == {"weight_class": "Lightweight", "is_title_bout": 0, "is_womens": 0}


def test_division_is_not_guessed_when_the_announced_card_is_unclear(tmp_db, monkeypatch):
    _bmf_world(monkeypatch, ("espn", "Opponent Number1", "Opponent Number2", "Lightweight"),
               ("wikipedia", "Opponent Number1", "Opponent Number2", "Welterweight"))
    P.step_finalize()
    assert _stored_bmf()["weight_class"] is None
    with db.session() as conn:
        conn.execute("DELETE FROM scheduled_bouts")
    P.step_finalize()
    assert _stored_bmf()["weight_class"] is None
