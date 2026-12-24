"""Log-only data collectors: the UFC YouTube feed (#23) and the internal hidden benchmark (#25 / #30).

Everything is offline: HTTP is simulated with ``httpx.MockTransport`` and the fixtures under ``tests/fixtures/youtube``
and ``tests/fixtures/polymarket`` are synthetic (same structure as the live responses, made-up values).
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta

import httpx
import pytest

from conftest import FIXTURES

FEED = (FIXTURES / "youtube" / "ufc_feed.xml").read_text(encoding="utf-8")
OPEN = json.loads((FIXTURES / "polymarket" / "events_open.json").read_text(encoding="utf-8"))
CLOSED = json.loads((FIXTURES / "polymarket" / "event_closed.json").read_text(encoding="utf-8"))
ALLOW_ALL = "User-agent: *\nDisallow:\n"
YT_ROBOTS = "User-agent: *\nDisallow: /api/\nDisallow: /feeds/videos.xml\nDisallow: /results\n"   # as on 2026-11-19

FIGHTERS = {"merab": "Merab Dvalishvili", "yan": "Petr Yan", "omalley": "Sean O'Malley", "song": "Song Yadong",
            "umar": "Umar Nurmagomedov", "arman": "Arman Tsarukyan", "gaethje": "Justin Gaethje", "jones": "Jon Jones",
            "jsilva": "Jean Silva", "bsilva": "Bruno Silva", "nsilva": "Natalia Silva", "msilva": "Mairon Silva"}


def _world() -> None:
    from ufcpredictor import db
    from ufcpredictor.ingest.normalize import normalize_name

    today = date.today()
    with db.session() as conn:
        for fid, name in FIGHTERS.items():
            conn.execute("INSERT INTO fighters(fighter_id, name, name_norm) VALUES (?,?,?)", (fid, name, normalize_name(name)))
        events = [("ev300", "UFC 300", (today - timedelta(days=170)).isoformat(), 300),
                  ("ev323", "UFC 323", (today - timedelta(days=45)).isoformat(), 323),
                  ("ev_old", "UFC Fight Night: O'Malley vs. Song", "2023-02-04", None),
                  ("ev_s1", "UFC Fight Night 1", "2024-01-01", None), ("ev_s2", "UFC Fight Night 2", "2025-01-01", None)]
        for eid, name, d, num in events:
            conn.execute("INSERT INTO events(event_id, name, date, event_number, status) VALUES (?,?,?,?, 'completed')",
                         (eid, name, d, num))
        bouts = [("b300", "ev300", "merab", "yan"), ("b323", "ev323", "merab", "yan"), ("b_old", "ev_old", "omalley", "song"),
                 ("b_s1", "ev_s1", "jsilva", "bsilva"), ("b_s2", "ev_s2", "nsilva", "msilva")]
        for bid, eid, a, b in bouts:
            conn.execute("""INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name,
                            fighter2_name) VALUES (?,?,0,?,?,?,?)""", (bid, eid, a, b, FIGHTERS[a], FIGHTERS[b]))


def _yt_client(feed: str | Exception = FEED, robots: str = ALLOW_ALL, seen: list | None = None):
    from ufcpredictor.http import HttpClient, _Robots

    _Robots.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=robots)
        if request.url.path == "/feeds/videos.xml":
            if isinstance(feed, Exception):
                raise feed
            return httpx.Response(200, text=feed, headers={"content-type": "text/xml; charset=UTF-8"})
        return httpx.Response(404)

    return HttpClient("youtube_views", min_interval=0.0, max_retries=0, transport=httpx.MockTransport(handler))


# =============================================================================== YouTube feed
def test_parse_feed_fixture():
    from ufcpredictor.sources.youtube_feed import parse_feed

    vids = parse_feed(FEED)
    assert [v["video_id"] for v in vids] == ["testvid0001", "testvid0002", "testvid0003"]
    assert vids[0] == {"video_id": "testvid0001", "title": "UFC 323: Merab Dvalishvili vs Petr Yan 2 | Full Fight",
                       "published": "2026-11-18T20:00:06+00:00", "views": 904512, "likes": 18234}
    assert vids[1]["likes"] is None and vids[1]["views"] == 120045      # no starRating -> likes unknown, not 0
    assert vids[2]["likes"] == 0 and vids[2]["views"] == 0


@pytest.mark.parametrize("bad", ["<html><body>Not a feed</body></html>", "<feed", "",
                                 '<!DOCTYPE x [<!ENTITY a "aaaa">]><feed xmlns="http://www.w3.org/2005/Atom"/>'])
def test_parse_feed_rejects_garbage(bad):
    from ufcpredictor.sources.youtube_feed import FeedParseError, parse_feed

    with pytest.raises(FeedParseError):
        parse_feed(bad)


def test_update_appends_snapshots_and_links(tmp_db, monkeypatch):
    from ufcpredictor import db
    from ufcpredictor.sources import youtube_feed as Y

    _world()
    clock = {"t": "2026-11-19T10:17:00Z"}
    monkeypatch.setattr(Y.db, "utcnow_iso", lambda: clock["t"])
    assert Y.update(client=_yt_client())["status"] == "ok"
    clock["t"] = "2026-11-20T10:17:00Z"
    res = Y.update(client=_yt_client(FEED.replace('views="904512"', 'views="950001"')))
    assert res["status"] == "ok" and res["videos"] == 3
    rows = db.query("SELECT * FROM youtube_video_stats WHERE video_id='testvid0001' ORDER BY fetched_at")
    assert [(r["fetched_at"], r["views"], r["likes"]) for r in rows] == [
        ("2026-11-19T10:17:00Z", 904512, 18234), ("2026-11-20T10:17:00Z", 950001, 18234)]
    links = {r["video_id"]: r for r in db.query("SELECT * FROM youtube_video_links")}
    assert links["testvid0001"]["event_id"] == "ev323" and links["testvid0001"]["bout_id"] == "b323"
    assert json.loads(links["testvid0001"]["fighter_ids"]) == ["merab", "yan"]
    assert json.loads(links["testvid0002"]["fighter_ids"]) == ["jones"] and links["testvid0002"]["bout_id"] is None
    assert links["testvid0003"]["fighter_ids"] is None and links["testvid0003"]["event_id"] is None
    runs = db.query("SELECT status, n_rows FROM collector_runs WHERE collector='youtube_views'")
    assert [(r["status"], r["n_rows"]) for r in runs] == [("ok", 3), ("ok", 3)]


def test_title_linker_never_guesses(tmp_db):
    from ufcpredictor.sources.youtube_feed import TitleLinker

    _world()
    lk = TitleLinker()
    pub = date.today().isoformat()
    # surname-only rematch without an event number: the fighters are certain, the bout is not
    r = lk.link("Dvalishvili vs Yan 2 | Highlights", pub)
    assert r["bout_id"] is None and r["fighter_ids"] == ["merab", "yan"] and r["event_id"] is None
    # an event number settles it
    r = lk.link("UFC 300 Free Fight: Dvalishvili vs. Yan", pub)
    assert (r["event_id"], r["bout_id"]) == ("ev300", "b300")
    # an old fight, unique in the whole history
    r = lk.link("Free Fight: Sean O'Malley vs Song Yadong", pub)
    assert (r["bout_id"], r["event_id"], r["fighter_ids"]) == ("b_old", "ev_old", ["omalley", "song"])
    # "Silva vs Silva" matches two different pairs -> nothing linked
    r = lk.link("Silva vs Silva: Free Fight", pub)
    assert r == {"event_id": None, "bout_id": None, "fighter_ids": None, "method": None}
    # unknown names / no names / unknown event number
    assert lk.link("John Doe vs Max Mustermann", pub)["fighter_ids"] is None
    assert lk.link("UFC 999 Countdown", pub)["event_id"] is None
    assert lk.link(None, pub)["method"] is None


def test_update_respects_robots_txt(tmp_db):
    from ufcpredictor import db
    from ufcpredictor.sources import youtube_feed as Y

    seen: list[str] = []
    res = Y.update(client=_yt_client(robots=YT_ROBOTS, seen=seen))
    assert res["status"] == "robots_disallowed" and res["videos"] == 0
    assert seen == ["/robots.txt"]                       # the feed itself was never requested
    assert db.query("SELECT COUNT(*) n FROM youtube_video_stats")[0]["n"] == 0
    assert db.query("SELECT status FROM collector_runs")[0]["status"] == "robots_disallowed"


@pytest.mark.parametrize("feed", [httpx.ConnectError("boom"), httpx.ReadTimeout("slow"), "<html>oops</html>"])
def test_update_fails_soft(tmp_db, feed):
    from ufcpredictor import db
    from ufcpredictor.sources import youtube_feed as Y

    res = Y.update(client=_yt_client(feed=feed))         # must not raise
    assert res["status"] == "error" and res["videos"] == 0 and res["message"]
    assert db.query("SELECT COUNT(*) n FROM youtube_video_stats")[0]["n"] == 0
    assert db.query("SELECT status FROM collector_runs")[0]["status"] == "error"


def test_update_never_logs_a_stale_copy(tmp_db, monkeypatch):
    """A failed fetch after a good one must not re-log the cached feed as a new snapshot."""
    from ufcpredictor import db
    from ufcpredictor.sources import youtube_feed as Y

    clock = {"t": "2026-11-19T10:17:00Z"}
    monkeypatch.setattr(Y.db, "utcnow_iso", lambda: clock["t"])
    assert Y.update(client=_yt_client())["videos"] == 3
    clock["t"] = "2026-11-20T10:17:00Z"
    assert Y.update(client=_yt_client(feed=httpx.ConnectError("down")))["status"] == "error"
    assert db.query("SELECT COUNT(DISTINCT fetched_at) n FROM youtube_video_stats")[0]["n"] == 1


def test_offline_mode_fetches_nothing(tmp_db):
    from ufcpredictor import config, market_benchmark as MB
    from ufcpredictor.sources import youtube_feed as Y

    config.configure(offline=True)
    assert Y.update()["status"] == "offline"
    assert MB.collect()["status"] == "offline"


def test_pipeline_steps_registered():
    from ufcpredictor.ingest import pipeline as P

    for name in ("youtube_views", "hidden_benchmark"):
        assert name in P.STEP_ORDER and name in P.STEPS
        assert P.STEP_ORDER.index(name) < P.STEP_ORDER.index("finalize")
        assert P.STEP_SOURCE[name] is None          # not a public data source (no source_status row)


# =============================================================================== hidden benchmark
def _pm_transport(seen: list | None = None, fail: str | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        if fail == "connect" and request.url.path != "/robots.txt":
            raise httpx.ConnectError("no route")
        if request.url.path == "/robots.txt":
            return httpx.Response(404, text="404 page not found")
        if fail == "503":
            return httpx.Response(503)
        if fail == "html":
            return httpx.Response(200, text="<html>maintenance</html>")
        if request.url.path == "/events":
            off = int(request.url.params.get("offset", "0"))
            return httpx.Response(200, json=OPEN if off == 0 else [])
        if request.url.path == "/events/900009":
            return httpx.Response(200, json=CLOSED)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("title,kind,extra", [
    ("UFC: Who Will Petr Yan Fight Next?", "next_fight", {"subject_name": "Petr Yan"}),
    ("Who Will Dricus Du Plessis Fight Next?", "next_fight", {"subject_name": "Dricus Du Plessis"}),
    ("Who will be UFC Light Heavyweight champion at the end of 2026?", "division_champion", {"division": "Light Heavyweight"}),
    ("Who will be UFC Women's Strawweight champion at the end of 2026?", "division_champion", {"division": "Women's Strawweight"}),
    ("Who will become a UFC champion in 2026?", "title_window", {}),
])
def test_classify_event(title, kind, extra):
    from ufcpredictor.market_benchmark import classify_event

    got = classify_event(title)
    assert got["kind"] == kind and all(got[k] == v for k, v in extra.items())


@pytest.mark.parametrize("title", ["UFC Fight Night: Jirí Procházka vs. Navajo Stirling (Light Heavyweight, Main Card)",
                                   "Who will be UFC Pound-For-Pound #1 at the end of 2026?",
                                   "Will Islam Makhachev retire from the UFC by the end of 2027?", "", None])
def test_classify_event_ignores_other_questions(title):
    from ufcpredictor.market_benchmark import classify_event

    assert classify_event(title) is None


def test_parse_outcomes_skips_placeholders():
    from ufcpredictor.market_benchmark import parse_outcomes

    outs = {o["outcome_name"]: o for o in parse_outcomes(OPEN[0])}
    assert set(outs) == {"Sean O'Malley", "Song Yadong", "Umar Nurmagomedovv", "Other"}
    assert outs["Sean O'Malley"]["price_yes"] == 0.65 and outs["Sean O'Malley"]["best_ask"] == 0.66
    assert outs["Other"]["is_other"] == 1
    closed = {o["outcome_name"]: o for o in parse_outcomes(CLOSED)}
    assert closed["Petr Yan"]["resolved_yes"] == 1 and closed["Sean O'Malley"]["resolved_yes"] == 0
    assert closed["Petr Yan"]["resolved_at"].startswith("2027-02-17")
    assert "Placeholder C" not in closed


def test_collect_logs_prices_and_maps_only_confident_names(tmp_db, monkeypatch):
    from ufcpredictor import db, market_benchmark as MB

    _world()
    clock = {"t": "2027-01-10T10:17:00Z"}
    monkeypatch.setattr(MB.db, "utcnow_iso", lambda: clock["t"])
    seen: list[str] = []
    res = MB.collect(transport=_pm_transport(seen))
    clock["t"] = "2027-01-11T10:17:00Z"
    assert res["status"] == "ok" and res["outcomes"] == 8 and res["snapshots"] == 7
    assert res["requests"] == len(seen) <= 3                         # robots.txt + one listing page (+ none to refresh)
    assert all("gamma-api.polymarket.com" in u for u in seen)
    m = {r["outcome_name"] + "|" + r["kind"]: r for r in db.query("SELECT * FROM polymarket_markets")}
    yan = m["Sean O'Malley|next_fight"]
    assert yan["subject_fighter_id"] == "yan" and yan["outcome_fighter_id"] == "omalley"
    assert m["Umar Nurmagomedovv|next_fight"]["outcome_fighter_id"] is None     # misspelt: left unmapped
    assert m["Other|next_fight"]["outcome_fighter_id"] is None
    assert m["Arman Tsarukyan|division_champion"]["division"] == "Lightweight"
    assert m["Sean O'Malley|title_window"]["resolved_yes"] == 1
    MB.collect(transport=_pm_transport())                            # second run appends, never overwrites
    n = db.query("SELECT market_id, COUNT(*) n FROM polymarket_prices GROUP BY market_id")
    assert {r["n"] for r in n} == {2} and len(n) == 7
    assert db.query("SELECT first_seen_at FROM polymarket_markets WHERE market_id='800001'")[0]["first_seen_at"] == \
        "2027-01-10T10:17:00Z"
    # nothing about this collector reaches the public data-source / data-issue tables or the fetch log
    assert db.query("SELECT COUNT(*) n FROM source_status")[0]["n"] == 0
    assert db.query("SELECT COUNT(*) n FROM data_issues")[0]["n"] == 0
    assert db.query("SELECT COUNT(*) n FROM fetch_log")[0]["n"] == 0


def test_collect_rereads_closed_events_for_resolution(tmp_db):
    from ufcpredictor import db, market_benchmark as MB

    _world()
    store = MB.store([{**CLOSED, "closed": False, "markets": [{**mk, "closed": False, "active": True,
                                                                "outcomePrices": "[\"0.4\", \"0.6\"]"}
                                                               for mk in CLOSED["markets"]]}],
                     "2027-01-01T10:00:00Z", MB._Mapper())
    assert store["resolved"] == 0
    seen: list[str] = []
    res = MB.collect(transport=_pm_transport(seen))
    assert res["refreshed"] == 1 and any(u.endswith("/events/900009") for u in seen)
    r = db.query("SELECT resolved_yes, resolved_at, closed FROM polymarket_markets WHERE market_id='800091'")[0]
    assert r["resolved_yes"] == 1 and r["closed"] == 1 and r["resolved_at"].startswith("2027-02-17")
    seen.clear()
    MB.collect(transport=_pm_transport(seen))                        # resolved -> not re-read again
    assert not any("/events/900009" in u for u in seen)


@pytest.mark.parametrize("fail", ["connect", "503", "html"])
def test_collect_fails_soft(tmp_db, fail):
    from ufcpredictor import db, market_benchmark as MB

    res = MB.collect(transport=_pm_transport(fail=fail))            # must not raise
    assert res["status"] == "error" and res["snapshots"] == 0
    assert "polymarket" not in res["message"].lower()               # neutral messages (they reach job logs)
    assert db.query("SELECT status FROM collector_runs")[0]["status"] == "error"
    assert db.query("SELECT COUNT(*) n FROM polymarket_prices")[0]["n"] == 0


def test_collect_respects_robots(tmp_db):
    from ufcpredictor import market_benchmark as MB

    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /events\n")
        return httpx.Response(200, json=OPEN)

    res = MB.collect(transport=httpx.MockTransport(handler))
    assert res["status"] == "robots_disallowed" and seen == ["/robots.txt"]


def _resolved(market_id, kind, y, resolved_at, fighter="arman", end_date=None, event_id="e1", other=0):
    return {"market_id": market_id, "event_id": event_id, "kind": kind, "question": f"Q {market_id}",
            "outcome_name": "x", "outcome_fighter_id": fighter, "is_other": other, "closed": 1, "resolved_yes": y,
            "resolved_at": resolved_at, "end_date": end_date, "last_seen_at": resolved_at}


def test_evaluate_on_synthetic_resolved_markets(tmp_db):
    from ufcpredictor import config, db, market_benchmark as MB

    markets = [_resolved("A", "next_fight", 1, "2027-03-10 05:00:00+00"),
               _resolved("B", "next_fight", 0, "2027-03-10 05:00:00+00", event_id="e2"),
               _resolved("C", "next_fight", 1, "2027-03-10 05:00:00+00"),          # no model number -> left out
               _resolved("D", "division_champion", 1, "2027-12-31 17:00:00+00", end_date="2028-01-01T04:59:00Z",
                         event_id="e3"),
               _resolved("O", "next_fight", 0, "2027-03-10 05:00:00+00", fighter=None, other=1)]
    prices = [("A", "2027-03-01T10:00:00Z", 0.6), ("A", "2027-03-02T09:00:00Z", 0.7),
              ("A", "2027-03-02T23:00:00Z", 0.8),                                  # last snapshot of the day counts
              ("A", "2027-03-10T10:00:00Z", 1.0),                                  # on resolution day: excluded
              ("B", "2027-03-01T10:00:00Z", 0.3), ("C", "2027-03-01T10:00:00Z", 0.5),
              ("D", "2027-01-05T10:00:00Z", 0.2), ("O", "2027-03-01T10:00:00Z", 0.1)]
    probs = [("A", "2027-03-01", "matchcast", 0.5), ("A", "2027-03-02", "matchcast", 0.7),
             ("A", "2027-03-10", "matchcast", 0.9), ("B", "2027-03-01", "matchcast", 0.1),
             ("C", "2027-03-01", "matchcast", None), ("D", "2027-01-05", "crowncast", 0.4)]
    with db.session() as conn:
        db.upsert_many(conn, "polymarket_markets", markets, ["market_id"])
        conn.executemany("INSERT INTO polymarket_prices(market_id, fetched_at, price_yes) VALUES (?,?,?)", prices)
        conn.executemany("INSERT INTO benchmark_model_probs(market_id, made_on, model, p) VALUES (?,?,?,?)", probs)
    res = MB.evaluate()
    mc = res["matchcast"]
    assert (mc["n_questions"], mc["n_events"], mc["n_pairs"]) == (2, 2, 3)
    # A: market (0.4^2 + 0.2^2)/2 = 0.10, model (0.5^2 + 0.3^2)/2 = 0.17; B: market 0.09, model 0.01
    assert mc["mean"]["market"]["brier"] == pytest.approx((0.10 + 0.09) / 2)
    assert mc["mean"]["model"]["brier"] == pytest.approx((0.17 + 0.01) / 2)
    ll_mk = ((-math.log(0.6) - math.log(0.8)) / 2 - math.log(0.7)) / 2
    ll_md = ((-math.log(0.5) - math.log(0.7)) / 2 - math.log(0.9)) / 2
    assert mc["mean"]["market"]["log_loss"] == pytest.approx(ll_mk)
    assert mc["mean"]["model"]["log_loss"] == pytest.approx(ll_md)
    assert mc["last"]["model"]["brier"] == pytest.approx((0.09 + 0.01) / 2)       # A's last pair: 0.7 -> 0.09
    assert mc["mean"]["model_minus_market"]["brier"] == pytest.approx(0.09 - 0.095)
    assert res["coverage"]["next_fight"] == {"resolved": 3, "mapped": 3, "scored": 2}   # C: no model p; Other excluded
    cc = res["crowncast"]
    assert cc["n_questions"] == 1 and cc["mean"]["model"]["brier"] == pytest.approx(0.36)
    assert cc["one_year"]["n_questions"] == 1                       # 361 days before the window ends
    path = config.get_settings().artifacts_dir / "internal" / MB.ARTIFACT
    assert path.exists() and json.loads(path.read_text())["internal_only"] is True


def test_evaluate_empty_db(tmp_db):
    from ufcpredictor import market_benchmark as MB

    res = MB.evaluate(write=False)
    assert res["matchcast"] == {"n_questions": 0, "kinds": ["next_fight"]} and res["questions"] == []


def test_model_snapshots(tmp_db):
    from ufcpredictor import db, market_benchmark as MB

    _world()
    today = MB._today()
    MB.store(OPEN, f"{today}T10:00:00Z", MB._Mapper())
    live = {"model": {"label": "MatchCast 1.0"}, "fighters": {
        "yan": {"booked": None, "candidates": [{"opponent_id": "omalley", "p": 0.4}], "p_all": {"omalley": 0.4, "x": 0.1}}}}
    assert MB.snapshot_matchcast(live) == {"questions": 2, "with_p": 1}        # O'Malley yes, Song not a candidate
    rows = {r["market_id"]: r for r in db.query("SELECT * FROM benchmark_model_probs WHERE model='matchcast'")}
    assert rows["800001"]["p"] == 0.4 and rows["800002"]["note"] == "not_a_candidate"
    live["fighters"]["yan"]["booked"] = {"opponent_id": "song"}
    MB.snapshot_matchcast(live)
    assert db.query("SELECT note FROM benchmark_model_probs WHERE market_id='800001'")[0]["note"] == "booked"
    fc = {"generated_at": "x", "fighters": [{"fighter_id": "arman", "p_within": {"1": 0.25}}],
          "current_champions": [{"fighter_id": "gaethje"}]}
    assert MB.snapshot_crowncast(fc) == {"questions": 3, "with_p": 2}          # Arman twice, Gaethje is champion
    notes = {r["market_id"]: (r["p"], r["note"]) for r in db.query(
        "SELECT * FROM benchmark_model_probs WHERE model='crowncast'")}
    assert notes["800011"] == (0.25, None) and notes["800012"] == (None, "current_champion")


# =============================================================================== no leak into the public site
def test_public_code_never_reads_the_hidden_benchmark():
    from pathlib import Path

    import ufcpredictor

    pkg = Path(ufcpredictor.__file__).parent
    public = ["export.py", "seo.py", "seo_extra.py", "seo_i18n.py", "services.py", "og_images.py", "calendar_ics.py",
              "api/app.py", "insights.py", "insights_deep.py", "chart_data.py", "model_names.py", "track_record.py"]
    for f in public:
        text = (pkg / f).read_text(encoding="utf-8").lower()
        for needle in ("polymarket", "market_benchmark", "benchmark_model_probs", "hidden_benchmark"):
            assert needle not in text, f"{f} mentions {needle}"
    frontend = pkg.parent / "frontend" / "src"
    if frontend.exists():
        for p in frontend.rglob("*.ts*"):
            assert "polymarket" not in p.read_text(encoding="utf-8").lower(), p


def test_export_does_not_leak_benchmark_data(tmp_db, tmp_path, monkeypatch):
    from helpers import make_world

    from ufcpredictor import market_benchmark as MB
    from ufcpredictor.export import export_site
    from ufcpredictor.ingest import pipeline
    from ufcpredictor.sources import youtube_feed as Y

    make_world(n_events=24, fighters_per_div=6)
    MB.collect(transport=_pm_transport())
    MB.store([CLOSED], "2027-01-01T10:00:00Z", MB._Mapper())
    MB.evaluate()
    Y.update(client=_yt_client())
    monkeypatch.setattr(pipeline, "STEP_ORDER", ["hidden_benchmark", "youtube_views"])
    monkeypatch.setattr(pipeline, "STEPS", {"hidden_benchmark": lambda p, full=False: MB.collect(transport=_pm_transport()),
                                            "youtube_views": lambda p, full=False: {"status": "ok"}})
    pipeline.update_all()                                   # the step summary lands in meta('last_update')
    out = tmp_path / "site"
    export_site(out)
    assert '"cards":[]' in (out / "data" / "fight_day.json").read_text(encoding="utf-8")     # the fight-day timer reads it
    needles = ["polymarket", "gamma-api", "hidden_benchmark", "petr yan fight", "lightweight champion on"]
    hits = []
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".html", ".xml", ".txt", ".js", ".ics", ".webmanifest", ""):
            text = p.read_text(encoding="utf-8", errors="ignore").lower()
            hits += [(str(p.relative_to(out)), n) for n in needles if n in text]
    assert not hits, hits
