"""Search pages (ufcpredictor/seo.py): slugs, prerendered shells, sitemap lastmod, redirects."""
import json
from pathlib import Path

from ufcpredictor import seo

BASE_HTML = """<!doctype html><html><head><title>MMA Predictor</title>
<meta name="description" content="x" /><link rel="canonical" href="https://mmapredictor.net/" />
<meta property="og:title" content="x" /><meta property="og:description" content="x" /><meta property="og:url" content="x" />
<meta name="twitter:title" content="x" /><meta name="twitter:description" content="x" />
<meta property="og:image" content="https://mmapredictor.net/og-image.png" /><meta name="twitter:image" content="x" />
<script type="application/ld+json">{"@type":"WebSite"}</script>
</head><body><div id="root"></div><noscript>js</noscript></body></html>"""


def _bout(a, aid, b, bid, main=False):
    return {"bout_order": 0, "is_main_event": main, "weight_class": "Lightweight", "scheduled_rounds": 5 if main else 3,
            "title_fight": False, "fighter1": {"fighter_id": aid, "name": a}, "fighter2": {"fighter_id": bid, "name": b},
            "p_fighter1_wins": 0.38, "p_decision": 0.29, "p_ko": 0.51, "p_sub": 0.2,
            "outcomes": {"A_KO": 0.1, "A_SUB": 0.14, "A_DEC": 0.14, "B_KO": 0.42, "B_SUB": 0.06, "B_DEC": 0.14},
            "pick": {"winner": b, "winner_id": bid, "p_win": 0.62, "method": "KO/TKO", "p_method": 0.42,
                     "round": {"round": 1, "p_given_method": 0.32}},
            "why": {"summary": f"The model leans to {b} mainly on age.", "factors_for": [{"label": "Age", "detail": "x", "impact": 0.3}],
                    "factors_against": []}}


def _site(tmp_path: Path) -> Path:
    out = tmp_path / "site"
    d = out / "data"
    (d / "predictions").mkdir(parents=True)
    (d / "picks").mkdir(parents=True)
    (out / "index.html").write_text(BASE_HTML)
    ev = {"event_id": "espn:1", "name": "UFC 335: Oliveira vs. Lopes", "date": "2099-12-12", "location": "Las Vegas, Nevada, U.S.",
          "event_type": "numbered", "hypothetical": False}
    (d / "predictions" / "index.json").write_text(json.dumps({"events": [
        {"key": "espn:1", "file": "predictions/espn_1.json", "name": ev["name"], "date": ev["date"], "hypothetical": False},
        {"key": "UFC 340", "file": "predictions/UFC_340.json", "name": "UFC 340", "date": "2099-12-30", "hypothetical": True}]}))
    m = {"rank": 1, "fighter1": {"name": "A One"}, "fighter2": {"name": "B Two"}, "probability": 0.05, "division": "Lightweight"}
    (d / "predictions" / "espn_1.json").write_text(json.dumps({"event": ev, "matchups": [m],
        "announced_main_event": {"fighter1": "Charles Oliveira", "fighter2": "Diego Lopes"}}))
    (d / "predictions" / "UFC_340.json").write_text(json.dumps({"event": {"name": "UFC 340", "date": "2099-12-30", "hypothetical": True},
                                                                "matchups": [m], "announced_main_event": None}))
    (d / "picks" / "index.json").write_text(json.dumps({"events": [{"event_id": "espn:1", "name": ev["name"], "date": ev["date"]}]}))
    (d / "picks" / "espn_1.json").write_text(json.dumps({"event": ev, "bouts": [
        _bout("Charles Oliveira", "oli", "Diego Lopes", "lop", main=True), _bout("Jiří Procházka", "pro", "Navajo Stirling", "sti")]}))
    (d / "model_performance.json").write_text(json.dumps({"fight_picks": {"winner_accuracy": 0.626, "exact_outcome_accuracy": 0.34,
                                                                          "n_bouts": 5819, "years": [2015, 2026]}}))
    return out


def test_slugs():
    assert seo.event_slug("UFC 335: Oliveira vs. Lopes", "2026-12-12") == "ufc-335"
    assert seo.event_slug("UFC 338", None) == "ufc-338"
    assert seo.event_slug("UFC Fight Night: Dallas", "2027-01-16") == "ufc-fight-night-2027-01-16"
    assert seo.fight_slug("Jiří Procházka", "Navajo Stirling", "ufc-335") == "jiri-prochazka-vs-navajo-stirling-ufc-335"
    assert seo.tidy("in Nevada, U.S.. In the") == "in Nevada, U.S. In the"
    sl = seo.fighter_slugs([("aaaaaa111", "Bruno Silva"), ("bbbbbb222", "Bruno Silva"), ("c", "José Aldo")])
    assert sl == {"aaaaaa111": "bruno-silva-aaaaaa", "bbbbbb222": "bruno-silva-bbbbbb", "c": "jose-aldo"}


def test_build_pages_shells_sitemap(tmp_db, tmp_path):
    out = _site(tmp_path)
    prof = {"summary": {"name": "Diego Lopes", "division": "Featherweight", "nationality": "Brazil", "ufc_record": "7-3-0",
                        "rank": 2, "roster_status": {"code": "active"}}, "bio": {}, "stats": {"slpm": 3.9, "sig_acc": 0.47},
            "fights": []}
    gone = {"summary": {"name": "Old Timer", "roster_status": {"code": "not_on_roster"}}, "bio": {}, "stats": {}, "fights": [{}]}
    r = seo.build(out, [("lop", "Diego Lopes", prof), ("old", "Old Timer", gone)])
    assert r["pages"] > 5
    html = (out / "predictions" / "ufc-335.html").read_text()
    assert "<title>UFC 335 Predictions &amp; Picks: Charles Oliveira vs. Diego Lopes" in html
    assert '<link rel="canonical" href="https://mmapredictor.net/predictions/ufc-335"' in html
    assert '<div id="root"><div class="prerender">' in html and 'href="/fights/charles-oliveira-vs-diego-lopes-ufc-335"' in html
    assert "Diego Lopes to beat Charles Oliveira (62% to win), most likely by KO/TKO in round 1" in html
    assert '"@type": "SportsEvent"' in html and '"@type": "WebSite"' not in html
    assert (out / "fights" / "jiri-prochazka-vs-navajo-stirling-ufc-335.html").exists()
    assert (out / "predictions" / "ufc-340.html").exists()
    # React page data mirrors the prerendered text
    pd = json.loads((out / "data" / "pages" / "event" / "ufc-335.json").read_text())
    assert pd["intro"] in html and len(pd["fights"]) == 2
    # fighter: summary + next fight; long-gone fighters are noindex and out of the sitemap
    assert "Next fight: vs. Charles Oliveira" in prof["seo"]["summary"]
    assert '<meta name="robots" content="noindex"' in (out / "fighters" / "old-timer.html").read_text()
    idx = (out / "sitemap.xml").read_text()
    assert "<sitemapindex" in idx and "sitemap-main.xml" in idx and "sitemap-fighters.xml" in idx
    sm = (out / "sitemap-fighters.xml").read_text() + (out / "sitemap-main.xml").read_text()
    assert "/fighters/diego-lopes</loc>" in (out / "sitemap-fighters.xml").read_text() and "/fighters/old-timer</loc>" not in sm
    assert "/predictions/ufc-335</loc>" in (out / "sitemap-main.xml").read_text()
    assert 'href="/fights/charles-oliveira-vs-diego-lopes-ufc-335"' in (out / "index.html").read_text()
    assert prof["seo"]["path"] == "/fighters/diego-lopes"
    assert 'href="/fighters/diego-lopes"' in (out / "fights" / "charles-oliveira-vs-diego-lopes-ufc-335.html").read_text()
    assert json.loads((out / "data" / "fighters" / "slugs.json").read_text())["diego-lopes"] == "lop"
    assert "/fighters/lop  /fighters/diego-lopes  301" in (out / "_redirects").read_text()
    assert "<priority>" not in sm and "predict?" not in sm
    assert "Disallow" not in (out / "robots.txt").read_text()
    assert "/*  /index.html  404" in (out / "_redirects").read_text()
    assert (out / f"{seo.INDEXNOW_KEY}.txt").read_text() == seo.INDEXNOW_KEY


def test_lastmod_only_changes_with_content(tmp_db, tmp_path):
    from ufcpredictor import db

    out = _site(tmp_path)
    seo.build(out, [])
    with db.session() as conn:
        conn.execute("UPDATE seo_pages SET lastmod='2000-01-01'")
    seo.build(out, [])   # same content: the old date is kept
    assert "<lastmod>2000-01-01</lastmod>" in (out / "sitemap-main.xml").read_text()
    assert json.loads((tmp_path / "site-indexnow.json").read_text())["urls"] == []


def test_feed(tmp_db, tmp_path):
    out = _site(tmp_path)
    seo.build(out, [])
    feed = (out / "feed.xml").read_text()
    assert "<rss version=\"2.0\">" in feed and "https://mmapredictor.net/predictions/ufc-335</link>" in feed
    assert "| MMA Predictor</title>" not in feed


def test_preview_images(tmp_db, tmp_path):
    import pytest

    from ufcpredictor import og_images

    if not og_images.available():
        pytest.skip("Pillow not installed")
    out = _site(tmp_path)
    seo.build(out, [])
    assert (out / "og" / "fights" / "charles-oliveira-vs-diego-lopes-ufc-335.png").stat().st_size > 5000
    html = (out / "fights" / "charles-oliveira-vs-diego-lopes-ufc-335.html").read_text()
    assert 'content="https://mmapredictor.net/og/fights/charles-oliveira-vs-diego-lopes-ufc-335.png"' in html


def test_dream_fight_pages(tmp_db, tmp_path):
    out = _site(tmp_path)
    (out / "data" / "sim").mkdir(parents=True)
    fight = {"a": {"id": "mcg", "name": "Conor McGregor", "year": 2016, "record": "9-1"},
             "b": {"id": "hol", "name": "Max Holloway", "year": 2025, "record": "20-8"},
             "division": "Lightweight", "rounds": 5, "venue": "UFC Apex, Las Vegas",
             "p": [0.3, 0.05, 0.21, 0.08, 0.04, 0.32], "r_ko": [0.4, 0.3, 0.15, 0.1, 0.05], "r_sub": [0.3, 0.3, 0.2, 0.1, 0.1]}
    (out / "data" / "sim" / "dream.json").write_text(json.dumps({"fights": [fight]}))
    seo.build(out, [])
    html = (out / "dream-fights" / "conor-mcgregor-2016-vs-max-holloway-2025.html").read_text()
    assert "Conor McGregor (2016) vs. Max Holloway (2025): Who Would Win?" in html
    assert "The model gives Conor McGregor a 56% chance to win" in html
    assert "/simulator?a=mcg&amp;ay=2016&amp;b=hol&amp;by=2025&amp;r=5&amp;div=Lightweight" in html
    assert (out / "dream-fights.html").exists()
    assert "/dream-fights/conor-mcgregor-2016-vs-max-holloway-2025" in (out / "simulator.html").read_text()
    from ufcpredictor import og_images

    if og_images.available():
        assert (out / "og" / "dream-fights" / "conor-mcgregor-2016-vs-max-holloway-2025.png").exists()
    sm = seo.dream_summary(fight)
    assert sm["winner_method"] == "KO/TKO" and sm["winner_round"] == 1


def test_schedule_compare_rankings(tmp_db, tmp_path):
    out = _site(tmp_path)
    d = out / "data"
    (d / "fighters").mkdir(parents=True, exist_ok=True)
    roster = [{"fighter_id": f"f{i}", "name": f"Fighter {i}", "division": "Lightweight", "rank": (i if i < 10 else None),
               "is_champion": i == 0, "elo": 1700 - 10 * i + (60 if i == 8 else 0), "ufc_record": "5-1-0",
               "days_since_last_fight": 100, "roster_status": {"code": "active"}} for i in range(20)]
    (d / "fighters" / "all.json").write_text(json.dumps({"fighters": roster}))
    prof = {"summary": {"name": "X", "ufc_record": "1-0", "elo": 1500}, "bio": {"reach_in": 72}, "stats": {"slpm": 4.0}}
    seo.build(out, [("oli", "Charles Oliveira", prof), ("lop", "Diego Lopes", {**prof, "bio": {"reach_in": 70}})])
    assert "UFC 335" in (out / "ufc-schedule.html").read_text()
    cmp_html = (out / "compare" / "charles-oliveira-vs-diego-lopes.html").read_text()
    assert "Charles Oliveira vs. Diego Lopes: stats comparison" in cmp_html and "72 in" in cmp_html
    fight = json.loads((d / "pages" / "fight" / "charles-oliveira-vs-diego-lopes-ufc-335.json").read_text())
    assert fight["compare_path"] == "/compare/charles-oliveira-vs-diego-lopes"
    rk = json.loads((d / "pages" / "rankings" / "lightweight.json").read_text())
    assert rk["rows"][0]["elo_rank"] == 1 and len(rk["rows"]) == 15
    assert any("underrated" in n for n in rk["notes"])   # Fighter 8: official #8, much higher by Elo
    assert (out / "rankings.html").exists() and (out / "rankings" / "lightweight.html").exists()


def test_finish_phrase_for_recaps():
    from ufcpredictor.seo import finish_phrase

    assert finish_phrase("KO/TKO", "Punches", 2, 194) == "by KO/TKO (punches) in round 2 (3:14)"
    assert finish_phrase("SUB", "Rear Naked Choke", 1, 65) == "by submission (rear naked choke) in round 1 (1:05)"
    assert finish_phrase("DEC_U", "Smith 29-28 x3", 3, 300) == "by unanimous decision"
    assert finish_phrase("Decision", None, 3, None) == "by decision"
    assert finish_phrase(None, None, None, None) == ""


def test_strike_detail_cleanup():
    from ufcpredictor.seo import finish_phrase, strike_detail

    assert strike_detail("Kick to Head At DistanceWheel Kick") == "Wheel Kick"
    assert strike_detail("Punch to Head At Distance") == "punch to the head"
    assert strike_detail("Elbows to Head On Ground") == "elbow to the head on the ground"
    assert strike_detail("Rear Naked Choke") == "Rear Naked Choke"
    assert finish_phrase("KO/TKO", "Kick to Head At DistanceWheel Kick", 3, 174) == "by KO/TKO (wheel kick) in round 3 (2:54)"


def test_llms_txt(tmp_db, tmp_path):
    out = _site(tmp_path)
    seo.build(out, [])
    t = (out / "llms.txt").read_text(encoding="utf-8")
    assert t.startswith("# MMA Predictor\n\n> ")
    assert "/predictions/ufc-335" in t and "UFC 335: Oliveira vs. Lopes predictions" in t
    assert "model pick Diego Lopes (62%)" in t and "/es/predicciones" in t and "/model" in t
    assert "not betting advice" in t
    assert "UFC 340" not in t    # not-yet-scheduled events are left out
    import re
    assert not re.search(r"(?i)\b(odds|sportsbook|parlay|lock)\b", t)


def test_sources_credits_and_past_odds_disclosure(tmp_db):
    """The closing-odds dataset is credited (CC BY 4.0), hidden inputs stay unnamed, and "stats only" is described honestly."""
    from ufcpredictor import db, services

    src = seo.STATIC_PAGES["/sources"][2]
    for x in ("Noah Bair", "github.com/nlbair/ufc-data", "creativecommons.org/licenses/by/4.0", "martj42/ufc-rankings", "MMA News", "Sherdog"):
        assert x in src
    about = seo.STATIC_PAGES["/about"][2]
    assert "who was favoured going into them" in about and "never sees the odds of the fight it picks" in about
    assert services.sources() == []        # nothing stored yet
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status) VALUES ('e1', 'UFC 1', '2020-01-01', 'completed')")
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name) "
                     "VALUES ('b1', 'e1', 0, 'a', 'b', 'A One', 'B Two')")
        conn.execute("INSERT INTO closing_lines VALUES ('b1', 'a', 0.6, 'nlbair/ufc-data', ?)", (db.utcnow_iso(),))
        conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, system, retrieved_at, n_entries) "
                     "VALUES ('kaggle', '2017-09-04T12:00:00Z', '2017-09-04', 'media', '2020-01-01T00:00:00Z', 1)")
        conn.execute("INSERT INTO news_headlines VALUES ('sherdog', 'a-vs-b', '2020-01-01', '2020-01-02T00:00:00Z')")
    rows = {r["source"]: r for r in services.sources()}
    assert set(rows) == {"odds_history", "rankings_history", "news"}
    assert rows["odds_history"]["records"] == 1 and rows["odds_history"]["data_as_of"] == "2020-01-01" and not rows["odds_history"]["stale"]
    assert "CC BY 4.0" in rows["odds_history"]["notes"] and not rows["rankings_history"]["stale"] and rows["news"]["stale"]
    assert services.dashboard()["freshness"] == []          # the dashboard lists the live sources only
    assert "fightmatrix" not in (src + about + str(rows)).lower()


def test_round_history(tmp_db, tmp_path):
    from ufcpredictor import db
    with db.session() as conn:
        for eid, d in (("p1", "2025-01-01"), ("p2", "2025-06-01"), ("p3", "2026-01-01"), ("late", "2100-01-01")):
            conn.execute("INSERT INTO events(event_id, name, date, status) VALUES (?,?,?, 'completed')", (eid, eid, d))
        for bid, eid, a, b, w, m, r in (("x1", "p1", "oli", "zz", "oli", "SUB", 1), ("x2", "p2", "oli", "zz", "oli", "SUB", 2),
                                        ("x3", "p3", "yy", "oli", "yy", "KO/TKO", 3), ("x4", "p3", "lop", "zz", "lop", "DEC_U", 3),
                                        ("x5", "late", "oli", "zz", "oli", "KO/TKO", 1)):
            conn.execute("""INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name,
                            fighter2_name, winner_id, result, method, round) VALUES (?,?,0,?,?,?,?,?,'win',?,?)""",
                         (bid, eid, a, b, a, b, w, m, r))
    out = _site(tmp_path)
    seo.build(out, [])
    fd = json.loads((out / "data" / "pages" / "fight" / "charles-oliveira-vs-diego-lopes-ufc-335.json").read_text())
    rh = {r["name"]: r for r in fd["round_history"]}
    oli, lop = rh["Charles Oliveira"], rh["Diego Lopes"]
    assert oli["fights"] == 3 and oli["won"]["SUB"] == {"1": 1, "2": 1} and oli["lost"]["KO/TKO"] == {"3": 1}
    assert oli["won"]["KO/TKO"] == {}          # the 2100 bout is after the event: not counted
    assert oli["line"] == ("Charles Oliveira - UFC wins: 0 by KO/TKO; 2 by submission (round 1: 1, round 2: 1); "
                           "0 by decision. Stopped: 1 by KO/TKO (round 3: 1) (in 3 UFC fights).")
    assert lop["dec_won"] == 1 and "Stopped: never" in lop["line"]
    page = (out / "fights" / "charles-oliveira-vs-diego-lopes-ufc-335.html").read_text()
    assert "Finish history by round" in page and "2 by submission (round 1: 1, round 2: 1)" in page
    es = (out / "es" / "peleas" / "charles-oliveira-vs-diego-lopes-ufc-335.html").read_text()
    assert "Historial de finalizaciones por round" in es and "2 por sumisión (round 1: 1, round 2: 1)" in es
    assert "Perdió antes del límite: 1 por nocaut (round 3: 1)" in es
    pt = (out / "pt" / "lutas" / "charles-oliveira-vs-diego-lopes-ufc-335.html").read_text()
    assert "Histórico de finalizações por round" in pt and "Perdeu antes do fim: nunca" in pt


def test_version_items_scores_both_versions():
    import json as _json
    from ufcpredictor.seo import _tally, version_items

    base = {"winner_id": "a", "winner_name": "A", "p_win": 0.6, "method": "KO/TKO", "status": "scored", "fighter1_id": "a",
            "fighter2_id": "b", "fighter1_name": "A", "fighter2_name": "B", "actual_winner_id": "b", "actual_method": "Decision"}
    so = {"pick": {"winner_id": "b", "winner": "B", "p_win": 0.55, "method": "Decision"}}
    odds = {"pick": {"winner_id": "a", "winner": "A", "p_win": 0.6, "method": "KO/TKO"}}
    names = {"a": "Al Ay", "b": "Bo Bee"}
    # the odds version published (A, wrong), the stats-only pick (B by decision) right with the method
    v = version_items({**base, "payload": _json.dumps({"variant": "market", "stats_only": so})}, names)
    assert v["published"] == "market" and v["line"] is True
    assert v["stats_only"] == {"pick": "Bo Bee", "p_win": 0.55, "method": "Decision", "outcome": "correct", "method_hit": True}
    assert v["with_odds"]["pick"] == "Al Ay" and v["with_odds"]["outcome"] == "wrong"
    # the other way round: stats only published, the odds version still scored next to it
    v2 = version_items({**base, "winner_id": "b", "winner_name": "B", "p_win": 0.55, "method": "Decision",
                        "payload": _json.dumps({"variant": "stats", "stats_only": so, "with_odds": odds})}, names)
    assert v2["published"] == "stats" and v2["stats_only"] == v["stats_only"] and v2["with_odds"] == v["with_odds"]
    assert _tally([v, v2], "stats_only") == {"scored": 2, "winner_hits": 2, "method_hits": 2}
    assert _tally([v, v2], "with_odds") == {"scored": 2, "winner_hits": 0, "method_hits": 0}
    # no betting line: one pick for both
    v = version_items({**base, "winner_id": "b", "payload": _json.dumps({"variant": "stats", "stats_only": so, "with_odds": None})}, names)
    assert v["line"] is False and v["with_odds"] == v["stats_only"]
    # before the odds version existed: the logged pick is the stats-only pick
    v = version_items({**base, "payload": _json.dumps({"pick": {}})}, names)
    assert v["with_odds"] is None and v["stats_only"]["pick"] == "Al Ay" and v["stats_only"]["outcome"] == "wrong"
    # not scored yet
    v = version_items({**base, "status": None, "payload": None}, names)
    assert v["stats_only"]["outcome"] is None and _tally([v], "stats_only")["scored"] == 0


def test_past_fight_pages_redirect_to_results(tmp_path):
    from ufcpredictor import seo

    (tmp_path / "index.html").write_text('<html><head><title>x</title></head><body><div id="root"></div>'
                                         '<noscript></noscript></body></html>', encoding="utf-8")
    seo._PAST_FIGHTS.clear(); seo._PAST_COMPARE.clear()
    seo._PAST_FIGHTS.update({"a-vs-b-ufc-1": "/predictions/ufc-1", "c-vs-d-ufc-2": "/predictions/ufc-2"})
    seo._PAST_COMPARE.update({"a-vs-b": "/predictions/ufc-1", "c-vs-d": "/predictions/ufc-2"})
    # c vs d is booked again: its live pages keep working
    seo.write(tmp_path, [seo.Page("/fights/c-vs-d-ufc-2", "t", "d", "<p>x</p>"), seo.Page("/compare/c-vs-d", "t", "d", "<p>x</p>"),
                         seo.Page("/", "t", "d", "<p>x</p>")])
    r = (tmp_path / "_redirects").read_text(encoding="utf-8")
    assert "/fights/a-vs-b-ufc-1  /predictions/ufc-1  301" in r and "/es/peleas/a-vs-b-ufc-1  /predictions/ufc-1  301" in r
    assert "/compare/a-vs-b  /predictions/ufc-1  301" in r
    assert "/fights/c-vs-d-ufc-2 " not in r and "/compare/c-vs-d " not in r
    assert r.rstrip().endswith("/*  /index.html  404")
    seo._PAST_FIGHTS.clear(); seo._PAST_COMPARE.clear()


def test_booked_next_fight_page_has_content(tmp_path):
    import json as _json
    from ufcpredictor import seo_extra

    nfd = tmp_path / "nextfight"; nfd.mkdir()
    lf = {"date": "2026-05-09", "event": "UFC 328", "opponent": "C", "opponent_id": "c", "result": "W", "method": "DEC_S"}
    a = {"fighter": {"fighter_id": "a", "name": "Al Ay", "division": "Middleweight", "rank": 0, "ufc_record": "18-7-0", "last_fight": lf},
         "booked": {"opponent": "Bo Bee", "opponent_id": "b", "event": "UFC 337", "event_path": "/predictions/ufc-337", "date": "2027-02-20"},
         "as_of": "2026-12-06", "model": {"name": "MatchCast", "label": "MatchCast 1.5"}, "candidates": [], "p_other": None}
    b = {"fighter": {"fighter_id": "b", "name": "Bo Bee", "division": "Middleweight", "rank": 3, "ufc_record": "9-2-0", "last_fight": None}}
    (nfd / "a.json").write_text(_json.dumps(a)); (nfd / "b.json").write_text(_json.dumps(b))
    (nfd / "index.json").write_text(_json.dumps({"model": a["model"], "fighters": [
        {"fighter_id": "a", "name": "Al Ay", "division": "Middleweight", "rank": 0, "booked": True, "top": None}]}))
    pages = seo_extra.next_fight(tmp_path, {"a": {"opponent_id": "b", "fight_path": "/fights/al-ay-vs-bo-bee-ufc-337",
                                                  "pick": "Al Ay", "p_win": 0.61, "method": "Decision"}})
    body = pages[0].body if hasattr(pages[0], "body") else str(pages[0])
    assert "tale of the tape" in body and "UFC record 9-2-0" in body and "beat C by split decision" in body
    assert "picks Al Ay to win (61%)" in body and "/fights/al-ay-vs-bo-bee-ufc-337" in body
    out = _json.loads((nfd / "a.json").read_text())
    assert out["booked"]["pick"] == "Al Ay" and [x["name"] for x in out["tape"]] == ["Al Ay", "Bo Bee"]
