"""KnockoutCast 5.0 test inputs (batch 3): referee tendencies (fight night only), the Nevada commission's official
weigh-ins, the Wikipedia training base (travel and time zones) and camp. Every input must use only information
from before the fight."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ufcpredictor import camps as C
from ufcpredictor import db
from ufcpredictor import fight_picks as F
from ufcpredictor import officials as O
from ufcpredictor import travel as T
from ufcpredictor.sources import nac
from ufcpredictor.sources import wiki_base as WB

from .helpers import make_world, truncate_after

REFS = ["Herb Dean", "Marc Goddard", "Jason Herzog", "Keith Peterson"]
BASES = ["Denver, Colorado, U.S.", "Las Vegas, Nevada", "Rio de Janeiro, Brazil", "London, England"]
TEAMS = ["Elevation Fight Team", "Xtreme Couture MMA", "Nova Uniao (2010–present)", "London Shootfighters"]


def _ctx():
    from ufcpredictor.features.builder import FeatureContext

    return FeatureContext()


def _batch3_world(n_events: int = 50) -> None:
    """A synthetic world with referees, Wikipedia reads (base + camp) dated at each fighter's first bout and again
    later, Nevada weigh-ins for some cards, and venue cities."""
    make_world(n_events=n_events)
    bouts = db.query("SELECT b.bout_id, b.fighter1_id, b.fighter2_id, e.date, e.event_id FROM bouts b JOIN events e "
                     "ON e.event_id = b.event_id ORDER BY e.date")
    first: dict[str, str] = {}
    later: dict[str, str] = {}
    for b in bouts:
        for f in (b["fighter1_id"], b["fighter2_id"]):
            first.setdefault(f, b["date"])
            if b["date"] >= "2016-01-01":
                later.setdefault(f, b["date"])
    with db.session() as conn:
        for k, b in enumerate(bouts):
            conn.execute("UPDATE bouts SET referee=? WHERE bout_id=?", (REFS[k % 4], b["bout_id"]))
        conn.execute("UPDATE events SET city='Las Vegas', region='Nevada', country='United States' "
                     "WHERE CAST(substr(event_id, 3) AS INTEGER) % 2 = 0")
        conn.execute("UPDATE events SET city='London', region=NULL, country='United Kingdom' "
                     "WHERE CAST(substr(event_id, 3) AS INTEGER) % 2 = 1")
        for i, (f, d) in enumerate(sorted(first.items())):
            conn.execute("INSERT INTO fighter_bases(fighter_id, as_of, revid, rev_ts, base_raw, team_raw) "
                         "VALUES (?,?,?,?,?,?)", (f, d, 1000 + i, d + "T00:00:00Z", BASES[i % 4], TEAMS[i % 4]))
        for i, (f, d) in enumerate(sorted(later.items())):
            if d != first[f]:
                conn.execute("INSERT INTO fighter_bases(fighter_id, as_of, revid, rev_ts, base_raw, team_raw) "
                             "VALUES (?,?,?,?,?,?)", (f, d, 5000 + i, d + "T00:00:00Z", BASES[(i + 1) % 4],
                                                      TEAMS[(i + 1) % 4]))
        for k, b in enumerate(bouts):
            if b["event_id"].endswith(("0", "4")):
                for side, f in (("a", b["fighter1_id"]), ("b", b["fighter2_id"])):
                    conn.execute("INSERT INTO nac_weighins(pdf_url, bout_no, side, event_id, event_date, bout_id, "
                                 "fighter_id, name, weight_lbs) VALUES (?,?,?,?,?,?,?,?,?)",
                                 (f"u{b['event_id']}", k, side, b["event_id"], b["date"], b["bout_id"], f, f,
                                  155.0 + (k % 3) * 0.5 + (side == "b") * 15.0))


BATCH3_SIDE = F.TRAVEL_SIDE + F.WEIGHIN_SIDE + F.CAMP_SIDE


def _cols(D):
    return [c for c in D.columns if any(c in (f"a_{s}", f"b_{s}", f"d_{s}") for s in BATCH3_SIDE)] + F.REF_COLS


def test_batch3_inputs_ignore_everything_after_the_fight(tmp_db):
    """Referee, travel, weigh-in and camp columns of every bout before a cutoff are identical whether or not the
    database holds the later bouts, Wikipedia reads and weigh-ins (nothing later leaks back)."""
    _batch3_world()
    D_full = F.training_data(_ctx(), start="2000-01-01")
    cols = _cols(D_full)
    assert D_full["ref_fin"].notna().mean() > 0.9 and D_full["a_travel_lkm"].notna().mean() > 0.9
    assert D_full["a_wi_margin"].notna().any() and D_full["a_camp_wr"].notna().mean() > 0.9
    cutoff = sorted(D_full["date"].unique())[len(D_full["date"].unique()) * 2 // 3]
    truncate_after(cutoff)
    with db.session() as conn:
        conn.execute("DELETE FROM fighter_bases WHERE as_of >= ?", (cutoff,))
        conn.execute("DELETE FROM nac_weighins WHERE event_date >= ?", (cutoff,))
    D_cut = F.training_data(_ctx(), start="2000-01-01")
    early = D_full[D_full["date"] < cutoff].set_index("bout_id").sort_index()
    D_cut = D_cut.set_index("bout_id").sort_index()
    assert list(early.index) == list(D_cut.index)
    pd.testing.assert_frame_equal(early[cols], D_cut[cols], check_dtype=False)
    # and the production model never reads them (all four groups are switched off)
    assert {"referee", "travel", "weighin", "camp"} <= set(F.EXCLUDED_GROUPS)
    assert set(cols) <= F.group_columns(F.FightPickModel().excluded_groups)


def test_referee_stats_use_only_earlier_bouts(tmp_db):
    rows = [{"date": f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}", "referee": "Ref A" if i % 2 else "Ref B",
             "method": "KO/TKO" if i % 3 == 0 else "DEC_U", "result": "win"} for i in range(200)]
    rs = O.RefereeStats(rows)
    assert all(math.isnan(v) for v in O.RefereeStats(rows).at(None, "2021-01-01"))
    assert rs.at("Ref Z", "2021-01-01") == [0.0, 0.0, 0.0, 0.0]          # never refereed: neutral
    when = rows[150]["date"]
    n, fin, ko, sub = rs.at("ref a", when)                              # case / spacing insensitive
    mine = [i for i, r in enumerate(rows) if r["referee"] == "Ref A" and r["date"] < when]
    assert n == len(mine) and sub == 0.0
    # each earlier bout's residual against the 365 days before it (only bouts with >= 50 earlier ones count)
    res = []
    for i in mine:
        prev = [r for r in rows if r["date"] < rows[i]["date"]]
        if len(prev) >= 50:
            base = sum(r["method"] != "DEC_U" for r in prev) / len(prev)
            res.append(float(rows[i]["method"] != "DEC_U") - base)
    assert fin == pytest.approx(sum(res) / (len(mine) + O.REF_K))
    assert ko == pytest.approx(fin)                                    # every finish here is a KO


def test_referee_night_layer_moves_only_the_method(tmp_db, monkeypatch):
    _batch3_world(n_events=60)
    D = F.training_data(_ctx(), start="2000-01-01").reset_index(drop=True)
    monkeypatch.setattr(F, "REF_NIGHT_MIN", 10)
    monkeypatch.setattr(F, "WI_NIGHT_MIN", 10)
    monkeypatch.setattr(F, "FIGHT_WEEK_INNER_YEARS", 1)
    m0 = F.FightPickModel().fit(D)
    m1 = F.FightPickModel(ref_night=True).fit(D)
    assert m0.rn is None and m1.rn is not None and set(m1.rn) >= {"g_dec", "g_ko"}
    X = D.tail(60).reset_index(drop=True)
    p0, p1 = m0.outcome_proba(X), m1.outcome_proba(X)
    assert np.allclose(p0[:, :3].sum(1), p1[:, :3].sum(1), atol=1e-9)    # who wins is unchanged
    assert np.allclose(p1.sum(1), 1.0)
    # a pre-fight prediction (referee unknown) is never touched by the fight-night layer
    Xn = X.copy()
    Xn[F.REF_COLS] = np.nan
    assert np.allclose(m1.outcome_proba(Xn), m0.outcome_proba(Xn))
    # the weigh-in layer shifts who wins only where both weights are known
    m2 = F.FightPickModel(wi_night=True).fit(D)
    p2 = m2.outcome_proba(X)
    unknown = (X["a_wi_margin"].isna() | X["b_wi_margin"].isna()).to_numpy()
    assert np.allclose(p2[unknown], p0[unknown])


NAC_TEXT = """                STATE OF NEVADA                                                       MIXED MARTIAL ARTS SHOW RESULTS
                                                    Referee: Ann Ref & Bob Ref           Visiting Referees: Cid Ref
                  Contestants                              Results                 Federal ID    Rds               Weight                      Remarks
                                                                                    Number
JOHN QUINCY TESTER                         Tester won by TKO 2:16 of the 3rd         111-222       5                156.0
Las Vegas, NV                              round
                   ----- vs. -----
MAX ‘THE AXE’ SAMPLE                                                               333-444                        155.5
                                                                                                                            Referee: Ann Ref
Almaty, KAZAKHSTAN
PAULO ROBERTO DE                           Exemplo won by submission 1:17 of         555-666      3               145.5
OLIVEIRA EXEMPLO                           round 1
Sao Paulo, SP, BRAZIL
                  ----- vs. -----
                                                   Armbar                    777-888            146.0
OTTO NORMAL                                                                                              Referee: Bob Ref
Coventry, England, UNITED KINGDOM
"""


def test_nac_results_parse_and_link():
    bouts = nac.parse_results(NAC_TEXT)
    assert len(bouts) == 2
    a, b = bouts[0]["a"], bouts[0]["b"]
    assert (a["name"], a["hometown"], a["weight"]) == ("JOHN QUINCY TESTER", "Las Vegas, NV", 156.0)
    assert (b["name"], b["hometown"], b["weight"]) == ("MAX ‘THE AXE’ SAMPLE", "Almaty, KAZAKHSTAN", 155.5)
    assert bouts[0]["rounds"] == 5 and bouts[0]["referee"] == "Ann Ref"
    a, b = bouts[1]["a"], bouts[1]["b"]
    assert a["name"] == "PAULO ROBERTO DE OLIVEIRA EXEMPLO" and a["hometown"] == "Sao Paulo, SP, BRAZIL"
    assert (b["name"], b["weight"], bouts[1]["referee"]) == ("OTTO NORMAL", 146.0, "Bob Ref")   # weight a line above
    ours = [{"bout_id": "x1", "fighter1_id": "f1", "fighter2_id": "f2", "fighter1_name": "Max Sample",
             "fighter2_name": "John Tester"},
            {"bout_id": "x2", "fighter1_id": "f3", "fighter2_id": "f4", "fighter1_name": "Paulo Oliveira",
             "fighter2_name": "Otto Normal"}]
    linked = nac.link_bouts(bouts, ours)
    assert (linked[0]["bout_id"], linked[0]["a_id"], linked[0]["b_id"]) == ("x1", "f2", "f1")     # corners swapped
    assert (linked[1]["bout_id"], linked[1]["a_id"], linked[1]["b_id"]) == ("x2", "f3", "f4")
    html = ('<a href="/siteassets/results2/2025-results/03-01-25MMA_REDACTED.pdf">x</a>'
            '<a href="/siteassets/results2/2025-results/03-07-25SLAP_REDACTED.pdf">x</a>'
            '<a href="/uploadedFiles/r/2024_Results/04-13-24 MMA_Redacted.pdf">x</a>')
    pdfs = nac.list_pdfs(html)
    assert [p["date"] for p in pdfs] == ["2025-03-01", "2024-04-13"]
    assert pdfs[1]["url"].endswith("04-13-24%20MMA_Redacted.pdf")
    # weigh-in margin: weight minus the division limit, NaN for a catchweight
    assert np.allclose(F.weighin_margin([156.0, 145.0, 150.0], [155.0, 145.0, np.nan]), [1.0, 0.0, np.nan],
                       equal_nan=True)


def test_nac_update_reads_only_nevada_ufc_cards(tmp_db, monkeypatch):
    import datetime

    import httpx

    from ufcpredictor.http import HttpClient

    db.init_db()
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, city, region, country, status, source) VALUES "
                     "('e1', 'UFC Test', '2025-03-01', 'Las Vegas', 'Nevada', 'United States', 'completed', 't')")
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name, "
                     "source) "
                     "VALUES ('x1', 'e1', 0, 'f1', 'f2', 'Max Sample', 'John Tester', 't')")
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if req.url.path.endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /episerver/\n")
        if "/results/2025-results/" in req.url.path:
            return httpx.Response(200, text='<a href="/r/03-01-25MMA_REDACTED.pdf">a</a>'
                                            '<a href="/r/03-08-25MMA_REDACTED.pdf">b</a>')
        if req.url.path.endswith(".pdf"):
            return httpx.Response(200, content=b"%PDF-1.4")
        return httpx.Response(404)

    monkeypatch.setattr(nac.shutil, "which", lambda name: "/usr/bin/pdftotext")
    monkeypatch.setattr(nac, "pdf_text", lambda content: NAC_TEXT)
    http = HttpClient("nac", min_interval=0.0, max_retries=0, transport=httpx.MockTransport(handler))
    out = nac.update(http=http, first_year=2025, today=datetime.date(2025, 12, 31))
    assert out["pdfs"] == 1 and out["linked"] == 2 and out["remaining"] == 0
    assert sum(u.endswith(".pdf") for u in seen) == 1          # the 03-08 card is not a UFC card in Nevada: not read
    w = nac.weighins_by_bout()
    assert w[("x1", "f2")]["weight_lbs"] == 156.0 and w[("x1", "f1")]["referee"] == "Ann Ref"
    assert nac.update(http=http, first_year=2025, today=datetime.date(2025, 12, 31))["pdfs"] == 0   # resumable


def test_wikipedia_base_and_team_parsing():
    text = """{{Infobox martial artist
| name = Someone
| residence       = [[Somewhere]]
| fightingoutof   = [[Albuquerque, New Mexico]], U.S.<ref>{{cite web|url=x}}</ref><br>[[Isa Town]], Bahrain
| team            = Fit NHB (1999–2008)<ref name=a /> <br /> [[Greg Jackson|Jackson Wink MMA Academy]] (2009–present)
| height = 6 ft
}}"""
    assert WB.parse_base(text) == "Albuquerque, New Mexico, U.S"
    assert WB.parse_team(text) == "Jackson Wink MMA Academy"
    assert WB.parse_team("| team = [[Nova União (mixed martial arts)|Nova União]]/Kimura\n") == "Nova União"
    assert WB.parse_base("| fightingoutof =\n| team = X\n") is None and WB.parse_base(None) is None
    days = ["2010-01-01", "2011-05-01", "2012-01-02", "2013-06-01", "2016-03-01"]
    assert WB.next_read(days, []) == "2011-05-01"                                     # the second bout
    assert WB.next_read(days, [("2011-05-01", None)]) == "2013-06-01"                # no article yet: a year later
    assert WB.next_read(days, [("2011-05-01", 7)]) == "2016-03-01"                   # found: three years later
    assert WB.next_read(days, [("2011-05-01", 7), ("2016-03-01", 9)]) is None
    assert WB.next_read(["2020-01-01"], []) == "2020-01-01" and WB.next_read([], []) is None


def test_wikipedia_reads_are_used_only_for_later_bouts(tmp_db):
    _batch3_world(n_events=30)
    f = db.query("SELECT fighter_id, as_of FROM fighter_bases WHERE revid >= 5000 LIMIT 1")[0]
    first = db.query("SELECT as_of, base_raw FROM fighter_bases WHERE fighter_id=? ORDER BY as_of", (f["fighter_id"],))
    got = WB.bases_by_bout()
    for b in db.query("SELECT b.bout_id, e.date FROM bouts b JOIN events e ON e.event_id=b.event_id "
                      "WHERE ? IN (b.fighter1_id, b.fighter2_id)", (f["fighter_id"],)):
        want = [r["base_raw"] for r in first if r["as_of"] <= b["date"]]
        assert got.get((b["bout_id"], f["fighter_id"])) == (want[-1] if want else None)


def test_travel_geocoding_and_time_zones():
    assert T.split_place("Las Vegas, NV") == ("Las Vegas", "NV", "United States")
    assert T.split_place("Glendale, Arizona") == ("Glendale", "Arizona", "United States")
    assert T.split_place("Braganca Paulista, SP. BRAZIL")[2] == "Brazil"
    assert T.split_place("St. Petersburg, Russia") == ("St. Petersburg", None, "Russia")
    den = {"lat": 39.74, "lon": -104.98, "tz": "America/Denver"}
    lv = {"lat": 36.17, "lon": -115.14, "tz": "America/Los_Angeles"}
    assert 950 < T.km(den, lv) < 1050
    assert T.utc_offset("America/Denver", "2025-07-01") == -6.0 and T.utc_offset("America/Denver", "2025-01-15") == -7.0
    assert math.isnan(T.utc_offset(None, "2025-01-15"))
    # an unknown text falls back to its country; no country, no place
    p = T.place("Nowhere Village, Brazil")
    assert p is not None and p["precision"] == "country" and p["tz"].startswith("America/")
    assert T.place("Nowhere Village") is None
    lkm, cross, east = T.travel_values("Rio de Janeiro, Brazil", {"lat": 35.68, "lon": 139.69, "tz": "Asia/Tokyo"},
                                       "2025-03-01")
    assert east == 12.0 and cross == 12.0 and lkm > math.log(18000)
    lkm, cross, east = T.travel_values("London, England", {"lat": 40.71, "lon": -74.0, "tz": "America/New_York"},
                                       "2025-03-01")
    assert east == -5.0 and cross == 5.0


def test_camp_stats_are_point_in_time():
    assert C.camp_key("Jackson Wink MMA Academy") == C.camp_key("Jackson-Wink MMA") == "jackson wink"
    teams = {("b1", "x"): "Camp A", ("b2", "y"): "Camp A MMA", ("b3", "x"): "Camp A"}
    rows = [{"bout_id": "b1", "date": "2020-01-01", "fighter1_id": "x", "fighter2_id": "o", "winner_id": "x", "result": "win"},
            {"bout_id": "b2", "date": "2020-02-01", "fighter1_id": "y", "fighter2_id": "o", "winner_id": "o", "result": "win"},
            {"bout_id": "b3", "date": "2020-03-01", "fighter1_id": "x", "fighter2_id": "o", "winner_id": "x", "result": "win"}]
    cs = C.CampStats(teams, rows)
    assert cs.at("Camp A", "2020-01-01") == [0.5, 0.0] and cs.at("Camp Z", "2020-03-01") == [0.5, 0.0]
    wr, n = cs.at("Camp A", "2020-03-01")
    assert n == pytest.approx(math.log(3)) and wr == pytest.approx((1 + 0.5 * C.CAMP_K) / (2 + C.CAMP_K))
    # the fighter's own earlier bouts never count for his camp (survivorship of his own article)
    wr, n = cs.at("Camp A", "2020-03-01", "x")
    assert n == pytest.approx(math.log(2)) and wr == pytest.approx((0 + 0.5 * C.CAMP_K) / (1 + C.CAMP_K))
    assert all(math.isnan(v) for v in cs.at(None, "2020-03-01"))


def test_unknown_base_and_camp_are_imputed_neutrally():
    """A base / camp is known only when the fighter's article (still online today) had the field before the bout, so
    "known" must not show through: missing values become the training median / a camp without a record."""
    X = pd.DataFrame({"weight_lbs": [155.0] * 4, "womens": [0.0] * 4,
                      "a_travel_lkm": [1.0, np.nan, 3.0, np.nan], "b_travel_lkm": [5.0, 7.0, np.nan, np.nan],
                      "a_camp_wr": [0.7, np.nan, 0.4, np.nan], "b_camp_wr": [np.nan] * 4,
                      "a_camp_n": [2.0, np.nan, 1.0, np.nan], "b_camp_n": [np.nan] * 4})
    X["d_travel_lkm"] = X["a_travel_lkm"] - X["b_travel_lkm"]
    X["d_camp_wr"] = X["a_camp_wr"] - X["b_camp_wr"]
    Xi = F.Imputer().fit(X).transform(X)
    med = float(np.median([1.0, 3.0, 5.0, 7.0]))
    assert np.allclose(Xi["a_travel_lkm"], [1.0, med, 3.0, med]) and np.allclose(Xi["b_travel_lkm"], [5, 7, med, med])
    assert np.allclose(Xi["d_travel_lkm"], Xi["a_travel_lkm"] - Xi["b_travel_lkm"])
    assert np.allclose(Xi["b_camp_wr"], 0.5) and np.allclose(Xi["b_camp_n"], 0.0)
    assert np.allclose(Xi["d_camp_wr"], [0.2, 0.0, -0.1, 0.0])


def test_wiki_base_update_reads_a_revision_before_each_read_day(tmp_db):
    from urllib.parse import parse_qs, urlsplit

    import httpx

    from ufcpredictor.http import HttpClient
    from ufcpredictor.sources.wikidata import PoliteFetcher

    make_world(n_events=8)
    f = db.query("SELECT fighter1_id FROM bouts LIMIT 1")[0]["fighter1_id"]
    with db.session() as conn:
        conn.execute("INSERT INTO wiki_titles(fighter_id, wiki_title, resolved_via, checked_at) VALUES (?,?,?,?)",
                     (f, "Test Fighter", "test", "2026-01-01"))
    seen = []

    def handler(req):
        q = {k: v[0] for k, v in parse_qs(urlsplit(str(req.url)).query).items()}
        seen.append(q)
        rev = {"revid": 7, "timestamp": "2014-12-30T10:00:00Z",
               "slots": {"main": {"content": "{{Infobox\n| fightingoutof = [[Denver, Colorado]]\n| team = Elevation\n}}"}}}
        return httpx.Response(200, json={"query": {"pages": [{"title": q["titles"], "revisions": [rev]}]}})

    http = HttpClient("t", min_interval=0.0, max_retries=0, transport=httpx.MockTransport(handler), respect_robots=False)
    out = WB.update(fetcher=PoliteFetcher(http, auth={}, base_interval=0.0), since="2000-01-01")
    days = [r["d"] for r in db.query("SELECT e.date d FROM bouts b JOIN events e ON e.event_id=b.event_id "
                                     "WHERE ? IN (b.fighter1_id, b.fighter2_id) ORDER BY e.date", (f,))]
    first = days[1]                                         # read at the second bout
    assert out["done"] == 1 and out["with_base"] == 1 and len(seen) == 1
    assert seen[0]["rvstart"] == first + "T00:00:00Z" and seen[0]["rvdir"] == "older" and seen[0]["rvsection"] == "0"
    row = db.query("SELECT * FROM fighter_bases")[0]
    assert (row["as_of"], row["base_raw"], row["team_raw"]) == (first, "Denver, Colorado", "Elevation")
    again = WB.update(fetcher=PoliteFetcher(http, auth={}, base_interval=0.0), since="2000-01-01")
    assert again["todo"] == 0 and len(seen) == 1                                     # resumable


def test_new_fetch_steps_are_registered_and_never_fail_offline(tmp_db):
    from ufcpredictor import config
    from ufcpredictor.ingest import pipeline as P

    # Not adopted by any model, so they stay out of the daily run (runnable by hand with --steps <name>).
    for name in ("wiki_base", "nac"):
        assert name in P.STEPS and P.STEP_SOURCE[name] is None
        assert name not in P.STEP_ORDER
    for name in ("fightmatrix", "youtube_views", "hidden_benchmark"):
        assert name in P.STEP_ORDER
    make_world(n_events=4)
    config.configure(offline=True)
    assert P.step_nac()["pdfs"] == 0
    assert P.step_wiki_base()["done"] == 0
