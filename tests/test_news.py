"""Booking headlines (sources/news.py) and what MatchCast makes of them."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from helpers import make_world
from ufcpredictor import db
from ufcpredictor import matchcast as M
from ufcpredictor.sources import news as N


def _sitemap(rows):
    return "<urlset>" + "".join(f"<url><loc>{u}</loc><lastmod>{d}</lastmod></url>" for u, d in rows) + "</urlset>"


def _add(rows):
    with db.session() as conn:
        db.upsert_many(conn, "news_headlines", [{"source": "mmanews", "slug": s, "published": d, "first_seen": d} for s, d in rows],
                       ["source", "slug"])


# --------------------------------------------------------------------------- reading the sitemaps
MM, SD = "https://www.mmanews.com/article/", "https://www.sherdog.com/news/articles/"


def test_sitemap_rows_keep_the_slug_and_the_day_only():
    t = _sitemap([(MM + "makhachev-garry-targeted-ufc-330", "2026-04-25T10:00:00Z"), ("https://www.mmanews.com/tag/ufc", "2026-04-25T10:00:00Z")])
    assert N.dated("mmanews", [t]) == [("makhachev-garry-targeted-ufc-330", "2026-04-25")]
    t = _sitemap([(SD + "Preview-UFC-335-Oliveira-vs-Lopes-204000", "2026-12-10T01:12:55+00:00"),
                  (SD + "1/UFC-28-High-Stakes-Preview-24", "2005-01-01T00:00:00+00:00")])
    assert N.dated("sherdog", [t]) == [("preview-ufc-335-oliveira-vs-lopes", "2026-12-10"), ("ufc-28-high-stakes-preview", "2005-01-01")]


def test_an_old_story_touched_up_later_keeps_its_place_in_time():
    """MMA News lists the newest story first: a story cannot be newer than the ones above it, whatever ``lastmod`` says.
    Sherdog's list is not in order, but its article numbers are."""
    pages = [_sitemap([(MM + "new", "2026-12-20T00:00:00Z"), (MM + "october", "2025-10-02T00:00:00Z")]),
             _sitemap([(MM + "chimaev-du-plessis-odds", "2026-11-12T00:00:00Z"), (MM + "august", "2025-08-10T00:00:00Z")])]
    assert dict(N.dated("mmanews", pages)) == {"new": "2026-12-20", "october": "2025-10-02", "chimaev-du-plessis-odds": "2025-10-02",
                                               "august": "2025-08-10"}
    t = _sitemap([(SD + "newest-300", "2026-12-20T00:00:00Z"), (SD + "old-100", "2026-12-01T00:00:00Z"), (SD + "mid-200", "2024-05-01T00:00:00Z")])
    assert dict(N.dated("sherdog", [t])) == {"newest": "2026-12-20", "mid": "2024-05-01", "old": "2024-05-01"}


def test_a_known_story_never_moves_forward_in_time(tmp_db):
    day = lambda: db.query("SELECT published FROM news_headlines")[0]["published"]          # noqa: E731
    N.store("mmanews", [("a-vs-b", "2026-04-25")])
    N.store("mmanews", [("a-vs-b", "2026-06-01")])
    assert day() == "2026-04-25"
    N.store("mmanews", [("a-vs-b", "2026-04-20")])
    assert day() == "2026-04-20"


def test_a_site_that_refuses_is_skipped(tmp_db):
    from ufcpredictor.errors import SourceUnavailableError

    class Down:
        def get(self, *a, **k):
            raise SourceUnavailableError("403")

    out = N.update(http=Down())
    assert out["new"] == 0 and set(out["errors"]) == set(N.SITES)


# --------------------------------------------------------------------------- pairs
@pytest.fixture()
def world(tmp_db):
    make_world(n_events=100, fighters_per_div=50, start=date.today() - timedelta(days=14 * 100 + 30))
    names = {"li01": "Dustin Poirier", "li02": "Max Holloway", "li03": "Joe Silva", "li04": "Ana Silva", "li05": "Renato Moicano"}
    with db.session() as conn:
        for f, n in names.items():
            conn.execute("UPDATE fighters SET name=? WHERE fighter_id=?", (n, f))
    return names


def test_pairs_need_both_names_a_booking_word_and_a_story_since_the_last_fight(world):
    last = lambda f: {"li01": "2026-03-01"}.get(f, "2025-01-01")           # noqa: E731
    _add([("dustin-poirier-vs-max-holloway-in-the-works", "2026-05-01")])
    H = N.Headlines()
    assert H.booked_pair("li01", "li02", "2026-06-01", last("li01")) == "2026-05-01"
    assert H.booked_pair("li02", "li01", "2026-06-01", last("li02")) == "2026-05-01"
    assert H.booked_pair("li01", "li02", "2026-05-01", last("li01")) is None           # not out yet
    assert H.booked_pair("li01", "li02", "2026-12-01", last("li01")) is None           # too old by then
    assert H.booked_pair("li01", "li02", "2026-06-01", "2026-04-30") is None           # about the fight just held
    assert H.booked_pair("li01", "li05", "2026-06-01", last("li01")) is None


def test_a_shared_surname_needs_the_first_name(world):
    _add([("poirier-vs-silva-targeted", "2026-05-01"), ("max-holloway-vs-joe-silva-booked", "2026-05-02")])
    H = N.Headlines()
    assert H.booked_pair("li01", "li03", "2026-06-01", None) is None                   # which Silva?
    assert H.booked_pair("li02", "li03", "2026-06-01", None) == "2026-05-02"
    assert H.booked_pair("li02", "li04", "2026-06-01", None) is None


@pytest.mark.parametrize("slug,pairs", [
    ("dustin-poirier-vs-max-holloway-in-the-works", {("li01", "li02")}),
    ("ufc-330-poirier-faces-renato-moicano", {("li01", "li05")}),
    ("holloway-to-face-poirier-next", {("li01", "li02")}),
    ("poirier-moicano-targeted-ufc-330", {("li01", "li05")}),                          # two names and a booking word
    ("holloway-set-for-poirier-fight", {("li01", "li02")}),
    ("poirier-and-holloway-agreed-to-rematch", {("li01", "li02")}),
    ("poirier-vs-holloway-and-moicano-vs-kevin-christian-added-to-ufc-330", {("li01", "li02"), ("li05", "li06")}),   # never across
    ("canelo-returns-for-poirier-christian-mbilli-title-fight-set-for-halloween", set()),        # a boxer's first name
    ("holloway-doubts-poirier-wants-rematch-ufc-333", set()),
    ("poirier-says-holloway-vs-moicano-is-next", set()),                              # somebody's wish, not a booking
    ("holloway-vs-christian-leroy-duncan-booked", {("li02", "li07")}),                 # not Kevin Christian
    ("poirier-out-ufc-330-holloway-faces-moicano", set()),                             # somebody is out: not read at all
    ("matches-to-make-after-ufc-300-poirier-vs-holloway", set()),
    ("poirier-clashes-with-reporter-over-holloway", set()),
    ("poirier-predicts-holloway-win", set()),
    ("opening-odds-for-poirier-vs-holloway", set()),
    ("poirier-vs-holloway-results-highlights", set()),
])
def test_who_a_headline_books_against_whom(world, slug, pairs):
    with db.session() as conn:
        for f, n in (("li06", "Kevin Christian"), ("li07", "Christian Leroy Duncan")):
            conn.execute("UPDATE fighters SET name=? WHERE fighter_id=?", (n, f))
    _add([(slug, "2026-05-01")])
    H = N.Headlines()
    got = {tuple(sorted((a, b))) for a in [f"li{i:02d}" for i in range(1, 8)] for b in H.partners(a, "2026-06-01", None)}
    assert got == pairs


# --------------------------------------------------------------------------- MatchCast
def test_choice_sets_carry_the_headline_flag(world):
    today = date.today()
    _add([("dustin-poirier-vs-max-holloway-targeted", (today - timedelta(days=5)).isoformat())])
    d = M.MatchCastData()
    cs = M.build_sets(d, today.isoformat(), ["li01"], set())
    assert cs.X["nw_booking"].sum() == 1 and cs.cand[cs.X["nw_booking"].to_numpy() == 1][0] == "li02"
    assert "nw_booking" not in M.FEATURES                     # a separate weight, not an input of the scorers


def _toy(n=400, seed=0):
    """Choice sets of 10 where a headline triples the odds and nothing else is known."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n):
        flag = np.zeros(10)
        if g % 4 == 0:
            flag[rng.integers(10)] = 1
        w = np.exp(np.log(6) * flag)
        y = np.zeros(10, int)
        y[rng.choice(10, p=w / w.sum())] = 1
        rows += [(f"g{g}", f"x{i}", flag[i], y[i]) for i in range(10)]
    X = pd.DataFrame({"nw_booking": [r[2] for r in rows]})
    for c in M.FEATURES:
        X[c] = 0.0
    X["elo_gap"] = rng.normal(size=len(X))
    cs = M.ChoiceSets(X=X, group=np.array([r[0] for r in rows], object), anchor=np.array(["f"] * len(rows), object),
                      cand=np.array([r[1] for r in rows], object), groups=pd.DataFrame(index=list(dict.fromkeys(r[0] for r in rows))))
    cs.y = np.array([r[3] for r in rows])
    return cs


def test_the_headline_weight_is_learned_and_moves_the_probability():
    cs = _toy()
    m = M.MatchCastModel("clogit").fit(cs, cs)
    assert 1.0 < m.news_w < 2.3
    p, po = m.predict(cs.X, cs.group)
    k = cs.X["nw_booking"].to_numpy() == 1
    assert p[k].mean() > 2.5 * p[~k].mean()
    one = cs.group == cs.group[0]
    assert abs(p[one].sum() + po[0] - 1) < 1e-6
    assert m.contributions(cs.X)["nw_booking"][k].iloc[0] == pytest.approx(m.news_w)


def test_without_enough_headlines_the_weight_is_zero():
    cs = _toy()
    cs.X["nw_booking"] = 0.0
    assert M.MatchCastModel("clogit").fit(cs, cs).news_w == 0.0


def test_headline_is_explained_with_its_day(world):
    today = date.today()
    day = (today - timedelta(days=5)).isoformat()
    _add([("dustin-poirier-vs-max-holloway-targeted", day)])
    d = M.MatchCastData()
    cs = M.build_sets(d, today.isoformat(), ["li01"], set())
    row = cs.X[cs.cand == "li02"].iloc[0]
    ff = d.frame(today.isoformat())
    fi, xi = M._fighter_info(d, ff, "li01", today.isoformat()), M._fighter_info(d, ff, "li02", today.isoformat())
    lab, detail = M.factor_text("news", row, fi, xi, d, "li01", "li02", today.isoformat(), True)
    assert lab == "Named together in a booking headline" and fi["name"] in detail and xi["name"] in detail
