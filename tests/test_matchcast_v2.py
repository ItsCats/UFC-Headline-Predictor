"""MatchCast 2.0: rankings back to 2013, FightMatrix closeness, rivals and the averaged scorer."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from helpers import add_fightmatrix_rows, make_world, truncate_after
from ufcpredictor import db
from ufcpredictor import matchcast as M

N_EVENTS = 100
NEW = ["fm_elo_gap", "fm_x_elo", "fm_rank_gap", "fm_x_rank", "x_rivals", "x_rivals_fm"]


def _start() -> date:
    return date.today() - timedelta(days=14 * N_EVENTS + 30)


@pytest.fixture()
def world(tmp_db):
    w = make_world(n_events=N_EVENTS, fighters_per_div=50, start=_start())
    assert add_fightmatrix_rows() > 100
    return w


# --------------------------------------------------------------------------- rankings before our first own snapshot
def test_old_rankings_are_loaded_once_and_used_point_in_time(tmp_db):
    from ufcpredictor.features.context import RankingsHistory
    from ufcpredictor.sources import rankings_history as RH

    make_world(n_events=3, start=date(2013, 1, 5))
    with db.session() as conn:
        conn.execute("UPDATE fighters SET name='Georges St-Pierre', name_norm='georges st pierre' WHERE fighter_id='we03'")
        conn.execute("UPDATE bouts SET fighter1_name='Georges St-Pierre' WHERE fighter1_id='we03'")
        conn.execute("UPDATE bouts SET fighter2_name='Georges St-Pierre' WHERE fighter2_id='we03'")
    n = RH.load()
    assert n == 176 and RH.load() == 0                       # weekly boards from 2013-02-04 on, stored once
    from ufcpredictor.ingest.pipeline import relink_ranking_entries

    relink_ranking_entries()
    h = RankingsHistory()
    first, snap = h.at("2013-02-04"), h.at("2013-02-20")
    assert first is None and snap.published_date >= "2013-02-04"
    assert snap.champion["Welterweight"] == "we03"
    assert max(r["published_at"] for r in db.query("SELECT published_at FROM rankings_snapshots")) < "2017-09-15"


def test_old_rankings_never_replace_our_own(tmp_db):
    from ufcpredictor.sources import rankings_history as RH

    make_world(n_events=2)
    with db.session() as conn:
        conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, system) VALUES "
                     "('wikipedia','2016-01-01T00:00:00Z','1','media')")
    RH.load()
    q = db.query("SELECT MAX(published_at) m FROM rankings_snapshots WHERE source='kaggle'")[0]["m"]
    assert q < "2016-01-01"


def test_old_boards_say_nothing_about_interim_titles_and_skip_vacant_rows(tmp_db):
    """The old boards do not mark interim champions: the title-fight timeline keeps them. "NA" = a vacant belt."""
    from ufcpredictor.features.builder import FeatureContext
    from ufcpredictor.ingest.pipeline import relink_ranking_entries
    from ufcpredictor.sources import rankings_history as RH

    w = make_world(n_events=30, start=date(2013, 1, 5))
    when = {e["event_id"]: e["date"] for e in w["events"]}
    b = next(x for x in w["bouts"] if x["is_title_bout"] and x["weight_class"] == "Lightweight" and when[x["event_id"]] > "2013-03-01")
    day = when[b["event_id"]]
    with db.session() as conn:
        conn.execute("UPDATE fighters SET name='Benson Henderson', name_norm='benson henderson' WHERE fighter_id='li05'")
        conn.execute("UPDATE bouts SET is_interim_title=1 WHERE bout_id=?", (b["bout_id"],))
    RH.load()
    relink_ranking_entries()
    assert not db.query("SELECT 1 FROM ranking_entries WHERE fighter_name='NA'")
    ctx = FeatureContext()
    T = (date.fromisoformat(day) + timedelta(days=10)).isoformat()
    snap = ctx.ranks.at(T)
    assert snap is not None and snap.source == "kaggle"
    assert ctx.champs.state_at(T, snap)["Lightweight"]["interim"] == b["winner_id"]


# --------------------------------------------------------------------------- the inputs
def _sets(cutoff, n=6):
    d = M.MatchCastData()
    return d, M.build_sets(d, cutoff, list(d.frame(cutoff).index[:n]), set())


def test_fightmatrix_closeness_is_the_rating_after_the_last_card_before_the_cutoff(world):
    cutoff = (_start() + timedelta(days=14 * 60 + 3)).isoformat()
    _, cs = _sets(cutoff)

    def rating(f):
        r = db.query("SELECT elo_post, rank FROM fightmatrix_ranks WHERE fighter_id=? AND event_date < ? ORDER BY event_date "
                     "DESC LIMIT 1", (f, cutoff))
        return r[0] if r else None

    seen = 0
    for i in range(0, len(cs.group), 37):
        a, x = rating(cs.anchor[i]), rating(cs.cand[i])
        if a and x:
            assert cs.X["fm_x_elo"].iloc[i] == pytest.approx(x["elo_post"] - a["elo_post"], abs=1e-2)
            assert cs.X["fm_elo_gap"].iloc[i] == pytest.approx(abs(x["elo_post"] - a["elo_post"]), abs=1e-2)
            seen += 1
    assert seen > 5


def test_new_inputs_ignore_everything_from_the_cutoff_on(world):
    cutoff = (_start() + timedelta(days=14 * 60 + 3)).isoformat()
    _, full = _sets(cutoff)
    truncate_after(cutoff)
    with db.session() as conn:
        conn.execute("DELETE FROM fightmatrix_ranks WHERE event_date >= ?", (cutoff,))
    _, cut = _sets(cutoff)
    assert set(NEW) <= set(M.FEATURES)
    np.testing.assert_allclose(np.nan_to_num(full.X[NEW].to_numpy(float), nan=-9), np.nan_to_num(cut.X[NEW].to_numpy(float), nan=-9))


def test_rivals_count_close_alternatives(world):
    """A candidate surrounded by others with the same rating and timeline has more rivals than an outlier."""
    cutoff = (_start() + timedelta(days=14 * 60 + 3)).isoformat()
    _, cs = _sets(cutoff, n=1)
    e, d, r = (cs.X[c].to_numpy(float) for c in ("x_elo", "x_days_since", "x_rivals"))
    want = [np.nansum(np.exp(-np.abs(e - e[i]) / 40) * np.exp(-np.abs(d - d[i]) / 60)) for i in range(len(e))]
    np.testing.assert_allclose(r, want, rtol=1e-4)
    assert r.min() >= 1


# --------------------------------------------------------------------------- the averaged scorer
def test_blend_averages_both_scorers_and_explains_itself(world):
    data = M.MatchCastData()
    cs, _ = M.historical_examples(data)
    cut = cs.groups["cutoff"].reindex(cs.group).to_numpy(object)
    mid = sorted(cs.groups["cutoff"])[int(0.8 * len(cs.groups))]
    tr, ca = M._subset(cs, cut < mid), M._subset(cs, cut >= mid)
    b = M.MatchCastModel("blend").fit(tr, ca)
    lg, cl = b.parts
    assert (lg.kind, cl.kind) == ("lgbm", "clogit")
    want = 0.7 * lg.score(ca.X) / lg.cal.T_ + 0.3 * cl.score(ca.X) / cl.cal.T_
    np.testing.assert_allclose(b.score(ca.X), want)
    p, po = b.predict(ca.X, ca.group)
    assert abs(sum(p[ca.group == ca.group[0]]) + po[0] - 1) < 1e-6
    # contributions add up to the score differences the probabilities come from
    C = b.contributions(ca.X.head(50))
    s = b.score(ca.X.head(50)) / b.cal.T_
    got = C.sum(axis=1).to_numpy()
    np.testing.assert_allclose(got - got[0], s - s[0], atol=1e-3)


def test_backtest_compares_the_blend_with_its_parts(world):
    cs, _ = M.historical_examples(M.MatchCastData())
    bt = M.backtest(cs, first_year=date.today().year - 1)
    assert {"clogit", "lgbm", "blend"} <= {c["model"] for c in bt["comparison"]}


def test_public_version():
    from ufcpredictor.model_names import label

    assert label("matchcast") == "MatchCast 2.0"


def test_a_model_stored_by_the_previous_version_still_predicts(world):
    """If a retrain fails, the daily run falls back on yesterday's file: its object has no blend parts or headline weight."""
    cs, _ = M.historical_examples(M.MatchCastData())
    m = M.MatchCastModel("lgbm").fit(cs, cs)
    want = m.predict(cs.X, cs.group)[0]
    del m.parts, m.news_w
    np.testing.assert_allclose(m.predict(cs.X, cs.group)[0], want)
    assert len(m.contributions(cs.X.head(5))) == 5


def test_wider_rating_wording_follows_the_gap_and_never_contradicts_the_direction():
    t = lambda gap, positive: M.factor_text("wider_mma", {"fm_elo_gap": gap}, {"name": "A"}, {"name": "B"}, None, "a", "b", "x", positive)   # noqa: E731
    assert t(20.0, True)[0] == "Similar level across all of MMA" and t(400.0, False)[0] == "Different level across all of MMA"
    assert t(400.0, True) is None and t(20.0, False) is None and t(float("nan"), True) is None
