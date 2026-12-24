"""CardCast 6.5: MatchCast's probability that two fighters meet next, as an input of the headliner model (pair_scores.py)."""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from helpers import make_world, truncate_after
from ufcpredictor import db
from ufcpredictor import matchcast as M
from ufcpredictor import pair_scores as PS

N_EVENTS = 150


def _start() -> date:
    return date.today() - timedelta(days=14 * N_EVENTS + 30)


@pytest.fixture()
def world(tmp_db):
    return make_world(n_events=N_EVENTS, fighters_per_div=30, start=_start())


def _cutoff(days_before_today: int = 200) -> str:
    return (date.today() - timedelta(days=days_before_today)).isoformat()


def test_scores_are_symmetric_and_a_listed_pairing_is_certain(world):
    s = PS.PairScorer(M.MatchCastData(), PS.year_models(M.MatchCastData()))
    T = _cutoff()
    ids = [f for f in s.data.frame(T).index if f.startswith("li")][:8]
    a, b = np.array(ids[:4], object), np.array(ids[4:], object)
    S = s.scores(T, a, b)
    assert S.shape == (4, 2) and np.isfinite(S).all() and (S <= 0).all() and (S[:, 1] <= S[:, 0] + 1e-9).all()
    np.testing.assert_allclose(S, s.scores(T, b, a))
    assert len(np.unique(S[:, 0].round(6))) > 1
    s.data.listings.booked_at = lambda *k: {a[0]: b[0], b[0]: a[0], a[1]: None}
    S2 = s.scores(T, a, b)
    assert S2[0].tolist() == [0.0, 0.0]                          # listed as each other's next fight
    assert S2[1, 0] == pytest.approx(math.log(PS.FLOOR))         # booked against somebody else
    assert s.scores(T, np.array(["nobody"], object), a[:1])[0, 0] == pytest.approx(math.log(PS.FLOOR))


def test_scores_use_nothing_from_the_cutoff_on(world):
    T = _cutoff(400)
    d = M.MatchCastData()
    models = PS.year_models(d)
    ids = [f for f in d.frame(T).index if f.startswith("we")][:10]
    a, b = np.array(ids[:5], object), np.array(ids[5:], object)
    full = PS.PairScorer(d, models).scores(T, a, b)
    used = PS.PairScorer(d, models).model_for(T)
    truncate_after(f"{T[:4]}-01-01")
    early = PS.year_models(M.MatchCastData(), force=True)[int(T[:4])]            # the model only saw bouts before 1 January
    X = M.build_sets(d, T, ids[:1], set()).X
    np.testing.assert_allclose(used.score(X), early.score(X))
    assert np.isfinite(full).all()


def test_no_model_yet_means_unknown_not_zero(world):
    s = PS.PairScorer(M.MatchCastData(), PS.year_models(M.MatchCastData()))
    assert np.isnan(s.scores(_start().isoformat(), np.array(["li01"], object), np.array(["li02"], object))).all()


def test_year_models_are_reused_until_their_data_changes(world, monkeypatch):
    d = M.MatchCastData()
    first = PS.year_models(d)
    assert first
    monkeypatch.setattr(M, "historical_examples", lambda *a, **k: pytest.fail("fitted again"))
    again = PS.year_models(d)
    assert set(again) == set(first)
    monkeypatch.undo()
    with db.session() as conn:          # an old result changes hands: every later year must be fitted again
        conn.execute("DELETE FROM bouts WHERE bout_id=?", (world["bouts"][3]["bout_id"],))
    calls = []
    real = M.historical_examples
    monkeypatch.setattr(M, "historical_examples", lambda *a, **k: calls.append(1) or real(*a, **k))
    PS.year_models(M.MatchCastData())
    assert calls


def test_headlines_that_arrive_later_refit_the_year_they_belong_to(world):
    before = PS._key(date.today().year)
    old = (date.today().replace(month=1, day=1) - timedelta(days=30)).isoformat()
    with db.session() as conn:
        conn.execute("INSERT INTO news_headlines(source, slug, published) VALUES ('mmanews', 'a-vs-b', ?)", (old,))
    assert PS._key(date.today().year) != before
    assert PS._key(date.today().year - 1) == PS._key(date.today().year - 1)


def test_live_predictions_survive_a_broken_or_outdated_score(world, monkeypatch):
    import pandas as pd

    d = M.MatchCastData()
    PS.year_models(d)
    P = pd.DataFrame({"fighter1_id": ["li01"], "fighter2_id": ["li02"]})
    PS._LIVE.clear()
    assert np.isfinite(PS.add_live(P, date.today().isoformat(), d.ctx)[PS.COLUMNS].to_numpy()).all()
    monkeypatch.setattr(PS.PairScorer, "scores", lambda *a: 1 / 0)
    assert np.isnan(PS.add_live(P, date.today().isoformat(), d.ctx)[PS.COLUMNS].to_numpy(dtype=float)).all()
    PS._LIVE.clear()
    monkeypatch.setattr(M, "FEATURES", M.FEATURES + ["brand_new_input"])                 # models of another recipe are not used
    assert PS.live_scorer(d.ctx) is None


def test_the_store_is_built_without_the_scores_when_they_fail(tmp_db, monkeypatch):
    from ufcpredictor import config
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.features import dataset

    config.configure(model=ModelConfig(horizons=(60,), primary_horizon=60, train_start="2010-01-01", per_division_k=4,
                                       per_division_k2=6, cross_k1=2, cross_k2=3, max_pairs=60, train_negatives_per_event=40))
    make_world(n_events=160, fighters_per_div=14, start=date.today() - timedelta(days=14 * 160))
    monkeypatch.setattr(PS, "add_to_store", lambda *a, **k: 1 / 0)
    st = dataset.build()
    assert not set(PS.COLUMNS) & set(st.columns) and st.load([st.years[-1]], "train")["X"].shape[1] == len(st.columns)
    assert db.query("SELECT 1 FROM data_issues WHERE code='matchcast_scores_missing'")


def test_store_carries_the_scores_and_drops_the_host_country(tmp_db, monkeypatch):
    from ufcpredictor import config
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.features import dataset

    config.configure(model=ModelConfig(horizons=(30, 60), primary_horizon=60, train_start="2010-01-01", per_division_k=4,
                                       per_division_k2=6, cross_k1=2, cross_k2=3, max_pairs=150, train_negatives_per_event=60))
    make_world(n_events=N_EVENTS, fighters_per_div=30, start=date.today() - timedelta(days=14 * N_EVENTS))
    st = dataset.build()
    assert set(PS.COLUMNS) <= set(st.columns)
    assert not {"host_match_count", "host_x_fn", "host_x_numbered", "region_match_count", "cis_at_gulf_count"} & set(st.columns)
    j = [st.columns.index(c) for c in PS.COLUMNS]
    y = st.years[-1]
    full, tr = st.load([y], "full"), st.load([y], "train")
    assert full["X"].shape[1] == tr["X"].shape[1] == len(st.columns)
    assert np.isfinite(full["X"][:, j]).all() and full["X"][:, j].std() > 0
    assert np.isnan(st.load([st.years[0]], "full")["X"][:, j]).all()             # before MatchCast had anything to learn from
    # a training row is one of the full rows of its problem, scores included
    known = {(int(g), r.tobytes()) for g, r in zip(full["group"], full["X"])}
    assert all((int(g), r.tobytes()) in known for g, r in zip(tr["group"], tr["X"]))
    # the stored value is the scorer's
    G = st.groups.set_index("gid")
    k = np.flatnonzero(full["group"] == full["group"][0])[:5]
    d = M.MatchCastData()
    want = PS.PairScorer(d, PS.year_models(d)).scores(G.at[int(full["group"][0]), "cutoff"], full["f1"][k], full["f2"][k])
    np.testing.assert_allclose(full["X"][np.ix_(k, j)], want, rtol=1e-5)


def test_public_version():
    from ufcpredictor.model_names import label

    assert label("headliner") == "CardCast 6.5"
