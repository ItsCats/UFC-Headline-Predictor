"""KnockoutCast 5.0: the closing-odds history (sources/odds_history.py) and the odds-memory rating (odds_memory.py)."""
from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import pytest

from ufcpredictor import db
from ufcpredictor import fight_picks as F
from ufcpredictor.sources import odds_history as OH

from .helpers import make_world, truncate_after


def _ctx():
    from ufcpredictor.features.builder import FeatureContext

    return FeatureContext()


def _csv(rows: list[tuple]) -> str:
    head = "fight_id,event_date,f1_name,f1_id,f2_name,f2_id,has_odds,f1_close_odds,f1_close_prob_novig,f2_close_prob_novig"
    return "\n".join([head] + [",".join("" if v is None else str(v) for v in r) for r in rows]) + "\n"


def _history(world, p_winner: float = 0.7, bouts=None) -> int:
    """Closing lines for the given bouts (default: all) with the winner at ``p_winner``."""
    rows = []
    for b in bouts if bouts is not None else world["bouts"]:
        p1 = p_winner if b["winner_id"] == b["fighter1_id"] else 1 - p_winner
        rows.append((b["bout_id"], "2020-01-01", "x", b["fighter1_id"], "y", b["fighter2_id"], True, -150, round(p1, 4), round(1 - p1, 4)))
    return OH.store(OH.parse_rows(_csv(rows)))


# --------------------------------------------------------------------------- the import
def test_history_rows_are_linked_to_our_corners_whichever_way_they_are_listed(tmp_db):
    w = make_world(n_events=6)
    a, b, c = w["bouts"][:3]
    text = _csv([(a["bout_id"], "x", "n", a["fighter1_id"], "n", a["fighter2_id"], True, -200, 0.65, 0.35),
                 (b["bout_id"], "x", "n", b["fighter2_id"], "n", b["fighter1_id"], True, 150, 0.4, 0.6),     # other order
                 (c["bout_id"], "x", "n", c["fighter1_id"], "n", c["fighter2_id"], False, None, None, None),  # no odds
                 ("not-ours", "x", "n", "zz", "n", "yy", True, -110, 0.5, 0.5),
                 (c["bout_id"], "x", "n", "zz", "n", c["fighter2_id"], True, -110, 0.5, 0.5)])               # other fighters
    assert OH.store(OH.parse_rows(text)) == 2
    lines = OH.lines_by_bout()
    assert lines[a["bout_id"]] == (a["fighter1_id"], pytest.approx(0.65))
    assert lines[b["bout_id"]] == (b["fighter1_id"], pytest.approx(0.6))
    assert set(lines) == {a["bout_id"], b["bout_id"]}


def test_history_keeps_probabilities_only_never_prices(tmp_db):
    w = make_world(n_events=3)
    _history(w)
    cols = [r["name"] for r in db.query("SELECT name FROM pragma_table_info('closing_lines')")]
    assert set(cols) == {"bout_id", "fighter1_id", "p_fighter1", "source", "retrieved_at"}


def test_a_failed_download_keeps_the_stored_history(tmp_db):
    from ufcpredictor.errors import SourceUnavailableError

    w = make_world(n_events=3)
    n = _history(w)

    class Down:
        def get(self, *a, **k):
            raise SourceUnavailableError("down")

    assert "error" in OH.update(http=Down())
    assert len(OH.lines_by_bout()) == n


def test_training_data_uses_the_history_where_espn_has_no_line(tmp_db):
    w = make_world(n_events=20)
    last = w["bouts"][-1]
    D0 = F.training_data(_ctx(), start="2000-01-01").set_index("bout_id")
    assert D0["has_market"].sum() == 0
    with db.session() as conn:
        db.upsert_many(conn, "bout_favourites", [{"espn_competition_id": "c", "espn_event_id": "e", "event_id": last["event_id"],
                       "bout_id": last["bout_id"], "fighter1_id": last["fighter1_id"], "fighter2_id": last["fighter2_id"],
                       "favourite_espn_id": "x", "favourite_id": last["fighter1_id"], "p_favourite": 0.8, "source": "espn",
                       "is_final": 1, "capture": "archive"}], ["espn_competition_id"])
    _history(w, bouts=w["bouts"][:10])
    D = F.training_data(_ctx(), start="2000-01-01").set_index("bout_id")
    assert D["has_market"].sum() == 11
    assert D.at[last["bout_id"], "market_p_a"] == pytest.approx(0.8)
    b = w["bouts"][0]
    assert D.at[b["bout_id"], "market_p_a"] == pytest.approx(0.7 if b["winner_id"] == b["fighter1_id"] else 0.3)


# --------------------------------------------------------------------------- the rating
OM = [f"{s}_{c}" for s in "abd" for c in F.OM_SIDE]


def test_rating_ignores_everything_from_the_fight_on(tmp_db):
    w = make_world(n_events=40)
    _history(w)
    full = F.training_data(_ctx(), start="2000-01-01").set_index("bout_id")[OM]
    cutoff = w["events"][25]["date"]
    truncate_after(cutoff)
    early = F.training_data(_ctx(), start="2000-01-01").set_index("bout_id")[OM]
    assert len(early) > 50
    np.testing.assert_allclose(full.loc[early.index].to_numpy(), early.to_numpy(), atol=1e-9)
    # the line and the result of the very fight are not in its own rating
    from ufcpredictor.odds_memory import OddsMemory

    b = next(x for x in w["bouts"] if x["event_id"] == w["events"][20]["event_id"])
    with db.session() as conn:
        conn.execute("UPDATE closing_lines SET p_fighter1 = 1 - p_fighter1 WHERE bout_id=?", (b["bout_id"],))
    again = OddsMemory()
    assert again.before(b["fighter1_id"], b["bout_id"])[0] == pytest.approx(full.at[b["bout_id"], "a_om"])


def test_rating_starts_neutral_rises_for_past_favourites_and_gets_less_certain_with_time(tmp_db):
    from ufcpredictor.odds_memory import START_VAR, OddsMemory

    w = make_world(n_events=40)
    _history(w, p_winner=0.75)
    om = OddsMemory()
    first: dict[str, dict] = {}
    for b in w["bouts"]:
        for f in (b["fighter1_id"], b["fighter2_id"]):
            first.setdefault(f, b)
    f, b = next(iter(first.items()))
    assert om.before(f, b["bout_id"]) == (0.0, pytest.approx(math.sqrt(START_VAR)))
    end = date.fromisoformat(w["events"][-1]["date"])
    wins = {f: sum((x["winner_id"] == f) - (f in (x["fighter1_id"], x["fighter2_id"]) and x["winner_id"] != f) for x in w["bouts"])
            for f in first}
    best, worst = max(wins, key=wins.get), min(wins, key=wins.get)
    soon, later = (end + timedelta(days=1)).isoformat(), (end + timedelta(days=700)).isoformat()
    assert om.at(best, soon)[0] > 0.3 > -0.3 > om.at(worst, soon)[0]
    assert om.at(best, later)[0] == om.at(best, soon)[0] and om.at(best, later)[1] > om.at(best, soon)[1]
    assert om.at("nobody", soon) == (0.0, pytest.approx(math.sqrt(START_VAR)))
    assert om.at(None, soon) == (0.0, pytest.approx(math.sqrt(START_VAR)))


def test_rating_listens_to_the_odds_not_only_to_results(tmp_db):
    """Two winners of their only fight: the one who went in as a heavy favourite rates higher."""
    from ufcpredictor.odds_memory import OddsMemory

    w = make_world(n_events=1)
    b1, b2 = w["bouts"][0], w["bouts"][1]
    _history(w, p_winner=0.85, bouts=[b1])
    _history(w, p_winner=0.25, bouts=[b2])
    om = OddsMemory()
    assert om.at(b1["winner_id"], "2030-01-01")[0] > om.at(b2["winner_id"], "2030-01-01")[0] + 0.3


def test_rating_learns_from_how_one_sided_a_win_was(tmp_db):
    """Before 2013 the synthetic world has enough bouts to fit what a dominant fight looks like."""
    from ufcpredictor.odds_memory import OddsMemory

    w = make_world(n_events=90, start=date(2009, 6, 6))
    b = w["bouts"][-1]                      # the last bout: nothing after it
    win, lose = b["winner_id"], b["fighter1_id"] if b["winner_id"] == b["fighter2_id"] else b["fighter2_id"]
    with db.session() as conn:              # make knockdowns decide who wins, so that they mean something
        for x in w["bouts"]:
            conn.execute("UPDATE bout_stats SET kd = (fighter_id = ?) * 2 WHERE bout_id=?", (x["winner_id"], x["bout_id"]))
    after = OddsMemory({}).at(win, "2030-01-01")[0]
    with db.session() as conn:              # the same win, but knocked down twice on the way
        conn.execute("UPDATE bout_stats SET kd = (fighter_id = ?) * 2 WHERE bout_id=?", (lose, b["bout_id"]))
    assert after > OddsMemory({}).at(win, "2030-01-01")[0] + 0.1


# --------------------------------------------------------------------------- the model
@pytest.fixture()
def data(tmp_db):
    w = make_world(n_events=60)
    _history(w)
    return F.training_data(_ctx(), start="2000-01-01")


def test_winner_comes_from_the_rating_model_and_method_from_the_one_without_it(data):
    m = F.FightPickModel(fight_week=False).fit(data)
    plain = F.FightPickModel(fight_week=False, rating=False).fit(data)
    assert not set(m.cols) & set(OM) and set(OM) <= set(m.win_part["cols"])
    P, Q = m.outcome_proba(data), plain.outcome_proba(data)
    pa, qa = P[:, :3].sum(1), Q[:, :3].sum(1)
    assert np.abs(pa - qa).max() > 0.02                                                # another winner probability
    np.testing.assert_allclose(P[:, :3] / pa[:, None], Q[:, :3] / qa[:, None], atol=1e-9)       # the same method shares
    np.testing.assert_allclose(P[:, 3:] / (1 - pa)[:, None], Q[:, 3:] / (1 - qa)[:, None], atol=1e-9)
    np.testing.assert_allclose(P.sum(1), 1, atol=1e-9)
    S = m.outcome_proba(F._swap(data))
    np.testing.assert_allclose(P, S[:, F.SWAP], atol=1e-9)


def test_without_ratings_the_plain_model_decides(data):
    """The Fight Simulator's snapshots carry no odds-memory rating: such a row gets the model without it."""
    m = F.FightPickModel(fight_week=False).fit(data)
    plain = F.FightPickModel(fight_week=False, rating=False).fit(data)
    X = data.copy()
    X.loc[X.index[:5], OM] = np.nan
    P, Q = m.outcome_proba(X), plain.outcome_proba(X)
    np.testing.assert_allclose(P[:5], Q[:5], atol=1e-9)
    assert np.abs(P[5:] - Q[5:]).max() > 0.01


def test_both_versions_read_the_rating(data):
    assert F.FightPickModel().rating and F.FightPickModel(market=True).rating
    m = F.FightPickModel(market=True).fit(data)
    assert set(OM) <= set(m.win_part["cols"]) and not set(m.win_part["cols"]) & set(F.MARKET_COLS)


def test_rating_is_explained_without_numbers(data):
    m = F.FightPickModel(fight_week=False).fit(data)
    X = data.tail(30).reset_index(drop=True)
    side = lambda s: X[[f"{s}_{c}" for c in F.SIDE_COLS]].rename(columns=lambda c: c[2:])      # noqa: E731
    P = m.outcome_proba(X)
    why = F.explain_picks(m, X, side("a"), side("b"), [f"A{i}" for i in X.index], [f"B{i}" for i in X.index],
                          [bool(p[:3].sum() >= 0.5) for p in P], top_for=50, top_against=50)
    got = [f for w in why for f in w["factors_for"] + w["factors_against"] if f["key"] == "past_rating"]
    assert got
    for f in got:
        assert not any(ch.isdigit() for ch in f["detail"].split(" ", 1)[1])
    assert "%" not in json.dumps([f["detail"] for f in got])


def test_a_debutant_is_never_said_to_rate_higher_or_lower(data):
    m = F.FightPickModel(fight_week=False).fit(data)
    X = data.tail(10).reset_index(drop=True)
    X["a_om"], X["a_om_sd"] = 0.0, np.sqrt(0.8)                  # corner A has no earlier UFC fight
    for c in F.OM_SIDE:
        X[f"d_{c}"] = X[f"a_{c}"] - X[f"b_{c}"]
    side = lambda s: X[[f"{s}_{c}" for c in F.SIDE_COLS]].rename(columns=lambda c: c[2:])      # noqa: E731
    why = F.explain_picks(m, X, side("a"), side("b"), ["A"] * 10, ["B"] * 10, [True] * 10, top_for=50, top_against=50)
    assert not [f for w in why for f in w["factors_for"] + w["factors_against"] if f["key"] == "past_rating"]


def test_public_name_and_signature():
    from ufcpredictor.model_names import label

    assert label("fight") == "KnockoutCast 5.0"
    assert F.feature_signature().startswith("v9:") and "odds_memory" in F.feature_signature()


def test_history_is_part_of_the_daily_update_after_the_live_lines():
    from ufcpredictor.ingest import pipeline as P

    assert "odds_history" in P.STEPS and P.STEP_ORDER.index("odds_history") > P.STEP_ORDER.index("espn_odds")
