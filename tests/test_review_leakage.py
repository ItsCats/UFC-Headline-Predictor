"""Review regression tests: data leakage and statistical validity of features / backtest.

The core check (as in tests/test_features.py) is "features at a cutoff are identical when the database is
truncated at that cutoff", extended to rankings snapshots (incl. champion overrides), pageviews and the set of
fighters whose Wikipedia article was looked up. Plus: nationality missingness, champion overrides from snapshots
that omit a division / cannot resolve the champion, tie-aware top-k, factor-analysis deciles, embargo >= horizon.
"""
import random

import numpy as np
import pandas as pd
import pytest

from helpers import make_world, truncate_after

CUTOFF, EV_DATE = "2016-02-01", "2016-04-01"


# ----------------------------------------------------------------------------- helpers
def _ctx_frame(country="Brazil", cutoff=CUTOFF, ev_date=EV_DATE):
    from ufcpredictor.features.builder import EventSpec, FeatureContext

    ctx = FeatureContext()
    ev = EventSpec(None, "UFC 999", ev_date, "numbered", country)
    ff = ctx.fighter_frame(ev, cutoff, bookings={})
    return ctx, ev, ff.sort_index()


def _add_snapshot(published_at, divisions: dict[str, list[str | None]], *, champion=True, interim=None,
                  next_fight=None, note=None, rev=None, unresolved_names=None):
    """divisions: division -> [champion_id, rank1_id, rank2_id, ...] (None = unresolved name)."""
    from ufcpredictor import db

    next_fight = next_fight or {}
    note = note or {}
    unresolved_names = unresolved_names or {}
    with db.session() as conn:
        cur = conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, system, retrieved_at, n_entries) "
                           "VALUES ('wikipedia', ?, ?, 'media', ?, 0)", (published_at, rev or published_at, published_at))
        sid = cur.lastrowid
        for div, ids in divisions.items():
            for rank, fid in enumerate(ids):
                if rank == 0 and not champion:
                    continue
                name = unresolved_names.get((div, rank), fid or f"unresolved {div} {rank}")
                conn.execute(
                    "INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, fighter_name, fighter_id, "
                    "next_fight_event, note) VALUES (?,?,?,?,?,?,?,?,?)",
                    (sid, div, rank, int(rank == 0), 0, name, fid, next_fight.get(fid), note.get(fid)))
            if interim and div in interim:
                conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, fighter_name, "
                             "fighter_id) VALUES (?,?,?,?,?,?,?)", (sid, div, 0, 1, 1, f"interim {div}", interim[div]))
    return sid


def _rank_lists(rnd: random.Random) -> dict[str, list[str]]:
    out = {}
    for d in ("Lightweight", "Welterweight", "Middleweight"):
        ids = [f"{d[:2].lower()}{i:02d}" for i in range(14)]
        rnd.shuffle(ids)
        out[d] = ids[:11]
    return out


def _add_pageviews(fighter_ids, months, seed=1):
    from ufcpredictor import db

    with db.session() as conn:
        for fid in fighter_ids:
            rnd = random.Random(f"{seed}:{fid}")        # views depend only on the fighter, not on who else is listed
            t = f"Article_{fid}"
            conn.execute("INSERT OR REPLACE INTO wiki_titles(fighter_id, wiki_title, resolved_via, checked_at) VALUES (?,?,?,?)",
                         (fid, t, "name", "2026-11-09"))
            conn.execute("INSERT OR REPLACE INTO pageviews_fetch(wiki_title, fetched_through, fetched_at, status) VALUES (?,?,?,?)",
                         (t, months[-1], "2026-11-09", "ok"))
            for m in months:
                conn.execute("INSERT OR REPLACE INTO pageviews(wiki_title, month, views) VALUES (?,?,?)",
                             (t, m, rnd.randint(100, 50000)))


MONTHS = [f"{y}-{m:02d}" for y in (2015, 2016) for m in range(1, 13) if f"{y}-{m:02d}" >= "2015-07"]


# ----------------------------------------------------------------------------- truncation tests
def test_rankings_champion_snapshots_and_pageviews_identical_after_truncation(tmp_db):
    """Snapshots published on/after the cutoff (incl. later the same day), later champion changes in snapshots and
    pageviews of the cutoff month or later must not influence any fighter or pair feature."""
    w = make_world()
    rnd = random.Random(5)
    fids = [f["fighter_id"] for f in w["fighters"]]
    # before the cutoff: two snapshots (one declares the Lightweight title VACANT, one with notes / next fights)
    r1 = _rank_lists(rnd)
    _add_snapshot("2015-11-01T12:00:00Z", r1)
    r2 = _rank_lists(rnd)
    sid = _add_snapshot("2016-01-31T23:59:59Z", {k: v for k, v in r2.items() if k != "Lightweight"},
                        next_fight={r2["Welterweight"][3]: "UFC 999"}, note={r2["Middleweight"][2]: "injured (knee surgery)"})
    from ufcpredictor import db
    with db.session() as conn:     # Lightweight listed but without a champion -> vacant
        for rank, fid in enumerate(r2["Lightweight"][1:], start=1):
            conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, fighter_name, fighter_id) "
                         "VALUES (?,?,?,?,?,?,?)", (sid, "Lightweight", rank, 0, 0, fid, fid))
    # on the cutoff day (later that day) and after: different champions, ranks, notes
    _add_snapshot("2016-02-01T10:00:00Z", _rank_lists(rnd), next_fight={fids[0]: "UFC 999"})
    _add_snapshot("2016-03-15T08:00:00Z", _rank_lists(rnd), interim={"Welterweight": fids[20]}, note={fids[1]: "suspended"})
    _add_pageviews(fids, MONTHS)

    ctx, ev, full = _ctx_frame()
    assert ctx.pop.enabled and full["pv_3m"].notna().all()
    assert full["rank_official"].notna().any() and full["rank_next_fight_listed"].sum() == 1
    assert full["rank_unavailable_note"].sum() == 1
    assert full.loc[r2["Lightweight"][1:], "is_champion"].sum() == 0          # vacancy from the pre-cutoff snapshot
    truncate_after(CUTOFF)
    ctx2, _, trunc = _ctx_frame()
    cols = [c for c in full.columns if c != "rank_source"]
    pd.testing.assert_frame_equal(full[cols], trunc[cols], check_dtype=False)
    assert (full["rank_source"] == trunc["rank_source"]).all()
    from ufcpredictor.config import get_settings
    from ufcpredictor.features.candidates import generate_pairs

    sc = -full["rank_eff"].to_numpy()
    pairs = generate_pairs(full, sc, get_settings().model)
    pd.testing.assert_frame_equal(ctx.pair_frame(full, pairs, ev, CUTOFF, 60, retrieval_scores=sc),
                                  ctx2.pair_frame(trunc, pairs, ev, CUTOFF, 60, retrieval_scores=sc), check_dtype=False)


def _lookup_rule(conn, before: str | None):
    """Mirror of ingest.pipeline.step_wikipedia_pageviews' selection: fighters with a bout on/after 2014-01-01
    (in a database that only contains data before ``before``)."""
    q = ("SELECT DISTINCT f FROM (SELECT fighter1_id f, e.date d FROM bouts b JOIN events e ON e.event_id=b.event_id "
         "UNION ALL SELECT fighter2_id, e.date FROM bouts b JOIN events e ON e.event_id=b.event_id) "
         "WHERE f IS NOT NULL AND d >= '2014-01-01'" + (" AND d < ?" if before else ""))
    return {r[0] for r in conn.execute(q, (before,) if before else ()).fetchall()}


def _add_returning_fighters():
    """zz01 fought in 2013 and returns AFTER the cutoff; zz02 fought in 2013 and never again."""
    from ufcpredictor import db
    from ufcpredictor.ingest.normalize import normalize_name

    with db.session() as conn:
        for fid in ("zz01", "zz02", "zz03"):
            conn.execute("INSERT INTO fighters(fighter_id, name, name_norm, dob) VALUES (?,?,?,?)",
                         (fid, f"Returning {fid}", normalize_name(f"Returning {fid}"), "1988-01-01"))
        for eid, d, a, b in (("old1", "2013-06-01", "zz01", "zz02"), ("new1", "2016-05-01", "zz01", "zz03")):
            conn.execute("INSERT INTO events(event_id, name, date, country, event_type, status, source) VALUES (?,?,?,?,?,?,?)",
                         (eid, "UFC Fight Night 1" + eid, d, "Brazil", "fight_night", "completed", "test"))
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, is_main_event, fighter1_id, fighter2_id, fighter1_name, "
                         "fighter2_name, winner_id, result, method, round, total_time_sec, scheduled_rounds, weight_class, "
                         "is_title_bout, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (eid + "b0", eid, 0, 1, a, b, a, b, a, "win", "DEC_U", 3, 900, 3, "Lightweight", 0, "test"))


def test_pageview_lookup_set_does_not_encode_future_bouts(tmp_db):
    """Which fighters had their Wikipedia article looked up depends on bouts after the cutoff (the pipeline looks up
    fighters with any bout since 2014). A fighter whose last pre-cutoff bout was in 2013 and who returns after the
    cutoff must get the same (unknown) popularity as one who never returns."""
    make_world()
    _add_returning_fighters()
    from ufcpredictor import db

    with db.reader() as conn:
        looked_up_now = _lookup_rule(conn, None)
    assert "zz01" in looked_up_now and "zz02" not in looked_up_now
    _add_pageviews(sorted(looked_up_now), MONTHS)
    _, _, full = _ctx_frame()
    assert {"zz01", "zz02"} <= set(full.index)
    # the database as it would have been at the cutoff: only pre-cutoff bouts, lookup rule applied to them
    truncate_after(CUTOFF)
    with db.session() as conn:
        conn.execute("DELETE FROM wiki_titles")
        conn.execute("DELETE FROM pageviews_fetch")
        conn.execute("DELETE FROM pageviews")
        looked_up_then = _lookup_rule(conn, CUTOFF)
    _add_pageviews(sorted(looked_up_then), [m for m in MONTHS if m < CUTOFF[:7]])
    _, _, asof = _ctx_frame()
    for c in ("pv_3m", "pv_12m_max", "pv_trend"):
        pd.testing.assert_series_equal(full[c], asof[c], check_dtype=False)
    assert np.isnan(full.loc["zz01", "pv_3m"]) and np.isnan(full.loc["zz02", "pv_3m"])
    assert full.drop(index=["zz01", "zz02"])["pv_3m"].notna().all()       # everyone else keeps popularity


# ----------------------------------------------------------------------------- nationality
def test_unknown_nationality_is_not_a_missing_value_signal(tmp_db):
    """Stored nationalities come from later data (ESPN flags of later cards, later rankings, Sherdog lookups of
    currently active fighters): a fighter whose (non-host) nationality is unknown must get exactly the same
    features as a known non-host fighter, and no NaN that a missing-indicator could pick up."""
    w = make_world()
    from ufcpredictor import db
    from ufcpredictor.features.builder import FIGHTER_FEATURES, stage_a_matrix

    russians = [f["fighter_id"] for f in w["fighters"] if f["nationality"] == "Russia"]
    _, ev, known = _ctx_frame("Brazil")
    with db.session() as conn:
        conn.executemany("UPDATE fighters SET nationality=NULL WHERE fighter_id=?", [(f,) for f in russians])
    ctx, ev, unknown = _ctx_frame("Brazil")
    pd.testing.assert_frame_equal(known[FIGHTER_FEATURES], unknown[FIGHTER_FEATURES], check_dtype=False)
    for c in ("host_match", "region_match", "cis_at_gulf_event"):
        assert unknown[c].notna().all(), c
    XA = stage_a_matrix(unknown, ev, 60)
    assert XA[["host_match", "region_match"]].notna().all().all()
    # Gulf event: CIS indicator also 0 (not NaN) for unknown nationality
    _, _, gulf = _ctx_frame("United Arab Emirates")
    assert gulf["cis_at_gulf_event"].notna().all() and gulf.loc[russians, "cis_at_gulf_event"].eq(0).all()


# ----------------------------------------------------------------------------- champion overrides
def _clear_snapshots():
    from ufcpredictor import db

    with db.session() as conn:
        conn.execute("DELETE FROM ranking_entries")
        conn.execute("DELETE FROM rankings_snapshots")


def test_champion_override_keeps_timeline_for_absent_or_unresolved_divisions(tmp_db):
    """A rankings snapshot that does not list a division (e.g. Women's Featherweight, never ranked by the UFC) or
    whose champion row could not be linked to a fighter (e.g. 'T.J. Dillashaw' in 41 real snapshots) must not wipe
    the title-fight champion; a division listed without a champion is vacant; a resolved champion overrides."""
    w = make_world()
    from ufcpredictor import db
    from ufcpredictor.features.context import ChampionTimeline, RankingsHistory
    from ufcpredictor.features.history import load_bouts

    ct = ChampionTimeline(load_bouts())
    lw = ct.state_at(CUTOFF)["Lightweight"]["undisputed"]      # the synthetic world only has Lightweight title fights
    assert lw
    others = [f["fighter_id"] for f in w["fighters"] if f["division"] == "Lightweight" and f["fighter_id"] != lw]
    ww = [f["fighter_id"] for f in w["fighters"] if f["division"] == "Welterweight"]
    last_title = max(e.date for e in ct.events if e.date < CUTOFF)
    pub = (pd.Timestamp(last_title) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT12:00:00Z")   # no title result re-applied

    def champ_with(divisions, **kw):
        _clear_snapshots()
        _add_snapshot(pub, divisions, **kw)
        snap = RankingsHistory().at(CUTOFF)
        assert snap is not None
        return snap, ct.state_at(CUTOFF, snap)["Lightweight"]["undisputed"]

    snap, c = champ_with({"Welterweight": ww[:5]})
    assert "Lightweight" not in snap.divisions and c == lw            # absent division: timeline kept
    snap, c = champ_with({"Lightweight": [None] + others[:5], "Welterweight": ww[:5]})
    assert "Lightweight" in snap.champion_unresolved and c == lw      # unresolved champion row: timeline kept
    _, c = champ_with({"Lightweight": [others[0]] + others[1:5]})
    assert c == others[0]                                             # resolved champion: snapshot wins
    _, c = champ_with({"Lightweight": [None] + others[:5]}, champion=False)
    assert c is None                                                  # listed without a champion: vacant
    # absent division whose timeline champion has not fought for > 2 years: not resurrected
    _clear_snapshots()
    far = "2019-12-01"
    _add_snapshot("2019-11-01T00:00:00Z", {"Welterweight": ww[:5]})
    assert ct.state_at(far, RankingsHistory().at(far))["Lightweight"]["undisputed"] is None
    with db.reader() as conn:
        last_bout = conn.execute("SELECT MAX(e.date) FROM bouts b JOIN events e USING(event_id)").fetchone()[0]
    assert (pd.Timestamp(far) - pd.Timestamp(last_bout)).days > 730


# ----------------------------------------------------------------------------- metrics
def test_backtest_topk_counts_ties_as_random_tie_breaks():
    """A constant-score model must not get top-1 credit: with 4 tied rows the true pair is top-1 with p=1/4."""
    from ufcpredictor.backtest import group_outcomes, summarize
    from ufcpredictor.models.metrics import evaluate_choice

    p = np.array([0.2, 0.2, 0.2, 0.2, 0.5, 0.1, 0.1])
    y = np.array([0, 1, 0, 0, 0, 1, 0])
    g = np.array([0, 0, 0, 0, 1, 1, 1])
    po = np.array([0.2, 0.3])
    go = group_outcomes(p, po, y, g)
    s = summarize(go)
    assert go["rank"].tolist() == [2.5, 2.5]
    assert s["top1"] == pytest.approx((0.25 + 0.0) / 2)
    assert s["top3"] == pytest.approx((0.75 + 1.0) / 2)
    ev = evaluate_choice(p, po, y, g)
    assert s["top1"] == pytest.approx(ev["top1"]) and s["top3"] == pytest.approx(ev["top3"])
    assert s["log_loss"] == pytest.approx(ev["log_loss"])


class _FakeStore:
    def __init__(self, X, y, w):
        self.stage_a_columns = list(X.columns)
        self._z = {"X": X.to_numpy(dtype=np.float32), "y": y, "w": w}

    def stage_a(self):
        return self._z


def test_factor_analysis_deciles_of_binary_feature_and_weighting():
    """is_champion is 1 for ~2% of the pool: its 'top decile' must be the champions (not the whole pool), and the
    deciles must be computed on the weighted pool, not on the over-sampled training rows."""
    from ufcpredictor.backtest import factor_analysis

    rnd = np.random.default_rng(0)
    n = 6000
    champ = (rnd.random(n) < 0.02).astype(float)
    y = (rnd.random(n) < np.where(champ > 0, 0.30, 0.01)).astype(int)
    elo = rnd.normal(1500, 100, n) + 400 * y            # positives over-sampled with high Elo
    w = np.where(y == 1, 1.0, 9.0)                      # negatives stand for 9 pool fighters each
    X = pd.DataFrame({"is_champion": champ, "elo": elo})
    fa = {r["feature"]: r for r in factor_analysis(_FakeStore(X, y, w))}
    ch = fa["is_champion"]
    m = champ > 0
    assert ch["headliner_rate_top_decile"] == pytest.approx(np.average(y[m], weights=w[m]))
    assert ch["headliner_rate_bottom_decile"] == pytest.approx(np.average(y[~m], weights=w[~m]))
    # weighted 90th percentile of Elo: the top group holds ~10% of the pool WEIGHT
    hi_thr = np.quantile(np.repeat(elo, w.astype(int)), 0.9)
    top = elo >= hi_thr
    assert fa["elo"]["headliner_rate_top_decile"] == pytest.approx(np.average(y[top], weights=w[top]), rel=0.05)


# ----------------------------------------------------------------------------- embargo
def test_embargo_never_shorter_than_longest_horizon():
    from ufcpredictor.backtest import fold_bounds
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.features.dataset import effective_embargo

    three = ModelConfig(horizons=(30, 60, 90))
    assert effective_embargo(three) == 90
    assert fold_bounds(2020, three) == ("2018-10-03", "2019-10-03")
    # default: 120/150-day horizons are evaluated, so the embargo grows with them (even if not trained on)
    assert effective_embargo(ModelConfig()) == 150
    assert effective_embargo(ModelConfig(train_horizons=(30, 60, 90))) == 150
    assert fold_bounds(2020, ModelConfig()) == ("2018-08-04", "2019-08-04")
    cfg = ModelConfig(horizons=(30, 60, 120), embargo_days=90)
    assert effective_embargo(cfg) == 120
    train_until, calib_until = fold_bounds(2020, cfg)
    earliest_test_cutoff = (pd.Timestamp("2020-01-01") - pd.Timedelta(days=max(cfg.horizons))).strftime("%Y-%m-%d")
    assert calib_until <= earliest_test_cutoff
