"""Review regression tests: leakage audit of the numbered-event article signal and the "earned a title shot" features.

Extends the truncation idea of tests/test_features.py::test_features_identical_when_future_data_removed to
``art_mentioned`` / the undercard exclusion (synthetic ``event_article_state`` rows for several horizons),
``last_win_vs_ranked`` / ``last_win_vs_top5`` (rankings snapshots before, on and after the last fight / cutoff) and
the pair features built from them (``*_count``, ``challenger_earned``, ``art_mention_x_numbered``).
"""
import json

import numpy as np
import pandas as pd

from helpers import make_world, truncate_after

TARGET = "ev033"                       # numbered event of the synthetic world, dated 2016-04-09
EV_DATE = "2016-04-09"
H = 60
CUTOFF = "2016-02-09"                  # EV_DATE - 60 days


# ----------------------------------------------------------------------------- helpers
def _add_snapshot(published_at, divisions: dict[str, list[str]]):
    """divisions: division -> [champion_id, rank1_id, rank2_id, ...]"""
    from ufcpredictor import db

    with db.session() as conn:
        sid = conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, system, retrieved_at, n_entries) "
                           "VALUES ('wikipedia', ?, ?, 'media', ?, 0)", (published_at, published_at, published_at)).lastrowid
        for div, ids in divisions.items():
            for rank, fid in enumerate(ids):
                conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, fighter_name, "
                             "fighter_id) VALUES (?,?,?,?,?,?,?)", (sid, div, rank, int(rank == 0), 0, fid, fid))
    return sid


def _add_article(event_id, horizon, cutoff, *, rev_ts="auto", main=None, card=(), mentioned=()):
    from ufcpredictor import db

    if rev_ts == "auto":
        rev_ts = (pd.Timestamp(cutoff) - pd.Timedelta(days=2)).strftime("%Y-%m-%dT12:00:00Z")
    row = {"event_id": event_id, "horizon": horizon, "cutoff": cutoff, "title": "UFC 133", "revid": 1000 + horizon if rev_ts else None,
           "rev_timestamp": rev_ts, "main_f1": main[0] if main else None, "main_f2": main[1] if main else None,
           "main_source": "main card" if main else None, "card_ids": json.dumps(list(card)),
           "mentioned_ids": json.dumps(list(mentioned)), "retrieved_at": "2026-11-09T00:00:00Z"}
    with db.session() as conn:
        db.upsert_many(conn, "event_article_state", [row], ["event_id", "horizon"])


def _spec():
    from ufcpredictor.features.builder import EventSpec

    return EventSpec(TARGET, "UFC 133", EV_DATE, "numbered", "Brazil")


def _frame(ctx, horizon=H, cutoff=CUTOFF):
    from ufcpredictor.features.builder import article_for_features

    art, announced = article_for_features(ctx.articles.get((TARGET, horizon)))
    return ctx.fighter_frame(_spec(), cutoff, bookings={}, article=art).sort_index(), art, announced


def _rank_lists(world, skip=()):
    out = {}
    for d in ("Lightweight", "Welterweight", "Middleweight"):
        ids = [f["fighter_id"] for f in world["fighters"] if f["division"] == d and f["fighter_id"] not in skip]
        out[d] = ids[:12]
    return out


def _last_bouts(cutoff=CUTOFF):
    from ufcpredictor.features.history import FighterHistory

    return FighterHistory().state_at(cutoff)


# ----------------------------------------------------------------------------- truncation
def test_article_and_last_win_features_identical_after_truncation(tmp_db):
    """Article states of OTHER horizons (later cutoffs, incl. the live horizon 0 with the real card and main event),
    snapshots published on/after the cutoff and every later bout must not change any fighter or pair feature."""
    w = make_world()
    from ufcpredictor import db
    from ufcpredictor.config import get_settings
    from ufcpredictor.features.builder import FeatureContext
    from ufcpredictor.features.candidates import generate_pairs

    rl = _rank_lists(w)
    _add_snapshot("2015-10-01T12:00:00Z", rl)
    _add_snapshot("2015-12-20T12:00:00Z", {d: v[::-1] for d, v in rl.items()})
    _add_snapshot("2016-02-09T03:00:00Z", {d: v[1:] + v[:1] for d, v in rl.items()})     # cutoff day: invisible
    _add_snapshot("2016-03-01T12:00:00Z", {d: v[2:] + v[:2] for d, v in rl.items()})
    real = [b for b in w["bouts"] if b["event_id"] == TARGET]
    main = next((b["fighter1_id"], b["fighter2_id"]) for b in real if b["bout_order"] == 0)
    pool = [f for f in FeatureContext().pool(CUTOFF) if f not in main]
    card_then, rumoured = pool[:6], pool[6:9]
    real_card = [f for b in real if b["bout_order"] > 0 for f in (b["fighter1_id"], b["fighter2_id"])]
    _add_article(TARGET, H, CUTOFF, card=card_then, mentioned=card_then + rumoured)
    _add_article(TARGET, 30, "2016-03-10", main=main, card=real_card, mentioned=list(main) + real_card)
    _add_article(TARGET, 0, "2026-11-10", main=main, card=real_card, mentioned=list(main) + real_card)

    ctx = FeatureContext()
    full, art, announced = _frame(ctx)
    assert not announced and art["article"]
    assert set(card_then) <= set(full.index)                             # reported undercard kept, flagged
    assert set(full.index[full["art_on_card"] == 1]) == set(card_then)
    assert set(full.index[full["art_mentioned"] == 1]) == set(rumoured) | set(card_then)
    assert set(main) <= set(full.index) and full.loc[list(main), "art_mentioned"].eq(0).all()
    assert full["last_win_vs_ranked"].eq(1).any() and full["last_main_win"].eq(1).any()

    truncate_after(CUTOFF)
    with db.session() as conn:      # only the state of THIS group's cutoff was public at the cutoff
        conn.execute("DELETE FROM event_article_state WHERE NOT (event_id=? AND horizon=?)", (TARGET, H))
    ctx2 = FeatureContext()
    trunc, _, _ = _frame(ctx2)
    cols = [c for c in full.columns if c != "rank_source"]
    pd.testing.assert_frame_equal(full[cols], trunc[cols], check_dtype=False)

    sc = -full["rank_eff"].to_numpy()
    pairs = generate_pairs(full, sc, get_settings().model)
    p1 = ctx.pair_frame(full, pairs, _spec(), CUTOFF, H, retrieval_scores=sc)
    p2 = ctx2.pair_frame(trunc, pairs, _spec(), CUTOFF, H, retrieval_scores=sc)
    pd.testing.assert_frame_equal(p1, p2, check_dtype=False)
    for c in ("last_win_vs_ranked_count", "last_win_vs_top5_count", "last_main_win_count", "art_mentioned_count",
              "art_on_card_count", "challenger_earned", "art_mention_x_numbered"):
        assert c in p1.columns


# ----------------------------------------------------------------------------- last win vs ranked
def _winner_with_opponent():
    st = _last_bouts()
    r = st[(st["res"] == "W") & st["opp_id"].notna()].iloc[0]
    return r.name, r["opp_id"], r["date"], r["division"]


def _lists_with_opp_rank(w, div, fighter, opp, rank):
    """Rankings where ``opp`` holds ``rank`` in ``div`` (None = unranked); champion is somebody else."""
    rl = _rank_lists(w, skip={fighter, opp})
    if rank is not None:
        rl[div] = rl[div][:rank] + [opp] + rl[div][rank:11]
    return rl


def test_last_win_vs_ranked_uses_rankings_published_before_that_fight(tmp_db):
    w = make_world()
    from ufcpredictor.features.builder import FeatureContext

    fid, opp, d, div = _winner_with_opponent()
    day = pd.Timestamp(d)
    before = (day - pd.Timedelta(days=10)).strftime("%Y-%m-%dT12:00:00Z")
    same_day = day.strftime("%Y-%m-%dT01:00:00Z")      # published on the fight day (could reflect the result)
    after = (day + pd.Timedelta(days=3)).strftime("%Y-%m-%dT12:00:00Z")     # after the fight, before the cutoff
    assert after[:10] < CUTOFF

    _add_snapshot(before, _lists_with_opp_rank(w, div, fid, opp, 3))
    ctx = FeatureContext()
    ff, _, _ = _frame(ctx)
    assert ff.loc[fid, "last_win_vs_ranked"] == 1.0 and ff.loc[fid, "last_win_vs_top5"] == 1.0

    # later snapshots (same day / after the fight, still before the cutoff) say "unranked": ignored
    _add_snapshot(same_day, _lists_with_opp_rank(w, div, fid, opp, None))
    _add_snapshot(after, _lists_with_opp_rank(w, div, fid, opp, None))
    ff2, _, _ = _frame(FeatureContext())
    assert ff2.loc[fid, "last_win_vs_ranked"] == 1.0 and ff2.loc[fid, "last_win_vs_top5"] == 1.0


def test_last_win_vs_ranked_ignores_rank_gained_on_or_after_the_fight(tmp_db):
    w = make_world()
    from ufcpredictor.features.builder import FeatureContext

    fid, opp, d, div = _winner_with_opponent()
    day = pd.Timestamp(d)
    _add_snapshot((day - pd.Timedelta(days=10)).strftime("%Y-%m-%dT12:00:00Z"), _lists_with_opp_rank(w, div, fid, opp, 9))
    _add_snapshot(day.strftime("%Y-%m-%dT01:00:00Z"), _lists_with_opp_rank(w, div, fid, opp, 1))
    _add_snapshot((day + pd.Timedelta(days=2)).strftime("%Y-%m-%dT12:00:00Z"), _lists_with_opp_rank(w, div, fid, opp, 1))
    _add_snapshot("2016-03-01T12:00:00Z", _lists_with_opp_rank(w, div, fid, opp, 1))        # after the cutoff
    ff, _, _ = _frame(FeatureContext())
    assert ff.loc[fid, "last_win_vs_ranked"] == 1.0
    assert ff.loc[fid, "last_win_vs_top5"] == 0.0          # #9 when they fought, not the later #1


def test_last_win_vs_ranked_missingness_never_depends_on_later_snapshots(tmp_db):
    """No snapshot before the last fight -> NaN for winners / 0 otherwise, even if snapshots appear later."""
    make_world()
    from ufcpredictor.features.builder import FeatureContext

    ff0, _, _ = _frame(FeatureContext())
    st = _last_bouts().loc[ff0.index]
    won = (st["res"] == "W") & st["opp_id"].notna()
    assert ff0.loc[won, "last_win_vs_ranked"].isna().all() and ff0.loc[~won, "last_win_vs_ranked"].eq(0).all()
    _add_snapshot("2016-02-05T12:00:00Z", {"Lightweight": list(ff0.index[:12])})           # after every last fight
    ff1, _, _ = _frame(FeatureContext())
    recent = st["date"] >= "2016-02-05"
    pd.testing.assert_series_equal(ff0.loc[~recent, "last_win_vs_ranked"], ff1.loc[~recent, "last_win_vs_ranked"])


# ----------------------------------------------------------------------------- challenger_earned
def test_challenger_earned_takes_the_non_champion_side(tmp_db):
    w = make_world()
    from ufcpredictor.features.builder import FeatureContext

    _add_snapshot("2016-01-20T12:00:00Z", _rank_lists(w))          # a champion in every division
    ctx = FeatureContext()
    ff, _, _ = _frame(ctx)
    champs = ff.index[ff["is_champion"] == 1].tolist()
    assert len(champs) >= 2
    c = champs[0]
    cdiv = ff.loc[c, "champ_division"]
    others = ff.index[(ff["division"] == cdiv) & (ff["is_champion"] == 0) & (ff["is_interim"] == 0)].tolist()
    x1, x0, xn = others[:3]
    ff = ff.copy()
    ff.loc[c, "last_win_vs_top5"] = 1.0              # the champion's own value must never be used
    ff.loc[x1, "last_win_vs_top5"] = 1.0
    ff.loc[x0, "last_win_vs_top5"] = 0.0
    ff.loc[xn, "last_win_vs_top5"] = np.nan
    pos = {f: i for i, f in enumerate(ff.index)}
    pairs = np.array([[pos[c], pos[x1]], [pos[x1], pos[c]], [pos[c], pos[x0]], [pos[x0], pos[c]],
                      [pos[c], pos[xn]], [pos[x1], pos[x0]], [pos[c], pos[champs[1]]]])
    P = ctx.pair_frame(ff, pairs, _spec(), CUTOFF, H)
    assert P["is_title_fight"].iloc[:6].tolist()[:5] == [1.0] * 5
    ce = P["challenger_earned"].tolist()
    assert ce[0] == 1.0 and ce[1] == 1.0                     # symmetric in the order of the pair
    assert ce[2] == 0.0 and ce[3] == 0.0                     # champion's 1.0 not used
    assert np.isnan(ce[4])                                    # unknown challenger value stays unknown
    assert P["is_title_fight"].iloc[5] == 0.0 and np.isnan(ce[5])          # no title fight
    assert np.isnan(ce[6])                                    # champion vs champion: no challenger


# ----------------------------------------------------------------------------- article semantics
def test_article_signal_semantics_and_group_constant_missingness(tmp_db):
    """'mentioned' is withheld when the article already states the main event (undercard exclusion kept); missing
    values are constant within a group (cannot rank candidates); the announcement flag / stated main never reach
    the feature matrices."""
    make_world()
    from ufcpredictor.features.builder import (FIGHTER_FEATURES, FeatureContext, article_for_features,
                                               pair_feature_columns, stage_a_matrix)

    pool = FeatureContext().pool(CUTOFF)
    main, card = pool[:2], pool[2:6]
    _add_article(TARGET, H, CUTOFF, main=main, card=card, mentioned=main + card)
    _add_article(TARGET, 90, "2016-01-10", rev_ts=None)                 # no article existed yet
    ctx = FeatureContext()
    ann, art, announced = _frame(ctx)
    assert announced and art["mentioned"] is None
    assert ann["art_mentioned"].isna().all()
    assert set(card) <= set(ann.index) and set(main) <= set(ann.index)
    assert set(ann.index[ann["art_on_card"] == 1]) == set(card)
    none_yet, art90, ann90 = _frame(ctx, horizon=90, cutoff="2016-01-10")
    assert not ann90 and not art90["article"] and none_yet["art_mentioned"].eq(0).all()
    no_row, art_none, _ = _frame(ctx, horizon=30, cutoff="2016-03-10")
    assert art_none is None and no_row["art_mentioned"].isna().all()
    assert article_for_features(None) == (None, False)
    for bad in ("announced_at_cutoff", "has_article", "main", "main_f1", "main_source"):
        assert bad not in FIGHTER_FEATURES
        assert bad not in stage_a_matrix(ann, _spec(), H).columns
    pairs = np.array([[0, 1], [1, 2], [2, 3]])
    P = ctx.pair_frame(ann, pairs, _spec(), CUTOFF, H)
    assert not [c for c in pair_feature_columns(P) if "announced" in c or "article" in c or c in ("main", "main_f1", "main_f2", "main_source")]
    assert P["art_mentioned_count"].isna().all() and P["art_mention_x_numbered"].eq(0).all()


# ----------------------------------------------------------------------------- stale article states (fix)
def test_article_state_collected_for_a_later_cutoff_is_withheld(tmp_db):
    """Regression: states are keyed by (event_id, horizon) only. A state collected when the event was dated later
    (date corrected since, e.g. postponed/moved card or local vs UTC date) was chosen for a later cutoff and may
    contain revisions published after the group's cutoff (event date - horizon). It must not be used."""
    make_world()
    from ufcpredictor.features.builder import FeatureContext

    pool = FeatureContext().pool(CUTOFF)
    late_cut = "2016-02-14"                                          # collected for event date 2016-04-14
    _add_article(TARGET, H, late_cut, rev_ts="2016-02-12T09:00:00Z", card=pool[:4], mentioned=pool[:4] + pool[4:6])
    _add_article(TARGET, 90, "2016-01-10", card=pool[10:12], mentioned=pool[10:13])       # consistent: kept
    ctx = FeatureContext()
    assert (TARGET, H) not in ctx.articles and (TARGET, 90) in ctx.articles
    ff, art, _ = _frame(ctx)
    assert art is None and ff["art_mentioned"].isna().all() and set(pool[:4]) <= set(ff.index)
    ff90, _, _ = _frame(ctx, horizon=90, cutoff="2016-01-10")
    assert ff90.loc[pool[12], "art_mentioned"] == 1.0 and ff90.loc[pool[10:12], "art_on_card"].eq(1).all()
    assert ff["art_on_card"].isna().all()
    # a stored revision timestamped on/after the cutoff is withheld too, whatever the stored cutoff says
    _add_article(TARGET, H, CUTOFF, rev_ts=f"{CUTOFF}T00:30:00Z", card=pool[:4], mentioned=pool[:6])
    assert (TARGET, H) not in FeatureContext().articles
    _add_article(TARGET, H, CUTOFF, card=pool[:4], mentioned=pool[:6])
    assert (TARGET, H) in FeatureContext().articles
