"""Rankings 'next fight' features (accuracy review 0.1): point-in-time event resolution, pair features,
candidate injection, the announcement split, and the ranked-name aliases (review 0.9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import make_world


# ----------------------------------------------------------------------------- resolver
def _ev(eid, date, etype, num=None, name=None, wiki=None, status="completed"):
    return {"event_id": eid, "date": date, "event_type": etype, "event_number": num,
            "name": name or (f"UFC {num}: A vs. B" if num else "UFC Fight Night: A vs. B"), "status": status,
            "wiki_title": wiki}


def _fn_schedule(start="2026-01-03", n=20):
    d0 = pd.Timestamp(start)
    return [_ev(f"fn{i}", (d0 + pd.Timedelta(days=7 * i)).strftime("%Y-%m-%d"), "fight_night") for i in range(n)]


def test_numbered_and_named_codes_resolve_directly():
    from ufcpredictor.features.next_fight import EventCodeResolver

    # a scheduled card counts only while it is still ahead, so its dates follow the clock
    ahead = lambda days: (pd.Timestamp.today() + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    evs = [_ev("u300", "2024-04-13", "numbered", 300), _ev("u301", "2024-05-04", "numbered", 301),
           _ev("free", "2026-06-14", "special", name="UFC Freedom 250"),
           _ev("wiki", ahead(30), "fight_night", name="UFC Fight Night: Adesanya vs Magomedov",
               wiki="UFC Fight Night 295", status="scheduled")]
    R = EventCodeResolver(evs, [("2024-03-01", ["UFC 300"]), ("2026-05-01", ["UFC Freedom 250"]),
                                (ahead(-15), ["UFC Fight Night 295"])])
    assert R.resolve("UFC 300", 0) == "u300"
    assert R.resolve("UFC 301", 0) == "u301"
    assert R.resolve("UFC 999", 0) is None                      # not in the schedule
    assert R.resolve("UFC 300", 2) is None                      # a card two years earlier is not 'next'
    assert R.resolve("UFC Freedom 250", 1) == "free"
    assert R.resolve("UFC Fight Night 295", 2) == "wiki"        # Wikipedia title stored on the scheduled card


def test_fight_night_codes_resolve_by_schedule_order_in_the_single_brand_era():
    from ufcpredictor.features.next_fight import EventCodeResolver

    evs = _fn_schedule()
    dates = [e["date"] for e in evs]
    # code 270 + i is the i-th card; snapshots list the next three cards and drop codes once they took place
    snaps = []
    for s in range(2, 12):
        pub = (pd.Timestamp(dates[s]) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        snaps.append((pub, [f"UFC Fight Night {270 + s + k}" for k in range(3)]))
    R = EventCodeResolver(evs, snaps)
    last = len(snaps) - 1
    assert R.offset(last) is not None
    assert R.resolve("UFC Fight Night 281", last) == "fn11"
    assert R.resolve("UFC Fight Night 283", last) == "fn13"
    # point-in-time: the answer for a snapshot never depends on later snapshots
    R_early = EventCodeResolver(evs, snaps[:6])
    for i in range(6):
        for code in snaps[i][1]:
            assert R_early.resolve(code, i) == R.resolve(code, i)


def test_ordinal_codes_stay_unresolved_when_several_numberings_exist():
    from ufcpredictor.features.next_fight import EventCodeResolver

    evs = _fn_schedule("2024-01-06")
    dates = [e["date"] for e in evs]
    snaps = [((pd.Timestamp(dates[s]) - pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
              [f"UFC Fight Night {230 + s}", f"UFC Fight Night {231 + s}"]) for s in range(2, 12)]
    R = EventCodeResolver(evs, snaps)
    # ESPN era (UFC Fight Night / on ESPN / on ABC numberings): the schedule does not say which card is which
    assert R.offset(len(snaps) - 1) is None
    assert R.resolve("UFC Fight Night 240", len(snaps) - 1) is None
    snaps26 = [(d.replace("2024", "2026"), t + ["UFC on ESPN 70"]) for d, t in snaps]
    R26 = EventCodeResolver(_fn_schedule("2026-01-03"), snaps26)
    assert R26.offset(len(snaps26) - 1) is None                    # a second brand is still listed: ambiguous


# ----------------------------------------------------------------------------- features
EVENT_IDX = 45                       # ev045, a numbered event ('UFC 145'), 2016-09-24 in the synthetic world


def _snapshot(published_at, entries):
    """entries: (division, rank, fighter_id, next_fight_event, next_fight_opponent_name)."""
    from ufcpredictor import db

    with db.session() as conn:
        sid = conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, system, retrieved_at, n_entries) "
                           "VALUES ('wikipedia', ?, ?, 'media', ?, 0)", (published_at, published_at, published_at)).lastrowid
        for div, rank, fid, ev, opp in entries:
            conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, fighter_name, "
                         "fighter_id, next_fight_event, next_fight_opponent) VALUES (?,?,?,?,?,?,?,?,?)",
                         (sid, div, rank, int(rank == 0), 0, fid, fid, ev, opp))


def _world_with_listing():
    from ufcpredictor import db
    from ufcpredictor.features.builder import EventSpec

    make_world()
    e = db.query("SELECT * FROM events WHERE event_id=?", (f"ev{EVENT_IDX:03d}",))[0]
    nxt = db.query("SELECT * FROM events WHERE event_id=?", (f"ev{EVENT_IDX + 3:03d}",))[0]   # next numbered card
    assert e["event_type"] == "numbered" and nxt["event_type"] == "numbered"
    names = {r["fighter_id"]: r["name"] for r in db.query("SELECT fighter_id, name FROM fighters")}
    cutoff = (pd.Timestamp(e["date"]) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    pub = (pd.Timestamp(cutoff) - pd.Timedelta(days=5)).strftime("%Y-%m-%dT12:00:00Z")
    late = (pd.Timestamp(cutoff) + pd.Timedelta(days=5)).strftime("%Y-%m-%dT12:00:00Z")
    _snapshot(pub, [
        ("Lightweight", 3, "li03", e["name"].split(":")[0], names["li07"]),      # li03 vs li07 listed for this event
        ("Lightweight", 7, "li07", e["name"].split(":")[0], names["li03"]),
        ("Lightweight", 1, "li01", nxt["name"].split(":")[0], names["li02"]),    # booked on a later card
        ("Lightweight", 2, "li02", nxt["name"].split(":")[0], names["li01"]),
        ("Welterweight", 9, "we09", e["name"].split(":")[0], names["we11"]),     # another bout listed here, worse ranks
        ("Welterweight", 2, "we02", None, None),
    ])
    # published after the cutoff: must never be used
    _snapshot(late, [("Middleweight", 1, "mi01", e["name"].split(":")[0], names["mi02"])])
    spec = EventSpec(e["event_id"], e["name"], e["date"], e["event_type"], e["country"])
    return spec, cutoff


def test_next_fight_pair_features_and_candidate_injection(tmp_db):
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.features.builder import NEXT_FIGHT_PAIR_FEATURES, FeatureContext
    from ufcpredictor.features.candidates import generate_pairs
    from ufcpredictor.features.dataset import pair_listed

    spec, cutoff = _world_with_listing()
    ctx = FeatureContext()
    ff = ctx.fighter_frame(spec, cutoff, bookings={})
    assert ff.at["li03", "nf_status"] == "this" and ff.at["li03", "nf_opponent"] == "li07"
    assert ff.at["li01", "nf_status"] == "other" and ff.at["li01", "nf_listed_other"] == 1
    assert pd.isna(ff.at["we02", "nf_status"]) and ff.at["we02", "nf_listed_this"] == 0
    assert "mi01" not in set(ff.index[ff["nf_status"].notna()])          # the later snapshot is not visible
    assert pair_listed(ff, "li07", "li03") and not pair_listed(ff, "li01", "li03")
    pos = {f: i for i, f in enumerate(ff.index)}
    # tiny candidate rules that would never pair li03 with li07: the listed pair is still injected
    cfg = ModelConfig(per_division_k=1, per_division_k2=1, cross_k1=0, cross_k2=0, max_pairs=3)
    scores = -np.arange(len(ff), dtype=float)
    pairs = generate_pairs(ff, scores, cfg, max_pairs=cfg.max_pairs)
    got = {frozenset((ff.index[i], ff.index[j])) for i, j in pairs}
    assert frozenset(("li03", "li07")) in got and frozenset(("we09", "we11")) in got
    assert len(pairs) <= cfg.max_pairs
    some = np.array(sorted({tuple(sorted((pos[a], pos[b]))) for a, b in
                            (("li03", "li07"), ("li01", "li02"), ("li03", "li01"), ("we09", "we11"), ("we02", "mi01"))}))
    P = ctx.pair_frame(ff, some, spec, cutoff, 60.0).set_index(["fighter1_id", "fighter2_id"])

    def row(a, b):
        return P.loc[(a, b)] if (a, b) in P.index else P.loc[(b, a)]

    assert set(NEXT_FIGHT_PAIR_FEATURES) <= set(P.columns)
    r = row("li03", "li07")
    assert r["nf_this_mutual"] == 1 and r["nf_this_count"] == 2 and r["nf_other_count"] == 0 and r["nf_this_rule_top"] == 1
    r = row("li01", "li02")
    assert r["nf_this_mutual"] == 0 and r["nf_mutual_other"] == 1 and r["nf_other_count"] == 2
    r = row("li03", "li01")
    assert r["nf_this_mutual"] == 0 and r["nf_this_count"] == 1 and r["nf_other_count"] == 1
    r = row("we09", "we11")
    assert r["nf_this_mutual"] == 1 and r["nf_this_rule_top"] == 0          # li03 (#3) outranks we09 (#9)
    assert row("we02", "mi01")[NEXT_FIGHT_PAIR_FEATURES].sum() == 0


def test_next_fight_features_missing_without_snapshot(tmp_db):
    from ufcpredictor.features.builder import NEXT_FIGHT_PAIR_FEATURES, EventSpec, FeatureContext

    make_world()
    ctx = FeatureContext()
    spec = EventSpec("ev045", "UFC 145", "2016-09-24", "numbered", None)
    ff = ctx.fighter_frame(spec, "2016-07-26", bookings={})
    assert ff["nf_listed_this"].isna().all()
    P = ctx.pair_frame(ff, np.array([[0, 1], [1, 2]]), spec, "2016-07-26", 60.0)
    assert P[NEXT_FIGHT_PAIR_FEATURES].isna().all().all()


def test_a_fight_night_code_is_never_a_numbered_target(tmp_db):
    from ufcpredictor.features.builder import EventSpec, next_fight_status
    from ufcpredictor.features.context import RankSnapshot

    snap = RankSnapshot(1, "wikipedia", "2026-01-01T00:00:00Z", "2026-01-01", None,
                        next_fight={"a": "UFC Fight Night 300", "b": "UFC 340", "c": "UFC 341"},
                        next_fight_event={"a": None, "b": None, "c": None}, next_fight_opponent={"b": "x"})
    num = next_fight_status(snap, EventSpec(None, "UFC 340", "2026-03-01", "numbered", None), "2026-01-05", None)
    assert num == {"a": ("other", None), "b": ("this", "x"), "c": ("other", None)}
    fn = next_fight_status(snap, EventSpec(None, "UFC Fight Night", "2026-03-01", "fight_night", None), "2026-01-05", None)
    assert fn["a"][0] == "unresolved" and fn["b"][0] == "other"


# ----------------------------------------------------------------------------- reporting
def test_announcement_split_includes_rankings_listings():
    from ufcpredictor.backtest import known_at_cutoff

    G = pd.DataFrame({"announced_at_cutoff": [True, False, False, False],
                      "pair_listed_at_cutoff": [False, True, False, None]})
    assert known_at_cutoff(G).tolist() == [True, True, False, False]


def test_live_prior_uses_not_yet_known_events_at_the_primary_horizon():
    from ufcpredictor.tracking import _pre_announcement_rates

    rows = [{"model": "m", "event_type": "all", "announced": False, "horizon_days": 60, "n_events": 300, "top1": 0.05,
             "top3": 0.10, "top5": 0.15},
            {"model": "m", "event_type": "all", "announced": False, "horizon_days": 90, "n_events": 400, "top1": 0.01,
             "top3": 0.02, "top5": 0.03},
            {"model": "m", "event_type": "numbered", "announced": False, "horizon_days": 60, "n_events": 80, "top1": 0.5,
             "top3": 0.5, "top5": 0.5},
            {"model": "m", "event_type": "all", "announced": True, "horizon_days": 60, "n_events": 200, "top1": 0.4,
             "top3": 0.5, "top5": 0.6}]
    rates = _pre_announcement_rates({"by_announcement": rows, "primary_horizon": 60}, "m")
    assert rates == {"top1": 0.05, "top3": 0.10, "top5": 0.15}
    old = [{"model": "m", "event_type": "numbered", "announced": False, "n_events": 60, "top1": 0.1},
           {"model": "m", "event_type": "fight_night", "announced": False, "n_events": 140, "top1": 0.0}]
    assert _pre_announcement_rates({"by_announcement": old, "primary_horizon": 60}, "m")["top1"] == pytest.approx(0.03)


# ----------------------------------------------------------------------------- aliases (review 0.9)
def test_known_aliases_resolve_ranked_names():
    from ufcpredictor.ingest.resolve import FighterIndex

    fighters = [{"fighter_id": "df", "name": "Diego Ferreira"}, {"fighter_id": "mz", "name": "Mizuki"},
                {"fighter_id": "se", "name": "Steve Erceg"}, {"fighter_id": "rn", "name": "Rogerio Nogueira"},
                {"fighter_id": "an", "name": "Antonio Rodrigo Nogueira"}, {"fighter_id": "ao", "name": "Aleksei Oleinik"},
                {"fighter_id": "dz", "name": "Daria Zhelezniakova"}, {"fighter_id": "ss", "name": "Serghei Spivac"}]
    idx = FighterIndex(fighters)
    for name, fid in (("Carlos Diego Ferreira", "df"), ("Mizuki Inoue", "mz"), ("Stephen Erceg", "se"),
                      ("Antônio Rogério Nogueira", "rn"), ("Oleksiy Oliynyk", "ao"), ("Darya Zheleznyakova", "dz"),
                      ("Sergey Spivak", "ss"), ("Antônio Rodrigo Nogueira", "an")):
        assert idx.resolve(name).fighter_id == fid, name
    # never steals the real name of another fighter, and needs a unique owner of the UFCStats name
    clash = FighterIndex([{"fighter_id": "df", "name": "Diego Ferreira"},
                          {"fighter_id": "cdf", "name": "Carlos Diego Ferreira"},
                          {"fighter_id": "m1", "name": "Mizuki"}, {"fighter_id": "m2", "name": "Mizuki"}])
    assert clash.resolve("Carlos Diego Ferreira").fighter_id == "cdf"
    assert clash.resolve("Mizuki Inoue").fighter_id is None
