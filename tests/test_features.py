"""Feature pipeline: leakage guarantees, Elo, champions, candidate generation, mirror parsing."""
import numpy as np
import pandas as pd
import pytest

from helpers import make_world, truncate_after


def _frame(cutoff, event_date, event_id=None):
    from ufcpredictor.features.builder import EventSpec, FeatureContext

    ctx = FeatureContext()
    ev = EventSpec(event_id, "UFC 999", event_date, "numbered", "Brazil")
    ff = ctx.fighter_frame(ev, cutoff, bookings={})       # bookings fixed: the proxy looks ahead by design
    return ctx, ev, ff


def test_features_identical_when_future_data_removed(tmp_db):
    """THE leakage test: features at a cutoff must not change if everything after the cutoff is deleted."""
    make_world()
    cutoff, ev_date = "2016-02-01", "2016-04-01"
    ctx, ev, full = _frame(cutoff, ev_date)
    truncate_after(cutoff)
    ctx2, _, trunc = _frame(cutoff, ev_date)
    assert len(full) > 20
    cols = [c for c in full.columns if c not in ("rank_source",)]
    pd.testing.assert_frame_equal(full[cols].sort_index(), trunc[cols].sort_index(), check_dtype=False)
    # pair features too
    from ufcpredictor.features.candidates import generate_pairs
    from ufcpredictor.config import get_settings

    sc = -full["elo_rank_div"].fillna(30).to_numpy()
    pairs = generate_pairs(full.sort_index(), sc, get_settings().model)
    p1 = ctx.pair_frame(full.sort_index(), pairs, ev, cutoff, 60)
    p2 = ctx2.pair_frame(trunc.sort_index(), pairs, ev, cutoff, 60)
    pd.testing.assert_frame_equal(p1, p2, check_dtype=False)


def test_state_strictly_before_cutoff(tmp_db):
    w = make_world()
    from ufcpredictor.features.history import FighterHistory

    h = FighterHistory()
    first = w["events"][0]["date"]
    assert h.state_at(first).empty                      # bout ON the cutoff date is not visible
    nxt = (pd.Timestamp(first) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert len(h.state_at(nxt)) > 0


def test_booking_proxy_excludes_target_card(tmp_db):
    w = make_world()
    from ufcpredictor.features.builder import EventSpec, FeatureContext

    ctx = FeatureContext()
    target = w["events"][30]
    ev = EventSpec(target["event_id"], target["name"], target["date"], target["event_type"], None)
    cutoff = (pd.Timestamp(target["date"]) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    bk = ctx.booking_proxy(ev, cutoff)
    on_target = {b["fighter1_id"] for b in w["bouts"] if b["event_id"] == target["event_id"]}
    for fid, info in bk.items():
        assert info["date"] != target["date"] or fid not in on_target


def test_champion_timeline(tmp_db):
    w = make_world()
    from ufcpredictor.features.context import ChampionTimeline
    from ufcpredictor.features.history import load_bouts

    ct = ChampionTimeline(load_bouts())
    titles = [b for b in w["bouts"] if b["is_title_bout"]]
    last = titles[-1]
    d = next(e["date"] for e in w["events"] if e["event_id"] == last["event_id"])
    after = (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert ct.state_at(after)[last["weight_class"]]["undisputed"] == last["winner_id"]


def test_elo_is_forward_only():
    from ufcpredictor.features.elo import compute_elo

    b = pd.DataFrame([
        {"bout_id": "1", "date": "2020-01-01", "event_id": "e1", "bout_order": 0, "fighter1_id": "A", "fighter2_id": "B",
         "winner_id": "A", "result": "win", "method": "KO/TKO", "is_title_bout": 0},
        {"bout_id": "2", "date": "2020-06-01", "event_id": "e2", "bout_order": 0, "fighter1_id": "A", "fighter2_id": "C",
         "winner_id": "C", "result": "win", "method": "DEC_U", "is_title_bout": 0},
    ])
    r = compute_elo(b)
    a1 = r[(r.bout_id == "1") & (r.fighter_id == "A")].iloc[0]
    assert a1.pre_elo == 1500 and a1.post_elo > 1500
    a2 = r[(r.bout_id == "2") & (r.fighter_id == "A")].iloc[0]
    assert a2.pre_elo == pytest.approx(a1.post_elo) and a2.post_elo < a2.pre_elo


def test_generate_pairs_includes_champions_and_adjacent():
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.features.candidates import generate_pairs

    rows = []
    for d in ("Lightweight", "Welterweight", "Heavyweight"):
        for i in range(30):
            rows.append({"division": d, "is_champion": float(i == 29), "is_interim": 0.0, "champ_division": d if i == 29 else None,
                         "is_womens": 0.0})
    ff = pd.DataFrame(rows)
    scores = np.array([-(i % 30) for i in range(len(ff))], dtype=float)      # champion (i==29) has the WORST score
    pairs = generate_pairs(ff, scores, ModelConfig(per_division_k=3, per_division_k2=5, cross_k1=2, cross_k2=2, max_pairs=None))
    s = {tuple(p) for p in pairs.tolist()}
    lw_champ, ww_top = 29, 30
    assert (0, lw_champ) in s                           # champion always considered
    assert (0, ww_top) in s                             # LW vs WW adjacent superfight
    hw = 60
    assert (0, hw) not in s                             # LW vs HW: not adjacent


def test_mirror_parsers_on_real_fixture():
    from tests.conftest import FIXTURES
    from ufcpredictor.sources import ufcstats_mirror as M

    d = FIXTURES / "ufcstats"
    events = M.parse_events((d / "ufc_event_details.csv").read_text(encoding="utf-8") +
                            "\n".join(f"Fake {i},http://ufcstats.com/event-details/{i:016x},\"January 01, 2000\",\"X, USA\"" for i in range(50)))
    bouts, issues = (None, None)
    with pytest.raises(Exception):
        M.parse_results((d / "ufc_fight_results.csv").read_text(encoding="utf-8"), events)   # < 500 bouts -> ParseError
    rows = (d / "ufc_fight_results.csv").read_text(encoding="utf-8")
    import csv, io

    data = list(csv.DictReader(io.StringIO(rows)))
    first = data[0]
    assert first["EVENT"].strip() == "UFC Fight Night: Cortes Acosta vs. Walker"
    assert first["BOUT"].startswith("Waldo Cortes Acosta")          # card order: main event first
    fighters = M.parse_fighters((d / "ufc_fighter_details.csv").read_text(encoding="utf-8"),
                                (d / "ufc_fighter_tott.csv").read_text(encoding="utf-8"))
    assert len(fighters) > 4000 and all(f["fighter_id"] for f in fighters)
    st = M.parse_stats((d / "ufc_fight_stats.csv").read_text(encoding="utf-8"))
    k = next(k for k in st if k[2] == "Waldo Cortes Acosta")
    assert st[k]["sig_landed"] > 0 and st[k]["sig_attempted"] >= st[k]["sig_landed"]
    # knockdowns / sub attempts are published as "1.0"-style floats: they must be parsed, not dropped
    assert st[k]["kd"] is not None and st[k]["sub_att"] is not None
    assert sum(1 for v in st.values() if v.get("kd") is None) < 0.05 * len(st)
