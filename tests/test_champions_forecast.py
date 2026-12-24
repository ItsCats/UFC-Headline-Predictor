"""Future-champion forecast building blocks."""
import numpy as np
import pandas as pd

from ufcpredictor import champions_forecast as CF


def _panel():
    rows = []
    for y in (2010, 2012, 2020):
        for i in range(4):
            rows.append({"snapshot": f"{y}-01-01", "division": "Lightweight",
                         "next_title_date": f"{y + 2}-06-01" if i == 0 else (f"{y + 8}-06-01" if i == 1 else None),
                         **{f: float(i) for f in CF.FEATURES}})
    return pd.DataFrame(rows)


def test_labels_and_observation_window():
    p = _panel()
    y3, obs3 = CF._labels(p, 3)
    # fighter 0 wins 2.5 years after each snapshot -> positive for k=3; fighter 1 only after 8.5 years
    assert y3.reshape(3, 4)[:, 0].tolist() == [1, 1, 1] and y3.reshape(3, 4)[:, 1].tolist() == [0, 0, 0]
    y10, obs10 = CF._labels(p, 10)
    assert y10.reshape(3, 4)[0, 1] == 1            # 2010 snapshot: title in 2018 is within 10 years
    # the 2020 snapshot's 10-year window has not elapsed: negatives are not observed yet (never used for training)
    assert not obs10.reshape(3, 4)[2, 2] and obs10.reshape(3, 4)[0, 2]


def test_design_has_horizon_terms():
    d = CF._design(_panel(), 5)
    assert "log_horizon" in d and np.allclose(d["log_horizon"], np.log(5))
    assert all(f"{c}_x_logk" in d for c in CF.HORIZON_INTERACT)


def test_expected_new_champions_per_division():
    e = CF._expected_new_champions(_panel())
    assert e[("Lightweight", 3)] == 1.0             # one future champion per snapshot within 3 years


def test_booked_title_fights_detection(monkeypatch):
    """Challenger vs current champion -> booked title fight with a calibrated win chance; vacant belt only for a
    numbered main event between two top-5 fighters of a division without a champion; other bouts ignored."""
    import pandas as pd
    from ufcpredictor import champions_forecast as CF

    cur = pd.DataFrame({"division": ["Flyweight", "Flyweight", "Lightweight", "Lightweight", "Heavyweight", "Heavyweight"],
                        "elo": [1700.0, 1600.0, 1550.0, 1540.0, 1500.0, 1500.0],
                        "rank_official": [0, 1, 2, 3, 1, 9]},
                       index=["champ", "chal", "lw2", "lw3", "hw1", "hw9"])
    champs_now = cur.loc[["champ"]]
    cand = cur.drop(index="champ")
    rows = [{"f1": "champ", "f2": "chal", "wc": "Flyweight", "main": 1, "event": "UFC 336: Van vs. Kape", "date": "2027-01-30", "event_type": "numbered"},
            {"f1": "lw2", "f2": "lw3", "wc": "Lightweight", "main": 1, "event": "UFC 337", "date": "2027-02-27", "event_type": "numbered"},
            {"f1": "hw1", "f2": "hw9", "wc": "Heavyweight", "main": 1, "event": "UFC 338", "date": "2027-03-27", "event_type": "numbered"}]
    monkeypatch.setattr(CF.db, "query", lambda *a, **k: rows)
    monkeypatch.setattr(CF, "title_win_calibration", lambda ctx: (-0.666, 0.512))
    monkeypatch.setattr(CF, "_pick_model_win_probs", lambda event_ids: {})     # no fight-pick model -> Elo
    ctx = type("C", (), {"names": {"champ": "Joshua Van", "chal": "Manel Kape"}})()
    out = CF.booked_title_fights(ctx, cur, champs_now, cand, "2026-11-10")
    assert set(out) == {"chal", "lw2", "lw3"}                      # heavyweight #9 is not a vacant-title bout
    k = out["chal"]
    assert k["opponent"] == "Joshua Van" and not k["vacant"] and k["date"] == "2027-01-30"
    # Elo alone gives the underdog ~36%; recalibrated toward the historical challenger rate it is lower
    assert 0.2 < k["p_win"] < 0.36 and 0.2 < k["years_until"] < 0.25 and k["p_win_source"] == "elo"
    assert out["lw2"]["vacant"] and abs(out["lw2"]["p_win"] + out["lw3"]["p_win"] - 1) < 1e-3


def _booked_setup(monkeypatch):
    cur = pd.DataFrame({"division": ["Flyweight", "Flyweight"], "elo": [1700.0, 1600.0], "rank_official": [0, 1]},
                       index=["champ", "chal"])
    rows = [{"f1": "champ", "f2": "chal", "wc": "Flyweight", "main": 1, "event": "UFC 336", "date": "2027-01-30",
             "event_type": "numbered", "event_id": "ev336"}]
    monkeypatch.setattr(CF.db, "query", lambda *a, **k: rows)
    monkeypatch.setattr(CF, "title_win_calibration", lambda ctx: (-0.666, 0.512))
    ctx = type("C", (), {"names": {}})()
    return ctx, cur, cur.loc[["champ"]], cur.drop(index="champ")


def test_booked_title_fight_blends_fight_pick_model(monkeypatch):
    ctx, cur, champs_now, cand = _booked_setup(monkeypatch)
    monkeypatch.setattr(CF, "_pick_model_win_probs", lambda event_ids: {})
    p_elo = CF.booked_title_fights(ctx, cur, champs_now, cand, "2026-11-10")["chal"]["p_win"]
    seen = []
    monkeypatch.setattr(CF, "_pick_model_win_probs",
                        lambda event_ids: seen.extend(event_ids) or {("chal", "champ"): 0.6, ("champ", "chal"): 0.4})
    b = CF.booked_title_fights(ctx, cur, champs_now, cand, "2026-11-10")["chal"]
    assert seen == ["ev336"] and b["p_win_source"] == "fight_picks+elo"
    w = CF.TITLE_PICK_WEIGHT
    assert abs(b["p_win"] - (w * 0.6 + (1 - w) * p_elo)) < 1e-3


def test_pick_model_adapter_falls_back_on_failure(monkeypatch):
    """Missing model, a failing predict_card or an unavailable card -> no probability (the caller uses Elo)."""
    from ufcpredictor import fight_picks as F

    monkeypatch.setattr(CF.db, "query", lambda *a, **k: [{"event_id": "ev336", "name": "UFC 336", "date": "2027-01-30"}])
    monkeypatch.setattr(F, "load", lambda: None)
    assert CF._pick_model_win_probs(["ev336"]) == {}
    monkeypatch.setattr(F, "load", lambda: {"model": object()})

    def boom(event):
        raise RuntimeError("fight-pick features changed")

    monkeypatch.setattr(F, "predict_card", boom)
    assert CF._pick_model_win_probs(["ev336"]) == {}
    monkeypatch.setattr(F, "predict_card", lambda event: {"available": False})
    assert CF._pick_model_win_probs(["ev336"]) == {}
    monkeypatch.setattr(F, "predict_card", lambda event: {"available": True, "bouts": [
        {"fighter1": {"fighter_id": "champ"}, "fighter2": {"fighter_id": "chal"}, "p_fighter1_wins": 0.7}]})
    got = CF._pick_model_win_probs(["ev336", "ev336", None])
    assert set(got) == {("champ", "chal"), ("chal", "champ")}
    assert abs(got[("champ", "chal")] - 0.7) < 1e-9 and abs(got[("chal", "champ")] - 0.3) < 1e-9
    # end to end: a failing adapter leaves the Elo-based chance in place
    ctx, cur, champs_now, cand = _booked_setup(monkeypatch)
    monkeypatch.setattr(F, "predict_card", boom)
    b = CF.booked_title_fights(ctx, cur, champs_now, cand, "2026-11-10")["chal"]
    assert b["p_win_source"] == "elo" and 0.2 < b["p_win"] < 0.36


# ------------------------------------------------------------------------------------------ hazard model
def test_person_years_rows_and_labels():
    p = _panel()
    X, y = CF._person_years(p, "2026-01-01")
    yr = X["horizon_year"].to_numpy()
    # 2010 snapshot, fighter 0 (title 2.5 years later): at risk in years 1-3, event in year 3, then out of the risk set
    f0 = (X["age"].to_numpy() == 0.0)
    assert sorted(zip(yr[f0], y[f0])) == sorted([(1, 0), (2, 0), (3, 1)] * 3)
    # fighter 2 (no title): every fully elapsed year up to 10 - the 2020 snapshot only has years 1-6 by 2026
    f2 = X["age"].to_numpy() == 2.0
    assert sorted(yr[f2].tolist()) == sorted(list(range(1, 11)) * 2 + list(range(1, 7))) and y[f2].sum() == 0
    # fighter 1 (title 8.5 years after the 2010 / 2012 snapshots): event in year 9; the 2020 snapshot's year 9 is unknown
    f1 = X["age"].to_numpy() == 1.0
    assert int(y[f1].sum()) == 2 and ((yr[f1] == 9) & (y[f1] == 1)).sum() == 2


def test_hazard_cumulative_is_monotone():
    rng = np.random.default_rng(0)
    h = rng.uniform(0, 0.4, size=(50, CF.MAX_YEARS))
    cum = CF.hazard_cumulative(h)
    assert (np.diff(cum, axis=1) >= -1e-12).all() and (cum >= 0).all() and (cum <= 1).all()
    assert np.allclose(cum[:, 0], h[:, 0]) and np.allclose(cum[:, -1], 1 - np.prod(1 - h, axis=1))


def _synthetic_panel(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(2002, 2020):
        for i in range(150):
            f = {c: float(rng.normal()) for c in CF.FEATURES}
            hz = 1 / (1 + np.exp(-(-3.5 + 1.2 * f["elo_gap_top"])))
            t = rng.geometric(hz)          # year of the first title after the snapshot
            rows.append({"snapshot": f"{y}-01-01", "division": ["Lightweight", "Flyweight"][i % 2],
                         "next_title_date": f"{y + t - 1}-06-01" if t <= 30 else None, **f})
    return pd.DataFrame(rows)


def test_hazard_forecaster_monotone_in_horizon_and_ranks():
    p = _synthetic_panel()
    f = CF._Forecaster("hazard").fit(p, "2026-01-01")
    assert f.model is not None and f.max_year == CF.MAX_YEARS
    P = f.predict(p.head(300))
    assert P.shape == (300, len(CF.HORIZONS)) and (np.diff(P, axis=1) >= -1e-12).all()
    # the simulated driver ranks fighters
    hi, lo = p.head(300)["elo_gap_top"] > 1, p.head(300)["elo_gap_top"] < -1
    assert P[hi.to_numpy(), -1].mean() > P[lo.to_numpy(), -1].mean()
    # early in the history only short follow-ups exist: later years reuse the last seen year's hazard
    g = CF._Forecaster("hazard").fit(p, "2006-01-01")
    assert g.max_year == 4
    H = g.hazards(p.head(20))
    assert np.allclose(H[:, 4:], H[:, [3]])


def test_evaluate_reports_stages_on_same_rows():
    p = _synthetic_panel()
    ev_h = CF.evaluate(p)
    ev_s = CF.evaluate(p, method="stacked")
    assert [e["horizon_years"] for e in ev_h] == [e["horizon_years"] for e in ev_s]
    for a, b in zip(ev_h, ev_s):
        assert a["n_forecasts"] == b["n_forecasts"] and a["base_rate"] == b["base_rate"]
        assert set(a["stages"]) == set(CF.STAGES) and a["stage"] == CF.PUBLISHED_STAGE
        assert a["brier"] == a["stages"][CF.PUBLISHED_STAGE]["brier"]
        assert sum(c["count"] for c in a["calibration"]) == a["n_forecasts"]


def test_tail_caps_wilson_and_monotone():
    # 40 past 3-year forecasts above the threshold, 8 came true -> cap = upper 90% Wilson bound of 8/40
    p3, y3 = np.full(40, 0.6), np.array([1] * 8 + [0] * 32)
    caps = CF._fit_tail_caps({1: (np.full(5, 0.5), np.zeros(5)), 3: (p3, y3), 10: (np.full(50, 0.7), np.zeros(50))})
    assert 1 not in caps and 2 not in caps                      # too few past high forecasts at 1 year
    u = CF._wilson_upper(8, 40)
    assert 0.31 < u < 0.33 and caps[3] == caps[5] == caps[7] == u
    assert caps[10] == u                                         # never below a shorter horizon's cap
    P = np.array([[0.1, 0.2, 0.5, 0.7, 0.8, 0.9],
                  [0.4, 0.45, 0.5, 0.55, 0.6, 0.65],
                  [0.01, 0.02, 0.03, 0.05, 0.07, 0.1]])
    out = CF._apply_tail(P, {2: 0.3, 3: u, 5: u, 7: u, 10: u}, exempt=np.array([False, False, True]))
    assert (np.diff(out, axis=1) >= 0).all() and (out[:2, 1:] <= max(u, 0.3) + 1e-12).all()
    assert out[1, 0] <= out[1, 1] < 0.3                          # a 1-year value above the 2-year cap is lowered
    assert np.allclose(out[2], P[2]) and out[0, 0] == 0.1 and abs(out[0, 1] - 0.2) < 0.005
    # soft cap: high values approach the cap without all landing on it, and keep their order
    sc = CF._soft_cap(np.array([0.1, 0.3, 0.5, 0.9]), 0.36)
    assert sc[0] == 0.1 and (np.diff(sc) > 0).all() and (sc < 0.36).all()


def test_cap_divisions_keeps_fixed():
    pk = np.array([0.5, 0.4, 0.4, 0.3])
    divs = np.array(["A", "A", "A", "B"], dtype=object)
    fixed = np.array([True, False, False, False])
    out = CF._cap_divisions(pk, divs, {"A": 0.7, "B": 1.0}, fixed)
    assert out[0] == 0.5 and abs(out[:3].sum() - 0.7) < 1e-12 and out[3] == 0.3


# ------------------------------------------------------------------------------------------ title picture
def test_rank_buckets():
    assert [CF._rank_bucket(r) for r in (1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20)] == [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    assert CF._rank_bucket(float("nan")) == CF._rank_bucket(None) == len(CF.RANK_BUCKETS) - 1


def test_title_shot_rates_point_in_time_and_shrunk():
    rows = []
    for m in range(1, 13):
        c = f"2015-{m:02d}-01"
        k = f"2016-{m:02d}-01"
        rows += [(c, k, "Lightweight", 0, 1, 1, 1), (c, k, "Lightweight", 0, 0, 1, 0), (c, k, "Flyweight", 0, 0, 0, 0),
                 (c, k, "Lightweight", 6, 0, 0, 0)]
    # a later row whose outcome is not known yet at 2016-07-01 (and would change the rates if it leaked)
    rows.append(("2016-03-01", "2017-03-01", "Flyweight", 0, 1, 1, 1))
    df = pd.DataFrame(rows, columns=["cutoff", "known", "division", "bucket", "shot6", "shot12", "win12"])
    assert CF.title_shot_rates(df, "2015-12-31") == {}                    # nothing known before the first outcome
    r = CF.title_shot_rates(df, "2016-07-01")                            # outcomes of Jan-Jun 2015 known
    pooled = r[(None, 0)]
    assert abs(pooled[1] - 2 / 3) < 0.15 and pooled[1] < 2 / 3          # #1s: 2 of 3 got a shot, shrunk to the mean
    # division rates are shrunk toward the pooled bucket rate: Lightweight above it, Flyweight below it
    assert r[("Lightweight", 0)][1] > pooled[1] > r[("Flyweight", 0)][1]
    assert r[("Lightweight", 6)][1] < pooled[1]
    r_all = CF.title_shot_rates(df, "2018-01-01")
    assert r_all[("Flyweight", 0)][2] > r[("Flyweight", 0)][2]           # the later win only counts once known


def test_title_picture_ignores_later_data(tmp_db, monkeypatch):
    """Base rates and title-picture features at a cutoff are the same whether or not later bouts exist."""
    from helpers import make_world, truncate_after
    from ufcpredictor.features.builder import FeatureContext

    make_world(n_events=60)                       # 2015-01 .. 2017-04, a title fight on every numbered event
    monkeypatch.setattr(CF, "RATE_FIRST_CUTOFF", "2015-02-01")
    cut = "2016-09-01"
    cols = CF.BASE_RATE_FEATURES + CF.CHAMPION_STATE_FEATURES + CF.QUEUE_FEATURES + CF.MOVE_FEATURES

    def at_cut(until):
        ctx = FeatureContext()
        rates = CF.title_shot_rates(CF.title_shot_rows(ctx, until=until), cut)
        return rates, CF._title_picture(ctx, cut, CF._snapshot(ctx, cut, {}), rates)[cols]

    rates_full, ff_full = at_cut("2017-06-01")
    truncate_after(cut)
    rates_cut, ff_cut = at_cut(cut)
    assert rates_full and set(rates_full) == set(rates_cut)
    assert all(np.allclose(rates_full[k], rates_cut[k]) for k in rates_full)
    pd.testing.assert_frame_equal(ff_full.sort_index(), ff_cut.sort_index())
    assert ff_full["br_shot12"].notna().all()


def test_base_rates_are_model_inputs_and_version():
    from ufcpredictor import model_names

    assert all(c in CF.FEATURES and c in CF.HORIZON_INTERACT for c in CF.BASE_RATE_FEATURES)
    # measured and rejected (docs/METHODOLOGY.md section 10): not model inputs
    assert not set(CF.CHAMPION_STATE_FEATURES + CF.QUEUE_FEATURES + CF.MOVE_FEATURES) & set(CF.FEATURES)
    assert model_names.public_version(model_names.CHAMPIONS_VERSION) == "3.0"


def test_title_shot_reason():
    rates = {(None, 0): (0.3, 0.45, 0.15), ("Lightweight", 4): (0.03, 0.06, 0.02), (None, 4): (0.04, 0.08, 0.03)}
    assert CF.title_shot_reason(rates, "Lightweight", 1.0) == {"ranks": "#1", "p_shot_6m": 0.3, "p_shot_12m": 0.45,
                                                               "p_win_12m": 0.15}
    assert CF.title_shot_reason(rates, "Lightweight", 7)["ranks"] == "#6-10"
    assert CF.title_shot_reason(rates, "Flyweight", 7)["p_shot_12m"] == 0.08          # pooled when no division rate
    assert CF.title_shot_reason(rates, "Lightweight", float("nan")) is None            # unranked
    assert CF.title_shot_reason(rates, None, 1) is None and CF.title_shot_reason({}, "Lightweight", 1) is None


def test_fightmatrix_inputs_are_the_rating_before_the_snapshot(tmp_db):
    """CrownCast 3.0: rating and division rank after the last card before the snapshot, and the gap to the division's best."""
    from helpers import add_fightmatrix_rows, make_world
    from ufcpredictor import db
    from ufcpredictor.features.builder import FeatureContext

    make_world(n_events=60)
    add_fightmatrix_rows()
    snap = "2016-07-01"
    ff = CF._snapshot(FeatureContext(), snap, {})
    seen = 0
    for fid, r in ff.iterrows():
        q = db.query("SELECT elo_post, rank FROM fightmatrix_ranks WHERE fighter_id=? AND event_date < ? ORDER BY event_date DESC "
                     "LIMIT 1", (fid, snap))
        if q:
            assert r["fm_elo"] == q[0]["elo_post"] and abs(r["fm_lrank"] - np.log1p(q[0]["rank"])) < 1e-9
            seen += 1
    assert seen > 10
    top = ff.groupby("division")["fm_elo"].transform("max")
    np.testing.assert_allclose(ff["fm_gap_top"], top - ff["fm_elo"])
    assert {"fm_elo", "fm_lrank", "fm_gap_top"} <= set(CF.FEATURES) and "fm_gap_top" in CF.HORIZON_INTERACT
