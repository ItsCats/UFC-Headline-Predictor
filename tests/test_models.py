"""Offline tests for the choice-model library (ufcpredictor.models)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime, check_grad

from ufcpredictor.errors import DataValidationError, ModelError, NotTrainedError
from ufcpredictor.models import (MODEL_CLASSES, BinaryLogistic, ConditionalLogit, EloBaseline, GroupIndex,
                                 LGBMBinary, LGBMRanker, LinearPool, LinearPreprocessor, RandomForestChoice,
                                 RankHeuristic, SoftmaxCalibrator, XGBRanker, evaluate_choice, group_softmax,
                                 load_model, make_model, positive_rows, save_model)
from ufcpredictor.models.registry import FORMAT_VERSION, sidecar_path

BETA = np.array([1.0, -0.5, 0.3])


# --------------------------------------------------------------------------------------------
# simulation helpers
# --------------------------------------------------------------------------------------------
def simulate_choice(G=400, J=30, beta=BETA, alpha=1.0, seed=0, sizes=None):
    """Multinomial choice with an outside option of utility ``alpha`` (rows contiguous per group)."""
    rng = np.random.default_rng(seed)
    sizes = np.full(G, J) if sizes is None else np.asarray(sizes)
    n = int(sizes.sum())
    X = rng.standard_normal((n, len(beta)))
    u = X @ beta
    groups = np.repeat(np.arange(G), sizes)
    gi = GroupIndex.from_groups(groups)
    p, po, _ = group_softmax(u, gi, alpha)
    y = np.zeros(n, dtype=int)
    for g in range(G):
        s, e = gi.starts[g], gi.starts[g] + gi.sizes[g]
        k = rng.choice(e - s + 1, p=np.append(p[s:e], po[g]))
        if k < e - s:
            y[s + k] = 1
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(len(beta))]), y, groups


def raw_beta(model: ConditionalLogit, X: pd.DataFrame) -> np.ndarray:
    """Coefficients on the raw feature scale (the preprocessor standardises with the population sd)."""
    return model.coef_.to_numpy() / X.std(ddof=0).to_numpy()


def mixed_dataset(seed=3, G=40, val=False):
    """Small synthetic data with NaNs, an all-NaN column, a constant column and groups without positive."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(15, 40, size=G)
    n = int(sizes.sum())
    groups = np.repeat(np.arange(100 * seed, 100 * seed + G), sizes)
    rank_best = rng.integers(0, 16, n).astype(float)
    rank_worst = np.maximum(rank_best, rng.integers(0, 21, n)).astype(float)
    title = (rng.random(n) < 0.08).astype(float)
    elo_sum = rng.normal(3100, 120, n)
    noise = rng.standard_normal(n)
    X = pd.DataFrame({
        "is_title_fight": title, "rank_eff_best": rank_best, "rank_eff_worst": rank_worst, "elo_sum": elo_sum,
        "noise": noise, "all_nan": np.nan, "constant": 1.0,
    })
    X.loc[rng.random(n) < 0.15, "rank_eff_best"] = np.nan
    X.loc[rng.random(n) < 0.1, "elo_sum"] = np.nan
    u = 2.5 * title - 0.2 * np.nan_to_num(rank_best, nan=20) - 0.1 * rank_worst + 0.01 * (elo_sum - 3100)
    gi = GroupIndex.from_groups(groups)
    p, po, _ = group_softmax(u, gi, -1.0)
    y = np.zeros(n, dtype=int)
    for g in range(G):
        s, e = gi.starts[g], gi.starts[g] + gi.sizes[g]
        k = rng.choice(e - s + 1, p=np.append(p[s:e], po[g]))
        if k < e - s:
            y[s + k] = 1
    # make sure at least one group has no positive (the "other" outcome)
    y[gi.starts[0]: gi.starts[0] + gi.sizes[0]] = 0
    return X, y, groups


@pytest.fixture(scope="module")
def mixed():
    return mixed_dataset(3), mixed_dataset(4)


# --------------------------------------------------------------------------------------------
# group helpers
# --------------------------------------------------------------------------------------------
def test_group_index_contiguity_and_positives():
    gi = GroupIndex.from_groups([7, 7, 3, 3, 3, 9])
    assert gi.ids.tolist() == [7, 3, 9] and gi.sizes.tolist() == [2, 3, 1]
    assert gi.row_group.tolist() == [0, 0, 1, 1, 1, 2]
    with pytest.raises(DataValidationError, match="contiguous"):
        GroupIndex.from_groups([1, 1, 2, 1])
    assert positive_rows(np.array([0, 1, 0, 0, 0, 0]), gi).tolist() == [1, -1, -1]
    with pytest.raises(DataValidationError):
        positive_rows(np.array([1, 1, 0, 0, 0, 0]), gi)


def test_group_softmax_matches_naive_and_is_stable():
    gi = GroupIndex.from_groups([0, 0, 0, 1, 1])
    u = np.array([1000.0, 999.0, 998.0, -5.0, 2.0])
    p, po, lse = group_softmax(u, gi, 999.5)
    ref = np.exp(np.array([1000, 999, 998, 999.5]) - 1000.0)
    ref /= ref.sum()
    assert p[:3] == pytest.approx(ref[:3]) and po[0] == pytest.approx(ref[3])
    assert np.add.reduceat(p, gi.starts) + po == pytest.approx(np.ones(2))
    # 2-D (samples) version agrees column by column
    U = np.column_stack([u, u - 1.0])
    P2, PO2, _ = group_softmax(U, gi, np.array([999.5, 998.5]))
    assert P2[:, 0] == pytest.approx(p) and P2[:, 1] == pytest.approx(p)
    assert PO2[:, 1] == pytest.approx(po)


# --------------------------------------------------------------------------------------------
# preprocessor
# --------------------------------------------------------------------------------------------
def test_linear_preprocessor():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [5.0, 5.0, 5.0, 5.0], "c": [np.nan] * 4,
                      "d": [0.0, 1.0, 0.0, 100.0], "e": [True, False, True, False]})
    pre = LinearPreprocessor(clip=1.5)
    Z = pre.fit_transform(X)
    assert pre.dropped_features_ == ["c"]
    assert pre.feature_names_out_ == ["a", "b", "d", "e", "a__missing"]
    assert pre.parents_ == ["a", "b", "d", "e", "a"]
    assert np.isfinite(Z).all() and Z.shape == (4, 5)
    assert Z[:, 1] == pytest.approx(np.zeros(4))            # zero variance -> constant 0
    assert np.abs(Z).max() <= 1.5 + 1e-12                    # clipping
    # median imputation: the NaN in "a" becomes the train median 2.0
    assert Z[2, 0] == pytest.approx(pre.transform(pd.DataFrame({"a": [2.0], "b": [5.0], "c": [1.0], "d": [0.0],
                                                                 "e": [True]}))[0, 0])
    # unseen NaN in a column complete in training, extra + missing columns handled
    Xt = pd.DataFrame({"a": [np.nan], "d": [np.nan], "e": [False], "zzz": [1.0]})
    Zt = pre.transform(Xt)
    assert Zt.shape == (1, 5) and np.isfinite(Zt).all()
    assert list(pre.transform_df(X).columns) == pre.feature_names_out_
    with pytest.raises(NotTrainedError):
        LinearPreprocessor().transform(X)
    with pytest.raises(DataValidationError, match="non-numeric"):
        LinearPreprocessor().fit(pd.DataFrame({"x": ["a", "b"]}))


# --------------------------------------------------------------------------------------------
# conditional logit
# --------------------------------------------------------------------------------------------
def _objective_setup(seed=1, outside=True):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 9, size=25)
    n = int(sizes.sum())
    groups = np.repeat(np.arange(25), sizes)
    gi = GroupIndex.from_groups(groups)
    Z = rng.standard_normal((n, 4))
    y = np.zeros(n)
    for g in range(25):
        if g % 5 != 0:                                       # every 5th group picks "other"
            y[gi.starts[g] + rng.integers(gi.sizes[g])] = 1
    pos = positive_rows(y.astype(int), gi)
    off = rng.normal(0, 0.7, n)
    w_grp = rng.uniform(0.5, 2.0, 25)
    w_row = w_grp[gi.row_group]
    args = (Z, y, off, gi, pos, w_row, w_grp, 0.3, 0.05, outside, float(w_grp.sum()))
    theta = rng.normal(0, 0.5, 5 if outside else 4)
    return args, theta


@pytest.mark.parametrize("outside", [True, False])
def test_clogit_gradient_check(outside):
    args, theta = _objective_setup(outside=outside)
    f = lambda t: ConditionalLogit._objective(t, *args)[0]          # noqa: E731
    g = lambda t: ConditionalLogit._objective(t, *args)[1]          # noqa: E731
    err = check_grad(f, g, theta, epsilon=1e-6)
    assert err < 1e-5 * max(1.0, np.linalg.norm(g(theta)))


def test_clogit_hessian_matches_finite_differences():
    args, theta = _objective_setup(seed=2)
    Z, y, off, gi, pos, w_row, w_grp, l2, alpha_l2, outside, W = args
    m = ConditionalLogit(l2=l2, alpha_l2=alpha_l2)
    H = m._hessian(Z, theta, off, gi, w_row, w_grp)
    g = lambda t: ConditionalLogit._objective(t, *args)[1] * W      # noqa: E731  (unnormalised gradient)
    H_num = np.array([approx_fprime(theta, lambda t, i=i: g(t)[i], 1e-6) for i in range(len(theta))])
    assert H == pytest.approx(0.5 * (H_num + H_num.T), abs=1e-4)


@pytest.fixture(scope="module")
def sim_fit():
    X, y, g = simulate_choice(G=800, J=30, seed=0)
    m = ConditionalLogit(l2=1e-3).fit(X, y, g)
    return m, X, y, g


def test_clogit_recovers_coefficients(sim_fit):
    m, X, y, g = sim_fit
    assert raw_beta(m, X) == pytest.approx(BETA, abs=0.15)
    assert m.alpha_ == pytest.approx(1.0, abs=0.4)
    assert (m.se_ > 0).all() and m.se_.max() < 0.1
    assert m.fit_info_["converged"]
    assert m.fit_info_["groups_without_positive"] == int((np.add.reduceat(y, GroupIndex.from_groups(g).starts) == 0)
                                                         .sum())


def test_clogit_probabilities_sum_to_one_and_intervals(sim_fit):
    m, X, y, g = sim_fit
    p, po = m.predict_proba(X, g)
    gi = GroupIndex.from_groups(g)
    assert len(po) == gi.n_groups
    assert np.add.reduceat(p, gi.starts) + po == pytest.approx(np.ones(gi.n_groups))
    lo, hi = m.posterior_interval(X.iloc[:300], g[:300], n_samples=100, level=0.8)
    assert (lo <= hi).all() and (lo >= 0).all() and (hi <= 1).all()
    inside = ((p[:300] >= lo - 1e-9) & (p[:300] <= hi + 1e-9)).mean()
    assert inside > 0.9
    draws = m.posterior_samples(2000, random_state=1)
    assert draws.shape == (2000, 4)
    assert draws[:, :3].std(axis=0) == pytest.approx(m.se_.to_numpy(), rel=0.1)
    # contributions add up to the score
    C = m.contributions(X.iloc[:50])
    assert list(C.columns) == list(X.columns)
    assert C.sum(axis=1).to_numpy() == pytest.approx(m.score(X.iloc[:50]))
    fi = m.feature_importance()
    assert list(fi.columns) == ["feature", "importance", "method"] and fi.iloc[0]["feature"] == "f0"
    assert fi["importance"].sum() == pytest.approx(1.0)
    coefs = m.coefficients()
    assert coefs["feature"].iloc[-1] == "__alpha__" and np.isfinite(coefs["z"]).all()


def test_clogit_offset_corrects_negative_sampling():
    """McFadden sampling of alternatives: subsample negatives, add ln(1/q) offsets -> same estimates."""
    rng = np.random.default_rng(5)
    G, J, k = 500, 120, 20
    X, y, g = simulate_choice(G=G, J=J, beta=BETA, alpha=2.5, seed=5)
    keep, off = [], []
    for grp in range(G):
        rows = np.arange(grp * J, (grp + 1) * J)
        pos = rows[y[rows] == 1]
        rest = np.setdiff1d(rows, pos)
        samp = np.sort(rng.choice(rest, size=k, replace=False))
        keep.extend(pos.tolist() + samp.tolist())
        off.extend([0.0] * len(pos) + [np.log(len(rest) / k)] * k)
    keep = np.array(keep)
    Xs, ys, gs, off = X.iloc[keep].reset_index(drop=True), y[keep], g[keep], np.array(off)
    full = ConditionalLogit(l2=1e-3).fit(X, y, g)
    with_off = ConditionalLogit(l2=1e-3).fit(Xs, ys, gs, offset=off)
    no_off = ConditionalLogit(l2=1e-3).fit(Xs, ys, gs)
    assert raw_beta(with_off, Xs) == pytest.approx(BETA, abs=0.2)
    # the outside-option utility is only right with the offset (without it 'other' looks too likely)
    assert with_off.alpha_ == pytest.approx(full.alpha_, abs=0.35)
    assert no_off.alpha_ < full.alpha_ - 1.0


def test_clogit_group_weights_equal_duplication():
    X, y, g = simulate_choice(G=60, J=8, seed=9)
    w_grp = np.where(np.arange(60) % 3 == 0, 2.0, 1.0)
    w = w_grp[g]
    dup = np.flatnonzero(w_grp == 2.0)
    rows_dup = np.concatenate([np.arange(d * 8, (d + 1) * 8) for d in dup])
    X2 = pd.concat([X, X.iloc[rows_dup]], ignore_index=True)
    y2 = np.concatenate([y, y[rows_dup]])
    g2 = np.concatenate([g, g[rows_dup] + 1000])
    a = ConditionalLogit(l2=0.5).fit(X, y, g, weight=w)
    b = ConditionalLogit(l2=0.5).fit(X2, y2, g2)
    # the preprocessors see different rows, so compare on the raw scale (same standardisation not guaranteed)
    assert a.alpha_ == pytest.approx(b.alpha_, abs=0.05)
    assert raw_beta(a, X) == pytest.approx(raw_beta(b, X2), abs=0.05)


def test_clogit_without_outside_option_drops_other_groups():
    X, y, g = simulate_choice(G=200, J=10, alpha=0.0, seed=11)
    m = ConditionalLogit(l2=1e-3, outside_option=False).fit(X, y, g)
    p, po = m.predict_proba(X, g)
    assert (po == 0).all()
    gi = GroupIndex.from_groups(g)
    assert np.add.reduceat(p, gi.starts) == pytest.approx(np.ones(gi.n_groups))
    assert raw_beta(m, X) == pytest.approx(BETA, abs=0.3)


def test_clogit_input_validation():
    X, y, g = simulate_choice(G=10, J=5, seed=1)
    with pytest.raises(DataValidationError):
        ConditionalLogit().fit(X, y, np.tile([0, 1], 25))                 # non-contiguous groups
    with pytest.raises(DataValidationError):
        ConditionalLogit().fit(X, np.zeros_like(y), g)                         # no positive at all
    with pytest.raises(DataValidationError):
        ConditionalLogit().fit(X, y, g, offset=np.full(len(y), np.nan))
    with pytest.raises(NotTrainedError):
        ConditionalLogit().score(X)


# --------------------------------------------------------------------------------------------
# calibration + ensemble
# --------------------------------------------------------------------------------------------
def _calibration_data(T=2.5, c=0.5, G=1500, J=20, seed=4):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 3, G * J) + 7.0                     # arbitrary location
    g = np.repeat(np.arange(G), J)
    gi = GroupIndex.from_groups(g)
    p, po, _ = group_softmax(s / T, gi, c)
    y = np.zeros(G * J, dtype=int)
    u = rng.random(G)
    cum = np.cumsum(p)
    for k in range(G):
        st = gi.starts[k]
        base = cum[st - 1] if st else 0.0
        hit = np.flatnonzero(cum[st:st + J] - base > u[k])
        if len(hit):
            y[st + hit[0]] = 1
    return s, y, g


def test_softmax_calibrator_recovers_temperature():
    s, y, g = _calibration_data()
    cal = SoftmaxCalibrator().fit(s, y, g)
    assert cal.T_ == pytest.approx(2.5, rel=0.12)
    assert cal.c_ == pytest.approx(0.5, abs=0.4)
    p, po = cal.transform(s, g)
    gi = GroupIndex.from_groups(g)
    assert np.add.reduceat(p, gi.starts) + po == pytest.approx(np.ones(gi.n_groups))
    assert (po > 0).all()
    # the formula of the contract holds with the fitted (T, c)
    p_ref, po_ref, _ = group_softmax(s / cal.T_, gi, cal.c_)
    assert p == pytest.approx(p_ref) and po == pytest.approx(po_ref)
    with pytest.raises(NotTrainedError):
        SoftmaxCalibrator().transform(s, g)
    with pytest.raises(DataValidationError):
        SoftmaxCalibrator().fit(s, np.zeros_like(y), g)


def test_softmax_calibrator_gradient():
    s, y, g = _calibration_data(G=50, J=6, seed=8)
    gi = GroupIndex.from_groups(g)
    pos = positive_rows(y, gi)
    w = np.linspace(0.5, 1.5, gi.n_groups)
    args = (s - s.mean(), gi, pos, w, float(w.sum()), 1e-3)
    f = lambda t: SoftmaxCalibrator._nll(t, *args)[0]               # noqa: E731
    gr = lambda t: SoftmaxCalibrator._nll(t, *args)[1]              # noqa: E731
    assert check_grad(f, gr, np.array([0.3, -0.4]), epsilon=1e-6) < 1e-5


def test_linear_pool_prefers_better_member():
    s, y, g = _calibration_data(seed=6)
    gi = GroupIndex.from_groups(g)
    good = group_softmax(s / 2.5, gi, 0.5)[:2]
    rng = np.random.default_rng(0)
    bad = group_softmax(rng.standard_normal(len(s)), gi, 0.0)[:2]
    pool = LinearPool().fit([bad, good], y, g)
    assert pool.weights_.sum() == pytest.approx(1.0) and (pool.weights_ >= 0).all()
    assert pool.weights_[1] > 0.85
    p, po = pool.combine([bad, good])
    assert np.add.reduceat(p, gi.starts) + po == pytest.approx(np.ones(gi.n_groups))
    assert pool.fit_info_["log_loss"] <= min(pool.fit_info_["member_log_loss"]) + 1e-9
    lo, hi = pool.spread([bad, good])
    assert (lo <= hi).all()
    with pytest.raises(DataValidationError):
        pool.combine([good])


# --------------------------------------------------------------------------------------------
# every model on messy data
# --------------------------------------------------------------------------------------------
FAST = {
    "conditional_logit": {},
    "binary_logistic": {},
    "random_forest": {"n_estimators": 40, "n_jobs": 1},
    "lgbm_ranker": {"n_estimators": 60, "min_child_samples": 10},
    "lgbm_binary": {"n_estimators": 60, "min_child_samples": 10},
    "xgb_ranker": {"n_estimators": 60},
    "rank_heuristic": {},
    "elo_baseline": {},
}


@pytest.mark.parametrize("name", sorted(MODEL_CLASSES))
def test_every_model_fits_and_scores(mixed, name):
    (X, y, g), (Xv, yv, gv) = mixed
    offset = np.where(y == 1, 0.0, 0.4)
    weight = np.ones(len(y))
    m = make_model(name, **FAST[name])
    assert m.fit(X, y, g, offset=offset, weight=weight, X_val=Xv, y_val=yv, groups_val=gv) is m
    s = m.score(Xv)
    assert s.shape == (len(Xv),) and np.isfinite(s).all()
    # scoring works on rows with NaN everywhere and with columns in another order
    Xn = Xv.iloc[:5][list(reversed(Xv.columns))].copy()
    Xn.loc[:, :] = np.nan
    assert np.isfinite(m.score(Xn)).all()
    fi = m.feature_importance()
    assert list(fi.columns) == ["feature", "importance", "method"]
    assert (fi["importance"] >= 0).all() and fi["importance"].sum() == pytest.approx(1.0)
    if name not in ("rank_heuristic", "elo_baseline"):
        assert set(fi["feature"]) == set(X.columns)
    C = m.contributions(Xv.iloc[:20])
    if C is not None:
        assert len(C) == 20 and np.isfinite(C.to_numpy()).all()
        assert set(C.columns) <= set(X.columns)
    p, po = m.predict_proba(Xv, gv)
    gi = GroupIndex.from_groups(gv)
    assert np.add.reduceat(p, gi.starts) + po == pytest.approx(np.ones(gi.n_groups))
    cal = SoftmaxCalibrator().fit(s, yv, gv)
    pc, poc = cal.transform(s, gv)
    res = evaluate_choice(pc, poc, yv, gv)
    assert 0 <= res["top1"] <= res["top3"] <= res["top5"] <= 1 and np.isfinite(res["log_loss"])


def test_tree_contributions_are_additive(mixed):
    (X, y, g), (Xv, yv, gv) = mixed
    for m in (LGBMRanker(n_estimators=40, min_child_samples=10), LGBMBinary(n_estimators=40, min_child_samples=10),
              XGBRanker(n_estimators=40)):
        m.fit(X, y, g)
        C = m.contributions(Xv.iloc[:30], include_bias=True)
        assert C.sum(axis=1).to_numpy() == pytest.approx(m.score(Xv.iloc[:30]), abs=1e-4)
    lin = BinaryLogistic().fit(X, y, g)
    C = lin.contributions(Xv.iloc[:30])
    assert C.sum(axis=1).to_numpy() + lin.fit_info_["intercept"] == pytest.approx(lin.score(Xv.iloc[:30]))
    assert RandomForestChoice(n_estimators=10, n_jobs=1).fit(X, y, g).contributions(Xv) is None


def test_rankers_ignore_groups_without_positive(mixed):
    (X, y, g), _ = mixed
    m = LGBMRanker(n_estimators=20, min_child_samples=10).fit(X, y, g)
    assert m.fit_info_["dropped_groups_without_positive"] >= 1
    x = XGBRanker(n_estimators=20).fit(X, y, g)
    assert x.fit_info_["dropped_groups_without_positive"] >= 1
    # unsorted (but contiguous) group ids are fine for XGBoost's qid
    order = np.argsort(-g, kind="stable")
    x2 = XGBRanker(n_estimators=20).fit(X.iloc[order], y[order], g[order])
    assert np.isfinite(x2.score(X)).all()


def test_lgbm_early_stopping_uses_validation(mixed):
    (X, y, g), (Xv, yv, gv) = mixed
    m = LGBMRanker(n_estimators=400, min_child_samples=10, early_stopping_rounds=10).fit(
        X, y, g, X_val=Xv, y_val=yv, groups_val=gv)
    assert m.fit_info_["early_stopping"] and m.best_iteration_ < 400
    with pytest.raises(DataValidationError):
        LGBMRanker().fit(X, y, g, X_val=Xv)


def test_baselines_formulas():
    X = pd.DataFrame({"is_title_fight": [1.0, 0.0, np.nan], "rank_eff_best": [0.0, 2.0, np.nan],
                      "rank_eff_worst": [3.0, 4.0, 5.0], "elo_sum": [3200.0, np.nan, 2900.0]})
    assert RankHeuristic().score(X) == pytest.approx([3 - 0.75, -1.5, -0.25 * 25])
    assert EloBaseline().score(X) == pytest.approx([32.0, 30.0, 29.0])
    with pytest.raises(DataValidationError):
        RankHeuristic().score(X.drop(columns="rank_eff_worst"))


def test_make_model_unknown():
    with pytest.raises(ModelError):
        make_model("nope")


# --------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------
def test_registry_round_trip(tmp_path, mixed):
    (X, y, g), (Xv, yv, gv) = mixed
    m = ConditionalLogit().fit(X, y, g)
    cal = SoftmaxCalibrator().fit(m.score(Xv), yv, gv)
    lg = LGBMRanker(n_estimators=20, min_child_samples=10).fit(X, y, g)
    bundle = {"clogit": m, "calibrator": cal, "lgbm": lg}
    path = tmp_path / "models" / "bundle.joblib"
    save_model(bundle, path, {"model_name": "clogit", "trained_at": pd.Timestamp("2026-11-09"),
                              "top1": np.float64(0.42), "features": list(X.columns)})
    assert path.exists() and sidecar_path(path).exists()
    with open(sidecar_path(path), encoding="utf-8") as f:
        side = json.load(f)
    assert side["_registry"]["format_version"] == FORMAT_VERSION and side["top1"] == 0.42
    obj, meta = load_model(path)
    assert meta["model_name"] == "clogit" and meta["features"] == list(X.columns)
    assert obj["clogit"].score(Xv) == pytest.approx(m.score(Xv))
    assert obj["lgbm"].score(Xv) == pytest.approx(lg.score(Xv))
    assert obj["calibrator"].T_ == cal.T_
    # tampering is detected, missing files raise NotTrainedError
    with open(path, "ab") as f:
        f.write(b"garbage")
    with pytest.raises(ModelError, match="checksum"):
        load_model(path)
    with pytest.raises(NotTrainedError):
        load_model(tmp_path / "missing.joblib")


# --------------------------------------------------------------------------------------------
# reviewer regression tests
# --------------------------------------------------------------------------------------------
def test_integer_column_labels_score_after_fit():
    X, y, g = simulate_choice(G=60, J=10, seed=11)
    Xi = X.set_axis(range(X.shape[1]), axis=1)          # bare integer labels (e.g. from a numpy matrix)
    m = ConditionalLogit().fit(Xi, y, g)
    assert m.feature_names_ == ["0", "1", "2"]
    s = m.score(Xi)
    assert np.isfinite(s).all() and s == pytest.approx(m.score(Xi.set_axis(["0", "1", "2"], axis=1)))


def test_object_dtype_numeric_columns_are_accepted_but_text_is_not():
    X, y, g = simulate_choice(G=60, J=10, seed=12)
    Xo = X.astype({"f1": object})
    Xo.loc[3, "f1"] = None
    m = ConditionalLogit().fit(Xo, y, g)
    assert "f1__missing" in m.coef_.index and np.isfinite(m.score(Xo)).all()
    with pytest.raises(DataValidationError, match="non-numeric"):
        ConditionalLogit().fit(X.assign(f1=["x"] * len(X)), y, g)


def test_zero_variance_column_stays_zero_at_scoring_time():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "k": [5.0, 5.0, 5.0, 5.0]})
    pre = LinearPreprocessor()
    pre.fit(X)
    Zt = pre.transform(pd.DataFrame({"a": [2.0], "k": [1e9]}))     # unseen value of a constant column
    assert Zt[0, 1] == 0.0


def test_softmax_calibrator_is_scale_free():
    s, y, g = _calibration_data()
    big = SoftmaxCalibrator().fit(s * 1e5, y, g)                    # same information, huge score scale
    assert big.T_ == pytest.approx(2.5e5, rel=0.12)
    p_big, po_big = big.transform(s * 1e5, g)
    p, po = SoftmaxCalibrator().fit(s, y, g).transform(s, g)
    assert p_big == pytest.approx(p, abs=1e-6) and po_big == pytest.approx(po, abs=1e-6)
    with pytest.raises(DataValidationError, match="weights are zero"):
        SoftmaxCalibrator().fit(s, y, g, weight=np.zeros(len(np.unique(g))))


def test_registry_error_paths(tmp_path):
    with pytest.raises(NotTrainedError):
        load_model(tmp_path)                                         # a directory is not a model
    path = tmp_path / "m.joblib"
    with pytest.raises(ModelError, match="serialise"):
        save_model(lambda x: x, path, {})                           # lambdas cannot be pickled
    assert not path.exists() and not sidecar_path(path).exists()
    assert not list(tmp_path.glob("*.tmp"))
    save_model({"a": 1}, path, {})
    side = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    side["_registry"]["format_version"] = "v-one"
    sidecar_path(path).write_text(json.dumps(side), encoding="utf-8")
    with pytest.raises(ModelError, match="format version"):
        load_model(path)


def test_posterior_samples_survive_indefinite_covariance(sim_fit):
    import copy
    m2 = copy.deepcopy(sim_fit[0])
    k = len(m2.cov_)
    m2.cov_ = m2.cov_.copy()
    m2.cov_[0, 0] = -1e-9                                            # rounding-level indefiniteness
    draws = m2.posterior_samples(50)
    assert draws.shape == (50, k) and np.isfinite(draws).all()


def test_datetime_and_string_dtype_columns():
    X, y, g = simulate_choice(G=30, J=8, seed=13)
    with pytest.raises(DataValidationError, match="non-numeric"):
        ConditionalLogit().fit(X.assign(when=pd.Timestamp("2026-01-01")), y, g)
    Xs = X.assign(f2=X["f2"].astype(str).astype("string"))          # numeric text in a string dtype
    assert np.isfinite(ConditionalLogit().fit(Xs, y, g).score(Xs)).all()


def test_clogit_without_the_posterior_gives_the_same_scores():
    """MatchCast only needs the scores: skipping the covariance must not change them."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc"))
    g = np.repeat(np.arange(60), 10)
    y = np.zeros(600, int)
    y[np.arange(0, 600, 10) + rng.integers(0, 10, 60)] = 1
    full, fast = ConditionalLogit(l2=1.0).fit(X, y, g), ConditionalLogit(l2=1.0, posterior=False).fit(X, y, g)
    np.testing.assert_allclose(full.score(X), fast.score(X))
    assert full.cov_ is not None and fast.cov_ is None and fast.se_ is None
