"""Hand-computed checks for ufcpredictor.models.metrics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ufcpredictor.errors import DataValidationError
from ufcpredictor.models.metrics import (RELIABILITY_EDGES, evaluate_choice, evaluate_fighters,
                                         expected_calibration_error, fighter_marginals, reliability_bins)

# three groups: g1 positive ranked 2nd, g2 positive ranked 1st, g3 has no positive ("other")
P = np.array([0.5, 0.3, 0.1, 0.6, 0.2, 0.4, 0.4])
PO = np.array([0.1, 0.2, 0.2])
Y = np.array([0, 1, 0, 1, 0, 0, 0])
G = np.array([1, 1, 1, 2, 2, 3, 3])


def test_evaluate_choice_hand_computed():
    m = evaluate_choice(P, PO, Y, G)
    assert m["n_groups"] == 3 and m["n_rows"] == 7
    assert m["top1"] == pytest.approx(1 / 3)
    assert m["top3"] == pytest.approx(2 / 3)
    assert m["top5"] == pytest.approx(2 / 3)
    assert m["log_loss"] == pytest.approx(-(math.log(0.3) + math.log(0.6) + math.log(0.2)) / 3)
    # g1: .25+.49+.01+.01 ; g2: .16+.04+.04 ; g3: .16+.16+.64
    assert m["brier"] == pytest.approx((0.76 + 0.24 + 0.96) / 3)
    assert m["mean_rank_true"] == pytest.approx(1.5)
    assert m["p_other_mean"] == pytest.approx(0.5 / 3)
    assert m["coverage"] == pytest.approx(2 / 3)
    bins = m["calibration"]
    assert [(b["count"]) for b in bins] == [1, 2, 2, 2]
    assert [b["p_mean"] for b in bins] == pytest.approx([0.1, 0.25, 0.4, 0.55])
    assert [b["freq"] for b in bins] == pytest.approx([0.0, 0.5, 0.0, 0.5])
    assert m["ece"] == pytest.approx((0.1 + 2 * 0.25 + 2 * 0.4 + 2 * 0.05) / 7)


def test_evaluate_choice_custom_ks_and_ties():
    # tie between the true row and another row: expected top-1 hit = 1/2, expected rank = 1.5
    m = evaluate_choice([0.4, 0.4, 0.2], [0.0], [1, 0, 0], [5, 5, 5], ks=(1, 2))
    assert m["top1"] == pytest.approx(0.5)
    assert m["top2"] == pytest.approx(1.0)
    assert m["mean_rank_true"] == pytest.approx(1.5)


def test_evaluate_choice_all_other():
    m = evaluate_choice([0.2, 0.3], [0.5], [0, 0], [1, 1])
    assert m["top1"] == 0.0 and m["coverage"] == 0.0
    assert math.isnan(m["mean_rank_true"])
    assert m["log_loss"] == pytest.approx(-math.log(0.5))


def test_evaluate_choice_validates_inputs():
    with pytest.raises(DataValidationError):
        evaluate_choice(P, PO[:2], Y, G)           # wrong p_other length
    with pytest.raises(DataValidationError):
        evaluate_choice(P, PO, Y, [1, 1, 2, 2, 1, 3, 3])   # non-contiguous groups
    with pytest.raises(DataValidationError):
        evaluate_choice([0.5, 0.5], [0.0], [1, 1], [1, 1])  # two positives


def test_reliability_bins_edges_and_ece():
    p = np.array([0.0, 0.004, 0.005, 0.99, 1.0])
    y = np.array([0, 0, 1, 1, 1])
    bins = reliability_bins(p, y)
    assert len(RELIABILITY_EDGES) == 11
    assert [(b["lo"], b["count"]) for b in bins] == [(0.0, 2), (0.005, 1), (0.75, 2)]
    assert bins[0]["p_mean"] == pytest.approx(0.002) and bins[0]["freq"] == 0.0
    assert bins[2]["p_mean"] == pytest.approx(0.995) and bins[2]["freq"] == 1.0
    ece = expected_calibration_error(bins)
    assert ece == pytest.approx((2 * 0.002 + 1 * 0.995 + 2 * 0.005) / 5)
    assert math.isnan(expected_calibration_error([]))


def _pairs():
    p = np.array([0.5, 0.3, 0.1, 0.6, 0.2])
    f1 = np.array(["A", "A", "B", "D", "D"])
    f2 = np.array(["B", "C", "C", "E", "F"])
    g = np.array([1, 1, 1, 2, 2])
    return p, f1, f2, g


def test_fighter_marginals():
    marg = fighter_marginals(*_pairs())
    assert list(marg.columns) == ["group", "fighter", "p"]
    got = {(int(r.group), r.fighter): r.p for r in marg.itertuples()}
    assert got == pytest.approx({(1, "A"): 0.8, (1, "B"): 0.6, (1, "C"): 0.4,
                                 (2, "D"): 0.8, (2, "E"): 0.6, (2, "F"): 0.2})
    # sorted by group then descending probability
    assert marg["fighter"].tolist() == ["A", "B", "C", "D", "E", "F"]


def test_evaluate_fighters_hand_computed():
    marg = fighter_marginals(*_pairs())
    truth = {1: {"A", "C"}, 2: {"E", "G"}}       # G was not a candidate
    m = evaluate_fighters(marg, truth, ks=(1, 3))
    assert m["n_groups"] == 2 and m["n_rows"] == 6
    assert m["top1_hit"] == pytest.approx(0.5)
    assert m["top3_hit"] == pytest.approx(1.0)
    assert m["both_top1"] == pytest.approx(0.0)
    assert m["both_top3"] == pytest.approx(0.5)
    assert m["precision_at_2"] == pytest.approx(0.5)
    assert m["recall_at_1"] == pytest.approx(0.25)
    assert m["recall_at_3"] == pytest.approx(0.75)
    assert m["brier"] == pytest.approx((0.04 + 0.36 + 0.36 + 0.64 + 0.16 + 0.04) / 6)
    ll = -(math.log(0.8) + math.log(0.4) + math.log(0.4) + math.log(0.2) + math.log(0.6) + math.log(0.8)) / 6
    assert m["log_loss"] == pytest.approx(ll)
    assert sum(b["count"] for b in m["calibration"]) == 6
    assert 0 <= m["ece"] <= 1


def test_evaluate_fighters_skips_groups_without_truth_and_empty():
    marg = fighter_marginals(*_pairs())
    m = evaluate_fighters(marg, {1: {"A", "B"}}, ks=(1,))
    assert m["n_groups"] == 1 and m["both_top1"] == 0.0 and m["precision_at_2"] == 1.0
    empty = evaluate_fighters(marg, {99: {"X"}}, ks=(1,))
    assert empty["n_groups"] == 0 and math.isnan(empty["top1_hit"])
    with pytest.raises(DataValidationError):
        evaluate_fighters(pd.DataFrame({"group": [1]}), {1: {"A"}})


def test_reliability_bins_ignore_non_finite_and_evaluate_rejects_nan():
    bins = reliability_bins([0.1, np.nan, 0.9], [0, 1, 1])
    assert [b["count"] for b in bins] == [1, 1] and all(np.isfinite(b["p_mean"]) for b in bins)
    with pytest.raises(DataValidationError, match="NaN"):
        evaluate_choice(np.where(np.arange(len(P)) == 0, np.nan, P), PO, Y, G)
    with pytest.raises(DataValidationError, match="NaN"):
        evaluate_choice(P, np.array([0.1, np.nan, 0.2]), Y, G)
    marg = pd.DataFrame({"group": [1, 1], "fighter": ["A", "B"], "p": [np.nan, 0.5]})
    with pytest.raises(DataValidationError, match="NaN"):
        evaluate_fighters(marg, {1: {"A"}})


def test_fighter_marginals_keep_unknown_fighters():
    p, f1, f2, g = _pairs()
    f1 = f1.astype(object)
    f1[0] = None                                                      # unresolved fighter id
    marg = fighter_marginals(p, f1, f2, g)
    # no probability mass may disappear: each pair contributes twice
    assert marg.loc[marg["group"] == 1, "p"].sum() == pytest.approx(2 * p[:3].sum())
    assert marg["fighter"].isna().sum() == 1
    res = evaluate_fighters(marg, {1: {"A", "B"}, 2: {"D", "E"}})
    assert res["n_rows"] == len(marg)
