"""Evaluation metrics for choice-set predictions.

Pair level (:func:`evaluate_choice`): each group is one prediction problem whose outcome is either
its positive row or "other" (main event outside the candidate set).

Fighter level (:func:`fighter_marginals`, :func:`evaluate_fighters`): pair probabilities summed per
fighter give P(fighter is one of the two headliners); since exactly one pairing headlines, these
marginals are exact and sum to 2 * (1 - p_other) per group.

Ties: pair ranks use the expected rank under uniformly random tie-breaking, i.e.
``rank = 1 + #(p > p_true) + #(p == p_true, other rows)/2``, and a top-k hit counts the probability
that random tie-breaking puts the true row within the top k.  Fighter rankings sort by
probability (descending) then fighter id, so they are deterministic.

Reliability bins use fixed edges suited to small probabilities (:data:`RELIABILITY_EDGES`); each
non-empty bin reports ``p_mean`` (mean predicted probability), ``freq`` (observed frequency) and
``count``.  ECE is the count-weighted mean of ``|p_mean - freq|``.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from ..errors import DataValidationError
from .base import COMPONENT, GroupIndex, positive_rows

RELIABILITY_EDGES: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
_EPS = 1e-15


# --------------------------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------------------------
def reliability_bins(p: Any, y: Any, edges: Iterable[float] = RELIABILITY_EDGES) -> list[dict[str, float]]:
    """Reliability diagram data: ``[{lo, hi, p_mean, freq, count}]`` for each non-empty bin.

    Bin ``i`` covers ``edges[i] <= p < edges[i+1]``; the last bin also includes its upper edge.
    Rows whose probability or label is not finite are left out (they belong to no bin).
    """
    p = np.asarray(p, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    e = np.asarray(list(edges), dtype=float)
    if len(p) != len(y):
        raise DataValidationError(f"reliability: {len(p)} probabilities vs {len(y)} labels", component=COMPONENT,
                                  hint="Probabilities and labels must be row-aligned.")
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    nb = len(e) - 1
    idx = np.clip(np.searchsorted(e, p, side="right") - 1, 0, nb - 1)
    counts = np.bincount(idx, minlength=nb)
    psum = np.bincount(idx, weights=p, minlength=nb)
    ysum = np.bincount(idx, weights=y, minlength=nb)
    out = []
    for i in range(nb):
        if counts[i]:
            out.append({"lo": float(e[i]), "hi": float(e[i + 1]), "p_mean": float(psum[i] / counts[i]),
                        "freq": float(ysum[i] / counts[i]), "count": int(counts[i])})
    return out


def expected_calibration_error(bins: list[dict[str, float]]) -> float:
    """Count-weighted mean ``|p_mean - freq|`` over bins (NaN if there are no rows)."""
    n = sum(b["count"] for b in bins)
    if n == 0:
        return float("nan")
    return float(sum(b["count"] * abs(b["p_mean"] - b["freq"]) for b in bins) / n)


# --------------------------------------------------------------------------------------------
# pair level
# --------------------------------------------------------------------------------------------
def true_ranks(p_rows: np.ndarray, gi: GroupIndex, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(greater, ties)`` per group with a positive: rows strictly above / tied with the true row."""
    has = pos >= 0
    p_true = np.full(gi.n_groups, np.nan)
    p_true[has] = p_rows[pos[has]]
    pt_row = p_true[gi.row_group]
    greater = np.add.reduceat((p_rows > pt_row).astype(np.int64), gi.starts)
    ties = np.add.reduceat((p_rows == pt_row).astype(np.int64), gi.starts) - 1  # minus the true row itself
    return greater[has], np.maximum(ties[has], 0)


def evaluate_choice(p_rows, p_other, y, groups, ks: Iterable[int] = (1, 3, 5)) -> dict[str, Any]:
    """Pair-level metrics.

    Returns a dict with ``n_groups, n_rows, top{k}`` for each k (share of groups whose true pair is
    ranked within the top k; groups without a positive count as misses), ``log_loss`` (mean
    ``-log P(actual outcome)``, outcome = positive row or 'other'), ``brier`` (multi-class over rows +
    'other', summed per group, averaged over groups), ``mean_rank_true`` (groups with a positive),
    ``p_other_mean``, ``coverage`` (share of groups with a positive), ``calibration`` (reliability
    bins over all rows) and ``ece``.
    """
    p = np.asarray(p_rows, dtype=float).reshape(-1)
    po = np.asarray(p_other, dtype=float).reshape(-1)
    yv = np.asarray(y).reshape(-1).astype(np.int64)
    if len(p) != len(yv):
        raise DataValidationError(f"evaluate_choice: {len(p)} probabilities vs {len(yv)} labels",
                                  component=COMPONENT, hint="p_rows, y and groups must be row-aligned.")
    gi = GroupIndex.from_groups(groups, n_rows=len(p))
    if len(po) != gi.n_groups:
        raise DataValidationError(f"evaluate_choice: p_other has {len(po)} entries for {gi.n_groups} groups",
                                  component=COMPONENT, hint="p_other must have one value per group.")
    if not (np.isfinite(p).all() and np.isfinite(po).all()):
        raise DataValidationError(
            f"evaluate_choice: {int((~np.isfinite(p)).sum())} row and {int((~np.isfinite(po)).sum())} group "
            "probabilities are NaN/inf", component=COMPONENT,
            hint="The model or calibrator produced invalid probabilities; check its inputs.")
    pos = positive_rows(yv, gi)
    has = pos >= 0
    G = gi.n_groups
    out: dict[str, Any] = {"n_groups": int(G), "n_rows": int(len(p))}
    greater, ties = true_ranks(p, gi, pos)
    for k in ks:
        hit = np.clip((k - greater) / (ties + 1.0), 0.0, 1.0)
        out[f"top{k}"] = float(hit.sum() / G)
    q = np.where(has, p[np.maximum(pos, 0)], po)
    out["log_loss"] = float(-np.log(np.clip(q, _EPS, None)).mean())
    sq = np.add.reduceat((p - yv) ** 2, gi.starts) + (po - (~has).astype(float)) ** 2
    out["brier"] = float(sq.mean())
    out["mean_rank_true"] = float((1 + greater + ties / 2.0).mean()) if has.any() else float("nan")
    out["p_other_mean"] = float(po.mean())
    out["coverage"] = float(has.mean())
    bins = reliability_bins(p, yv)
    out["calibration"] = bins
    out["ece"] = expected_calibration_error(bins)
    return out


# --------------------------------------------------------------------------------------------
# fighter level
# --------------------------------------------------------------------------------------------
def fighter_marginals(p_rows, fighter1, fighter2, groups) -> pd.DataFrame:
    """P(fighter headlines) per group = sum of the probabilities of the pairs containing the fighter.

    Columns ``group, fighter, p``; sorted by group (order of first appearance) then p descending.
    """
    p = np.asarray(p_rows, dtype=float).reshape(-1)
    f1 = np.asarray(fighter1).reshape(-1)
    f2 = np.asarray(fighter2).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    if not (len(p) == len(f1) == len(f2) == len(g)):
        raise DataValidationError("fighter_marginals: inputs must have equal length", component=COMPONENT,
                                  hint="p_rows, fighter1, fighter2 and groups must be row-aligned.")
    gi = GroupIndex.from_groups(g, n_rows=len(p))
    order = np.concatenate([gi.row_group, gi.row_group])
    long = pd.DataFrame({"_g": order, "fighter": np.concatenate([f1, f2]), "p": np.concatenate([p, p])})
    same = np.concatenate([np.zeros(len(p), bool), f1 == f2])   # a degenerate self-pair counts once
    long = long.loc[~same]
    # dropna=False: a pair with an unknown (None/NaN) fighter id must not silently lose probability mass
    m = long.groupby(["_g", "fighter"], sort=False, as_index=False, dropna=False)["p"].sum()
    m = m.sort_values(["_g", "p", "fighter"], ascending=[True, False, True], kind="mergesort")
    m.insert(0, "group", gi.ids[m["_g"].to_numpy()])
    return m.drop(columns="_g").reset_index(drop=True)


def evaluate_fighters(marg: pd.DataFrame, truth: Mapping[Any, set], ks: Iterable[int] = (1, 3, 5, 10)
                      ) -> dict[str, Any]:
    """Fighter-level metrics on :func:`fighter_marginals` output.

    ``truth`` maps group id -> set of the actual headliners' fighter ids (headliners missing from the
    candidate list count as not found).  Groups of ``marg`` absent from ``truth`` are skipped.

    Returns ``n_groups, n_rows, top{k}_hit`` (>= 1 actual headliner within the top k), ``both_top{k}``
    (all actual headliners within the top k), ``precision_at_2``, ``recall_at_{k}``, ``brier`` and
    ``log_loss`` (binary, per fighter row), ``calibration`` bins and ``ece``.
    """
    need = {"group", "fighter", "p"}
    if not need.issubset(marg.columns):
        raise DataValidationError(f"evaluate_fighters: marg needs columns {sorted(need)}", component=COMPONENT,
                                  hint="Pass the output of fighter_marginals().")
    ks = list(ks)
    df = marg.loc[marg["group"].isin(list(truth.keys()))]
    df = df.sort_values(["group", "p", "fighter"], ascending=[True, False, True], kind="mergesort")
    groups = pd.unique(df["group"])
    out: dict[str, Any] = {"n_groups": int(len(groups)), "n_rows": int(len(df))}
    if len(groups) == 0:
        for k in ks:
            out[f"top{k}_hit"] = out[f"both_top{k}"] = out[f"recall_at_{k}"] = float("nan")
        out.update(precision_at_2=float("nan"), brier=float("nan"), log_loss=float("nan"), calibration=[],
                   ece=float("nan"))
        return out
    yv = np.array([f in truth[g] for g, f in zip(df["group"], df["fighter"])], dtype=float)
    pv = df["p"].to_numpy(dtype=float)
    if not np.isfinite(pv).all():
        raise DataValidationError(f"evaluate_fighters: {int((~np.isfinite(pv)).sum())} NaN/inf probabilities",
                                  component=COMPONENT, hint="Pass the output of fighter_marginals() on valid p_rows.")
    pv = np.clip(pv, 0.0, 1.0)
    rank = df.groupby("group", sort=False).cumcount().to_numpy() + 1
    hits = {k: [] for k in ks}
    both = {k: [] for k in ks}
    rec = {k: [] for k in ks}
    prec2 = []
    gcol = df["group"].to_numpy()
    starts = np.flatnonzero(np.r_[True, gcol[1:] != gcol[:-1]])
    ends = np.r_[starts[1:], len(gcol)]
    for s, e in zip(starts, ends):
        T = truth[gcol[s]]
        n_true = max(len(T), 1)
        r_true = rank[s:e][yv[s:e] == 1]
        for k in ks:
            found = int((r_true <= k).sum())
            hits[k].append(found >= 1)
            both[k].append(found >= len(T) and len(T) > 0)
            rec[k].append(found / n_true)
        prec2.append(int((r_true <= 2).sum()) / 2.0)
    for k in ks:
        out[f"top{k}_hit"] = float(np.mean(hits[k]))
        out[f"both_top{k}"] = float(np.mean(both[k]))
        out[f"recall_at_{k}"] = float(np.mean(rec[k]))
    out["precision_at_2"] = float(np.mean(prec2))
    out["brier"] = float(np.mean((pv - yv) ** 2))
    pc = np.clip(pv, _EPS, 1 - _EPS)
    out["log_loss"] = float(-np.mean(yv * np.log(pc) + (1 - yv) * np.log1p(-pc)))
    bins = reliability_bins(pv, yv)
    out["calibration"] = bins
    out["ece"] = expected_calibration_error(bins)
    return out
