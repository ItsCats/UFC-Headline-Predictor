"""Linear opinion pool of calibrated choice models.

Each member is ``(p_rows, p_other)`` (calibrated probabilities on the same rows / groups).  The pool
is ``p = sum_m w_m p_m`` with weights on the simplex, parameterised as ``w = softmax(z)`` and fitted
by L-BFGS on the validation log loss of the realised outcome (the positive row, or "other" for
groups without one).  Since every member sums to one per group, so does the pool.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.optimize
from scipy.special import softmax

from ..errors import DataValidationError, NotTrainedError
from ..logging_setup import get_logger
from .base import COMPONENT, GroupIndex, positive_rows

log = get_logger(__name__)

_EPS = 1e-15

Member = tuple[np.ndarray, np.ndarray]


def _check_members(members: Sequence[Member]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not members:
        raise DataValidationError("ensemble: no members given", component=COMPONENT,
                                  hint="Pass a list of (p_rows, p_other) tuples.")
    P = [np.asarray(m[0], dtype=float).reshape(-1) for m in members]
    O = [np.asarray(m[1], dtype=float).reshape(-1) for m in members]
    n, g = len(P[0]), len(O[0])
    for i, (p, o) in enumerate(zip(P, O)):
        if len(p) != n or len(o) != g:
            raise DataValidationError(
                f"ensemble: member {i} has {len(p)} rows / {len(o)} groups, expected {n} / {g}",
                component=COMPONENT, hint="All members must be predictions for the same rows and groups.")
        if not (np.isfinite(p).all() and np.isfinite(o).all()):
            raise DataValidationError(f"ensemble: member {i} has non-finite probabilities", component=COMPONENT,
                                      hint="Calibrate every member before pooling.")
    return P, O


def outcome_probabilities(p_rows: np.ndarray, p_other: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Probability each group assigned to its realised outcome (positive row or 'other')."""
    has = pos >= 0
    return np.where(has, p_rows[np.maximum(pos, 0)], p_other)


class LinearPool:
    """Simplex-weighted linear pool minimising validation log loss (incl. the 'other' outcome).

    ``z_l2`` is a tiny ridge on the softmax logits that only pins down the parameterisation.
    """

    def __init__(self, z_l2: float = 1e-6, max_iter: int = 500) -> None:
        self.z_l2 = float(z_l2)
        self.max_iter = int(max_iter)
        self.weights_: np.ndarray | None = None
        self.fit_info_: dict = {}

    def fit(self, members: Sequence[Member], y, groups) -> "LinearPool":
        P, O = _check_members(members)
        gi = GroupIndex.from_groups(groups, n_rows=len(P[0]))
        if len(O[0]) != gi.n_groups:
            raise DataValidationError(f"ensemble: p_other has {len(O[0])} entries for {gi.n_groups} groups",
                                      component=COMPONENT, hint="p_other must have one value per group.")
        pos = positive_rows(np.asarray(y).astype(np.int64), gi)
        Q = np.column_stack([outcome_probabilities(p, o, pos) for p, o in zip(P, O)])   # (G, M)
        Q = np.clip(Q, _EPS, None)
        M = Q.shape[1]
        if M == 1:
            self.weights_ = np.ones(1)
            self.fit_info_ = {"log_loss": float(-np.log(Q[:, 0]).mean()), "member_log_loss": [
                float(-np.log(Q[:, 0]).mean())]}
            return self
        z_l2 = self.z_l2

        def obj(z: np.ndarray) -> tuple[float, np.ndarray]:
            w = softmax(z)
            mix = Q @ w
            f = -np.log(mix).mean() + 0.5 * z_l2 * (z @ z)
            g_w = -(Q / mix[:, None]).mean(axis=0)
            g_z = w * (g_w - w @ g_w) + z_l2 * z
            return float(f), g_z

        res = scipy.optimize.minimize(obj, np.zeros(M), jac=True, method="L-BFGS-B",
                                      options={"maxiter": self.max_iter, "gtol": 1e-10, "ftol": 1e-15})
        if not res.success:
            log.warning("ensemble: optimiser did not converge (%s)", res.message)
        self.weights_ = softmax(res.x)
        member_ll = (-np.log(Q)).mean(axis=0)
        self.fit_info_ = {"log_loss": float(-np.log(Q @ self.weights_).mean()),
                          "member_log_loss": [float(v) for v in member_ll], "n_groups": gi.n_groups}
        log.info("ensemble: weights %s (val log loss %.4f; members %s)",
                 np.round(self.weights_, 3).tolist(), self.fit_info_["log_loss"], np.round(member_ll, 4).tolist())
        return self

    def combine(self, members: Sequence[Member]) -> tuple[np.ndarray, np.ndarray]:
        """Pooled ``(p_rows, p_other)``."""
        if self.weights_ is None:
            raise NotTrainedError("ensemble is not fitted", component=COMPONENT)
        P, O = _check_members(members)
        if len(P) != len(self.weights_):
            raise DataValidationError(f"ensemble: fitted with {len(self.weights_)} members, got {len(P)}",
                                      component=COMPONENT, hint="Pass the members in the same order as in fit().")
        p = np.zeros_like(P[0])
        o = np.zeros_like(O[0])
        for w, pm, om in zip(self.weights_, P, O):
            p += w * pm
            o += w * om
        return p, o

    def spread(self, members: Sequence[Member]) -> tuple[np.ndarray, np.ndarray]:
        """Per-row (min, max) across members with non-negligible weight - a simple uncertainty band."""
        P, _ = _check_members(members)
        use = [pm for pm, w in zip(P, self.weights_ if self.weights_ is not None else np.ones(len(P)))
               if w > 1e-3] or P
        S = np.column_stack(use)
        return S.min(axis=1), S.max(axis=1)
