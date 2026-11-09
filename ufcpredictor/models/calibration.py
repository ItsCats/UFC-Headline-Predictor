"""Softmax calibration of arbitrary choice-model scores, with an outside option.

    P(j|g)     = exp(s_j/T) / (exp(c) + sum_k exp(s_k/T))
    P(other|g) = exp(c)     / (exp(c) + sum_k exp(s_k/T))

Two parameters - the temperature ``T > 0`` (fitted as ``log T``) and the outside-option log-odds
``c`` - are fitted by maximum likelihood (L-BFGS-B with analytic gradient) on validation choice
sets that contain the **full** candidate set.  Groups without a positive contribute
``log P(other|g)``, which is what identifies ``c``.

For conditioning, the optimisation runs on scores centred by their median (``shift_``) and the
fitted outside-option log-odds is then mapped back to the raw-score formula above
(``c = c_centred + shift / T``), so ``T_`` and ``c_`` are exactly the parameters of that formula.
"""
from __future__ import annotations

import numpy as np
import scipy.optimize

from ..errors import DataValidationError, NotTrainedError
from ..logging_setup import get_logger
from .base import COMPONENT, GroupIndex, group_softmax, positive_rows

log = get_logger(__name__)

_LOG_T_RANGE = 9.0   # log T is searched within +-9 of log(sd of the scores), i.e. scale-free
_C_BOUNDS = (-60.0, 60.0)


class SoftmaxCalibrator:
    """Temperature + outside-option calibrator (see module docstring)."""

    def __init__(self, c_l2: float = 1e-4, max_iter: int = 200) -> None:
        self.c_l2 = float(c_l2)
        self.max_iter = int(max_iter)
        self.T_: float | None = None
        self.c_: float | None = None
        self.shift_: float = 0.0
        self.fit_info_: dict = {}

    @staticmethod
    def _nll(theta: np.ndarray, s: np.ndarray, gi: GroupIndex, pos: np.ndarray, w: np.ndarray, W: float,
             c_l2: float) -> tuple[float, np.ndarray]:
        log_t, c = theta
        a = np.exp(-log_t)
        u = a * s
        p, po, lse = group_softmax(u, gi, c)
        has = pos >= 0
        chosen = np.where(has, u[np.maximum(pos, 0)], c)
        f = -(w @ (chosen - lse)) / W + 0.5 * c_l2 * c * c
        # d ll_g / d u_j = y_j - p_j ;  d u_j / d log T = -u_j
        y_minus_p = -p
        y_minus_p[pos[has]] += 1.0
        g_logt = -(w[gi.row_group] * y_minus_p) @ (-u) / W
        g_c = -(w @ ((~has).astype(float) - po)) / W + c_l2 * c
        return float(f), np.array([g_logt, g_c])

    def fit(self, scores, y, groups, weight=None) -> "SoftmaxCalibrator":
        """Maximum-likelihood ``(T, c)`` on validation choice sets."""
        s = np.asarray(scores, dtype=float).reshape(-1)
        if not np.isfinite(s).all():
            raise DataValidationError("calibrator: scores must be finite", component=COMPONENT,
                                      hint="The underlying model produced NaN/inf scores.")
        yv = np.asarray(y).reshape(-1)
        if yv.shape != s.shape:
            raise DataValidationError(f"calibrator: y has {len(yv)} rows, scores {len(s)}", component=COMPONENT,
                                      hint="scores, y and groups must be row-aligned.")
        gi = GroupIndex.from_groups(groups, n_rows=len(s))
        pos = positive_rows(yv.astype(np.int64), gi)
        if not (pos >= 0).any():
            raise DataValidationError("calibrator: no validation group contains a positive", component=COMPONENT,
                                      hint="The temperature cannot be identified; use more validation events.")
        w = np.ones(gi.n_groups) if weight is None else np.asarray(weight, dtype=float).reshape(-1)
        if len(w) == len(s):
            w = w[gi.starts]
        if len(w) != gi.n_groups or (w < 0).any() or not np.isfinite(w).all():
            raise DataValidationError("calibrator: weight must be one non-negative value per row or per group",
                                      component=COMPONENT, hint="Pass group weights or omit them.")
        W = float(w.sum())
        if W <= 0:
            raise DataValidationError("calibrator: all group weights are zero", component=COMPONENT,
                                      hint="At least one validation group needs a positive weight.")
        self.shift_ = float(np.median(s))
        sc = s - self.shift_
        spread = float(np.std(sc)) or 1.0
        frac_other = float(np.clip(w[pos < 0].sum() / W, 1e-3, 1 - 1e-3))
        lse0 = np.log(np.add.reduceat(np.exp(sc / spread - (sc / spread).max()), gi.starts)) + (sc / spread).max()
        c0 = float(np.clip(np.log(frac_other / (1 - frac_other)) + np.median(lse0), *_C_BOUNDS))
        log_t_bounds = (np.log(spread) - _LOG_T_RANGE, np.log(spread) + _LOG_T_RANGE)
        x0 = np.array([np.log(spread), c0])
        res = scipy.optimize.minimize(self._nll, x0, args=(sc, gi, pos, w, W, self.c_l2), jac=True,
                                      method="L-BFGS-B", bounds=[log_t_bounds, _C_BOUNDS],
                                      options={"maxiter": self.max_iter, "gtol": 1e-9, "ftol": 1e-14})
        if not res.success:
            log.warning("calibrator: optimiser did not converge (%s)", res.message)
        log_t, c = res.x
        self.T_ = float(np.exp(log_t))
        self.c_ = float(c + self.shift_ / self.T_)
        for name, val, (lo, hi) in (("log T", log_t, log_t_bounds), ("c (centred)", c, _C_BOUNDS)):
            if val <= lo + 1e-6 or val >= hi - 1e-6:
                log.warning("calibrator: %s hit its bound (%.3f); scores may be degenerate", name, val)
        self.fit_info_ = {"n_groups": gi.n_groups, "groups_without_positive": int((pos < 0).sum()),
                          "nll_per_group": float(res.fun), "converged": bool(res.success),
                          "T": self.T_, "c": self.c_, "shift": self.shift_}
        log.info("calibrator: T=%.4f c=%.3f (shift %.3f) on %d groups, nll/group=%.4f",
                 self.T_, self.c_, self.shift_, gi.n_groups, res.fun)
        return self

    def transform(self, scores, groups) -> tuple[np.ndarray, np.ndarray]:
        """``(p_rows, p_other per group in order of first appearance)``; each group sums to 1 with other."""
        if self.T_ is None:
            raise NotTrainedError("calibrator is not fitted", component=COMPONENT)
        s = np.asarray(scores, dtype=float).reshape(-1)
        if not np.isfinite(s).all():
            raise DataValidationError("calibrator: scores must be finite", component=COMPONENT,
                                      hint="The underlying model produced NaN/inf scores.")
        gi = GroupIndex.from_groups(groups, n_rows=len(s))
        p, po, _ = group_softmax(s / self.T_, gi, self.c_)
        return p, po

    def get_params(self) -> dict:
        return {"T": self.T_, "c": self.c_, "shift": self.shift_, "c_l2": self.c_l2}
