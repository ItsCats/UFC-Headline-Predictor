"""McFadden conditional logit with an outside option ("other").

Model, for candidate ``j`` of choice set ``g``::

    u_j    = z_j . beta + offset_j                 (z = standardised features, see LinearPreprocessor)
    P(j|g) = exp(u_j) / (exp(alpha) + sum_k exp(u_k))
    P(other|g) = exp(alpha) / (exp(alpha) + sum_k exp(u_k))

``offset`` is the negative-sampling correction ``ln(1/q_j)`` (McFadden's sampling of alternatives:
with alternatives sampled with probability ``q_j``, adding ``ln(1/q_j)`` to the utility of the
sampled alternatives gives consistent estimates of ``beta``).  Groups without a positive row
contribute ``log P(other|g)``.

Estimation is MAP with Gaussian priors ``beta ~ N(0, 1/l2)`` and ``alpha ~ N(0, 1/alpha_l2)`` by
L-BFGS (scipy) with an analytic gradient; all group operations are vectorised with
``np.add.reduceat`` / ``np.maximum.reduceat``.  The Laplace approximation of the posterior uses the
exact Hessian at the MAP::

    H = sum_g w_g Z_g^T (diag(p_g) - p_g p_g^T) Z_g + prior precision

where ``Z_g`` includes the outside option as an extra alternative whose only non-zero entry is a 1
in the alpha column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize
import scipy.sparse

from ..errors import ModelError
from ..logging_setup import get_logger
from .base import (ChoiceModel, GroupIndex, aggregate_columns, group_softmax, importance_frame,
                   validate_choice_data)
from .preprocess import LinearPreprocessor

log = get_logger(__name__)

_HESSIAN_CHUNK = 50_000


class ConditionalLogit(ChoiceModel):
    """Conditional (multinomial choice) logit with outside option, offsets, group weights and a Laplace posterior.

    Parameters
    ----------
    l2:              prior precision of each standardised coefficient (ridge strength).
    max_iter:        L-BFGS iteration cap.
    alpha_l2:        prior precision of the outside-option utility ``alpha`` (weak by default).
    outside_option:  if False there is no "other" alternative; groups without a positive are dropped.
    clip:            clipping of the standardised features (in sd).
    tol:             L-BFGS projected-gradient tolerance (on the per-group-averaged objective).
    random_state:    seed for :meth:`posterior_samples` / :meth:`posterior_interval`.
    posterior:       False skips the Laplace covariance (slow on many rows) when only the scores are needed.
    """

    name = "conditional_logit"

    def __init__(self, l2: float = 1.0, max_iter: int = 500, *, alpha_l2: float = 1e-2,
                 outside_option: bool = True, clip: float = 6.0, tol: float = 1e-7,
                 random_state: int = 0, posterior: bool = True) -> None:
        super().__init__()
        if l2 < 0 or alpha_l2 < 0:
            raise ValueError("l2 and alpha_l2 must be non-negative")
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.alpha_l2 = float(alpha_l2)
        self.outside_option = bool(outside_option)
        self.clip = float(clip)
        self.tol = float(tol)
        self.random_state = int(random_state)
        self.posterior = bool(posterior)
        self.params = dict(l2=self.l2, max_iter=self.max_iter, alpha_l2=self.alpha_l2,
                           outside_option=self.outside_option, clip=self.clip, tol=self.tol,
                           random_state=self.random_state)
        self.preprocessor_: LinearPreprocessor | None = None
        self.coef_: pd.Series | None = None
        self.se_: pd.Series | None = None
        self.alpha_: float = float("-inf")
        self.alpha_se_: float = float("nan")
        self.cov_: np.ndarray | None = None

    # ------------------------------------------------------------------------------------------
    # objective
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _objective(theta: np.ndarray, Z: np.ndarray, y: np.ndarray, off: np.ndarray, gi: GroupIndex,
                   pos: np.ndarray, w_row: np.ndarray, w_grp: np.ndarray, l2: float, alpha_l2: float,
                   outside: bool, W: float) -> tuple[float, np.ndarray]:
        """Negative log posterior divided by the total group weight ``W`` and its gradient."""
        p_dim = Z.shape[1]
        beta = theta[:p_dim]
        alpha = theta[p_dim] if outside else None
        u = Z @ beta + off
        p, po, lse = group_softmax(u, gi, alpha)
        has = pos >= 0
        chosen = np.where(has, u[np.maximum(pos, 0)], alpha if outside else 0.0)
        ll = chosen - lse
        f = -(w_grp @ ll) + 0.5 * l2 * (beta @ beta)
        r = w_row * (y - p)
        g_beta = -(Z.T @ r) + l2 * beta
        if outside:
            f += 0.5 * alpha_l2 * alpha * alpha
            g_alpha = -(w_grp @ ((~has).astype(float) - po)) + alpha_l2 * alpha
            grad = np.append(g_beta, g_alpha)
        else:
            grad = g_beta
        return float(f / W), grad / W

    # ------------------------------------------------------------------------------------------
    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None
            ) -> "ConditionalLogit":
        """MAP fit + Laplace posterior.  ``X_val`` etc. are accepted for API symmetry and ignored."""
        d = validate_choice_data(X, y, groups, offset, weight, model=self.name)
        gi, pos, Xf = d.gi, d.pos, d.X
        y_arr, off, w_row, w_grp = d.y, d.offset, d.weight, d.group_weight
        n_no_pos = int((pos < 0).sum())
        if not self.outside_option and n_no_pos:
            keep_g = pos >= 0
            keep_rows = keep_g[gi.row_group]
            log.info("%s: outside option disabled; dropping %d group(s) without a positive", self.name, n_no_pos)
            Xf = Xf.loc[keep_rows]
            y_arr, off, w_row = y_arr[keep_rows], off[keep_rows], w_row[keep_rows]
            gi = GroupIndex.from_groups(np.asarray(groups)[keep_rows])
            w_grp = w_grp[keep_g]
            pos = np.full(gi.n_groups, -1, dtype=np.int64)
            pos[gi.row_group[np.flatnonzero(y_arr == 1)]] = np.flatnonzero(y_arr == 1)

        pre = LinearPreprocessor(clip=self.clip)
        Z = pre.fit_transform(Xf)
        p_dim = Z.shape[1]
        W = float(w_grp.sum())

        theta0 = np.zeros(p_dim + (1 if self.outside_option else 0))
        if self.outside_option:
            frac = float(np.clip(w_grp[pos < 0].sum() / W, 1e-3, 1 - 1e-3))
            log_sum_off = np.log(np.add.reduceat(np.exp(off - off.max()), gi.starts)) + off.max()
            theta0[-1] = np.log(frac / (1 - frac)) + float(np.median(log_sum_off))

        args = (Z, y_arr.astype(float), off, gi, pos, w_row, w_grp, self.l2, self.alpha_l2, self.outside_option, W)
        res = scipy.optimize.minimize(self._objective, theta0, args=args, jac=True, method="L-BFGS-B",
                                      options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-13,
                                               "maxcor": 20})
        if not np.isfinite(res.x).all():
            raise ModelError(f"{self.name}: optimisation diverged (non-finite parameters)",
                             hint="Check the features for extreme values or increase l2.")
        if not res.success:
            log.warning("%s: L-BFGS did not fully converge after %d iterations (%s); grad-norm=%.2e",
                        self.name, res.nit, res.message, float(np.abs(res.jac).max()))
        theta = res.x
        self.preprocessor_ = pre
        self.feature_names_ = list(pre.input_features_)
        names = pre.feature_names_out_
        self.coef_ = pd.Series(theta[:p_dim], index=names, name="coef")
        self.alpha_ = float(theta[p_dim]) if self.outside_option else float("-inf")

        if self.posterior:
            H = self._hessian(Z, theta, off, gi, w_row, w_grp)
            self.cov_ = self._invert(H)
            sd = np.sqrt(np.clip(np.diag(self.cov_), 0, None))
            self.se_ = pd.Series(sd[:p_dim], index=names, name="se")
            self.alpha_se_ = float(sd[p_dim]) if self.outside_option else float("nan")

        self.fit_info_ = {
            "n_rows": int(len(y_arr)), "n_groups": gi.n_groups, "n_features_in": len(self.feature_names_),
            "n_features_out": p_dim, "groups_without_positive": n_no_pos,
            "iterations": int(res.nit), "converged": bool(res.success), "message": str(res.message),
            "neg_log_posterior_per_group": float(res.fun), "dropped_all_nan": list(pre.dropped_features_),
        }
        log.info("%s: fitted %d groups / %d rows / %d features in %d iterations (converged=%s, nlp/group=%.4f)",
                 self.name, gi.n_groups, len(y_arr), p_dim, res.nit, res.success, res.fun)
        return self

    # ------------------------------------------------------------------------------------------
    def _hessian(self, Z: np.ndarray, theta: np.ndarray, off: np.ndarray, gi: GroupIndex,
                 w_row: np.ndarray, w_grp: np.ndarray) -> np.ndarray:
        """Exact Hessian of the negative log posterior (unnormalised) at ``theta``."""
        n, p_dim = Z.shape
        beta = theta[:p_dim]
        alpha = theta[p_dim] if self.outside_option else None
        p, po, _ = group_softmax(Z @ beta + off, gi, alpha)
        wp = w_row * p
        H_bb = np.zeros((p_dim, p_dim))
        for i in range(0, n, _HESSIAN_CHUNK):
            Zc = Z[i:i + _HESSIAN_CHUNK]
            H_bb += Zc.T @ (wp[i:i + _HESSIAN_CHUNK, None] * Zc)
        S = scipy.sparse.csr_matrix((p, (gi.row_group, np.arange(n))), shape=(gi.n_groups, n))
        M = np.asarray(S @ Z)                       # (G, p): sum_j p_j z_j per group
        H_bb -= M.T @ (w_grp[:, None] * M)
        H_bb += self.l2 * np.eye(p_dim)
        if not self.outside_option:
            return 0.5 * (H_bb + H_bb.T)
        H = np.zeros((p_dim + 1, p_dim + 1))
        H[:p_dim, :p_dim] = H_bb
        h_ba = -(M.T @ (w_grp * po))
        H[:p_dim, p_dim] = h_ba
        H[p_dim, :p_dim] = h_ba
        H[p_dim, p_dim] = float(w_grp @ (po - po * po)) + self.alpha_l2
        return 0.5 * (H + H.T)

    @staticmethod
    def _invert(H: np.ndarray) -> np.ndarray:
        """Inverse of a symmetric positive-definite matrix with escalating jitter if needed."""
        eye = np.eye(len(H))
        scale = max(float(np.trace(H)) / max(len(H), 1), 1e-12)
        for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
            try:
                c = scipy.linalg.cho_factor(H + jitter * scale * eye, lower=True)
                cov = scipy.linalg.cho_solve(c, eye)
                if jitter:
                    log.warning("conditional logit: Hessian needed jitter %.0e to be inverted", jitter)
                return 0.5 * (cov + cov.T)
            except np.linalg.LinAlgError:
                continue
        raise ModelError("conditional logit: posterior Hessian is not positive definite",
                         hint="Features may be collinear; increase l2.")

    # ------------------------------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------------------------------
    @property
    def beta_(self) -> np.ndarray:
        self._check_fitted()
        return self.coef_.to_numpy()

    def transform(self, X) -> np.ndarray:
        """Preprocessed (standardised) design matrix for ``X``."""
        self._check_fitted()
        return self.preprocessor_.transform(X)

    def score(self, X) -> np.ndarray:
        """Utility ``z . beta`` (without offset)."""
        return self._finite(self.transform(X) @ self.beta_, self.name)

    def predict_proba(self, X, groups, offset=None) -> tuple[np.ndarray, np.ndarray]:
        """``(p_rows, p_other)``; ``p_other`` per group in order of first appearance. Rows + other sum to 1."""
        u = self.score(X)
        if offset is not None:
            u = u + np.asarray(offset, dtype=float)
        gi = GroupIndex.from_groups(groups, n_rows=len(u))
        p, po, _ = group_softmax(u, gi, self.alpha_ if self.outside_option else None)
        return p, po

    def posterior_samples(self, n: int = 200, random_state: int | None = None) -> np.ndarray:
        """Draws ``theta = [beta, alpha]`` from the Laplace posterior ``N(MAP, H^-1)``; shape (n, p+1) or (n, p)."""
        self._check_fitted()
        rng = np.random.default_rng(self.random_state if random_state is None else random_state)
        mean = self.coef_.to_numpy()
        if self.outside_option:
            mean = np.append(mean, self.alpha_)
        try:
            L = np.linalg.cholesky(self.cov_ + 1e-12 * np.eye(len(mean)))
        except np.linalg.LinAlgError:
            # rounding made the covariance slightly indefinite: use its PSD part (eigenvalues clipped at 0)
            vals, vecs = np.linalg.eigh(self.cov_)
            L = vecs * np.sqrt(np.clip(vals, 0.0, None))[None, :]
        return mean[None, :] + rng.standard_normal((int(n), len(mean))) @ L.T

    def posterior_interval(self, X, groups, n_samples: int = 200, level: float = 0.8, offset=None,
                           random_state: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-row central ``level`` interval of P(row headlines) under the Laplace posterior."""
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        Z = self.transform(X)
        gi = GroupIndex.from_groups(groups, n_rows=len(Z))
        thetas = self.posterior_samples(n_samples, random_state)
        p_dim = Z.shape[1]
        off = 0.0 if offset is None else np.asarray(offset, dtype=float)[:, None]
        P = np.empty((len(Z), len(thetas)), dtype=np.float32)
        step = 50
        for s in range(0, len(thetas), step):
            T = thetas[s:s + step]
            U = Z @ T[:, :p_dim].T + off
            alpha = T[:, p_dim] if self.outside_option else None
            P[:, s:s + step] = group_softmax(U, gi, alpha)[0]
        q = (1 - level) / 2
        lo, hi = np.quantile(P, [q, 1 - q], axis=1)
        return lo.astype(np.float64), hi.astype(np.float64)

    # ------------------------------------------------------------------------------------------
    # explanations
    # ------------------------------------------------------------------------------------------
    def coefficients(self) -> pd.DataFrame:
        """Table of transformed coefficients: feature, parent, coef, se, z (+ the ``__alpha__`` row)."""
        self._check_fitted()
        df = pd.DataFrame({"feature": self.coef_.index, "parent": self.preprocessor_.parents_,
                           "coef": self.coef_.to_numpy(), "se": self.se_.to_numpy()})
        if self.outside_option:
            df = pd.concat([df, pd.DataFrame([{"feature": "__alpha__", "parent": "__alpha__",
                                               "coef": self.alpha_, "se": self.alpha_se_}])], ignore_index=True)
        df["z"] = df["coef"] / df["se"].where(df["se"] > 0)
        return df

    def feature_importance(self) -> pd.DataFrame:
        """|standardised coefficient| summed per original feature (value + missing indicator), as shares."""
        self._check_fitted()
        imp = aggregate_columns(np.abs(self.coef_.to_numpy())[None, :], self.preprocessor_.parents_,
                                self.feature_names_)[0]
        return importance_frame(self.feature_names_, imp, "abs_std_coef")

    def contributions(self, X) -> pd.DataFrame:
        """``beta_k * z_k`` per row, summed per original feature; rows sum to :meth:`score`."""
        Z = self.transform(X)
        C = aggregate_columns(Z * self.beta_[None, :], self.preprocessor_.parents_, self.feature_names_)
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(C, columns=self.feature_names_, index=index)

