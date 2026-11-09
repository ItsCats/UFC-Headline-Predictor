"""Row-wise scikit-learn models used as choice models.

These treat each candidate row as an independent binary example ("is this the main event?").
Their scores are only meaningful *within* a group and are turned into calibrated choice
probabilities by :class:`~ufcpredictor.models.calibration.SoftmaxCalibrator`.

Negative sampling: training rows are negative-sampled with an offset ``ln(1/q)``.  Binary models
cannot take an offset, so by default (``use_offset_weights=True``) every row is weighted by its
inverse sampling probability ``exp(offset)`` (Horvitz-Thompson), which makes the weighted training
set represent the full candidate pool.  Positives and hard negatives have offset 0 (weight 1).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ..errors import DataValidationError
from ..logging_setup import get_logger
from .base import COMPONENT, ChoiceModel, aggregate_columns, importance_frame, validate_choice_data
from .preprocess import LinearPreprocessor

log = get_logger(__name__)


def row_weights(weight: np.ndarray, offset: np.ndarray, use_offset_weights: bool) -> np.ndarray:
    """Per-row training weights: group weight x (inverse sampling probability if requested)."""
    w = np.asarray(weight, dtype=float)
    if use_offset_weights:
        w = w * np.exp(np.asarray(offset, dtype=float))
    return w


def _check_two_classes(y: np.ndarray, name: str) -> None:
    if y.min() == y.max():
        raise DataValidationError(f"{name}: training labels contain a single class", component=COMPONENT,
                                  hint="Training data needs both positive (main event) and negative rows.")


class BinaryLogistic(ChoiceModel):
    """L2 logistic regression on rows (sklearn, lbfgs) with the :class:`LinearPreprocessor`.

    ``score`` is the decision function (log-odds).
    """

    name = "binary_logistic"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, *, use_offset_weights: bool = True,
                 clip: float = 6.0, tol: float = 1e-6) -> None:
        super().__init__()
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.use_offset_weights = bool(use_offset_weights)
        self.clip = float(clip)
        self.tol = float(tol)
        self.params = dict(C=self.C, max_iter=self.max_iter, use_offset_weights=self.use_offset_weights,
                           clip=self.clip, tol=self.tol)
        self.preprocessor_: LinearPreprocessor | None = None
        self.model_: LogisticRegression | None = None
        self.coef_: pd.Series | None = None

    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None
            ) -> "BinaryLogistic":
        d = validate_choice_data(X, y, groups, offset, weight, model=self.name)
        _check_two_classes(d.y, self.name)
        pre = LinearPreprocessor(clip=self.clip)
        Z = pre.fit_transform(d.X)
        sw = row_weights(d.weight, d.offset, self.use_offset_weights)
        sw = sw * (len(sw) / sw.sum())   # keep C on the usual per-row scale
        clf = LogisticRegression(C=self.C, max_iter=self.max_iter, solver="lbfgs", tol=self.tol)
        clf.fit(Z, d.y, sample_weight=sw)
        self.preprocessor_ = pre
        self.model_ = clf
        self.feature_names_ = list(pre.input_features_)
        self.coef_ = pd.Series(clf.coef_[0], index=pre.feature_names_out_, name="coef")
        n_iter = int(np.max(clf.n_iter_))
        self.fit_info_ = {"n_rows": int(len(d.y)), "n_groups": d.gi.n_groups, "n_features_out": Z.shape[1],
                          "iterations": n_iter, "intercept": float(clf.intercept_[0]),
                          "dropped_all_nan": list(pre.dropped_features_)}
        if n_iter >= self.max_iter:
            log.warning("%s: lbfgs hit max_iter=%d", self.name, self.max_iter)
        log.info("%s: fitted %d rows / %d features", self.name, len(d.y), Z.shape[1])
        return self

    def score(self, X) -> np.ndarray:
        self._check_fitted()
        return self._finite(self.model_.decision_function(self.preprocessor_.transform(X)), self.name)

    def feature_importance(self) -> pd.DataFrame:
        self._check_fitted()
        imp = aggregate_columns(np.abs(self.coef_.to_numpy())[None, :], self.preprocessor_.parents_,
                                self.feature_names_)[0]
        return importance_frame(self.feature_names_, imp, "abs_std_coef")

    def contributions(self, X) -> pd.DataFrame:
        """``coef_k * z_k`` per original feature; rows sum to ``score - intercept``."""
        self._check_fitted()
        Z = self.preprocessor_.transform(X)
        C = aggregate_columns(Z * self.coef_.to_numpy()[None, :], self.preprocessor_.parents_, self.feature_names_)
        return pd.DataFrame(C, columns=self.feature_names_, index=X.index if isinstance(X, pd.DataFrame) else None)


class RandomForestChoice(ChoiceModel):
    """Random forest on rows (``class_weight="balanced_subsample"``); NaN -> training median.

    ``score = logit(clip(P(y=1), eps, 1-eps))``.
    """

    name = "random_forest"

    def __init__(self, n_estimators: int = 200, *, min_samples_leaf: int = 30, max_features: str | float = "sqrt",
                 max_depth: int | None = None, max_samples: float | None = 0.3, use_offset_weights: bool = True,
                 n_jobs: int = -1, random_state: int = 7, eps: float = 1e-4) -> None:
        super().__init__()
        self.params = dict(n_estimators=int(n_estimators), min_samples_leaf=int(min_samples_leaf),
                           max_features=max_features, max_depth=max_depth, max_samples=max_samples,
                           use_offset_weights=bool(use_offset_weights), n_jobs=int(n_jobs),
                           random_state=int(random_state), eps=float(eps))
        self.model_: RandomForestClassifier | None = None
        self.medians_: np.ndarray | None = None

    def _fill(self, A: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(A), self.medians_[None, :], A)

    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None
            ) -> "RandomForestChoice":
        d = validate_choice_data(X, y, groups, offset, weight, model=self.name)
        _check_two_classes(d.y, self.name)
        A = d.X.to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN column -> NaN median (filled with 0)
            med = np.nanmedian(A, axis=0)
        self.medians_ = np.where(np.isfinite(med), med, 0.0)
        p = self.params
        clf = RandomForestClassifier(
            n_estimators=p["n_estimators"], min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
            max_depth=p["max_depth"], max_samples=p["max_samples"], bootstrap=True,
            class_weight="balanced_subsample", n_jobs=p["n_jobs"], random_state=p["random_state"])
        sw = row_weights(d.weight, d.offset, p["use_offset_weights"])
        clf.fit(self._fill(A), d.y, sample_weight=sw)
        self.model_ = clf
        self.feature_names_ = list(d.X.columns)
        self.fit_info_ = {"n_rows": int(len(d.y)), "n_groups": d.gi.n_groups, "n_features": A.shape[1]}
        log.info("%s: fitted %d trees on %d rows", self.name, p["n_estimators"], len(d.y))
        return self

    def score(self, X) -> np.ndarray:
        A = self._fill(self._matrix(X))
        pos_col = int(np.flatnonzero(self.model_.classes_ == 1)[0])
        prob = self.model_.predict_proba(A)[:, pos_col]
        eps = self.params["eps"]
        prob = np.clip(prob, eps, 1 - eps)
        return self._finite(np.log(prob) - np.log1p(-prob), self.name)

    def feature_importance(self) -> pd.DataFrame:
        self._check_fitted()
        return importance_frame(self.feature_names_, self.model_.feature_importances_, "impurity")

    def contributions(self, X) -> None:
        """Not available for the random forest."""
        return None
