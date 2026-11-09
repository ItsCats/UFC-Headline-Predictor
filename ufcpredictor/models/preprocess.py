"""Preprocessing for linear models (conditional logit, binary logistic).

:class:`LinearPreprocessor` is fitted on the **training rows only** and then applied unchanged to
calibration / test / live rows, so no information leaks from the future:

1. columns that are entirely NaN in training are dropped (and remembered: they are ignored later);
2. a missing-indicator column ``<feature>__missing`` is added for every feature with any NaN in
   training (later NaNs in features that were complete in training are simply imputed);
3. NaNs are imputed with the training median;
4. every output column (indicators included) is standardised with the training mean / sd
   (zero-variance columns get sd 1, i.e. they become constant 0);
5. values are clipped to ``+-clip`` standard deviations.

``feature_names_out_`` lists the transformed columns and ``parents_`` maps each of them back to
its original feature so coefficients / contributions can be aggregated per original feature.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataValidationError, NotTrainedError
from ..logging_setup import get_logger
from .base import COMPONENT, align_matrix, as_float_frame

log = get_logger(__name__)

MISSING_SUFFIX = "__missing"


class LinearPreprocessor:
    """Median-impute, add missing indicators, standardise and clip (fit on train only)."""

    def __init__(self, clip: float = 6.0, add_indicators: bool = True) -> None:
        if clip <= 0:
            raise ValueError("clip must be positive")
        self.clip = float(clip)
        self.add_indicators = bool(add_indicators)
        self.input_features_: list[str] | None = None
        self.kept_features_: list[str] | None = None
        self.dropped_features_: list[str] | None = None
        self.indicator_features_: list[str] | None = None
        self.feature_names_out_: list[str] | None = None
        self.parents_: list[str] | None = None

    # ------------------------------------------------------------------------------------------
    def fit(self, X: Any) -> "LinearPreprocessor":
        """Learn medians, indicator set, means and sds from the training rows."""
        self._fit_transform(X, return_matrix=False)
        return self

    def fit_transform(self, X: Any) -> np.ndarray:
        """Fit and return the transformed training matrix (one pass)."""
        return self._fit_transform(X, return_matrix=True)

    def _fit_transform(self, X: Any, return_matrix: bool) -> np.ndarray | None:
        df = as_float_frame(X)
        if len(df) == 0:
            raise DataValidationError("cannot fit the preprocessor on zero rows", component=COMPONENT,
                                      hint="The training set is empty.")
        A = df.to_numpy()
        names = list(df.columns)
        nan = np.isnan(A)
        all_nan = nan.all(axis=0)
        self.input_features_ = names
        self.dropped_features_ = [n for n, d in zip(names, all_nan) if d]
        if self.dropped_features_:
            log.info("preprocessor: dropping %d all-NaN training column(s): %s",
                     len(self.dropped_features_), self.dropped_features_[:10])
        keep = ~all_nan
        self._keep_idx = np.flatnonzero(keep)
        self.kept_features_ = [n for n, k in zip(names, keep) if k]
        if not self.kept_features_:
            raise DataValidationError("every feature column is entirely NaN in the training data",
                                      component=COMPONENT, hint="The feature builder produced no usable values.")
        A = A[:, keep]
        nan = nan[:, keep]
        self._medians = np.nanmedian(A, axis=0)
        any_nan = nan.any(axis=0) if self.add_indicators else np.zeros(A.shape[1], dtype=bool)
        self._ind_cols = np.flatnonzero(any_nan)
        self.indicator_features_ = [self.kept_features_[i] for i in self._ind_cols]
        Z = self._assemble(A, nan)
        self._mean = Z.mean(axis=0)
        sd = Z.std(axis=0)
        self._zero_var = sd < 1e-12
        self._sd = np.where(self._zero_var, 1.0, sd)
        self.feature_names_out_ = self.kept_features_ + [f + MISSING_SUFFIX for f in self.indicator_features_]
        self.parents_ = self.kept_features_ + list(self.indicator_features_)
        if return_matrix:
            return self._finish(Z)
        return None

    def _assemble(self, A: np.ndarray, nan: np.ndarray) -> np.ndarray:
        Z = np.where(nan, self._medians[None, :], A)
        if len(self._ind_cols):
            Z = np.concatenate([Z, nan[:, self._ind_cols].astype(np.float64)], axis=1)
        return Z

    def _finish(self, Z: np.ndarray) -> np.ndarray:
        Z -= self._mean
        Z /= self._sd
        if self._zero_var.any():
            # constant in training -> no information; keep them exactly 0 at scoring time too, so an unseen
            # value can never move the score through a coefficient that was never identified
            Z[:, self._zero_var] = 0.0
        np.clip(Z, -self.clip, self.clip, out=Z)
        return Z

    # ------------------------------------------------------------------------------------------
    def transform(self, X: Any) -> np.ndarray:
        """Transformed float64 matrix (n, len(feature_names_out_)); always finite."""
        if self.feature_names_out_ is None:
            raise NotTrainedError("preprocessor is not fitted", component=COMPONENT)
        A = align_matrix(X, self.input_features_, model="preprocessor")
        A = A[:, self._keep_idx]
        nan = np.isnan(A)
        return self._finish(self._assemble(A, nan))

    def transform_df(self, X: Any) -> pd.DataFrame:
        """:meth:`transform` as a DataFrame with ``feature_names_out_`` columns."""
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(self.transform(X), columns=self.feature_names_out_, index=index)

    @property
    def n_features_out(self) -> int:
        return len(self.feature_names_out_ or [])

    def describe(self) -> pd.DataFrame:
        """One row per output column: name, parent, median (raw scale), mean, sd, zero_variance."""
        if self.feature_names_out_ is None:
            raise NotTrainedError("preprocessor is not fitted", component=COMPONENT)
        med = list(self._medians) + [np.nan] * len(self._ind_cols)
        return pd.DataFrame({
            "feature": self.feature_names_out_, "parent": self.parents_, "median": med,
            "mean": self._mean, "sd": self._sd, "zero_variance": self._zero_var,
        })
