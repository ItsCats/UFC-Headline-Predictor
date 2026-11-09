"""Hand-written baselines (no learning; ``fit`` only validates the inputs and records column names).

* :class:`RankHeuristic`: ``score = 3*is_title_fight - 0.25*(rank_eff_best + rank_eff_worst)``
  ("title fights headline; otherwise the best-ranked pair").
* :class:`EloBaseline`: ``score = elo_sum / 100``.

Missing values are filled with neutral, documented constants so scores are always finite:
``is_title_fight`` NaN -> 0, ``rank_eff_*`` NaN -> 20 (the effective rank of an unranked fighter used by
the feature builder), ``elo_sum`` NaN -> 3000 (two fighters at the initial Elo of 1500).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import DataValidationError
from .base import COMPONENT, ChoiceModel, importance_frame, validate_choice_data

UNRANKED_RANK = 20.0
DEFAULT_ELO_SUM = 3000.0


class _FixedLinear(ChoiceModel):
    """``score = sum_k w_k * fill(x_k)`` with fixed weights."""

    weights: dict[str, float] = {}
    fills: dict[str, float] = {}

    def __init__(self) -> None:
        super().__init__()
        self.params = {}

    def _frame(self, X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise DataValidationError(f"{self.name}: needs a DataFrame with columns {list(self.weights)}",
                                      component=COMPONENT, hint="Pass the feature DataFrame, not a bare array.")
        missing = [c for c in self.weights if c not in X.columns]
        if missing:
            raise DataValidationError(f"{self.name}: required feature column(s) missing: {missing}",
                                      component=COMPONENT, hint="The feature builder must produce these columns.")
        out = X[list(self.weights)].apply(pd.to_numeric, errors="coerce").astype(float)
        out = out.where(np.isfinite(out))
        return out.fillna(value=self.fills)

    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None):
        """No learning: validates the inputs and the presence of the required columns."""
        self._frame(X)
        d = validate_choice_data(X[list(self.weights)], y, groups, offset, weight, model=self.name,
                                 require_positive=False)
        self.feature_names_ = list(self.weights)
        self.fit_info_ = {"n_rows": int(len(d.y)), "n_groups": d.gi.n_groups}
        return self

    def _ensure(self) -> None:
        if self.feature_names_ is None:          # usable without fit: there is nothing to learn
            self.feature_names_ = list(self.weights)

    def score(self, X) -> np.ndarray:
        self._ensure()
        F = self._frame(X).to_numpy()
        return self._finite(F @ np.array([self.weights[c] for c in self.weights]), self.name)

    def feature_importance(self) -> pd.DataFrame:
        self._ensure()
        return importance_frame(list(self.weights), np.abs(list(self.weights.values())), "fixed_weight")

    def contributions(self, X) -> pd.DataFrame:
        """``w_k * x_k`` per feature (rows sum to :meth:`score`)."""
        self._ensure()
        F = self._frame(X)
        return F * pd.Series(self.weights)


class RankHeuristic(_FixedLinear):
    """``3*is_title_fight - 0.25*(rank_eff_best + rank_eff_worst)``."""

    name = "rank_heuristic"
    weights = {"is_title_fight": 3.0, "rank_eff_best": -0.25, "rank_eff_worst": -0.25}
    fills = {"is_title_fight": 0.0, "rank_eff_best": UNRANKED_RANK, "rank_eff_worst": UNRANKED_RANK}


class EloBaseline(_FixedLinear):
    """``elo_sum / 100``."""

    name = "elo_baseline"
    weights = {"elo_sum": 0.01}
    fills = {"elo_sum": DEFAULT_ELO_SUM}
