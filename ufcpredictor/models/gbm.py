"""Gradient-boosted tree choice models (LightGBM / XGBoost).

* :class:`LGBMRanker` - LightGBM ``lambdarank`` with one query per choice set.
* :class:`LGBMBinary` - LightGBM ``binary`` on rows (inverse-sampling weights by default).
* :class:`XGBRanker`  - XGBoost ``rank:pairwise`` with ``qid`` = choice set.

All handle NaN natively.  Ranking objectives cannot learn from a group without a positive, so such
groups are dropped from the ranking fit (and from the early-stopping set); they still matter for
calibration, which is fitted afterwards on full candidate sets.  Early stopping is used when a
validation set ``(X_val, y_val, groups_val)`` is passed to :meth:`fit`.

Feature names are passed to the libraries as ``f0..f{p-1}`` (real names may contain characters
LightGBM rejects) and mapped back in :meth:`feature_importance` / :meth:`contributions`.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataValidationError, ModelError
from ..logging_setup import get_logger
from .base import (COMPONENT, ChoiceData, ChoiceModel, align_matrix, importance_frame, resolve_threads,
                   validate_choice_data)
from .sk_models import row_weights

log = get_logger(__name__)

BIAS_COLUMN = "__bias__"
# XGBoost's thread count lives on the booster, so changing it and predicting must not interleave between
# threads (the API may score from several worker threads); module level so the models stay picklable.
_XGB_PREDICT_LOCK = threading.Lock()
_CONTRIB_COST = 100


def _ranking_rows(d: ChoiceData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row mask, group sizes, group mask) restricted to groups that contain a positive."""
    gmask = d.pos >= 0
    return gmask[d.gi.row_group], d.gi.sizes[gmask], gmask


def _validation(model: ChoiceModel, X_val, y_val, groups_val, names: list[str]) -> ChoiceData | None:
    if X_val is None:
        return None
    if y_val is None or groups_val is None:
        raise DataValidationError(f"{model.name}: X_val given without y_val/groups_val", component=COMPONENT,
                                  hint="Pass X_val, y_val and groups_val together.")
    A = align_matrix(X_val, names, model=model.name)
    return validate_choice_data(pd.DataFrame(A, columns=names), y_val, groups_val, model=f"{model.name}[val]",
                                require_positive=False)


def _internal_names(p: int) -> list[str]:
    return [f"f{i}" for i in range(p)]


class _LGBMBase(ChoiceModel):
    """Shared LightGBM plumbing (lazy import so the package imports without LightGBM installed)."""

    objective = "lambdarank"

    def __init__(self, *, n_estimators: int = 600, learning_rate: float = 0.05, num_leaves: int = 31,
                 min_child_samples: int = 50, feature_fraction: float = 0.8, bagging_fraction: float = 0.8,
                 bagging_freq: int = 1, lambda_l2: float = 1.0, early_stopping_rounds: int = 50,
                 n_jobs: int | None = None, random_state: int = 7, extra_params: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.params = dict(n_estimators=int(n_estimators), learning_rate=float(learning_rate),
                           num_leaves=int(num_leaves), min_child_samples=int(min_child_samples),
                           feature_fraction=float(feature_fraction), bagging_fraction=float(bagging_fraction),
                           bagging_freq=int(bagging_freq), lambda_l2=float(lambda_l2),
                           early_stopping_rounds=int(early_stopping_rounds), n_jobs=n_jobs,
                           random_state=int(random_state), extra_params=dict(extra_params or {}))
        self.booster_ = None
        self.best_iteration_: int | None = None

    def _lgb_params(self, n_rows: int) -> dict[str, Any]:
        p = self.params
        out = {
            "objective": self.objective, "learning_rate": p["learning_rate"], "num_leaves": p["num_leaves"],
            "min_data_in_leaf": p["min_child_samples"], "feature_fraction": p["feature_fraction"],
            "bagging_fraction": p["bagging_fraction"], "bagging_freq": p["bagging_freq"],
            "lambda_l2": p["lambda_l2"], "seed": p["random_state"], "deterministic": True,
            "force_row_wise": True, "num_threads": resolve_threads(p["n_jobs"], n_rows), "verbosity": -1,
        }
        out.update(self._objective_params())
        out.update(p["extra_params"])
        return out

    def _objective_params(self) -> dict[str, Any]:
        return {}

    def _datasets(self, d: ChoiceData, v: ChoiceData | None):  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None):
        import lightgbm as lgb

        d = validate_choice_data(X, y, groups, offset, weight, model=self.name)
        names = list(d.X.columns)
        v = _validation(self, X_val, y_val, groups_val, names)
        dtrain, dval, info = self._datasets(d, v)
        callbacks = []
        valid_sets = []
        if dval is not None:
            valid_sets = [dval]
            callbacks.append(lgb.early_stopping(self.params["early_stopping_rounds"], first_metric_only=True,
                                                verbose=False))
        try:
            booster = lgb.train(self._lgb_params(len(d.y)), dtrain, num_boost_round=self.params["n_estimators"],
                                valid_sets=valid_sets, valid_names=["val"] if valid_sets else None,
                                callbacks=callbacks)
        except lgb.basic.LightGBMError as exc:
            raise ModelError(f"{self.name}: LightGBM training failed: {exc}",
                             hint="Check the training matrix (all-constant features, too few rows).") from exc
        best = int(booster.best_iteration or 0)
        self.best_iteration_ = best if best > 0 else int(booster.current_iteration())
        self.booster_ = booster
        self.feature_names_ = names
        self.fit_info_ = {"n_rows": int(len(d.y)), "n_groups": d.gi.n_groups, "n_trees": self.best_iteration_,
                          "early_stopping": dval is not None, **info}
        if dval is not None:
            try:
                self.fit_info_["best_val_score"] = {k: float(vv) for k, vv in booster.best_score["val"].items()}
            except (KeyError, TypeError, AttributeError):
                pass
        log.info("%s: fitted %d trees (%s)", self.name, self.best_iteration_, info)
        return self

    def _predict(self, A: np.ndarray, **kw) -> np.ndarray:
        # TreeSHAP is ~100x the work of a plain prediction, so it is worth threads much earlier
        work = len(A) * (_CONTRIB_COST if kw.get("pred_contrib") else 1)
        return self.booster_.predict(A, num_iteration=self.best_iteration_,
                                     num_threads=resolve_threads(self.params["n_jobs"], work), **kw)

    def score(self, X) -> np.ndarray:
        return self._finite(self._predict(self._matrix(X), raw_score=True), self.name)

    def feature_importance(self) -> pd.DataFrame:
        """Total split gain per feature (as shares)."""
        self._check_fitted()
        imp = self.booster_.feature_importance(importance_type="gain", iteration=self.best_iteration_)
        return importance_frame(self.feature_names_, imp, "gain")

    def contributions(self, X, include_bias: bool = False) -> pd.DataFrame:
        """TreeSHAP contributions (``pred_contrib``); rows sum to ``score`` when the bias column is included."""
        A = self._matrix(X)
        C = np.asarray(self._predict(A, pred_contrib=True))
        cols = list(self.feature_names_)
        if include_bias:
            cols = cols + [BIAS_COLUMN]
        else:
            C = C[:, :-1]
        return pd.DataFrame(C, columns=cols, index=X.index if isinstance(X, pd.DataFrame) else None)


class LGBMRanker(_LGBMBase):
    """LightGBM lambdarank (query = choice set, ``label_gain=[0, 1]``), early stopping on NDCG@3."""

    name = "lgbm_ranker"
    objective = "lambdarank"

    def _objective_params(self) -> dict[str, Any]:
        return {"label_gain": [0.0, 1.0], "metric": "ndcg", "eval_at": [3]}

    def _datasets(self, d: ChoiceData, v: ChoiceData | None):
        import lightgbm as lgb

        rows, sizes, gmask = _ranking_rows(d)
        if not gmask.any():
            raise DataValidationError(f"{self.name}: no group contains a positive", component=COMPONENT,
                                      hint="Ranking needs at least one choice set with its actual main event.")
        A = d.X.to_numpy()
        fn = _internal_names(A.shape[1])
        w = d.weight[rows]
        dtrain = lgb.Dataset(A[rows], label=d.y[rows], group=sizes, weight=None if np.allclose(w, 1) else w,
                             feature_name=fn, free_raw_data=True, params={"verbosity": -1})
        info = {"ranking_groups": int(gmask.sum()), "dropped_groups_without_positive": int((~gmask).sum())}
        dval = None
        if v is not None:
            vrows, vsizes, vg = _ranking_rows(v)
            if vg.any():
                dval = lgb.Dataset(v.X.to_numpy()[vrows], label=v.y[vrows], group=vsizes, feature_name=fn,
                                   reference=dtrain, free_raw_data=True)
            else:
                log.warning("%s: validation set has no group with a positive; early stopping disabled", self.name)
        return dtrain, dval, info


class LGBMBinary(_LGBMBase):
    """LightGBM binary classifier on rows; ``score`` = raw log-odds."""

    name = "lgbm_binary"
    objective = "binary"

    def __init__(self, *, use_offset_weights: bool = True, **kw) -> None:
        super().__init__(**kw)
        self.params["use_offset_weights"] = bool(use_offset_weights)

    def _objective_params(self) -> dict[str, Any]:
        return {"metric": "binary_logloss"}

    def _datasets(self, d: ChoiceData, v: ChoiceData | None):
        import lightgbm as lgb

        if d.y.min() == d.y.max():
            raise DataValidationError(f"{self.name}: training labels contain a single class", component=COMPONENT,
                                      hint="Training data needs both positive and negative rows.")
        A = d.X.to_numpy()
        fn = _internal_names(A.shape[1])
        w = row_weights(d.weight, d.offset, self.params["use_offset_weights"])
        dtrain = lgb.Dataset(A, label=d.y, weight=None if np.allclose(w, 1) else w, feature_name=fn,
                             free_raw_data=True, params={"verbosity": -1})
        dval = None
        if v is not None:
            dval = lgb.Dataset(v.X.to_numpy(), label=v.y, feature_name=fn, reference=dtrain, free_raw_data=True)
        return dtrain, dval, {}


class XGBRanker(ChoiceModel):
    """XGBoost ``rank:pairwise`` (qid = choice set), early stopping on NDCG@3 when a validation set is given."""

    name = "xgb_ranker"

    def __init__(self, *, n_estimators: int = 600, learning_rate: float = 0.05, max_depth: int = 6,
                 min_child_weight: float = 1.0, subsample: float = 0.8, colsample_bytree: float = 0.8,
                 reg_lambda: float = 1.0, early_stopping_rounds: int = 50, n_jobs: int | None = None,
                 random_state: int = 7, extra_params: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.params = dict(n_estimators=int(n_estimators), learning_rate=float(learning_rate),
                           max_depth=int(max_depth), min_child_weight=float(min_child_weight),
                           subsample=float(subsample), colsample_bytree=float(colsample_bytree),
                           reg_lambda=float(reg_lambda), early_stopping_rounds=int(early_stopping_rounds),
                           n_jobs=n_jobs, random_state=int(random_state),
                           extra_params=dict(extra_params or {}))
        self.booster_ = None
        self.n_trees_: int | None = None

    def _xgb_params(self, n_rows: int) -> dict[str, Any]:
        p = self.params
        out: dict[str, Any] = {
            "objective": "rank:pairwise", "eta": p["learning_rate"], "max_depth": p["max_depth"],
            "min_child_weight": p["min_child_weight"], "subsample": p["subsample"],
            "colsample_bytree": p["colsample_bytree"], "lambda": p["reg_lambda"], "tree_method": "hist",
            "eval_metric": "ndcg@3", "seed": p["random_state"], "verbosity": 0,
            "nthread": resolve_threads(p["n_jobs"], n_rows),
        }
        out.update(p["extra_params"])
        return out

    def _dmatrix(self, xgb, A: np.ndarray, d: ChoiceData, fn: list[str]):
        rows, _, gmask = _ranking_rows(d)
        # qid must be non-decreasing: use the 0..G-1 run index rather than the raw group ids
        dm = xgb.DMatrix(A[rows], label=d.y[rows], qid=d.gi.row_group[rows], feature_names=fn, missing=np.nan,
                         nthread=resolve_threads(self.params["n_jobs"], int(rows.sum())))
        gw = d.group_weight[gmask]
        if not np.allclose(gw, 1):
            dm.set_weight(gw)          # XGBoost ranking weights are per group
        return dm, gmask

    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None
            ) -> "XGBRanker":
        import xgboost as xgb

        d = validate_choice_data(X, y, groups, offset, weight, model=self.name)
        names = list(d.X.columns)
        fn = _internal_names(len(names))
        dtrain, gmask = self._dmatrix(xgb, d.X.to_numpy(), d, fn)
        if not gmask.any():
            raise DataValidationError(f"{self.name}: no group contains a positive", component=COMPONENT,
                                      hint="Ranking needs at least one choice set with its actual main event.")
        v = _validation(self, X_val, y_val, groups_val, names)
        evals = []
        if v is not None:
            dval, vg = self._dmatrix(xgb, v.X.to_numpy(), v, fn)
            if vg.any():
                evals = [(dval, "val")]
            else:
                log.warning("%s: validation set has no group with a positive; early stopping disabled", self.name)
        try:
            booster = xgb.train(self._xgb_params(len(d.y)), dtrain, num_boost_round=self.params["n_estimators"],
                                evals=evals, early_stopping_rounds=self.params["early_stopping_rounds"] if evals
                                else None, verbose_eval=False)
        except xgb.core.XGBoostError as exc:
            raise ModelError(f"{self.name}: XGBoost training failed: {exc}",
                             hint="Check the training matrix (all-constant features, too few rows).") from exc
        best = getattr(booster, "best_iteration", None) if evals else None
        self.n_trees_ = int(best) + 1 if best is not None else int(booster.num_boosted_rounds())
        self.booster_ = booster
        self.feature_names_ = names
        self.fit_info_ = {"n_rows": int(len(d.y)), "n_groups": d.gi.n_groups, "n_trees": self.n_trees_,
                          "ranking_groups": int(gmask.sum()), "dropped_groups_without_positive": int((~gmask).sum()),
                          "early_stopping": bool(evals)}
        log.info("%s: fitted %d trees", self.name, self.n_trees_)
        return self

    def _predict(self, A: np.ndarray, **kw) -> np.ndarray:
        import xgboost as xgb

        nthread = resolve_threads(self.params["n_jobs"], len(A) * (_CONTRIB_COST if kw.get("pred_contribs") else 1))
        dm = xgb.DMatrix(A, feature_names=_internal_names(A.shape[1]), missing=np.nan, nthread=nthread)
        with _XGB_PREDICT_LOCK:
            self.booster_.set_param({"nthread": nthread})
            return self.booster_.predict(dm, iteration_range=(0, self.n_trees_), **kw)

    def score(self, X) -> np.ndarray:
        return self._finite(self._predict(self._matrix(X), output_margin=True), self.name)

    def feature_importance(self) -> pd.DataFrame:
        """Total gain per feature (as shares)."""
        self._check_fitted()
        sc = self.booster_.get_score(importance_type="total_gain")
        imp = np.array([sc.get(f, 0.0) for f in _internal_names(len(self.feature_names_))], dtype=float)
        return importance_frame(self.feature_names_, imp, "gain")

    def contributions(self, X, include_bias: bool = False) -> pd.DataFrame:
        """TreeSHAP contributions (``pred_contribs``); rows sum to ``score`` with the bias column."""
        C = np.asarray(self._predict(self._matrix(X), pred_contribs=True))
        cols = list(self.feature_names_)
        if include_bias:
            cols = cols + [BIAS_COLUMN]
        else:
            C = C[:, :-1]
        return pd.DataFrame(C, columns=cols, index=X.index if isinstance(X, pd.DataFrame) else None)
