"""Shared machinery for choice models.

A *choice set* (a "group") is one (event, horizon) prediction problem; each row is one
candidate matchup and at most one row per group is the actual main event (``y == 1``).
A group without a positive means the real main event was outside the candidate set
("other").  Rows of a group must be **contiguous**; all group operations below rely on
that so they can be vectorised with :func:`numpy.add.reduceat` /
:func:`numpy.maximum.reduceat` instead of Python loops or pandas ``groupby``.

This module provides:

* :class:`GroupIndex` - run-length description of the ``groups`` array (validated contiguity).
* :func:`group_softmax` - numerically stable per-group softmax with an optional outside option.
* :func:`positive_rows` - index of the positive row of each group (``-1`` if none).
* :func:`as_float_frame` / :func:`align_matrix` - input coercion and column alignment.
* :func:`validate_choice_data` - checks for ``(X, y, groups, offset, weight)``.
* :class:`ChoiceModel` - the abstract base every model implements.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..errors import DataValidationError, ModelError, NotTrainedError
from ..logging_setup import get_logger

log = get_logger(__name__)

COMPONENT = "model"


# --------------------------------------------------------------------------------------------
# groups
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GroupIndex:
    """Run-length encoding of a contiguous ``groups`` array.

    Attributes
    ----------
    starts:    index of the first row of each group (int64, length G)
    sizes:     number of rows per group (int64, length G)
    row_group: position (0..G-1) of each row's group (int64, length n)
    ids:       the original group id of each group, in order of first appearance
    """

    starts: np.ndarray
    sizes: np.ndarray
    row_group: np.ndarray
    ids: np.ndarray

    @property
    def n_groups(self) -> int:
        return int(len(self.starts))

    @property
    def n_rows(self) -> int:
        return int(len(self.row_group))

    @classmethod
    def from_groups(cls, groups: Any, *, n_rows: int | None = None, what: str = "groups") -> "GroupIndex":
        """Build the index; raises :class:`DataValidationError` if a group is not contiguous."""
        g = np.asarray(groups)
        if g.ndim != 1:
            raise DataValidationError(
                f"{what} must be one-dimensional, got shape {g.shape}", component=COMPONENT,
                hint="Pass one group id per row.")
        if n_rows is not None and len(g) != n_rows:
            raise DataValidationError(
                f"{what} has {len(g)} entries but the feature matrix has {n_rows} rows", component=COMPONENT,
                hint="X, y, groups (and offset/weight) must be row-aligned.")
        if len(g) == 0:
            raise DataValidationError(f"{what} is empty", component=COMPONENT,
                                      hint="There are no candidate rows to fit or score.")
        if g.dtype.kind == "f" and np.isnan(g).any():
            raise DataValidationError(f"{what} contains NaN", component=COMPONENT, hint="Every row needs a group id.")
        change = g[1:] != g[:-1]
        starts = np.concatenate(([0], np.flatnonzero(change) + 1)).astype(np.int64)
        ids = g[starts]
        if len(pd.unique(ids)) != len(ids):
            dup = pd.Series(ids).value_counts()
            bad = dup[dup > 1].index[:5].tolist()
            raise DataValidationError(
                f"{what} are not contiguous: group id(s) {bad} appear in more than one block of rows",
                component=COMPONENT,
                hint="Sort the rows by group (stable sort) before fitting/scoring.")
        sizes = np.diff(np.append(starts, len(g))).astype(np.int64)
        row_group = np.repeat(np.arange(len(starts), dtype=np.int64), sizes)
        return cls(starts=starts, sizes=sizes, row_group=row_group, ids=ids)


def group_softmax(u: np.ndarray, gi: GroupIndex, alpha: float | np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stable per-group softmax, optionally with an outside option of utility ``alpha``.

    ``P(j|g) = exp(u_j) / (exp(alpha) + sum_k exp(u_k))``; without ``alpha`` the outside option is
    absent (``p_other = 0``).  ``u`` may be 1-D (n,) or 2-D (n, S) for S parameter samples; ``alpha``
    is a scalar or shape (G,) for 1-D ``u``, and a scalar, shape (S,) or (G, S) for 2-D ``u``.

    Returns ``(p_rows, p_other, lse)`` where ``lse`` is the per-group log normaliser.
    """
    u = np.asarray(u, dtype=float)
    m = np.maximum.reduceat(u, gi.starts, axis=0)
    if alpha is not None:
        a = np.asarray(alpha, dtype=float)
        if u.ndim == 2 and a.ndim == 1:
            a = a[None, :]          # one outside utility per parameter sample
        a = np.broadcast_to(a, m.shape)
        m = np.maximum(m, a)
    e = np.exp(u - m[gi.row_group])
    s = np.add.reduceat(e, gi.starts, axis=0)
    if alpha is not None:
        eo = np.exp(a - m)
        s = s + eo
        p_other = eo / s
    else:
        p_other = np.zeros_like(s)
    p = e / s[gi.row_group]
    lse = m + np.log(s)
    return p, p_other, lse


def positive_rows(y: np.ndarray, gi: GroupIndex) -> np.ndarray:
    """Row index of the positive of each group, ``-1`` where the group has none.

    Raises :class:`DataValidationError` if a group has more than one positive.
    """
    y = np.asarray(y)
    counts = np.add.reduceat(y.astype(np.int64), gi.starts)
    if (counts > 1).any():
        bad = gi.ids[np.flatnonzero(counts > 1)[:5]].tolist()
        raise DataValidationError(
            f"{int((counts > 1).sum())} group(s) have more than one positive row (e.g. {bad})",
            component=COMPONENT, hint="Each choice set may contain at most one actual main event.")
    pos = np.full(gi.n_groups, -1, dtype=np.int64)
    rows = np.flatnonzero(y == 1)
    pos[gi.row_group[rows]] = rows
    return pos


# --------------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------------
def as_float_frame(X: Any, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Coerce ``X`` to a float64 DataFrame (bools -> 0/1, +-inf -> NaN).

    Non-numeric columns raise :class:`DataValidationError`.  A bare ndarray gets the names
    ``columns`` (if given and the width matches) or ``x0..x{p-1}``.
    """
    if isinstance(X, pd.DataFrame):
        df = X
    else:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise DataValidationError(f"feature matrix must be 2-D, got shape {arr.shape}", component=COMPONENT,
                                      hint="Pass a DataFrame with one column per feature.")
        names = list(columns) if columns is not None and len(columns) == arr.shape[1] else \
            [f"x{i}" for i in range(arr.shape[1])]
        df = pd.DataFrame(arr, columns=names)
    if len(set(map(str, df.columns))) != df.shape[1]:
        raise DataValidationError("duplicate feature column names", component=COMPONENT,
                                  hint="Feature names must be unique.")
    # object/string columns holding numbers (e.g. built from lists with None, Decimal from a DB driver) are
    # accepted if every non-missing value converts; genuine text still raises below
    # (datetimes / categoricals are not converted: they stay non-numeric and raise)
    obj = [c for c in df.columns if df[c].dtype == object or isinstance(df[c].dtype, pd.StringDtype)]
    if obj:
        conv = {}
        for c in obj:
            try:
                conv[c] = pd.to_numeric(df[c], errors="raise")
            except (TypeError, ValueError):
                continue
        if conv:
            df = pd.DataFrame({c: conv[c] if c in conv else df[c] for c in df.columns}, index=df.index)
    bad = [c for c in df.columns if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))]
    if bad:
        raise DataValidationError(
            f"non-numeric feature column(s): {bad[:10]}", component=COMPONENT,
            hint="Models take numeric features only; drop id/name/division columns before fitting.")
    values = df.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return pd.DataFrame(values, columns=[str(c) for c in df.columns], index=df.index)


def align_matrix(X: Any, feature_names: Sequence[str], *, model: str = "model") -> np.ndarray:
    """Return a float64 matrix whose columns follow ``feature_names`` (training order).

    Missing columns become NaN (with a warning); extra columns are ignored.
    """
    if not isinstance(X, pd.DataFrame):
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(feature_names):
            raise DataValidationError(
                f"{model}: expected a matrix with {len(feature_names)} columns, got shape {arr.shape}",
                component=COMPONENT, hint="Pass a DataFrame with the training feature names.")
        out = arr.astype(np.float64, copy=True)
        out[~np.isfinite(out)] = np.nan
        return out
    if not all(isinstance(c, str) for c in X.columns):
        # training names were stringified by as_float_frame (e.g. integer column labels 0..p-1)
        X = X.set_axis([str(c) for c in X.columns], axis=1)
    missing = [c for c in feature_names if c not in X.columns]
    if missing:
        if len(missing) == len(feature_names):
            raise DataValidationError(
                f"{model}: none of the {len(feature_names)} training features are present", component=COMPONENT,
                hint="The feature set changed since training; retrain the model.")
        log.warning("%s: %d training feature(s) missing at scoring time, treated as unknown: %s",
                    model, len(missing), missing[:10])
    df = X.reindex(columns=list(feature_names))
    return as_float_frame(df).to_numpy()


@dataclass
class ChoiceData:
    """Validated training inputs."""

    X: pd.DataFrame
    y: np.ndarray
    gi: GroupIndex
    offset: np.ndarray
    weight: np.ndarray           # per row
    group_weight: np.ndarray     # per group
    pos: np.ndarray              # positive row per group (-1 = none)


def validate_choice_data(X: Any, y: Any, groups: Any, offset: Any = None, weight: Any = None,
                         *, model: str = "model", require_positive: bool = True) -> ChoiceData:
    """Coerce and check training inputs; raises :class:`DataValidationError` on problems."""
    Xf = as_float_frame(X)
    n = len(Xf)
    yv = np.asarray(y)
    if yv.shape != (n,):
        raise DataValidationError(f"{model}: y has shape {yv.shape}, expected ({n},)", component=COMPONENT,
                                  hint="One 0/1 label per row.")
    if yv.dtype.kind == "f" and np.isnan(yv).any():
        raise DataValidationError(f"{model}: y contains NaN", component=COMPONENT, hint="Labels must be 0 or 1.")
    if not np.isin(yv, (0, 1)).all():
        raise DataValidationError(f"{model}: y must contain only 0/1, found {np.unique(yv)[:10].tolist()}",
                                  component=COMPONENT, hint="Labels must be 0 or 1.")
    yv = yv.astype(np.int64)
    gi = GroupIndex.from_groups(groups, n_rows=n)
    pos = positive_rows(yv, gi)
    if require_positive and not (pos >= 0).any():
        raise DataValidationError(f"{model}: no positive rows in the training data", component=COMPONENT,
                                  hint="At least one group must contain its actual main event.")
    if offset is None:
        off = np.zeros(n)
    else:
        off = np.asarray(offset, dtype=np.float64).reshape(-1)
        if off.shape != (n,) or not np.isfinite(off).all():
            raise DataValidationError(f"{model}: offset must be {n} finite values", component=COMPONENT,
                                      hint="offset = ln(1/q) of the negative-sampling probability; 0 when unsampled.")
    if weight is None:
        w = np.ones(n)
    else:
        w = np.asarray(weight, dtype=np.float64).reshape(-1)
        if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any():
            raise DataValidationError(f"{model}: weight must be {n} finite non-negative values", component=COMPONENT,
                                      hint="Use one (group) weight per row.")
    wmin = np.minimum.reduceat(w, gi.starts)
    wmax = np.maximum.reduceat(w, gi.starts)
    if not np.allclose(wmin, wmax, rtol=1e-6, atol=1e-12):
        log.warning("%s: weights vary within some groups; using the group mean as the group weight", model)
        gw = np.add.reduceat(w, gi.starts) / gi.sizes
        w = gw[gi.row_group]
    else:
        gw = w[gi.starts].copy()
    if gw.sum() <= 0:
        raise DataValidationError(f"{model}: all group weights are zero", component=COMPONENT,
                                  hint="At least one group needs a positive weight.")
    return ChoiceData(X=Xf, y=yv, gi=gi, offset=off, weight=w, group_weight=gw, pos=pos)


def aggregate_columns(values: np.ndarray, parents: Sequence[str], features: Sequence[str]) -> np.ndarray:
    """Sum the columns of ``values`` (n, p_out) into ``features`` according to ``parents`` (len p_out)."""
    idx = {f: i for i, f in enumerate(features)}
    A = np.zeros((len(parents), len(features)))
    for j, p in enumerate(parents):
        A[j, idx[p]] = 1.0
    return values @ A


def importance_frame(features: Sequence[str], importance: np.ndarray, method: str,
                     normalise: bool = True) -> pd.DataFrame:
    """Standard ``feature, importance, method`` frame, sorted descending (shares summing to 1 if ``normalise``)."""
    imp = np.asarray(importance, dtype=float)
    imp = np.where(np.isfinite(imp), imp, 0.0)
    if normalise and imp.sum() > 0:
        imp = imp / imp.sum()
    df = pd.DataFrame({"feature": list(features), "importance": imp, "method": method})
    return df.sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)


SMALL_DATA_ROWS = 20_000


def resolve_threads(n_jobs: int | None, n_rows: int) -> int:
    """Thread count for OpenMP libraries (LightGBM / XGBoost).

    ``n_jobs > 0`` is used as given.  ``None``/``0``/negative = automatic: 1 thread for small data (thread
    start-up and OpenMP spin-waiting dominate there, and are pathological on a busy machine) and
    otherwise half the logical CPUs (~ the physical cores), capped at 8.
    """
    if n_jobs is not None and n_jobs > 0:
        return int(n_jobs)
    if n_rows < SMALL_DATA_ROWS:
        return 1
    return max(1, min(8, (os.cpu_count() or 2) // 2))


# --------------------------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------------------------
class ChoiceModel(ABC):
    """Abstract choice model: learns a utility ``score(X)``; higher = more likely to headline.

    Subclasses set ``name`` and implement :meth:`fit`, :meth:`score` and :meth:`feature_importance`.
    :meth:`predict_proba` turns scores into within-group probabilities (no outside option unless a
    subclass, e.g. :class:`~ufcpredictor.models.clogit.ConditionalLogit`, models one); use
    :class:`~ufcpredictor.models.calibration.SoftmaxCalibrator` to calibrate arbitrary scores.
    """

    name: str = "choice_model"

    def __init__(self) -> None:
        self.feature_names_: list[str] | None = None
        self.fit_info_: dict[str, Any] = {}

    # -- API -------------------------------------------------------------------------------
    @abstractmethod
    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None
            ) -> "ChoiceModel":
        """Fit on choice sets; returns ``self``."""

    @abstractmethod
    def score(self, X) -> np.ndarray:
        """Utility per row (finite for every row, NaN features allowed)."""

    @abstractmethod
    def feature_importance(self) -> pd.DataFrame:
        """Columns ``feature, importance, method`` (importance shares sum to 1), sorted descending."""

    def contributions(self, X) -> pd.DataFrame | None:
        """Per-row additive feature contributions to :meth:`score` (columns = original features), or None."""
        return None

    def predict_proba(self, X, groups, offset=None) -> tuple[np.ndarray, np.ndarray]:
        """Uncalibrated within-group softmax of the scores; ``p_other`` is 0 for models without an outside option."""
        s = self.score(X)
        if offset is not None:
            s = s + np.asarray(offset, dtype=float)
        gi = GroupIndex.from_groups(groups, n_rows=len(s))
        p, po, _ = group_softmax(s, gi)
        return p, po

    def get_params(self) -> dict[str, Any]:
        """Constructor parameters (for metadata / reproducibility)."""
        return dict(getattr(self, "params", {}))

    # -- helpers ---------------------------------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return self.feature_names_ is not None

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise NotTrainedError(f"{self.name}: model is not fitted", component=COMPONENT)

    def _matrix(self, X) -> np.ndarray:
        self._check_fitted()
        return align_matrix(X, self.feature_names_, model=self.name)

    @staticmethod
    def _finite(s: np.ndarray, name: str) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64).reshape(-1)
        if not np.isfinite(s).all():
            raise ModelError(f"{name}: produced non-finite scores for {int((~np.isfinite(s)).sum())} row(s)",
                             hint="Check the features for extreme values; retrain the model.")
        return s

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({p})"
