"""Choice-model library (pure numerics: no database or network access).

See docs/CONTRACTS.md section 5.  Typical use::

    m = ConditionalLogit(l2=1.0).fit(X_train, y_train, groups_train, offset=offset_train)
    cal = SoftmaxCalibrator().fit(m.score(X_cal), y_cal, groups_cal)
    p_rows, p_other = cal.transform(m.score(X_test), groups_test)
    metrics = evaluate_choice(p_rows, p_other, y_test, groups_test)
"""
from __future__ import annotations

from typing import Any

from .base import ChoiceModel, GroupIndex, group_softmax, positive_rows
from .baselines import EloBaseline, RankHeuristic
from .calibration import SoftmaxCalibrator
from .clogit import ConditionalLogit
from .ensemble import LinearPool
from .gbm import LGBMBinary, LGBMRanker, XGBRanker
from .metrics import (RELIABILITY_EDGES, evaluate_choice, evaluate_fighters, expected_calibration_error,
                      fighter_marginals, reliability_bins)
from .preprocess import LinearPreprocessor
from .registry import FORMAT_VERSION, load_model, read_metadata, save_model
from .sk_models import BinaryLogistic, RandomForestChoice

#: model name -> class (the ``name`` attribute of each class)
MODEL_CLASSES: dict[str, type[ChoiceModel]] = {
    cls.name: cls for cls in (ConditionalLogit, BinaryLogistic, RandomForestChoice, LGBMRanker, LGBMBinary,
                              XGBRanker, RankHeuristic, EloBaseline)
}


def make_model(name: str, **params: Any) -> ChoiceModel:
    """Instantiate a model by its ``name`` (see :data:`MODEL_CLASSES`)."""
    try:
        cls = MODEL_CLASSES[name]
    except KeyError:
        from ..errors import ModelError
        raise ModelError(f"unknown model {name!r}", hint=f"Choose one of {sorted(MODEL_CLASSES)}.") from None
    return cls(**params)


__all__ = [
    "ChoiceModel", "GroupIndex", "group_softmax", "positive_rows", "LinearPreprocessor",
    "ConditionalLogit", "BinaryLogistic", "RandomForestChoice", "LGBMRanker", "LGBMBinary", "XGBRanker",
    "RankHeuristic", "EloBaseline", "SoftmaxCalibrator", "LinearPool",
    "evaluate_choice", "fighter_marginals", "evaluate_fighters", "reliability_bins", "expected_calibration_error",
    "RELIABILITY_EDGES", "save_model", "load_model", "read_metadata", "FORMAT_VERSION",
    "MODEL_CLASSES", "make_model",
]
