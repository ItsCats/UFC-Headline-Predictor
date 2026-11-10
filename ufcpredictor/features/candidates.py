"""Candidate retrieval (stage A) and candidate-matchup generation.

Scoring every possible pairing of ~900 active fighters (~400k pairs) per event is
neither necessary nor tractable, so the system works in two stages:

* **Stage A** - a fighter-level logistic regression estimates how "headliner-like" each
  fighter is for this event (champion status, rank, popularity, headlining history,
  activity, host country, booking conflicts ...). It is trained on past events only.
* **Pair generation** - the top-K fighters of each division plus the overall top-G
  (for champion-vs-champion / cross-division superfights) are paired. Champions are
  always included in their division.

The share of historical main events captured by this candidate set ("candidate recall")
is measured in the backtest and reported; anything outside it is the explicit
"other" outcome of the matchup model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import ModelConfig
from ..ingest.normalize import DIVISION_INDEX


class FighterScorer:
    """Stage-A retrieval model (logistic regression on fighter rows)."""

    def __init__(self, C: float = 0.3):
        self.C = C
        self.pipe = None
        self.columns: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "FighterScorer":
        self.columns = [c for c in X.columns if X[c].notna().any()]
        self.pipe = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=3000),
        )
        Xc = X[self.columns].clip(-1e6, 1e6)
        self.pipe.fit(Xc, y, logisticregression__sample_weight=sample_weight)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipe is None:
            raise RuntimeError("FighterScorer not fitted")
        Xc = X.reindex(columns=self.columns).clip(-1e6, 1e6)
        return self.pipe.decision_function(Xc)

    def coefficients(self) -> pd.Series:
        lr = self.pipe[-1]
        imp = self.pipe[0]
        names = list(self.columns) + [f"missing:{self.columns[i]}" for i in imp.indicator_.features_] if imp.indicator_ is not None else list(self.columns)
        return pd.Series(lr.coef_[0], index=names[: len(lr.coef_[0])])


def generate_pairs(ff: pd.DataFrame, scores: np.ndarray, cfg: ModelConfig, max_pairs: int | None = None,
                   forced: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Return an (n, 2) int array of row-index pairs (i < j) into ``ff``.

    Per division: every "anchor" (top ``per_division_k`` by stage-A score, plus champions) is paired with every
    "opponent" (top ``per_division_k2``). Across adjacent divisions of the same gender (moves up/down, superfights,
    catch-weight headliners): top ``cross_k1`` of one division x top ``cross_k2`` of the other.
    Optionally capped to the ``max_pairs`` pairs with the highest prior score s_i + s_j (champion pairs always kept).
    ``forced`` pairs are always included and never capped. When None, the pairs the rankings list against each
    other for this event (``builder.listed_pairs``: the 'next fight' columns) are used.
    """
    n = len(ff)
    if n < 2:
        return np.zeros((0, 2), dtype=int)
    scores = np.asarray(scores, dtype=float)
    div = ff["division"].to_numpy(dtype=object)
    champ = (ff["is_champion"].to_numpy() + ff["is_interim"].to_numpy()) > 0
    ranked_by_div: dict[str, list[int]] = {}
    for d in pd.unique(div):
        if isinstance(d, str):
            idx = np.where(div == d)[0]
            ranked_by_div[d] = [int(i) for i in idx[np.argsort(-scores[idx], kind="stable")]]
    pairs: set[tuple[int, int]] = set()

    def add(i: int, j: int) -> None:
        if i != j:
            pairs.add((i, j) if i < j else (j, i))

    for d, order in ranked_by_div.items():
        champs_d = [i for i in order if champ[i]]
        anchors = list(dict.fromkeys(order[: cfg.per_division_k] + champs_d))
        opponents = list(dict.fromkeys(order[: cfg.per_division_k2] + champs_d))
        for a in anchors:
            for o in opponents:
                add(a, o)
    by_gender = {False: sorted((d for d in ranked_by_div if not d.startswith("Women's")), key=lambda d: DIVISION_INDEX[d]),
                 True: sorted((d for d in ranked_by_div if d.startswith("Women's")), key=lambda d: DIVISION_INDEX[d])}
    for divs in by_gender.values():
        for d1, d2 in zip(divs, divs[1:]):
            if DIVISION_INDEX[d2] - DIVISION_INDEX[d1] != 1:
                continue
            o1, o2 = ranked_by_div[d1], ranked_by_div[d2]
            top1_a = list(dict.fromkeys(o1[: cfg.cross_k1] + [i for i in o1 if champ[i]]))
            top2_a = list(dict.fromkeys(o2[: cfg.cross_k1] + [i for i in o2 if champ[i]]))
            for a in top1_a:
                for b in o2[: cfg.cross_k2]:
                    add(a, b)
            for a in top2_a:
                for b in o1[: cfg.cross_k2]:
                    add(a, b)
    if forced is None:
        from .builder import listed_pairs

        forced = listed_pairs(ff)
    must = {(min(i, j), max(i, j)) for i, j in forced if i != j and 0 <= i < n and 0 <= j < n}
    arr = np.array(sorted(pairs - must), dtype=int).reshape(-1, 2)
    if max_pairs and len(arr) > max(0, max_pairs - len(must)):
        prior = scores[arr[:, 0]] + scores[arr[:, 1]]
        keep_champ = champ[arr[:, 0]] | champ[arr[:, 1]]
        order = np.argsort(-(prior + np.where(keep_champ, 1e6, 0.0)), kind="stable")[:max(0, max_pairs - len(must))]
        arr = arr[np.sort(order)]
    if must:
        arr = np.array(sorted(set(map(tuple, arr.tolist())) | must), dtype=int).reshape(-1, 2)
    return arr
