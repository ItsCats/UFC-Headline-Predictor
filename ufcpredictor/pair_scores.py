"""MatchCast's view of a pairing, as an input of CardCast (CardCast 6.5).

CardCast learns from about 2,000 main events; MatchCast learns from every bout which two fighters the UFC books next.
For a prediction made at a cutoff T this module gives, for each candidate pairing (a, b),

    mc_mean = ln((P(a's next opponent is b) + P(b's next opponent is a)) / 2)      mc_min = ln(the smaller of the two)

with MatchCast's calibrated probabilities over each fighter's full candidate list at T (booking headlines included).
Only bookings already listed at T make a fighter unavailable; two fighters listed against each other get 0 (certain).

Point in time: a cutoff in year Y is scored by the model of year Y, trained on bouts that took place before 1 January Y
(``year_models``; stored in ``matchcast_by_year.joblib`` and fitted again only when the data before that day changed).
Live predictions use the current year's model, so training rows and live rows come from the same recipe. Backtest: 30 days
ahead the real main event is among the top five 45% of the time instead of 38% (docs/METHODOLOGY.md section 14).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from . import matchcast as M
from .config import get_settings
from .logging_setup import get_logger

log = get_logger("pair_scores")

COLUMNS = ["mc_mean", "mc_min"]
KIND = "lgbm"                    # the scorer of the year models (the blend's main part; fast on long candidate lists)
FIRST_YEAR = 2013                # MatchCast's examples start in 2011: one year to train on, one to calibrate
FLOOR = 1e-5
MIN_TRAIN, MIN_CALIB = 20, 5     # positives needed to fit a year's model (as in the MatchCast backtest)
PARALLEL_FROM = 400              # prediction problems from which the store is scored in several processes
MAX_WORKERS = 4


# ----------------------------------------------------------------------------------------------- the year models
def _path() -> Path:
    return get_settings().models_dir / "matchcast_by_year.joblib"


def _recipe() -> str:
    """The inputs and settings a stored model needs from the running code."""
    return hashlib.sha1("|".join(map(str, [M.MODEL_VERSION, KIND, *M.FEATURES, *M.SIGNALS])).encode()).hexdigest()[:16]


def _key(year: int) -> str:
    """Changes when anything a year's model learned from changes: the recipe, or the data before 1 January."""
    day = f"{year}-01-01"
    parts = [_recipe()]
    for sql in ("SELECT COUNT(*) n, SUM(length(COALESCE(winner_id,''))) w FROM bouts JOIN events USING(event_id) WHERE date < ?",
                "SELECT COUNT(*) n, 0 w FROM fightmatrix_ranks WHERE event_date < ?",
                "SELECT COUNT(*) n, 0 w FROM rankings_snapshots WHERE published_at < ?",
                "SELECT COUNT(*) n, 0 w FROM news_headlines WHERE published < ?",
                "SELECT COUNT(*) n, 0 w FROM bout_cancellations WHERE visible_from < ?",
                "SELECT COUNT(*) n, 0 w FROM roster_history WHERE snapshot_date < ?"):
        r = db.query(sql, (day,))[0]
        parts.append(f"{r['n']}/{r['w']}")
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _read() -> dict[int, dict[str, Any]]:
    """{year: {"key", "recipe", "model"}} of the stored models that fit the running code."""
    import joblib

    try:
        stored = joblib.load(_path()) if _path().exists() else {}
        return {y: r for y, r in stored.items() if r.get("recipe") == _recipe()}
    except Exception as exc:       # an unreadable file is only a cache miss
        log.warning("stored year models unreadable: %s", exc)
        return {}


def year_models(data: M.MatchCastData, force: bool = False,
                progress: Callable[[float, str], None] | None = None) -> dict[int, M.MatchCastModel]:
    """{year: MatchCast model for cutoffs in that year}; fits the missing or outdated ones and stores them."""
    import joblib

    from datetime import date

    progress = progress or (lambda p, m: None)
    stored = {} if force else _read()
    keys = {y: _key(y) for y in range(FIRST_YEAR, date.today().year + 1)}
    todo = [y for y, k in keys.items() if stored.get(y, {}).get("key") != k]
    if todo:
        cs, _ = M.historical_examples(data, progress=lambda p, m: progress(0.4 * p, m))
        year = cs.groups["cutoff"].str[:4].astype(int).reindex(cs.group).to_numpy()
        bout = cs.groups["bout_date"].reindex(cs.group).to_numpy(dtype=object)
        for i, y in enumerate(todo):
            progress(0.4 + 0.6 * i / len(todo), f"MatchCast as of {y}")
            known = bout < f"{y}-01-01"
            tr, ca = M._subset(cs, known & (year <= y - 2)), M._subset(cs, known & (year == y - 1))
            ok = int(tr.y.sum()) >= MIN_TRAIN and int(ca.y.sum()) >= MIN_CALIB
            stored[y] = {"key": keys[y], "recipe": _recipe(), "model": M.MatchCastModel(KIND).fit(tr, ca) if ok else None}
        get_settings().models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({y: stored[y] for y in keys}, _path())
        log.info("fitted %d MatchCast year model(s)", len(todo))
    return {y: stored[y]["model"] for y in keys if stored[y]["model"] is not None}


# ----------------------------------------------------------------------------------------------- scoring
class PairScorer:
    def __init__(self, data: M.MatchCastData, models: dict[int, M.MatchCastModel]):
        self.data, self.models = data, models

    def model_for(self, cutoff: str) -> M.MatchCastModel | None:
        """The model of the cutoff's year, else the latest earlier one (it saw nothing later either)."""
        years = [y for y in self.models if y <= int(cutoff[:4])]
        return self.models[max(years)] if years else None

    def scores(self, cutoff: str, f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
        """(n, 2) COLUMNS of the pairs at the cutoff; NaN when there is no model that early."""
        m = self.model_for(cutoff)
        if m is None or not len(f1):
            return np.full((len(f1), 2), np.nan)
        d = self.data
        ff = d.frame(cutoff)
        booked = d.listings.booked_at(cutoff, d.last_bout)
        anchors = [f for f in dict.fromkeys([*f1, *f2]) if f in ff.index and f not in booked]
        cs = M.build_sets(d, cutoff, anchors, set(booked)) if anchors else None
        lp: dict[tuple[str, str], float] = {}
        if cs is not None:
            p, _ = m.predict(cs.X, cs.group)
            lp = dict(zip(zip(cs.anchor, cs.cand), np.log(np.clip(p, FLOOR, 1.0)).tolist()))
        lo = math.log(FLOOR)
        u = np.array([lp.get((a, b), lo) for a, b in zip(f1, f2)])
        v = np.array([lp.get((b, a), lo) for a, b in zip(f1, f2)])
        listed = np.array([booked.get(a) == b or booked.get(b) == a for a, b in zip(f1, f2)], dtype=bool)
        u[listed] = v[listed] = 0.0
        return np.column_stack([np.log((np.exp(u) + np.exp(v)) / 2), np.minimum(u, v)])


def live_scorer(ctx) -> PairScorer | None:
    """The scorer for live predictions; None while no year model is stored (the headliner model was never trained)."""
    models = {y: r["model"] for y, r in _read().items() if r["model"] is not None}
    return PairScorer(M.MatchCastData(ctx), models) if models else None


_LIVE: dict[int, PairScorer | None] = {}


def add_live(P: pd.DataFrame, cutoff: str, ctx) -> pd.DataFrame:
    """The pair frame of a live prediction with COLUMNS added: NaN without a scorer, or when scoring fails (the
    headliner prediction then does without them instead of stopping the daily run)."""
    S = np.full((len(P), 2), np.nan)
    try:
        if id(ctx) not in _LIVE:
            _LIVE.clear()
            _LIVE[id(ctx)] = live_scorer(ctx)
        if _LIVE[id(ctx)] is not None:
            S = _LIVE[id(ctx)].scores(cutoff, P["fighter1_id"].to_numpy(dtype=object), P["fighter2_id"].to_numpy(dtype=object))
    except Exception as exc:
        log.error("MatchCast's pair scores failed, predicting without them: %s", exc, exc_info=True)
    return P.assign(**{c: S[:, j] for j, c in enumerate(COLUMNS)})


# ----------------------------------------------------------------------------------------------- the feature store
_WORKER: dict[str, PairScorer] = {}


def _start_worker(data_dir: str) -> None:
    from . import config

    config.configure(data_dir=Path(data_dir))
    _WORKER["s"] = PairScorer(M.MatchCastData(), {y: r["model"] for y, r in _read().items() if r["model"] is not None})


def _score_problems(root: str, year: int, problems: list[tuple[int, str]], scorer: PairScorer | None = None
                    ) -> tuple[int, np.ndarray, np.ndarray]:
    """(year, row numbers, scores) of some prediction problems (gid, cutoff) of a year's full file."""
    s = scorer or _WORKER["s"]
    with np.load(Path(root) / f"full_{year}.npz", allow_pickle=True) as z:
        g, f1, f2 = z["group"], z["f1"], z["f2"]
    rows, out = [], []
    for gid, cutoff in problems:
        k = np.flatnonzero(g == gid)
        rows.append(k)
        out.append(s.scores(cutoff, f1[k], f2[k]))
    return year, np.concatenate(rows), np.concatenate(out)


def add_to_store(root: Path, groups: list[dict], ctx, progress: Callable[[float, str], None] | None = None) -> list[str]:
    """Write ``mc_{year}.npz`` (COLUMNS of every row of ``full_{year}.npz``) for a freshly built feature store."""
    progress = progress or (lambda p, m: None)
    data = M.MatchCastData(ctx)
    models = year_models(data, progress=lambda p, m: progress(0.4 * p, m))
    by_year: dict[int, list[tuple[int, str]]] = {}
    for r in groups:
        by_year.setdefault(int(r["year"]), []).append((int(r["gid"]), r["cutoff"]))
    jobs = [(str(root), y, ps[i::k]) for y, ps in by_year.items() for k in [max(1, len(ps) // 40)] for i in range(k)]
    S: dict[int, np.ndarray] = {}

    def keep(res: tuple[int, np.ndarray, np.ndarray], done: int) -> None:
        y, rows, v = res
        if y not in S:
            with np.load(root / f"full_{y}.npz", allow_pickle=True) as z:
                S[y] = np.full((len(z["group"]), 2), np.nan, dtype=np.float32)
        S[y][rows] = v
        progress(0.4 + 0.6 * done / len(jobs), f"MatchCast's view of the pairings ({done}/{len(jobs)})")

    workers = min(MAX_WORKERS, os.cpu_count() or 1)
    if len(groups) >= PARALLEL_FROM and workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        # fresh processes (spawn), one numerical thread each: forking after LightGBM has used its threads can hang
        old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        os.environ.update({k: "1" for k in old})
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_start_worker,
                                     initargs=(str(get_settings().data_dir),)) as pool:
                for n, f in enumerate(as_completed([pool.submit(_score_problems, *j) for j in jobs]), 1):
                    keep(f.result(), n)
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    else:
        scorer = PairScorer(data, models)
        for n, j in enumerate(jobs, 1):
            keep(_score_problems(*j, scorer), n)
    for y, v in S.items():
        np.savez(root / f"mc_{y}.npz", S=v)
    return list(COLUMNS)
