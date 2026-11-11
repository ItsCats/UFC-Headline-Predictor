"""Production training: the exact procedure evaluated by the backtest, applied to all data.

1. validate the dataset (refuses to train on empty / corrupted data);
2. build (or load cached) point-in-time problems;
3. fit every model on events older than one year, fit calibrators + ensemble weights on
   the most recent year, then refit the base models on everything;
4. fit the stage-A retrieval model on all fighter rows;
5. save one bundle (joblib + JSON metadata) used by the predictor.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from .backtest import BASELINES, _fit, _merge, _subset, load_report, model_factories, n_trees
from .config import get_settings
from .errors import InsufficientDataError, NotTrainedError
from .features.candidates import FighterScorer
from .features.dataset import build, train_horizons
from .ingest.validate import assert_trainable
from .logging_setup import get_logger
from .models.calibration import SoftmaxCalibrator
from .models.ensemble import LinearPool
from .models.registry import load_model, save_model

log = get_logger("training")
BUNDLE_NAME = "production_bundle.joblib"


def bundle_path():
    return get_settings().models_dir / BUNDLE_NAME


def train_production(progress: Callable[[float, str], None] | None = None, quick: bool = False) -> dict[str, Any]:
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    cfg = get_settings().model
    t0 = time.time()
    progress(0.0, "Validating dataset")
    validation = assert_trainable()
    store = build(cfg=cfg, progress=lambda p, m: progress(0.05 + 0.45 * p, m))
    G = store.groups
    G = G[G["horizon"].isin(train_horizons(cfg))]      # evaluation-only horizons are not trained on
    cols = store.columns
    last = pd.Timestamp(G["event_date"].max())
    b_cal = (last - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    g_tr = G[G["event_date"] < b_cal]["gid"].to_numpy()
    g_cal = G[G["event_date"] >= b_cal]["gid"].to_numpy()
    if len(g_tr) < 150 or len(g_cal) < 30:
        raise InsufficientDataError(f"Not enough events to train: {len(g_tr)} training / {len(g_cal)} calibration problems.")
    years = store.years
    tr = _subset(store.load(years, "train"), g_tr)
    cal = _subset(store.load(years[-3:], "full"), g_cal)
    cal_train = _subset(store.load(years[-3:], "train"), g_cal)
    Xcal = pd.DataFrame(cal["X"], columns=cols)
    weight = 1.0 / len(train_horizons(cfg))
    report = load_report()
    selected = report["selected_model"] if report else None
    factories = model_factories(quick)
    models, calibrators, cal_probs = {}, {}, {}
    for i, (name, fac) in enumerate(factories.items()):
        progress(0.5 + 0.4 * i / len(factories), f"Training {name}")
        try:
            m1 = _fit(name, fac, tr, cols, cal, weight)
            calib = SoftmaxCalibrator().fit(m1.score(Xcal), cal["y"].astype(int), cal["group"])
            cal_probs[name] = calib.transform(m1.score(Xcal), cal["group"])
            m2 = m1 if name in BASELINES else _fit(name, fac, _merge(tr, cal_train), cols, cal, weight,
                                                   fixed_trees=n_trees(m1))
            models[name], calibrators[name] = m2, calib
        except Exception as exc:
            log.error("production model %s failed: %s", name, exc, exc_info=True)
    learned = [n for n in models if n not in BASELINES]
    if not learned:
        raise NotTrainedError("Every model failed to train - see the log for tracebacks.")
    pool = None
    if len(learned) >= 2:
        pool = LinearPool().fit([cal_probs[n] for n in learned], cal["y"].astype(int), cal["group"])
    if selected not in models and selected != "ensemble":
        selected = "ensemble" if pool is not None else learned[0]
    if selected == "ensemble" and pool is None:
        selected = learned[0]
    progress(0.92, "Training stage-A retrieval model")
    z = store.stage_a()
    scorer = FighterScorer().fit(pd.DataFrame(z["X"], columns=store.stage_a_columns), z["y"], z["w"])
    version = time.strftime("%Y%m%d-%H%M%S")
    meta = {
        "version": version, "trained_at": db.utcnow_iso(), "selected_model": selected, "models": list(models),
        "ensemble_members": learned, "ensemble_weights": None if pool is None else [float(w) for w in pool.weights_],
        "columns": cols, "stage_a_columns": store.stage_a_columns, "train_groups": int(len(g_tr)),
        "calib_groups": int(len(g_cal)), "calibration_window_start": b_cal, "last_event": str(last.date()),
        "feature_fingerprint": store.root.name, "config": asdict(cfg), "validation_ok": validation["ok"],
        "backtest_generated_at": report.get("generated_at") if report else None,
    }
    specialists = None
    if report and report.get("route_numbered"):
        progress(0.95, "Training numbered-event specialists")
        specialists = _train_specialists(G, tr, cal, cal_train, cols, weight, factories)
    meta["numbered_specialists"] = None if specialists is None else specialists["members"]
    bundle = {"models": models, "calibrators": calibrators, "pool": pool, "stage_a": scorer, "meta": meta,
              "specialists": specialists}
    save_model(bundle, bundle_path(), meta)
    with db.session() as conn:
        conn.execute("INSERT INTO model_runs(created_at, kind, model_version, status, config, summary, artifact_path) "
                     "VALUES (?,?,?,?,?,?,?)", (db.utcnow_iso(), "train", version, "succeeded",
                                               json.dumps(asdict(cfg), default=str), json.dumps(meta, default=str),
                                               str(bundle_path())))
    progress(1.0, f"Model {version} trained ({selected}) in {time.time() - t0:.0f}s")
    return meta


_bundle_cache: dict[str, Any] = {}


def load_bundle() -> dict[str, Any]:
    p = bundle_path()
    if not p.exists():
        raise NotTrainedError("No trained model found.")
    key = (str(p), p.stat().st_mtime)
    if _bundle_cache.get("key") != key:
        obj, meta = load_model(p)
        _bundle_cache.update({"key": key, "bundle": obj})
    return _bundle_cache["bundle"]


def _train_specialists(G, tr, cal, cal_train, cols, weight, factories) -> dict[str, Any] | None:
    """Numbered-event specialists (same recipe as the backtest's 'segmented' model)."""
    from .backtest import SPECIALIST_MODELS

    num = set(G.loc[G["event_type"] == "numbered", "gid"].tolist())
    sub = lambda d: _subset(d, np.array(sorted(num & set(np.unique(d["group"]).tolist()))))   # noqa: E731
    tr_n, cal_n, ct_n = sub(tr), sub(cal), sub(cal_train)
    if not tr_n or not cal_n:
        return None
    Xc = pd.DataFrame(cal_n["X"], columns=cols)
    models, calibs, cps = {}, {}, {}
    for name in SPECIALIST_MODELS:
        if name not in factories:
            continue
        try:
            m1 = _fit(name, factories[name], tr_n, cols, cal_n, weight)
            c = SoftmaxCalibrator().fit(m1.score(Xc), cal_n["y"].astype(int), cal_n["group"])
            cps[name] = c.transform(m1.score(Xc), cal_n["group"])
            models[name] = _fit(name, factories[name], _merge(tr_n, ct_n), cols, cal_n, weight, fixed_trees=n_trees(m1))
            calibs[name] = c
        except Exception as exc:
            log.error("numbered specialist %s failed: %s", name, exc, exc_info=True)
    if not models:
        return None
    members = list(models)
    pool = LinearPool().fit([cps[n] for n in members], cal_n["y"].astype(int), cal_n["group"]) if len(members) >= 2 else None
    return {"models": models, "calibrators": calibs, "pool": pool, "members": members}


def score_all(bundle: dict[str, Any], X: pd.DataFrame, groups: np.ndarray,
              event_type: str | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Calibrated probabilities from every model in the bundle (+ 'ensemble'); for numbered events also
    'segmented' (the numbered-event specialists) when the backtest showed they are better there."""
    out = {}
    spec = bundle.get("specialists")
    if spec and event_type == "numbered":
        sp = {}
        for name, m in spec["models"].items():
            try:
                sp[name] = spec["calibrators"][name].transform(m.score(X), groups)
            except Exception as exc:
                log.error("scoring with specialist %s failed: %s", name, exc, exc_info=True)
        if sp:
            out["segmented"] = (spec["pool"].combine([sp[n] for n in spec["members"]])
                                if spec.get("pool") is not None and all(n in sp for n in spec["members"])
                                else next(iter(sp.values())))
    for name, m in bundle["models"].items():
        try:
            out[name] = bundle["calibrators"][name].transform(m.score(X), groups)
        except Exception as exc:
            log.error("scoring with %s failed: %s", name, exc, exc_info=True)
    members = bundle["meta"]["ensemble_members"]
    if bundle.get("pool") is not None and all(n in out for n in members):
        out["ensemble"] = bundle["pool"].combine([out[n] for n in members])
    return out
