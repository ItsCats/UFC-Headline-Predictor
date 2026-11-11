"""Fight Simulator: any two fighters, each as they were in a chosen year, at a chosen venue, over 3 or 5 rounds.

The website has no server, so the simulation runs in the browser with the real fight-pick model:

* ``export_model`` writes the trained model in a portable form - the LightGBM trees (one tree list per class), the
  multinomial logistic regression (imputer medians, scaler, coefficients), the missing-value imputer, the blend
  weight and the round prior - plus the exact column order the model expects.
* ``fighter_snapshots`` writes, per fighter, the point-in-time side features as they stood at the end of every year
  the fighter fought in (and today for the current year), computed by the same code as the live picks.
* ``venues`` lists host cities (country, altitude, UFC Apex).

``frontend/src/lib/simModel.ts`` rebuilds the model's input row exactly like ``fight_picks.pair_matrix`` /
``Imputer`` / ``_swap`` and evaluates the trees and the regression; ``simulate`` here is the Python reference used to
check that the two agree.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from . import db
from .logging_setup import get_logger

log = get_logger("simulator")

MODEL_VERSION = 1


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 6)


# --------------------------------------------------------------------------- model
def _tree(node: dict) -> list:
    """LightGBM tree -> compact nested list: leaf = [value]; split = [feature, threshold, default_left, missing, L, R]."""
    if "leaf_value" in node:
        return [float(node["leaf_value"])]
    if node.get("decision_type", "<=") != "<=":
        raise ValueError(f"unsupported split type {node.get('decision_type')}")
    miss = {"None": 0, "Zero": 1, "NaN": 2}[node.get("missing_type", "None")]
    return [int(node["split_feature"]), float(node["threshold"]), int(bool(node.get("default_left", True))), miss,
            _tree(node["left_child"]), _tree(node["right_child"])]


def export_model(bundle: dict | None = None) -> dict[str, Any] | None:
    from . import fight_picks as F

    bundle = bundle or F.load()
    if not bundle:
        return None
    m: F.FightPickModel = bundle["model"]
    forests = []
    for est in m.outcomes:
        dump = est.booster_.dump_model()
        k = int(dump.get("num_class", 1))
        classes = [int(c) for c in est.classes_]
        if k != 6 or classes != list(range(6)):
            raise ValueError("the simulator needs a six-class model with all classes")
        forests.append([_tree(t["tree_structure"]) for t in dump["tree_info"]])
    lr = None
    if m.lr is not None:
        imp, sc, reg = m.lr.steps[0][1], m.lr.steps[1][1], m.lr.steps[2][1]
        lr = {"cols": list(m.lr_cols), "impute": [float(v) for v in imp.statistics_], "mean": [float(v) for v in sc.mean_],
              "scale": [float(v) for v in sc.scale_], "coef": [[float(v) for v in row] for row in reg.coef_],
              "intercept": [float(v) for v in reg.intercept_], "classes": [int(c) for c in reg.classes_]}
    imp = m.imputer
    rp = m.rounds
    return {
        "version": MODEL_VERSION, "trained_at": bundle.get("trained_at"), "n_bouts": bundle.get("n_bouts"),
        "feature_signature": bundle.get("feature_signature"),
        "side_cols": list(F.SIDE_COLS), "cols": list(m.cols), "num_class": 6, "forests": forests,
        "lr": lr, "lr_weight": float(m.lr_weight if m.lr is not None else 0.0),
        "imputer": None if imp is None else {
            "by_division": list(F.IMPUTE_MEDIAN_BY_DIVISION), "median_cols": list(F.IMPUTE_MEDIAN),
            "zero_cols": list(F.IMPUTE_ZERO), "median": {k: _num(v) for k, v in imp.median.items()},
            "by_div": {c: {k: _num(v) for k, v in d.items()} for c, d in imp.by_div.items()}},
        "rounds": {"alpha": float(F.ROUND_PRIOR_ALPHA),
                   "counts": {f"{sub}|{five}": [float(x) for x in rp.counts[(sub, five)]] for sub in (0, 1) for five in (0, 1)}},
        "div_weight": dict(F.DIV_WEIGHT), "glicko_q": float(F.Ratings.Q),
        "evaluation": F.public_evaluation(bundle.get("evaluation")),
    }


# --------------------------------------------------------------------------- fighters
def fighter_snapshots(ctx=None) -> dict[str, dict[str, Any]]:
    """{fighter_id: {name, nationality, region, snapshots: [{year, as_of, record, weight_class, side: [...]}]}}."""
    from . import fight_picks as F
    from .ingest.normalize import country_region
    from .predict import live_context

    ctx = ctx or live_context()
    fb = ctx.history.fb
    years = pd.to_datetime(fb["date"]).dt.year
    by_year: dict[int, list[str]] = {}
    for y, g in fb.assign(_y=years.to_numpy()).groupby("_y"):
        by_year[int(y)] = sorted(set(g["fighter_id"].dropna()))
    phys, dob = F._phys()
    extras = F._live_extras(ctx)
    ratings = F._live_ratings(ctx)
    career, _ = F._live_sequential(ctx)
    today = date.today()
    out: dict[str, dict[str, Any]] = {}
    for y in sorted(by_year):
        ids = by_year[y]
        when = (today + timedelta(days=1)).isoformat() if y >= today.year else f"{y + 1}-01-01"
        st = ctx.history.state_at(when, ids)
        ids = [f for f in ids if f in st.index]
        if not ids:
            continue
        A = F._side(st, ids, when, phys, dob, extras, None, None, None)
        F._attach_sequential(A, ids, when, ratings, career)
        for c in F.REPL_SIDE:
            A[c] = math.nan
        A = A.reindex(columns=F.SIDE_COLS)
        vals = A.to_numpy(dtype=float)
        for i, f in enumerate(ids):
            s = st.loc[f]
            rec = f"{int(s['wins'])}-{int(s['losses'])}" + (f"-{int(s['draws'])}" if s["draws"] else "")
            if s.get("ncs"):
                rec += f" ({int(s['ncs'])} NC)"
            nat = ctx.nat.get(f)
            e = out.setdefault(f, {"id": f, "name": ctx.names.get(f, f), "nationality": nat,
                                   "region": country_region(nat) if nat else None, "snapshots": []})
            e["snapshots"].append({"year": y, "as_of": str(s["date"])[:10], "record": rec,
                                   "weight_class": s["weight_class"] if isinstance(s["weight_class"], str) else None,
                                   "side": [_num(v) for v in vals[i]]})
    return out


def venues(limit: int = 150) -> list[dict[str, Any]]:
    from .ingest.normalize import country_region
    from .insights_deep import CITY_ELEVATION_M

    rows = db.query("""SELECT city, country, COUNT(*) AS n FROM events WHERE city IS NOT NULL AND city != ''
                       GROUP BY city, country ORDER BY n DESC""")
    out = [{"label": "UFC Apex, Las Vegas", "city": "Las Vegas", "country": "United States", "region": "North America",
            "altitude_m": 610.0, "apex": 1, "events": None}]
    for r in rows[:limit]:
        alt = CITY_ELEVATION_M.get((r["city"], r["country"]))
        out.append({"label": f"{r['city']}, {r['country']}" if r["country"] else r["city"], "city": r["city"],
                    "country": r["country"], "region": country_region(r["country"]) if r["country"] else None,
                    "altitude_m": float(alt) if alt is not None else 0.0, "apex": 0, "events": int(r["n"])})
    return out


# --------------------------------------------------------------------------- reference simulation (Python)
def bout_context(model_json: dict, division: str, rounds: int, title: bool, venue: dict) -> dict[str, float]:
    wc = division.replace("Women's ", "")
    return {"weight_lbs": float(model_json["div_weight"].get(wc, math.nan)), "five_rounds": float(rounds == 5),
            "title": float(bool(title)), "womens": float(division.startswith("Women")), "apex": float(venue.get("apex") or 0),
            "altitude_m": float(venue.get("altitude_m") or 0.0)}


def side_for_bout(model_json: dict, fighter: dict, snap: dict, division: str, venue: dict) -> dict[str, float]:
    """A snapshot's side features with the bout-specific ones filled in (home crowd, weight-class move)."""
    cols = model_json["side_cols"]
    s = {c: (math.nan if v is None else float(v)) for c, v in zip(cols, snap["side"])}
    nat, country = fighter.get("nationality"), venue.get("country")
    if nat and country:
        s["home"] = float(nat == country)
        ra, rb = fighter.get("region"), venue.get("region")
        s["region_home"] = float(ra == rb) if ra and rb else math.nan
    else:
        s["home"], s["region_home"] = math.nan, math.nan
    dw = model_json["div_weight"]
    now_w = dw.get(division.replace("Women's ", ""))
    last_w = dw.get((snap.get("weight_class") or "").replace("Women's ", ""))
    s["weight_move"] = float(now_w - last_w) if now_w and last_w else math.nan
    s["h2h_wins"] = 0.0
    return s


def simulate(fighter_a: dict, snap_a: dict, fighter_b: dict, snap_b: dict, division: str, rounds: int, title: bool,
             venue: dict) -> dict[str, Any]:
    """Python reference of the browser simulation (same inputs, the real model object)."""
    from . import fight_picks as F

    bundle = F.load()
    m = bundle["model"]
    mj = {"side_cols": list(F.SIDE_COLS), "div_weight": dict(F.DIV_WEIGHT)}
    A = pd.DataFrame([side_for_bout(mj, fighter_a, snap_a, division, venue)])
    B = pd.DataFrame([side_for_bout(mj, fighter_b, snap_b, division, venue)])
    X = F.pair_matrix(A, B, [bout_context(mj, division, rounds, title, venue)])
    p = m.outcome_proba(X)[0]
    return {"p": [float(v) for v in p], "r_ko": [float(v) for v in m.round_proba(X, 0.0, np.array([rounds]))[0]],
            "r_sub": [float(v) for v in m.round_proba(X, 1.0, np.array([rounds]))[0]]}
