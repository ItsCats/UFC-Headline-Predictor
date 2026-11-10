"""Fight picks: winner, method (KO/TKO, submission, decision) and round for every bout on upcoming cards.

A separate model from the headliner predictor. For a bout between fighters A and B it estimates the six outcomes

    A by KO/TKO | A by submission | A by decision | B by KO/TKO | B by submission | B by decision

(draws / no contests / DQs, ~1.5% of bouts, are left out) and, for finishes, the round. Every feature is
point-in-time - computed only from each fighter's UFC bouts *before* the fight (FighterHistory.state_at):
Elo, record, streaks, finishing / being-finished history, striking and grappling rates, age, reach, height,
stance, layoff and experience, plus 3 vs 5 rounds, title fight, division and women's bout.

* Outcome model: gradient-boosted trees (LightGBM, multiclass) on both orientations of every bout (A/B swapped),
  predictions averaged over both orientations so the pick never depends on which corner a fighter is listed in.
* Round model: P(round | finish method, bout) - multiclass over rounds 1-5, renormalised to the scheduled rounds.
* Honest evaluation: rolling-origin backtest - each year from 2015 is predicted by models trained only on earlier
  years - against two baselines (higher pre-fight Elo; the historical outcome mix).

These are statistical estimates from public fight data, not inside information or betting advice.
"""
from __future__ import annotations

import json
import math
from datetime import date
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from .config import get_settings
from .errors import InsufficientDataError
from .logging_setup import get_logger

log = get_logger("fight_picks")

CLASSES = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]
METHOD_LABEL = {"KO": "KO/TKO", "SUB": "Submission", "DEC": "Decision"}
SWAP = [3, 4, 5, 0, 1, 2]          # class index after swapping corners
TRAIN_START = "2005-01-01"
FIRST_TEST_YEAR = 2015
DISCLAIMER = ("Fight picks are statistical estimates from past UFC fight data, not inside information or betting "
              "advice. MMA is unpredictable: even the model's most confident picks lose regularly, and method and "
              "round calls are right far less often than the winner.")

SIDE_COLS = ["elo", "n_fights", "win_rate", "win_streak", "loss_streak", "ko_rate", "sub_rate", "dec_rate",
             "finished_rate", "slpm", "sapm", "sig_acc", "sig_def", "td15", "td_acc", "td_def", "sub15", "kd_rate",
             "age", "reach", "height", "southpaw", "layoff", "tenure", "title_fights", "main_events", "wins_last5",
             "opp_elo_last5", "elo_peak"]


# --------------------------------------------------------------------------- features
def _method_class(method: str | None) -> str | None:
    if method == "KO/TKO":
        return "KO"
    if method == "SUB":
        return "SUB"
    if method in ("DEC_U", "DEC_S", "DEC_M"):
        return "DEC"
    return None


def _side(st: pd.DataFrame, ids: list[str | None], when: str, phys: dict[str, dict], dob: dict[str, str]) -> pd.DataFrame:
    """Per-fighter point-in-time features (rows aligned with ``ids``; unknown / debuting fighters get NaNs)."""
    rows = []
    t = pd.Timestamp(when)
    for f in ids:
        s = st.loc[f] if f is not None and f in st.index else None
        p = phys.get(f) or {}
        r: dict[str, float] = {}
        if s is None:
            r.update({c: math.nan for c in SIDE_COLS})
            r.update({"elo": 1500.0, "n_fights": 0.0, "win_streak": 0.0, "loss_streak": 0.0, "title_fights": 0.0,
                      "main_events": 0.0})
        else:
            n = float(s["n_fights"])
            wins = float(s["wins"])
            mins = float(s["stat_time_sec"]) / 60 if s["stat_time_sec"] else 0.0

            def rate(a, b):
                return float(a) / float(b) if b else math.nan

            r.update({
                "elo": float(s["post_elo"]), "n_fights": n, "win_rate": rate(wins, n),
                "win_streak": float(s["win_streak"]), "loss_streak": float(s["loss_streak"]),
                "ko_rate": rate(s["ko_wins"], n), "sub_rate": rate(s["sub_wins"], n), "dec_rate": rate(s["dec_wins"], n),
                "finished_rate": rate(s["finished_losses"], n),
                "slpm": rate(s["sig_l"], mins), "sapm": rate(s["sig_abs"], mins), "sig_acc": rate(s["sig_l"], s["sig_a"]),
                "sig_def": (1 - rate(s["sig_abs"], s["opp_sig_a"])) if s["opp_sig_a"] else math.nan,
                "td15": rate(s["td_l"], mins) * 15 if mins else math.nan, "td_acc": rate(s["td_l"], s["td_a"]),
                "td_def": (1 - rate(s["opp_td_l"], s["opp_td_a"])) if s["opp_td_a"] else math.nan,
                "sub15": rate(s["sub_att"], mins) * 15 if mins else math.nan, "kd_rate": rate(s["kd"], n),
                "layoff": float((t - pd.Timestamp(s["date"])).days),
                "tenure": float((t - pd.Timestamp(s["first_date"])).days) / 365.25 if isinstance(s["first_date"], str) else math.nan,
                "title_fights": float(s["title_fights"]), "main_events": float(s["main_events"]),
                "wins_last5": float(s["wins_last5"]) if not pd.isna(s["wins_last5"]) else math.nan,
                "opp_elo_last5": float(s["opp_elo_last5"]) if not pd.isna(s["opp_elo_last5"]) else math.nan,
                "elo_peak": float(s["elo_peak"]),
            })
        d = dob.get(f)
        r["age"] = (t - pd.Timestamp(d)).days / 365.25 if d else math.nan
        r["reach"] = float(p["reach_in"]) if p.get("reach_in") else math.nan
        r["height"] = float(p["height_in"]) if p.get("height_in") else math.nan
        r["southpaw"] = 1.0 if (p.get("stance") or "").lower() == "southpaw" else (0.0 if p.get("stance") else math.nan)
        rows.append(r)
    return pd.DataFrame(rows, columns=SIDE_COLS)


DIV_WEIGHT = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
              "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205, "Heavyweight": 265}


def _context(weight_class: str | None, rounds: float, title: float, womens: float) -> dict[str, float]:
    wc = (weight_class or "").replace("Women's ", "")
    return {"weight_lbs": float(DIV_WEIGHT.get(wc, math.nan)), "five_rounds": float(rounds == 5),
            "title": float(title), "womens": float(womens)}


def pair_matrix(A: pd.DataFrame, B: pd.DataFrame, ctx_rows: list[dict]) -> pd.DataFrame:
    """Orientation A-vs-B design matrix: A's and B's features, their differences, and the bout context."""
    out = {}
    for c in SIDE_COLS:
        a, b = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
        out[f"a_{c}"] = a
        out[f"b_{c}"] = b
        out[f"d_{c}"] = a - b
    # finishing match-ups: A's finishing power against B's durability, and vice versa
    out["a_ko_vs_b_chin"] = A["ko_rate"].to_numpy(dtype=float) + B["finished_rate"].to_numpy(dtype=float)
    out["b_ko_vs_a_chin"] = B["ko_rate"].to_numpy(dtype=float) + A["finished_rate"].to_numpy(dtype=float)
    out["elo_win_prob"] = 1 / (1 + 10 ** ((B["elo"].to_numpy(dtype=float) - A["elo"].to_numpy(dtype=float)) / 400))
    ctx = pd.DataFrame(ctx_rows)
    for c in ctx.columns:
        out[c] = ctx[c].to_numpy(dtype=float)
    return pd.DataFrame(out)


def _phys() -> tuple[dict, dict]:
    rows = db.query("SELECT fighter_id, height_in, reach_in, stance, dob FROM fighters")
    return {r["fighter_id"]: r for r in rows}, {r["fighter_id"]: r["dob"] for r in rows if r["dob"]}


def training_data(ctx, start: str = TRAIN_START) -> pd.DataFrame:
    """One row per completed decisive bout (orientation as listed) with features, outcome class, round, date."""
    b = ctx.history.bouts
    b = b[(b["date"] >= start) & b["fighter1_id"].notna() & b["fighter2_id"].notna()].copy()
    b["mclass"] = b["method"].map(_method_class)
    b = b[(b["result"] == "win") & b["mclass"].notna() & b["winner_id"].notna()]
    phys, dob = _phys()
    parts = []
    for d, g in b.groupby("date", sort=True):
        ids = list(pd.unique(pd.concat([g["fighter1_id"], g["fighter2_id"]])))
        st = ctx.history.state_at(d, ids)
        A = _side(st, list(g["fighter1_id"]), d, phys, dob)
        B = _side(st, list(g["fighter2_id"]), d, phys, dob)
        rounds = g["scheduled_rounds"].fillna(3).to_numpy()
        ctxr = [_context(w, r, t, wm) for w, r, t, wm in zip(g["weight_class"], rounds, g["is_title_bout"].fillna(0),
                                                              g["is_womens"].fillna(0))]
        X = pair_matrix(A, B, ctxr)
        a_won = (g["winner_id"].to_numpy() == g["fighter1_id"].to_numpy())
        y = [CLASSES.index(("A_" if w else "B_") + m) for w, m in zip(a_won, g["mclass"])]
        X["y"] = y
        X["round"] = g["round"].to_numpy()
        X["date"] = d
        X["bout_id"] = g["bout_id"].to_numpy()
        parts.append(X)
    if not parts:
        raise InsufficientDataError("No completed UFC bouts to train the fight-pick model on.")
    return pd.concat(parts, ignore_index=True)


def _swap(X: pd.DataFrame) -> pd.DataFrame:
    """The same bouts seen from the other corner (features mirrored)."""
    S = X.copy()
    for c in SIDE_COLS:
        S[f"a_{c}"], S[f"b_{c}"] = X[f"b_{c}"].to_numpy(), X[f"a_{c}"].to_numpy()
        S[f"d_{c}"] = -X[f"d_{c}"].to_numpy()
    S["a_ko_vs_b_chin"], S["b_ko_vs_a_chin"] = X["b_ko_vs_a_chin"].to_numpy(), X["a_ko_vs_b_chin"].to_numpy()
    S["elo_win_prob"] = 1 - X["elo_win_prob"].to_numpy()
    return S


FEATURES: list[str] | None = None


def _feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in ("y", "round", "date", "bout_id")]


# --------------------------------------------------------------------------- models
def _lgbm(num_class: int, seed: int = 7):
    import lightgbm as lgb

    return lgb.LGBMClassifier(objective="multiclass", num_class=num_class, n_estimators=350, learning_rate=0.03,
                              num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=2)


def _full_proba(model, X: pd.DataFrame, k: int) -> np.ndarray:
    """predict_proba spread over all ``k`` classes (classes absent from the training data get probability 0)."""
    p = model.predict_proba(X)
    if p.shape[1] == k:
        return p
    out = np.zeros((len(X), k))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


class FightPickModel:
    """Outcome (6 classes, corner-symmetric) + round-given-finish models."""

    def fit(self, D: pd.DataFrame) -> "FightPickModel":
        cols = _feature_cols(D)
        self.cols = cols
        X = pd.concat([D[cols], _swap(D[cols])], ignore_index=True)
        y = np.concatenate([D["y"].to_numpy(), np.array(SWAP)[D["y"].to_numpy()]])
        self.outcome = _lgbm(6).fit(X, y)
        fin = D[(D["y"] % 3 != 2) & D["round"].between(1, 5)]
        Xr = pd.concat([fin[cols], _swap(fin[cols])], ignore_index=True)
        Xr["method_sub"] = np.concatenate([(fin["y"] % 3 == 1).astype(float).to_numpy()] * 2)
        yr = np.concatenate([fin["round"].astype(int).to_numpy() - 1] * 2)
        self.round = _lgbm(5).fit(Xr, yr)
        self.n_train = int(len(D))
        return self

    def outcome_proba(self, X: pd.DataFrame) -> np.ndarray:
        """(n, 6) averaged over both corner orientations."""
        p1 = _full_proba(self.outcome, X[self.cols], 6)
        p2 = _full_proba(self.outcome, _swap(X[self.cols]), 6)[:, SWAP]
        return (p1 + p2) / 2

    def round_proba(self, X: pd.DataFrame, method_sub: float, rounds: np.ndarray) -> np.ndarray:
        """(n, 5) P(round | finish by the method), zero beyond the scheduled rounds, renormalised."""
        Xr = X[self.cols].copy()
        Xr["method_sub"] = method_sub
        p = (_full_proba(self.round, Xr, 5) + _full_proba(self.round, _swap(X[self.cols]).assign(method_sub=method_sub), 5)) / 2
        mask = np.arange(1, 6)[None, :] <= np.asarray(rounds)[:, None]
        p = p * mask
        return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


# --------------------------------------------------------------------------- evaluation
def backtest(D: pd.DataFrame, progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Rolling origin: each year from FIRST_TEST_YEAR predicted by a model trained on all earlier bouts."""
    progress = progress or (lambda p, m: None)
    years = sorted({int(d[:4]) for d in D["date"] if int(d[:4]) >= FIRST_TEST_YEAR})
    recs = []
    for i, y in enumerate(years):
        tr = D[D["date"] < f"{y}-01-01"]
        te = D[D["date"].str.startswith(str(y))]
        if len(tr) < 1000 or te.empty:
            continue
        m = FightPickModel().fit(tr)
        P = m.outcome_proba(te)
        prior = np.bincount(np.concatenate([tr["y"], np.array(SWAP)[tr["y"]]]), minlength=6) / (2 * len(tr))
        sched = np.where(te["five_rounds"].to_numpy() > 0, 5.0, 3.0)
        r_ko = m.round_proba(te, 0.0, sched)        # batched: one call per method for the whole year
        r_sub = m.round_proba(te, 1.0, sched)
        for j, (_, r) in enumerate(te.iterrows()):
            p = P[j]
            yv = int(r["y"])
            pa = p[:3].sum()
            pick_a = pa >= 0.5
            pick = int(np.argmax(p))
            # round pick (finishes only): most likely round of the most likely finish method of the pick
            rnd_hit = None
            if yv % 3 != 2 and 1 <= r["round"] <= 5:
                side = 0 if pick_a else 3
                meth = side + int(np.argmax(p[side:side + 2]))
                rp = (r_sub if meth % 3 == 1 else r_ko)[j]
                rnd_hit = int(np.argmax(rp) + 1 == int(r["round"]))
            recs.append({"year": y, "y": yv, "p_true": p[yv], "pa": pa, "a_won": yv < 3, "pick_a": pick_a,
                         "pick": pick, "elo_a": r["elo_win_prob"], "prior_true": prior[yv],
                         "method_true": yv % 3, "method_pred_for_winner": int(np.argmax(p[(yv // 3) * 3:(yv // 3) * 3 + 3])),
                         "round_hit": rnd_hit, "five": r["five_rounds"]})
        progress((i + 1) / len(years), f"Fight-pick backtest {y}")
    R = pd.DataFrame(recs)
    if R.empty:
        return {"available": False}
    R["win_hit"] = R["pick_a"] == R["a_won"]
    R["elo_hit"] = (R["elo_a"] >= 0.5) == R["a_won"]
    R["exact_hit"] = R["pick"] == R["y"]
    conf = np.maximum(R["pa"], 1 - R["pa"])
    buckets = []
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.8), (0.8, 1.01)):
        sub = R[(conf >= lo) & (conf < hi)]
        if len(sub):
            buckets.append({"from": lo, "to": min(hi, 1.0), "n": int(len(sub)), "mean_confidence": float(conf[sub.index].mean()),
                            "win_accuracy": float(sub["win_hit"].mean())})
    by_year = [{"year": int(y), "n": int(len(g)), "win_accuracy": float(g["win_hit"].mean()),
                "elo_accuracy": float(g["elo_hit"].mean())} for y, g in R.groupby("year")]
    fin = R[R["round_hit"].notna()]
    out = {
        "available": True, "n_bouts": int(len(R)), "years": [int(R["year"].min()), int(R["year"].max())],
        "winner_accuracy": float(R["win_hit"].mean()),
        "elo_winner_accuracy": float(R["elo_hit"].mean()),
        "winner_log_loss": float(-np.mean(np.log(np.clip(np.where(R["a_won"], R["pa"], 1 - R["pa"]), 1e-6, 1)))),
        "exact_outcome_accuracy": float(R["exact_hit"].mean()),
        "method_accuracy_given_winner": float((R["method_pred_for_winner"] == R["method_true"]).mean()),
        "round_accuracy_finishes": float(fin["round_hit"].mean()) if len(fin) else None,
        "outcome_log_loss": float(-np.mean(np.log(np.clip(R["p_true"], 1e-6, 1)))),
        "baseline_outcome_log_loss": float(-np.mean(np.log(np.clip(R["prior_true"], 1e-6, 1)))),
        "baseline_most_common_outcome": "decision",
        "share_decisions": float((R["method_true"] == 2).mean()),
        "confidence_buckets": buckets, "by_year": by_year,
    }
    return out


# --------------------------------------------------------------------------- training + serving
def _path():
    return get_settings().models_dir / "fight_picks.joblib"


def train(progress: Callable[[float, str], None] | None = None, with_backtest: bool = True) -> dict[str, Any]:
    import joblib

    from .features.builder import FeatureContext

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    ctx = FeatureContext()
    progress(0.05, "Fight-pick training data")
    D = training_data(ctx)
    evaluation = backtest(D, lambda p, m: progress(0.1 + 0.7 * p, m)) if with_backtest else None
    if evaluation is None:
        old = load()
        evaluation = (old or {}).get("evaluation")
    progress(0.85, "Fitting the final fight-pick model")
    model = FightPickModel().fit(D)
    bundle = {"model": model, "evaluation": evaluation, "trained_at": db.utcnow_iso(), "n_bouts": int(len(D)),
              "data_until": str(D["date"].max())}
    get_settings().models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, _path())
    progress(1.0, f"Fight-pick model trained on {len(D)} bouts")
    return {"n_bouts": int(len(D)), "evaluation": evaluation}


_CACHE: dict[str, Any] = {}


def load() -> dict[str, Any] | None:
    import joblib

    p = _path()
    if not p.exists():
        return None
    key = f"{p}:{p.stat().st_mtime}"
    if _CACHE.get("key") != key:
        _CACHE.update(key=key, bundle=joblib.load(p))
    return _CACHE["bundle"]


def _card(event_id: str) -> list[dict]:
    """The event's announced bouts from the most recently updated source."""
    rows = db.query("SELECT * FROM scheduled_bouts WHERE event_id=? ORDER BY source, bout_order", (event_id,))
    if not rows:
        return []
    by_src: dict[str, list] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    best = max(by_src, key=lambda s: (max((r["last_seen_at"] or "") for r in by_src[s]), len(by_src[s])))
    return sorted(by_src[best], key=lambda r: r["bout_order"])


def predict_card(event: dict) -> dict[str, Any]:
    """Picks for every announced bout of an upcoming event."""
    from .features.builder import FeatureContext   # noqa: F401
    from .predict import live_context

    bundle = load()
    if bundle is None:
        return {"available": False, "message": "The fight-pick model has not been trained yet."}
    model: FightPickModel = bundle["model"]
    card = _card(event["event_id"]) if event.get("event_id") else []
    if not card:
        return {"available": False, "message": "No fight card announced for this event yet."}
    ctx = live_context()
    when = event["date"]
    ids_a = [r["fighter1_id"] for r in card]
    ids_b = [r["fighter2_id"] for r in card]
    st = ctx.history.state_at(when, [f for f in ids_a + ids_b if f])
    phys, dob = _phys()
    A = _side(st, ids_a, when, phys, dob)
    B = _side(st, ids_b, when, phys, dob)
    champs = {}
    try:
        cs = ctx.champs.state_at(when, ctx.ranks.at(when))
        champs = {v for d in cs.values() for v in (d.get("undisputed"), d.get("interim")) if v}
    except Exception:
        champs = set()
    rounds, ctx_rows = [], []
    for r in card:
        title = float(bool(r["fighter1_id"] in champs or r["fighter2_id"] in champs) and bool(r["is_main_event"]))
        rd = 5.0 if (r["is_main_event"] or title) else 3.0
        rounds.append(rd)
        ctx_rows.append(_context(r["weight_class"], rd, title, float("Women" in (r["weight_class"] or ""))))
    X = pair_matrix(A, B, ctx_rows)
    P = model.outcome_proba(X)
    R_ko = model.round_proba(X, 0.0, np.array(rounds))
    R_sub = model.round_proba(X, 1.0, np.array(rounds))
    bouts = []
    for i, r in enumerate(card):
        p = P[i]
        pa = float(p[:3].sum())
        a_pick = pa >= 0.5
        side = 0 if a_pick else 3
        wp = p[side:side + 3]
        meth = int(np.argmax(wp))
        meth_key = ["KO", "SUB", "DEC"][meth]
        finish_round = None
        if meth_key != "DEC":
            rp = (R_ko if meth_key == "KO" else R_sub)[i]
            k = int(np.argmax(rp))
            finish_round = {"round": k + 1, "p_given_method": float(rp[k])}
        rounds_dist = {}
        for k in range(int(rounds[i])):
            rounds_dist[str(k + 1)] = float((p[0] + p[3]) * R_ko[i][k] + (p[1] + p[4]) * R_sub[i][k])
        name_a = ctx.names.get(r["fighter1_id"], r["fighter1_name"]) if r["fighter1_id"] else r["fighter1_name"]
        name_b = ctx.names.get(r["fighter2_id"], r["fighter2_name"]) if r["fighter2_id"] else r["fighter2_name"]
        bouts.append({
            "bout_order": r["bout_order"], "is_main_event": bool(r["is_main_event"]), "weight_class": r["weight_class"],
            "scheduled_rounds": int(rounds[i]), "title_fight": bool(ctx_rows[i]["title"]),
            "fighter1": {"fighter_id": r["fighter1_id"], "name": name_a, "elo": None if math.isnan(A["elo"][i]) else round(float(A["elo"][i]), 1),
                         "ufc_fights": int(A["n_fights"][i]) if not math.isnan(A["n_fights"][i]) else 0},
            "fighter2": {"fighter_id": r["fighter2_id"], "name": name_b, "elo": None if math.isnan(B["elo"][i]) else round(float(B["elo"][i]), 1),
                         "ufc_fights": int(B["n_fights"][i]) if not math.isnan(B["n_fights"][i]) else 0},
            "p_fighter1_wins": pa,
            "pick": {"winner": name_a if a_pick else name_b, "winner_id": r["fighter1_id"] if a_pick else r["fighter2_id"],
                     "p_win": pa if a_pick else 1 - pa, "method": METHOD_LABEL[meth_key], "p_method": float(wp[meth]),
                     "p_method_given_win": float(wp[meth] / max(wp.sum(), 1e-9)), "round": finish_round},
            "outcomes": {c: float(p[j]) for j, c in enumerate(CLASSES)},
            "p_decision": float(p[2] + p[5]), "p_ko": float(p[0] + p[3]), "p_sub": float(p[1] + p[4]),
            "finish_by_round": rounds_dist,
            "debut": [n for n, f, k in ((name_a, r["fighter1_id"], A["n_fights"][i]), (name_b, r["fighter2_id"], B["n_fights"][i]))
                      if f is None or k == 0],
        })
    return {"available": True, "event": {"event_id": event.get("event_id"), "name": event["name"], "date": event["date"]},
            "bouts": bouts, "model": {"trained_at": bundle["trained_at"], "n_bouts": bundle["n_bouts"],
                                      "data_until": bundle["data_until"]},
            "evaluation": bundle.get("evaluation"), "disclaimer": DISCLAIMER,
            "method": ("Gradient-boosted trees trained on every decisive UFC bout since 2005 with point-in-time "
                       "features of both fighters (Elo, record, finishing and being-finished history, striking and "
                       "grappling rates, age, reach, height, stance, layoff) and the bout context (3 or 5 rounds, title "
                       "fight, division). The pick is the more likely winner; method and round are the most likely "
                       "for that winner. Debuting fighters have no UFC history, so their picks are weaker.")}


def upcoming_picks() -> list[dict[str, Any]]:
    """Picks for every upcoming event with an announced card (used by the static export)."""
    evs = db.query("SELECT * FROM events WHERE status='scheduled' AND date >= ? ORDER BY date",
                   (date.today().isoformat(),))
    out = []
    for e in evs:
        try:
            r = predict_card(e)
        except Exception as exc:
            log.warning("fight picks for %s failed: %s", e["name"], exc)
            continue
        if r.get("available"):
            out.append(r)
    return out


__all__ = ["train", "load", "predict_card", "upcoming_picks", "backtest", "training_data", "DISCLAIMER", "json"]
