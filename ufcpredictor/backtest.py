"""Chronological (rolling-origin) backtest and model comparison.

For every test year Y (``cfg.backtest_first_year`` .. latest):

* **train**  = problems whose event happened before ``(Y-1)-01-01 - embargo``
* **calib**  = problems with events in ``[(Y-1)-01-01 - embargo, Y-01-01 - embargo)``
  -> early stopping, probability calibration (temperature + 'other' log-odds) and
  ensemble weights are fitted here only;
* base models are then **refit on train + calib** (exactly what production does) and the
  calibrator from the previous step is applied;
* **test**   = every event in year Y, predicted from cutoffs 30/60/90/120/150 days before the event
  (``cfg.horizons``; models train on ``cfg.train_horizons``).

The embargo guarantees that every training label (who headlined) was public before the
earliest test cutoff. Features are point-in-time by construction (``features.history``).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from .config import ModelConfig, get_settings
from .errors import InsufficientDataError
from .features.builder import FIGHTER_FEATURES
from .features.dataset import ProblemStore, build, effective_embargo, train_horizons
from .logging_setup import get_logger
from .models.baselines import EloBaseline, RankHeuristic
from .models.calibration import SoftmaxCalibrator
from .models.clogit import ConditionalLogit
from .models.ensemble import LinearPool
from .models.gbm import LGBMBinary, LGBMRanker, XGBRanker
from .models.metrics import evaluate_choice, evaluate_fighters, fighter_marginals
from .models.sk_models import BinaryLogistic, RandomForestChoice

log = get_logger("backtest")

ERAS = [("2008-2012 (pre-FOX)", 2008, 2012), ("2013-2018 (FOX era)", 2013, 2018),
        ("2019-2025 (ESPN era)", 2019, 2025), ("2026+ (Paramount era, Meta rankings)", 2026, 2100)]

FEATURE_LABELS = {
    "is_title_fight": "Title fight (champion + division contender)", "title_x_numbered": "Title fight on a numbered event",
    "title_x_fn": "Title fight on a Fight Night", "champions_in_pair": "Champions in the matchup",
    "interims_in_pair": "Interim champions in the matchup", "is_unification": "Title unification",
    "champ_superfight": "Champion vs champion superfight", "rank_eff_best": "Best divisional rank (0 = champion)",
    "rank_eff_worst": "Worse divisional rank of the two", "rank_official_best": "Higher-ranked fighter's UFC rank",
    "rank_official_worst": "Lower-ranked fighter's UFC rank", "queue_best": "Better fighter's place in the contender queue",
    "queue_worst": "Other fighter's place in the contender queue", "challenger_queue_pos": "Challenger's place in title queue",
    "elo_sum": "Combined Elo rating", "elo_max": "Higher Elo", "elo_min": "Lower Elo", "elo_absdiff": "Elo gap",
    "win_prob_fav": "Favourite's Elo win probability (competitiveness)", "pv_3m_max": "Popularity (Wikipedia views, higher)",
    "pv_3m_min": "Popularity (Wikipedia views, lower)", "pv_12m_max_max": "Peak popularity (12 months)",
    "main_events_max": "Previous main events (more experienced)", "main_events_min": "Previous main events (less experienced)",
    "numbered_mains_max": "Numbered-event headlining history", "fn_mains_max": "Fight Night headlining history",
    "mains_3y_max": "Main events in the last 3 years", "title_fights_max": "Previous title fights",
    "win_streak_max": "Longer win streak", "win_streak_min": "Shorter win streak", "both_won_last": "Both won their last fight",
    "days_since_last_max": "Longer layoff of the two", "days_since_last_min": "Shorter layoff of the two",
    "booked_any": "A fighter is already booked elsewhere", "booked_both": "Both fighters booked elsewhere",
    "host_match_count": "Fighters from the host country", "host_x_fn": "Home fighters on a Fight Night",
    "host_x_numbered": "Home fighters on a numbered event", "prior_meetings": "Previous meetings (rematch)",
    "last_meeting_inconclusive": "Previous meeting was inconclusive", "days_since_meeting": "Time since last meeting",
    "same_division": "Same weight class", "division_gap": "Weight classes between the fighters", "five_round_fights_max": "5-round experience",
    "age_max": "Older fighter's age", "age_min": "Younger fighter's age", "is_numbered": "Numbered event",
    "is_fight_night": "Fight Night", "days_ahead": "Days until the event", "any_unavailable_note": "Injury/inactivity note",
    "any_next_fight_listed": "Next fight already listed in rankings", "defenses_max": "Title defenses in current reign",
    "former_champions_in_pair": "Former champions in the matchup", "any_last_main": "Headlined their last fight",
    "rankbest_x_numbered": "Rank on a numbered event", "pvmax_x_numbered": "Popularity on a numbered event",
    "mains_x_numbered": "Numbered-event headliner experience on a numbered event", "both_ranked": "Both fighters ranked",
    "booked_gap_min": "Days between other booking and this event", "any_womens": "Women's division",
    "retrieval_rank_best": "Headliner-likeness (better fighter, rank in event pool)",
    "retrieval_rank_worst": "Headliner-likeness (weaker fighter, rank in event pool)",
    "retrieval_divrank_best": "Headliner-likeness within division (better fighter)",
    "retrieval_divrank_worst": "Headliner-likeness within division (weaker fighter)",
    "layoff_at_event_max": "Longer layoff at fight time", "layoff_at_event_min": "Shorter layoff at fight time",
    "n_layoff_ideal": "Fighters in their usual 4-10 month turnaround window", "n_layoff_short": "Quick turnaround (< 90 days)",
    "n_layoff_long": "Long layoff (> 15 months)", "n_layoff_very_long": "Very long layoff (> 2 years)",
    "rank_gap": "Gap between the two fighters' ranks", "elo_rank_gap": "Gap between Elo ranks in division",
    "div_mains_180d": "Division's main events in the last 6 months", "div_days_since_main": "Days since the division last headlined",
    "div_days_since_title": "Days since the division's last title fight", "is_tuf_finale": "TUF Finale",
    "is_special": "Special event", "event_country_known": "Event location known",
    "champions_ever": "Former champions", "opp_elo_last5_min": "Strength of recent opposition (lower)",
    "opp_elo_last5_max": "Strength of recent opposition (higher)",
    # fighter-level attributes (factor analysis)
    "rank_eff": "Divisional rank (0 = champion, unranked = 20)", "ranked": "Officially ranked",
    "rank_official": "Official UFC rank", "is_champion": "Current champion", "is_interim": "Interim champion",
    "former_champion": "Former champion", "reign_defenses": "Defenses in current reign",
    "title_defenses_career": "Career title defenses", "n_fights": "UFC fights", "win_rate": "UFC win rate",
    "win_streak": "Win streak", "loss_streak": "Losing streak", "last_won": "Won last fight",
    "last_finish_win": "Finished last opponent", "wins_last5": "Wins in last 5 fights",
    "days_since_last": "Days since last fight", "fights_2y": "Fights in last 2 years", "age": "Age",
    "tenure_years": "Years in the UFC", "elo": "Elo rating", "elo_peak": "Peak Elo", "elo_rank_div": "Elo rank in division",
    "opp_elo_last5": "Strength of recent opposition", "main_events": "Previous main events",
    "numbered_mains": "Numbered-event main events", "fn_mains": "Fight Night main events", "co_mains": "Co-main events",
    "mains_3y": "Main events in last 3 years", "title_fights": "Title fights", "title_wins": "Title fight wins",
    "five_round_fights": "5-round fights", "last_was_main": "Last fight was a main event",
    "last_was_title": "Last fight was a title fight", "ko_rate": "KO/TKO wins per fight", "sub_rate": "Submission wins per fight",
    "finish_rate": "Finish rate", "finished_losses": "Times finished", "slpm": "Sig. strikes landed / min",
    "sapm": "Sig. strikes absorbed / min", "str_diff": "Striking differential / min", "sig_acc": "Striking accuracy",
    "sig_def": "Striking defence", "td_avg": "Takedowns / 15 min", "td_acc": "Takedown accuracy", "td_def": "Takedown defence",
    "kd_per_fight": "Knockdowns per fight", "slpm_last3": "Recent striking output", "sapm_last3": "Recent strikes absorbed",
    "rank_change": "Rank movement (60 days)", "p4p_rank": "Pound-for-pound rank", "rank_next_fight_listed": "Next fight listed",
    "rank_unavailable_note": "Injury / inactivity note", "pv_3m": "Wikipedia popularity", "pv_12m_max": "Peak popularity",
    "pv_trend": "Popularity trend", "host_match": "From the host country", "region_match": "From the host region",
    "cis_at_gulf_event": "Russia/Caucasus/Central Asia fighter at a Gulf event", "booked": "Booked elsewhere",
    "booked_gap_days": "Days between other booking and event", "is_womens": "Women's division",
    "region_match_count": "Fighters from the host region",
    "last_win_vs_ranked": "Last win over a ranked fighter", "last_win_vs_top5": "Last win over a top-5 fighter",
    "last_main_win": "Won their last main event", "art_mentioned": "Named in the event's Wikipedia article",
    "art_on_card": "Already in another bout of this card (article)",
    "last_win_vs_ranked_count": "Fighters coming off a win over a ranked opponent",
    "last_win_vs_top5_count": "Fighters coming off a win over a top-5 opponent",
    "last_main_win_count": "Fighters who won their last main event",
    "art_mentioned_count": "Fighters named in the event article (reports/rumours)",
    "art_on_card_count": "Fighters already in another bout of this card",
    "challenger_earned": "Challenger earned the shot (last win over a top-5)",
    "art_mention_x_numbered": "Named in the article of a numbered event",
    "roster_off": "No longer on the UFC roster", "recent_setback": "Recent injury / withdrawal note",
    "roster_off_count": "Fighters no longer on the UFC roster", "recent_setback_count": "Fighters with a recent injury / withdrawal",
    "apex_event": "UFC Apex event", "apex_x_rankbest": "Rank at an Apex event", "apex_x_mains": "Headlining experience at an Apex event",
    "apex_x_title": "Title fight at an Apex event", "cis_at_gulf_count": "Russia/Caucasus/Central Asia fighters at a Gulf event",
    # rankings 'next fight' columns (event + opponent, resolved point-in-time)
    "nf_this_mutual": "Both fighters list this event as their next fight, against each other",
    "nf_this_count": "Fighters whose listed next fight is this event",
    "nf_other_count": "Fighters whose listed next fight is another event",
    "nf_mutual_other": "Already booked against each other for another event",
    "nf_mutual_unresolved": "Booked against each other for a Fight Night that cannot be identified yet",
    "nf_this_rule_top": "Best-ranked bout listed for this event",
    "nf_listed_this": "Next fight listed: this event", "nf_listed_other": "Next fight listed: another event",
    # multi-language pageviews, Wikidata regional ties, booking notes (candidates for CardCast 6.0)
    "pv_all_3m_max": "Popularity, all languages (higher)", "pv_all_3m_min": "Popularity, all languages (lower)",
    "pv_intl_3m_max": "Popularity outside English Wikipedia (higher)", "pv_intl_3m_min": "Popularity outside English Wikipedia (lower)",
    "pv_local_3m_max": "Popularity in the host country's language (higher)",
    "pv_local_3m_min": "Popularity in the host country's language (lower)",
    "wd_host_tie_count": "Fighters born / living in the host country", "affinity_tie_count": "Fighters with a regional tie to the host",
    "affinity_x_nonus": "Regional ties at an event outside the US",
    "pair_cancelled": "Booked against each other before, bout fell through", "pair_cancelled_main": "That bout was a main event",
    "pair_cancel_days": "Days since the cancelled booking", "won_eliminator_count": "Fighters coming off a title-eliminator win",
    "eliminator_x_title": "Title fight with a title-eliminator winner",
}


def label(feature: str) -> str:
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if feature.startswith("div_"):
        return f"Division: {feature[4:]}"
    for suf, word in (("_max", "(higher)"), ("_min", "(lower)")):
        if feature.endswith(suf):
            return f"{feature[: -len(suf)].replace('_', ' ')} {word}"
    return feature.replace("_", " ")


def model_factories(quick: bool = False) -> dict[str, Callable[[], Any]]:
    f: dict[str, Callable[[], Any]] = {
        "rank_heuristic": RankHeuristic,
        "elo_baseline": EloBaseline,
        "conditional_logit": lambda: ConditionalLogit(l2=1.0),
        # strongly regularised: ~2,000 small choice sets with one positive each overfit default GBMs badly
        "lightgbm_ranker": lambda: LGBMRanker(num_leaves=15, min_child_samples=200, learning_rate=0.03,
                                              feature_fraction=0.7, lambda_l2=10.0, n_estimators=800),
    }
    if not quick:
        f["lightgbm_binary"] = lambda: LGBMBinary(num_leaves=15, min_child_samples=200, learning_rate=0.03,
                                                  feature_fraction=0.7, lambda_l2=10.0, n_estimators=800)
        f["logistic_regression"] = BinaryLogistic
        f["random_forest"] = lambda: RandomForestChoice(n_estimators=200, min_samples_leaf=50)
        f["xgboost_ranker"] = lambda: XGBRanker(max_depth=4, min_child_weight=20.0, learning_rate=0.03,
                                                reg_lambda=10.0, n_estimators=800)
    return f


BASELINES = {"rank_heuristic", "elo_baseline"}


def known_at_cutoff(G: pd.DataFrame) -> pd.Series:
    """Was the real main event effectively public at the prediction cutoff? The event article already stated it,
    or the rankings listed the two fighters as each other's next fight (for this card or one that may be it)."""
    out = pd.Series(False, index=G.index)
    for c in ("announced_at_cutoff", "pair_listed_at_cutoff"):
        if c in G:
            out |= G[c].fillna(False).astype(bool)
    return out


ANNOUNCEMENT_LABELS = {False: "not yet announced or listed at prediction time",
                       True: "already announced (article) or listed (rankings)"}


def fold_bounds(Y: int, cfg: ModelConfig) -> tuple[str, str]:
    """(train_until, calib_until) for test year ``Y``: train < train_until <= calib < calib_until <= first test cutoff."""
    emb = pd.Timedelta(days=effective_embargo(cfg))
    return ((pd.Timestamp(f"{Y - 1}-01-01") - emb).strftime("%Y-%m-%d"),
            (pd.Timestamp(f"{Y}-01-01") - emb).strftime("%Y-%m-%d"))


def _subset(d: dict[str, np.ndarray], gids: np.ndarray) -> dict[str, np.ndarray]:
    if not d:
        return {}
    m = np.isin(d["group"], gids)
    return {k: v[m] for k, v in d.items()}


TOP_KS = (1, 3, 5)


def group_outcomes(p_rows: np.ndarray, p_other: np.ndarray, y: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Per-group: probability of the actual outcome, rank of the true pair, multi-class Brier."""
    order_gids, first = np.unique(groups, return_index=True)
    order = np.argsort(first)
    gids = order_gids[order]
    out = []
    start = 0
    # groups are contiguous; iterate boundaries
    bounds = np.r_[np.flatnonzero(np.diff(groups)) + 1, len(groups)]
    for gi, end in enumerate(bounds):
        p = p_rows[start:end]
        yy = y[start:end]
        po = float(p_other[gi])
        if yy.any():
            j = int(np.argmax(yy))
            pt = float(p[j])
            # ties are broken uniformly at random (same convention as models.metrics): expected rank, and
            # top-k hits are the probability that the true row lands within the top k
            greater = int((p > pt).sum())
            ties = int((p == pt).sum()) - 1
            rank = 1.0 + greater + ties / 2.0
            hits = {k: float(np.clip((k - greater) / (ties + 1.0), 0.0, 1.0)) for k in TOP_KS}
            brier = float(((p - yy) ** 2).sum() + po ** 2)
        else:
            pt, rank = po, None
            hits = {k: 0.0 for k in TOP_KS}
            brier = float((p ** 2).sum() + (1 - po) ** 2)
        out.append({"group": int(groups[start]), "p_true": pt, "rank": rank, "brier": brier, "p_other": po,
                    "p_top": float(p.max()) if len(p) else 0.0, **{f"hit{k}": v for k, v in hits.items()}})
        start = end
    return pd.DataFrame(out)


def summarize(go: pd.DataFrame) -> dict[str, float]:
    if go.empty:
        return {}
    r = go["rank"]
    tops = {f"top{k}": float(go[f"hit{k}"].mean()) if f"hit{k}" in go else float((r <= k).mean()) for k in TOP_KS}
    return {
        "n_events": int(len(go)), **tops,
        "log_loss": float(-np.log(np.clip(go["p_true"], 1e-12, 1)).mean()),
        "brier": float(go["brier"].mean()), "mean_p_other": float(go["p_other"].mean()),
    }


def n_trees(m) -> int | None:
    """Number of boosting rounds a fitted GBM actually uses (after early stopping)."""
    return getattr(m, "best_iteration_", None) or getattr(m, "n_trees_", None)


def _fit(name: str, factory, tr: dict, cols: list[str], cal: dict, weight: float, fixed_trees: int | None = None):
    """Fit one model. GBMs early-stop on the calibration window; a *refit* (train + calibration data) must not
    early-stop on data it trains on, so it reuses the first fit's number of trees (``fixed_trees``) - otherwise
    the refit grows more trees, its scores sharpen and the calibrator fitted on the first model is overconfident."""
    m = factory()
    Xtr = pd.DataFrame(tr["X"], columns=cols)
    Xcal = pd.DataFrame(cal["X"], columns=cols) if cal else None
    kw: dict[str, Any] = {}
    if name == "conditional_logit":
        kw = {"offset": tr["offset"].astype(float), "weight": np.full(len(Xtr), weight)}
    is_gbm = name.startswith("lightgbm") or name.startswith("xgboost")
    if is_gbm and fixed_trees:
        m.params["n_estimators"] = int(fixed_trees)
    elif is_gbm and cal:
        kw = {"X_val": Xcal, "y_val": cal["y"].astype(int), "groups_val": cal["group"]}
    m.fit(Xtr, tr["y"].astype(int), tr["group"], **kw)
    return m


def _merge(a: dict, b: dict) -> dict:
    if not a:
        return b
    if not b:
        return a
    return {k: np.concatenate([a[k], b[k]]) for k in a if k in b}


SPECIALIST_MODELS = ("conditional_logit", "lightgbm_ranker")


def _fit_family(names, factories, tr, cal, cal_train, te, cols, weight, label: str = ""):
    """Fit each model on ``tr``, calibrate on ``cal``, refit on train+calib and score ``te`` (the production recipe)."""
    Xcal = pd.DataFrame(cal["X"], columns=cols)
    Xte = pd.DataFrame(te["X"], columns=cols)
    cal_probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        fac = factories[name]
        ts = time.time()
        try:
            m1 = _fit(name, fac, tr, cols, cal, weight)
            calib = SoftmaxCalibrator().fit(m1.score(Xcal), cal["y"].astype(int), cal["group"])
            cal_probs[name] = calib.transform(m1.score(Xcal), cal["group"])
            m2 = m1 if name in BASELINES else _fit(name, fac, _merge(tr, cal_train), cols, cal, weight,
                                                   fixed_trees=n_trees(m1))
            test_probs[name] = calib.transform(m2.score(Xte), te["group"])
        except Exception as exc:   # one failing model must not kill the backtest
            log.error("model %s%s failed: %s", name, label, exc, exc_info=True)
            continue
        log.info("%s%s: %.1fs", name, label, time.time() - ts)
    return cal_probs, test_probs


def _gids_in_order(groups: np.ndarray) -> np.ndarray:
    _, first = np.unique(groups, return_index=True)
    return groups[np.sort(first)]


def route(general: tuple[np.ndarray, np.ndarray], special: tuple[np.ndarray, np.ndarray],
          groups: np.ndarray, special_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the specialist's probabilities for the rows/groups selected by ``special_mask`` (rows of whole groups)."""
    p = general[0].copy()
    p[special_mask] = special[0]
    po = general[1].copy()
    order = _gids_in_order(groups)
    spec_order = _gids_in_order(groups[special_mask])
    spec_po = dict(zip(spec_order.tolist(), special[1].tolist()))
    for i, g in enumerate(order.tolist()):
        if g in spec_po:
            po[i] = spec_po[g]
    return p, po


def run_backtest(cfg: ModelConfig | None = None, progress: Callable[[float, str], None] | None = None,
                 quick: bool = False, years: list[int] | None = None, ablations: bool = True,
                 store: ProblemStore | None = None, write_docs: bool = True) -> dict[str, Any]:
    cfg = cfg or get_settings().model
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    t0 = time.time()
    store = store or build(cfg=cfg, progress=lambda p, m: progress(0.3 * p, m))
    G = store.groups
    cols = store.columns
    all_years = sorted(G["year"].unique())
    test_years = years or [y for y in all_years if y >= cfg.backtest_first_year]
    if not test_years:
        raise InsufficientDataError(f"No test years >= {cfg.backtest_first_year} in the feature store.")
    factories = model_factories(quick)
    th = train_horizons(cfg)
    weight = 1.0 / len(th)
    G_fit = G[G["horizon"].isin(th)]          # problems models are trained / calibrated on
    per_group: list[pd.DataFrame] = []
    fighter_rows: list[pd.DataFrame] = []
    reliab: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    ens_weights: dict[int, dict[str, float]] = {}
    fold_info = []
    for fi, Y in enumerate(test_years):
        progress(0.3 + 0.6 * fi / len(test_years), f"Backtest fold {Y}: training models")
        b_train, b_cal = fold_bounds(Y, cfg)
        g_tr = G_fit[G_fit["event_date"] < b_train]["gid"].to_numpy()
        g_cal = G_fit[(G_fit["event_date"] >= b_train) & (G_fit["event_date"] < b_cal)]["gid"].to_numpy()
        g_te = G[G["year"] == Y]["gid"].to_numpy()
        if len(g_tr) < 150 or len(g_cal) < 20 or len(g_te) == 0:
            log.warning("skipping fold %s (train=%d calib=%d test=%d groups)", Y, len(g_tr), len(g_cal), len(g_te))
            continue
        yrs_tr = [y for y in all_years if y <= Y - 1]
        tr = _subset(store.load(yrs_tr, "train"), g_tr)
        cal = _subset(store.load([Y - 2, Y - 1], "full"), g_cal)
        cal_train = _subset(store.load([Y - 2, Y - 1], "train"), g_cal)
        te = _subset(store.load([Y], "full"), g_te)
        cal_probs, test_probs = _fit_family(list(factories), factories, tr, cal, cal_train, te, cols, weight,
                                            f" (fold {Y})")
        learned = [n for n in cal_probs if n not in BASELINES]
        if len(learned) >= 2:
            pool = LinearPool().fit([cal_probs[n] for n in learned], cal["y"].astype(int), cal["group"])
            test_probs["ensemble"] = pool.combine([test_probs[n] for n in learned])
            ens_weights[Y] = {n: float(w) for n, w in zip(learned, pool.weights_)}
        # numbered-event specialists: same recipe on numbered events only, routed for numbered test events
        num = set(G.loc[G["event_type"] == "numbered", "gid"].tolist())
        g_tr_n = np.array(sorted(num & set(g_tr.tolist())))
        g_cal_n = np.array(sorted(num & set(g_cal.tolist())))
        te_mask = np.isin(te["group"], list(num))
        if len(g_tr_n) >= 60 and len(g_cal_n) >= 8 and te_mask.any():
            spec_names = [n for n in SPECIALIST_MODELS if n in factories]
            cp_n, tp_n = _fit_family(spec_names, factories, _subset(tr, g_tr_n), _subset(cal, g_cal_n),
                                     _subset(cal_train, g_cal_n), _subset(te, np.unique(te["group"][te_mask])),
                                     cols, weight, f" [numbered specialist, fold {Y}]")
            if cp_n:
                cal_n = _subset(cal, g_cal_n)
                if len(cp_n) >= 2:
                    pn = LinearPool().fit([cp_n[n] for n in cp_n], cal_n["y"].astype(int), cal_n["group"])
                    spec = pn.combine([tp_n[n] for n in cp_n])
                else:
                    spec = next(iter(tp_n.values()))
                base = test_probs.get("ensemble") or test_probs.get("conditional_logit")
                if base is not None:
                    test_probs["segmented"] = route(base, spec, te["group"], te_mask)
        for name, (p_rows, p_other) in test_probs.items():
            go = group_outcomes(p_rows, p_other, te["y"].astype(int), te["group"])
            go["model"] = name
            go["test_year"] = Y
            per_group.append(go)
            reliab.setdefault(name, []).append((p_rows.astype(float), te["y"].astype(int)))
            marg = fighter_marginals(p_rows, te["f1"], te["f2"], te["group"])
            marg["model"] = name
            fighter_rows.append(marg)
        fold_info.append({"year": Y, "train_groups": int(len(g_tr)), "calib_groups": int(len(g_cal)),
                          "test_groups": int(len(g_te)), "train_until": b_train, "calib_until": b_cal})
    if not per_group:
        raise InsufficientDataError("The backtest produced no folds - not enough historical data.")
    PG = pd.concat(per_group, ignore_index=True).merge(G, left_on="group", right_on="gid", how="left")
    progress(0.92, "Aggregating metrics")
    report = _report(PG, pd.concat(fighter_rows, ignore_index=True), reliab, store, cfg, ens_weights, fold_info)
    if ablations:
        progress(0.94, "Ablation studies")
        report["ablations"] = run_ablations(store, cfg, test_years[-4:] if not quick else test_years[-2:])
    report["runtime_seconds"] = round(time.time() - t0, 1)
    report["generated_at"] = db.utcnow_iso()
    save_report(report)
    if write_docs:
        write_results_md(sanitize(report))
    progress(1.0, f"Backtest finished: selected {report['selected_model']}")
    return report


def _report(PG: pd.DataFrame, FM: pd.DataFrame, reliab, store: ProblemStore, cfg: ModelConfig,
            ens_weights, fold_info) -> dict[str, Any]:
    from .models.metrics import evaluate_choice as _ec  # noqa: F401  (documented equivalence)

    prim = cfg.primary_horizon
    comparison, by_h, by_era, by_type, by_year, by_announcement = [], [], [], [], [], []
    truth = {int(r.gid): {r.true1, r.true2} for r in store.groups.itertuples()}
    for name, g in PG.groupby("model"):
        gp = g[g["horizon"] == prim]
        s = summarize(gp)
        fm = FM[(FM["model"] == name) & FM["group"].isin(gp["group"])]
        fe = evaluate_fighters(fm[["group", "fighter", "p"]], {k: v for k, v in truth.items() if k in set(gp["group"])})
        p_all = np.concatenate([p for p, _ in reliab[name]])
        y_all = np.concatenate([y for _, y in reliab[name]])
        comparison.append({"model": name, **s, "ece": _ece(p_all, y_all),
                           "fighter_top1": fe.get("top1_hit"), "fighter_top3": fe.get("top3_hit"),
                           "fighter_top5": fe.get("top5_hit"), "fighter_top10": fe.get("top10_hit"),
                           "fighter_both_top5": fe.get("both_top5"), "fighter_recall_at_5": fe.get("recall_at_5"),
                           "fighter_brier": fe.get("brier"),
                           "fighter_log_loss": fe.get("log_loss"), "fighter_precision_at_2": fe.get("precision_at_2"),
                           "fighter_ece": fe.get("ece"), "is_baseline": name in BASELINES})
        for h, gh in g.groupby("horizon"):
            by_h.append({"model": name, "horizon_days": int(h), **summarize(gh)})
        for era, lo, hi in ERAS:
            ge = gp[(gp["year"] >= lo) & (gp["year"] <= hi)]
            if len(ge):
                by_era.append({"era": era, "model": name, **summarize(ge)})
        for et, ge in gp.groupby("event_type"):
            by_type.append({"event_type": et, "model": name, **summarize(ge)})
        if "announced_at_cutoff" in g:
            for h, gh in g.groupby("horizon"):
                ann = known_at_cutoff(gh)
                for et in ("all", "numbered", "fight_night"):
                    for flag in (False, True):
                        ge = gh[((gh["event_type"] == et) if et != "all" else True) & (ann == flag)]
                        if len(ge):
                            by_announcement.append({"event_type": et, "announced": flag, "label": ANNOUNCEMENT_LABELS[flag],
                                                    "horizon_days": int(h), "model": name, **summarize(ge)})
        for yv, ge in gp.groupby("year"):
            by_year.append({"year": int(yv), "model": name, **summarize(ge)})
    comp = pd.DataFrame(comparison)
    learned = comp[~comp["is_baseline"]]
    general = learned[learned["model"] != "segmented"]
    selected = general.sort_values("log_loss").iloc[0]["model"] if len(general) else comp.sort_values("log_loss").iloc[0]["model"]
    # numbered events: use the specialists (segmented) only if they beat the selected general model there
    num_ll = {r["model"]: r["log_loss"] for r in by_type if r["event_type"] == "numbered"}
    route_numbered = bool("segmented" in num_ll and selected in num_ll and num_ll["segmented"] < num_ll[selected])
    calibration = []
    for name, parts in reliab.items():
        p_all = np.concatenate([p for p, _ in parts])
        y_all = np.concatenate([y for _, y in parts])
        calibration.append({"model": name, "bins": _bins(p_all, y_all), "ece": _ece(p_all, y_all)})
    fighter_cal = []
    for name in PG["model"].unique():
        gp = PG[(PG["model"] == name) & (PG["horizon"] == prim)]
        fm = FM[(FM["model"] == name) & FM["group"].isin(gp["group"])]
        yv = np.array([f in truth[int(g)] for g, f in zip(fm["group"], fm["fighter"])], dtype=int)
        fighter_cal.append({"model": name, "bins": _bins(fm["p"].to_numpy(), yv), "ece": _ece(fm["p"].to_numpy(), yv)})
    recall = [{"horizon_days": int(h), **v} for h, v in store.recall.items()]
    return {
        "available": True, "selected_model": selected, "config": asdict(cfg), "folds": fold_info,
        "comparison": comp.sort_values("log_loss").to_dict("records"),
        "by_horizon": by_h, "by_era": by_era, "by_event_type": by_type, "by_year": by_year,
        "by_announcement": by_announcement, "route_numbered": route_numbered,
        "numbered_model": "segmented" if route_numbered else selected,
        "calibration": calibration, "fighter_calibration": fighter_cal, "candidate_recall": recall,
        "ensemble_weights": {str(k): v for k, v in ens_weights.items()},
        "factor_analysis": factor_analysis(store),
        "baselines_note": ("rank_heuristic = champion-vs-highest-ranked rule of thumb; elo_baseline = higher combined Elo. "
                           "Both are calibrated the same way as the learned models so the comparison is fair."),
        "n_test_events_primary": int(PG[(PG['horizon'] == prim)]["event_id"].nunique()),
        "primary_horizon": prim,
    }


BIN_EDGES = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0000001]


def _bins(p: np.ndarray, y: np.ndarray) -> list[dict]:
    out = []
    idx = np.digitize(p, BIN_EDGES) - 1
    for b in range(len(BIN_EDGES) - 1):
        m = idx == b
        if m.sum():
            out.append({"p_mean": float(p[m].mean()), "freq": float(y[m].mean()), "count": int(m.sum())})
    return out


def _ece(p: np.ndarray, y: np.ndarray) -> float:
    bins = _bins(p, y)
    n = sum(b["count"] for b in bins)
    return float(sum(b["count"] * abs(b["p_mean"] - b["freq"]) for b in bins) / n) if n else float("nan")


def factor_analysis(store: ProblemStore) -> list[dict]:
    """Which fighter attributes actually correlate with being booked as a headliner (weighted to the full pool)."""
    z = store.stage_a()
    X = pd.DataFrame(z["X"], columns=store.stage_a_columns)
    y = z["y"].astype(float)
    w = z["w"].astype(float)
    out = []
    for c in FIGHTER_FEATURES:
        if c not in X:
            continue
        x = X[c].to_numpy(dtype=float)
        m = ~np.isnan(x)
        if m.sum() < 500 or np.nanstd(x[m]) == 0:
            continue
        xw, yw, ww = x[m], y[m], w[m]
        mx, my = np.average(xw, weights=ww), np.average(yw, weights=ww)
        cov = np.average((xw - mx) * (yw - my), weights=ww)
        sx = math.sqrt(np.average((xw - mx) ** 2, weights=ww))
        sy = math.sqrt(np.average((yw - my) ** 2, weights=ww))
        corr = cov / (sx * sy) if sx > 0 and sy > 0 else 0.0
        hi, lo = _decile_masks(xw, ww)
        out.append({"feature": c, "label": label(c), "correlation": float(corr),
                    "headliner_rate_top_decile": float(np.average(yw[hi], weights=ww[hi])) if hi.any() else None,
                    "headliner_rate_bottom_decile": float(np.average(yw[lo], weights=ww[lo])) if lo.any() else None,
                    "coverage": float(w[m].sum() / w.sum()) if w.sum() > 0 else float(m.mean())})
    out.sort(key=lambda r: -abs(r["correlation"]))
    return out


def _weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x, kind="mergesort")
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, q * cw[-1], side="left"), len(x) - 1)])


def _decile_masks(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top / bottom 10% of the (weighted) fighter pool.

    Quantiles are weighted, because the stage-A rows over-sample headliners (all positives, ~100 negatives with
    weight N/k). With heavily tied values (binary flags, counts that are 0 for most fighters) ``x >= q90`` can
    cover the whole pool, so the comparison group is shrunk to ``x > q90`` (resp. ``x < q10``) whenever the
    inclusive one holds more than half of the pool weight and the strict one is not empty."""
    tot = w.sum()
    q_lo, q_hi = _weighted_quantile(x, w, 0.1), _weighted_quantile(x, w, 0.9)
    hi = x >= q_hi
    if w[hi].sum() > 0.5 * tot and (x > q_hi).any():
        hi = x > q_hi
    lo = x <= q_lo
    if w[lo].sum() > 0.5 * tot and (x < q_lo).any():
        lo = x < q_lo
    return hi, lo


ABLATION_GROUPS = {
    "no_booking_proxy": ("Without booking/availability features (tests sensitivity to the backtest booking proxy)",
                         ["booked_any", "booked_both", "booked_gap_min", "queue_best", "queue_worst", "challenger_queue_pos"]),
    "no_official_rankings": ("Without official rankings (Elo-derived ranks only)",
                             ["rank_official_best", "rank_official_worst", "both_ranked", "rank_change_max", "rank_change_min",
                              "any_next_fight_listed", "any_unavailable_note"]),
    "no_popularity": ("Without Wikipedia popularity", ["pv_3m_max", "pv_3m_min", "pv_12m_max_max", "pv_12m_max_min", "pvmax_x_numbered"]),
    "no_headlining_history": ("Without previous headlining history",
                              ["main_events_max", "main_events_min", "numbered_mains_max", "numbered_mains_min", "fn_mains_max",
                               "fn_mains_min", "mains_3y_max", "mains_3y_min", "mains_x_numbered", "any_last_main", "co_mains_max", "co_mains_min"]),
    "no_host_country": ("Without host-country / region features", ["host_match_count", "host_x_fn", "host_x_numbered",
                                                                    "region_match_count", "cis_at_gulf_count"]),
    "no_article_signal": ("Without the event-article rumour/report signal",
                          ["art_mentioned_count", "art_on_card_count", "art_mention_x_numbered"]),
    "no_apex": ("Without UFC Apex venue features", ["apex_event", "apex_x_rankbest", "apex_x_mains", "apex_x_title"]),
    "no_earned_shot": ("Without 'earned the title shot' features",
                       ["last_win_vs_ranked_count", "last_win_vs_top5_count", "last_main_win_count", "challenger_earned"]),
    "no_next_fight": ("Without the rankings 'next fight' event/opponent features",
                      ["nf_this_mutual", "nf_this_count", "nf_other_count", "nf_mutual_other", "nf_mutual_unresolved",
                       "nf_this_rule_top"]),
}


def run_ablations(store: ProblemStore, cfg: ModelConfig, years: list[int]) -> list[dict]:
    """Conditional logit with feature groups removed (fast, transparent), evaluated on the most recent test years."""
    G = store.groups
    cols = store.columns
    th = train_horizons(cfg)
    G_fit = G[G["horizon"].isin(th)]
    out = []
    variants = {"full_model": ("All features", [])} | ABLATION_GROUPS
    results: dict[str, list[pd.DataFrame]] = {k: [] for k in variants}
    for Y in years:
        b_train, b_cal = fold_bounds(Y, cfg)
        g_tr = G_fit[G_fit["event_date"] < b_train]["gid"].to_numpy()
        g_cal = G_fit[(G_fit["event_date"] >= b_train) & (G_fit["event_date"] < b_cal)]["gid"].to_numpy()
        g_te = G[(G["year"] == Y) & (G["horizon"] == cfg.primary_horizon)]["gid"].to_numpy()
        tr = _subset(store.load([y for y in store.years if y <= Y - 1], "train"), g_tr)
        cal = _subset(store.load([Y - 2, Y - 1], "full"), g_cal)
        te = _subset(store.load([Y], "full"), g_te)
        if not tr or not te or not cal:
            continue
        for name, (_, drop) in variants.items():
            keep = [i for i, c in enumerate(cols) if c not in set(drop)]
            kc = [cols[i] for i in keep]
            m = ConditionalLogit(l2=1.0).fit(pd.DataFrame(tr["X"][:, keep], columns=kc), tr["y"].astype(int), tr["group"],
                                             offset=tr["offset"].astype(float), weight=np.full(len(tr["y"]), 1 / len(th)))
            calib = SoftmaxCalibrator().fit(m.score(pd.DataFrame(cal["X"][:, keep], columns=kc)), cal["y"].astype(int), cal["group"])
            p, po = calib.transform(m.score(pd.DataFrame(te["X"][:, keep], columns=kc)), te["group"])
            results[name].append(group_outcomes(p, po, te["y"].astype(int), te["group"]))
    numbered = set(G.loc[G["event_type"] == "numbered", "gid"].tolist())
    unknown = set(G.loc[~known_at_cutoff(G), "gid"].tolist())
    for name, (desc, _) in variants.items():
        if results[name]:
            res = pd.concat(results[name])
            s = summarize(res)
            num = res[res["group"].isin(numbered)]
            s_num = {f"numbered_{k}": v for k, v in summarize(num).items()} if len(num) else {}
            un = res[res["group"].isin(unknown)]
            s_un = {f"unannounced_{k}": v for k, v in summarize(un).items()} if len(un) else {}
            out.append({"name": name, "description": desc, **s, **s_num, **s_un})
    return out


def sanitize(o):
    """Recursively convert numpy types and NaN/inf to JSON-safe values (NaN -> None)."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return [sanitize(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save_report(report: dict[str, Any]) -> None:
    path = get_settings().artifacts_dir / "backtest_latest.json"
    report = sanitize(report)
    path.write_text(json.dumps(report, default=_json_default, indent=1), encoding="utf-8")
    with db.session() as conn:
        conn.execute("INSERT INTO model_runs(created_at, kind, model_version, status, config, summary, artifact_path) "
                     "VALUES (?,?,?,?,?,?,?)",
                     (db.utcnow_iso(), "backtest", report.get("selected_model"), "succeeded",
                      json.dumps(report.get("config"), default=str),
                      json.dumps({"comparison": report.get("comparison")}, default=_json_default), str(path)))


def load_report() -> dict[str, Any] | None:
    path = get_settings().artifacts_dir / "backtest_latest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------- RESULTS.md
def _p(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def results_markdown(rep: dict[str, Any]) -> str:
    """Human-readable summary of a backtest report (written to docs/RESULTS.md)."""
    sel = rep.get("selected_model")
    prim = rep.get("primary_horizon")
    L = [
        "# Backtest results",
        "",
        f"Generated {rep.get('generated_at')} by `python -m ufcpredictor backtest` "
        f"(runtime {rep.get('runtime_seconds')} s). Regenerated automatically by every backtest; the same numbers are "
        "shown on the *Model Performance* page.",
        "",
        f"Out-of-sample, rolling-origin evaluation: each test year is predicted by models trained only on earlier events "
        f"(90-day embargo), with predictions made **{prim} days before each event** unless stated otherwise. "
        f"{rep.get('n_test_events_primary')} test events. Probabilities include an explicit *other* outcome. "
        f"Candidate sets contain up to {(rep.get('config') or {}).get('max_pairs', 1200):,} matchups per event, so a "
        "random guess has ~0.1% top-1 accuracy or less.",
        "",
        f"**Selected model (lowest log loss): `{sel}`**",
        "",
    ]
    ann_rows = [r for r in rep.get("by_announcement", []) if r.get("horizon_days") is not None]
    head = [r for r in ann_rows if r["model"] == sel and r["event_type"] == "all" and not r["announced"]]
    if head:
        L += ["## Headline: events whose main event was not yet public at prediction time", "",
              "The honest measure of predicting a headliner *before* it is known, and what the live tracker scores: the "
              "event's Wikipedia article did not yet state the main event **and** the rankings did not yet list the two "
              "fighters as each other's next fight at the cutoff.", "",
              "| Days before event | Events | Top-1 | Top-3 | Top-5 | Log loss |", "|---|---|---|---|---|---|"]
        for r in sorted(head, key=lambda r: r["horizon_days"]):
            L.append(f"| {r['horizon_days']} | {r['n_events']} | {_p(r['top1'])} | {_p(r['top3'])} | {_p(r['top5'])} | "
                     f"{r['log_loss']:.3f} |")
        L += ["", f"### Known vs not yet known, by event type ({prim} days before)", "",
              "| Event type | Subset | Events | Top-1 | Top-3 | Top-5 | Log loss |", "|---|---|---|---|---|---|---|"]
        for r in ann_rows:
            if r["model"] == sel and r["horizon_days"] == prim:
                L.append(f"| {r['event_type'].replace('_', ' ')} | {r['label']} | {r['n_events']} | {_p(r['top1'])} | "
                         f"{_p(r['top3'])} | {_p(r['top5'])} | {r['log_loss']:.3f} |")
        L.append("")
    L += [
        "## Model comparison (matchup level, all events)",
        "",
        "| Model | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE ×1000 | Fighter top-1 | Fighter top-5 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in rep.get("comparison", []):
        name = f"**{c['model']}**" if c["model"] == sel else c["model"] + (" (baseline)" if c.get("is_baseline") else "")
        L.append(f"| {name} | {_p(c.get('top1'))} | {_p(c.get('top3'))} | {_p(c.get('top5'))} | {c.get('log_loss', float('nan')):.3f} | "
                 f"{c.get('brier', float('nan')):.3f} | {1000 * (c.get('ece') or 0):.3f} | {_p(c.get('fighter_top1'))} | {_p(c.get('fighter_top5'))} |")
    L += ["", "*Fighter top-k*: at least one of the two actual headliners is among the model's k most likely headliners.",
          "", "## Selected model by event type", "", "| Event type | Events | Top-1 | Top-3 | Top-5 | Log loss |", "|---|---|---|---|---|---|"]
    for r in rep.get("by_event_type", []):
        if r["model"] == sel:
            L.append(f"| {r['event_type']} | {r['n_events']} | {_p(r['top1'])} | {_p(r['top3'])} | {_p(r['top5'])} | {r['log_loss']:.3f} |")
    nm = rep.get("numbered_model") or sel
    L += ["", f"## Numbered events (model used for numbered events: `{nm}`)", "",
          "| Subset | Events | Top-1 | Top-3 | Top-5 | Log loss |", "|---|---|---|---|---|---|"]
    for r in rep.get("by_event_type", []):
        if r["model"] == nm and r["event_type"] == "numbered":
            L.append(f"| all numbered events | {r['n_events']} | {_p(r['top1'])} | {_p(r['top3'])} | {_p(r['top5'])} | {r['log_loss']:.3f} |")
    for r in rep.get("by_announcement", []):
        if (r["model"] == nm and r["event_type"] == "numbered"
                and r.get("horizon_days", prim) == prim):
            L.append(f"| {r['label']} | {r['n_events']} | {_p(r['top1'])} | {_p(r['top3'])} | {_p(r['top5'])} | {r['log_loss']:.3f} |")
    L += ["", "*Not yet announced or listed* = at the cutoff the event's Wikipedia article did not yet state a main event "
          "and the rankings did not list the pairing as each other's next fight: the honest measure of predicting a "
          "headliner before it is known (what the live tracker scores)."]
    L += ["", "## Selected model by era", "", "| Era | Events | Top-1 | Top-3 | Top-5 | Log loss |", "|---|---|---|---|---|---|"]
    for r in rep.get("by_era", []):
        if r["model"] == sel:
            L.append(f"| {r['era']} | {r['n_events']} | {_p(r['top1'])} | {_p(r['top3'])} | {_p(r['top5'])} | {r['log_loss']:.3f} |")
    L += ["", "## Selected model by prediction horizon", "", "| Days before event | Top-1 | Top-3 | Top-5 | Log loss |", "|---|---|---|---|---|"]
    for r in rep.get("by_horizon", []):
        if r["model"] == sel:
            L.append(f"| {r['horizon_days']} | {_p(r['top1'])} | {_p(r['top3'])} | {_p(r['top5'])} | {r['log_loss']:.3f} |")
    L += ["", "## Candidate recall", "", "Share of real main events whose exact pairing was in the candidate set "
          "(the rest can only be scored through the *other* outcome).", "", "| Horizon | Pair recall | Fighter recall |", "|---|---|---|"]
    for r in rep.get("candidate_recall", []):
        L.append(f"| {r['horizon_days']} d | {_p(r.get('pair_recall'))} | {_p(r.get('fighter_recall'))} |")
    if rep.get("ablations"):
        L += ["", f"## Ablations (conditional logit, most recent test years, {prim} days before)", "",
              "| Variant | Top-1 | Top-3 | Log loss | Not yet known: top-1 | top-3 | log loss | Numbered top-1 | Numbered top-3 | Numbered log loss |",
              "|---|---|---|---|---|---|---|---|---|---|"]

        def _f(x):
            return f"{(x if x is not None else float('nan')):.3f}"

        for a in rep["ablations"]:
            L.append(f"| {a['description']} | {_p(a.get('top1'))} | {_p(a.get('top3'))} | {_f(a.get('log_loss'))} | "
                     f"{_p(a.get('unannounced_top1'))} | {_p(a.get('unannounced_top3'))} | {_f(a.get('unannounced_log_loss'))} | "
                     f"{_p(a.get('numbered_top1'))} | {_p(a.get('numbered_top3'))} | {_f(a.get('numbered_log_loss'))} |")
    fa = rep.get("factor_analysis") or []
    if fa:
        L += ["", "## What correlates with being booked as a headliner (fighter level)", "",
              "| Factor | Correlation | Headliner rate, top 10% | bottom 10% |", "|---|---|---|---|"]
        for f in fa[:15]:
            L.append(f"| {f['label']} | {f['correlation']:+.3f} | {_p(f.get('headliner_rate_top_decile'))} | {_p(f.get('headliner_rate_bottom_decile'))} |")
    L += ["", SAME_DAY_RESULTS_MD]
    L += ["", "These are historical, out-of-sample estimates of a statistical model, not guarantees about future bookings.", ""]
    return "\n".join(L)


# Live-only adjustments (predict.py) cannot be scored by the per-event backtest above: they need every card predicted
# on the same day. They were measured once with a same-day harness on the same folds (2026-11-17); kept here so a
# regenerated RESULTS.md does not lose them.
SAME_DAY_RESULTS_MD = """## Same-day predictions of neighbouring cards (live-only adjustments)

Measured 2026-11-17 with the backtest's fold models (all model families, ensemble) on the 540 test events 2014-2026.
Each event is predicted 60 days out **together with every other card within 6 weeks of it, from the same cutoff**,
with a realistic booking proxy: another card's main event only counts as a booking if it was already public at the
cutoff (article or rankings listing), as live. Paired bootstrap (2,000 resamples over events), 95% intervals.

How often the same pairing tops several cards predicted on the same day: the top-1 pairing of 68% of events is also
the top-1 pairing of another unannounced card within 6 weeks (78% within that card's top 3); for events whose main
event was not yet public, 74% / 82%. Those shared favourites headlined the event 6.0% of the time and the other card
4.1% (not-yet-public events: 1.0% / 4.4%): they mostly reflect how little a card 60 days out reveals, not a pairing two
cards are fighting over. Pushing them apart harder than the probability calculus does (discount exponent 2-8 instead
of 1) gave a worse log loss than exponent 1 and no consistent top-k gain (top-1 -2.2 to +0.4 points).

Joint scheduling (`predict.joint_weights`): a Fight Night's probabilities are multiplied by the chance that neither
fighter headlines another unannounced card within 42 days (mean-field fixed point), numbered events are left as
scored. "Before" is the previous live rule (earlier cards only, every event type).

| Subset | Events | Top-1 before / after | Top-3 before / after | Top-5 before / after | Log loss before / after | Log-loss change (95% CI) |
|---|---|---|---|---|---|---|
| all events | 540 | 11.3% / 11.5% | 18.5% / 18.7% | 23.1% / 23.1% | 4.430 / 4.417 | -0.013 (-0.022 to -0.003) |
| numbered | 163 | 22.1% / 22.1% | 31.9% / 31.9% | 38.7% / 38.7% | 4.572 / 4.557 | -0.015 (-0.032 to +0.001) |
| Fight Night | 366 | 6.6% / 6.8% | 12.8% / 13.1% | 16.7% / 16.7% | 4.420 / 4.409 | -0.011 (-0.024 to +0.001) |
| not yet public | 359 | 1.7% / 1.7% | 3.1% / 3.1% | 4.7% / 4.7% | 4.786 / 4.770 | -0.016 (-0.026 to -0.007) |

Without any cross-event adjustment the same events score 11.5% / 18.7% / 23.3% / 4.443. With the backtest's own
(hindsight) booking proxy instead of the realistic one, top-1 is 12.8%: the proxy's knowledge of other cards' main
events is worth about 1.3 points of top-1 at 60 days.

Unknown venue (`predict.venue_scenarios`): 173 Fight Nights 2021-2026, 60 days out. Scored with the location removed
(as live for a card whose venue is not announced) the log loss is 4.035 (top-1 15.0%); averaging a UFC Apex scoring
and a US arena scoring gives 3.839 (16.2%), change -0.196 (-0.405 to -0.026); with the real location, 3.935 (16.2%)."""


def write_results_md(rep: dict[str, Any]) -> None:
    from .config import PROJECT_ROOT

    try:
        target = PROJECT_ROOT / "docs" / "RESULTS.md"
        # only the project's own dataset may overwrite the committed results (tests use temporary data dirs)
        if target.parent.exists() and get_settings().data_dir.resolve() == (PROJECT_ROOT / "data").resolve():
            target.write_text(results_markdown(rep), encoding="utf-8")
        (get_settings().artifacts_dir / "RESULTS.md").write_text(results_markdown(rep), encoding="utf-8")
    except Exception:
        log.warning("could not write RESULTS.md", exc_info=True)
