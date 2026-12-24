"""BonusCast: each bout's chance of winning Fight of the Night (FOTN) and of producing a Performance of the Night (POTN).

Problem
-------
On fight night the UFC hands out a few bonuses per card: usually one Fight of the Night (the bout) and two to four
Performance of the Night awards (fighters; Knockout / Submission of the Night until 2014). For every bout of an
upcoming card BonusCast estimates

    P(FOTN)  - the bout is named Fight of the Night
    P(POTN)  - one of its two fighters wins a Performance of the Night (almost always the winner, by a finish)

Model
-----
One row per bout of every card whose Wikipedia bonus section was read (``bonuses.py``). Every feature is
point-in-time: both fighters' UFC records before the event (``FighterHistory.state_at`` - strictly earlier bouts;
the side features of the fight-pick model ``fight_picks._side``), their bonuses at EARLIER events, and the bout
context known before fight night (card position, main / co-main event, 3 or 5 rounds, title fight, division, card
size). Bout features are symmetric (sums / maxima / minima of the two fighters, Elo closeness), so the corner
order never matters.

A scorer (L2 logistic regression or LightGBM, whichever has the lower out-of-sample log loss) gives each bout a
log-odds score ``s``. Bonuses are awarded per card, so the probabilities are normalised WITHIN the card:

    p_i = sigmoid(s_i + c),   c chosen so that  sum_i p_i = K

where ``K`` is the expected number of awarded bouts for the card - the mean over a window of previous cards
(FOTN ~1, POTN ~2-3 depending on the era). This is the conditional-logit idea of MatchCast / CardCast extended to
several winners per card: the scores only decide how the card's expected awards are shared out.

BonusCast 1.5 (internal version 2) adds the fight week and the 2026 bonus regime: a fighter who missed weight at the
official weigh-ins is not eligible for bonus money, so the bout's POTN score is cut by that fighter's share
(``potn_offset``) and the FOTN scorer sees how many of the two missed (``miss_n``); and from UFC 324 (24 January
2026, $100k bonuses + $25k for every other finish) K is the mean of that regime's own cards once there are
REGIME_MIN_CARDS of them. Tested and left out (docs/METHODOLOGY.md section 13): closeness from the pre-fight line, a
card-level K from the expected finishes, and "entertainment history" features. Tested for 2.0 and left out (computed,
not used - ``extra_inputs``): ranking status, ESPN's card segments, and each fighter's highlight-finish history.

BonusCast 2.0 (internal version 3) chooses the length of K's window (20, 30, 50 or 80 cards) per award and per year
from the three years before it (``choose_k_window``: the window whose predictions of those years had the lowest log
loss, each year predicted by scorers fitted before it), instead of a fixed 30 cards. Tested for 2.0 and left out: a
tuned scorer (the logistic regression's C, LightGBM's settings, a logistic + boosted-trees hybrid, a within-card
centred fit, chosen the same way inside each training window), with or without the three input groups above.

BonusCast 2.5 (internal version 4) adds both fighters' fighting styles (``styles.py``: style axes and labels from each
fighter's own UFCStats bouts before the event; ``style_inputs``) to the FOTN scorer: the striking volume of the two,
striker vs striker, two high-volume strikers, grapplers in the bout, the submission threat, striker vs grappler and
grappling x striking. They lowered the FOTN log loss in 13 of 15 test years; for POTN they did not help and are left
out of that scorer.

Evaluation
----------
Rolling origin by year (``backtest``): every card of year Y is predicted by scorers trained on cards before
1 January Y, against baselines run through the same card normalisation: equal shares, "main event", card position,
and the highest combined finish rate. Metrics: FOTN top-1 hit rate per card, POTN precision / hit rate of the top-k
bouts, bout-level log loss and Brier score, and the card-level choice log loss of FOTN.

These are statistical estimates from public data for information and entertainment, not inside information.
"""
from __future__ import annotations

import json
import math
import re
import time
from datetime import date
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from .config import get_settings
from .ingest.normalize import base_division, is_womens_division
from .logging_setup import get_logger

log = get_logger("bonuscast")

# internal version -> public name (model_names.py): 2 = BonusCast 1.5 (weight misses, 2026 K); 3 = BonusCast 2.0 (the K
# window chosen from the cards before each year, ``choose_k_window``); 4 = BonusCast 2.5 (fighting styles in the FOTN
# scorer, ``STYLE_INPUTS``)
MODEL_VERSION = 4
TRAIN_START = "2006-01-01"   # bonus sections exist from 2006 (UFC 58 onwards)
FIRST_TEST_YEAR = 2012
# expected awards per card K: the mean of the previous K_WINDOW cards with bonus data. From BonusCast 2.0 the window is
# chosen per year and award among K_WINDOWS: the one with the lowest bout log loss over the K_SELECT_YEARS years before
# (each of those years predicted by scorers fitted before it), so the choice only ever sees earlier cards. K_WINDOW is
# the fallback while there are too few earlier years.
K_WINDOW = 30
K_WINDOWS = (20, 30, 50, 80)
K_SELECT_YEARS = 3
K_SELECT_MIN_CARDS = 20      # an inner year counts only when its scorer had at least this many earlier cards
DEFAULT_K = {"fotn": 1.0, "potn": 2.5}
# bonus regimes: from UFC 324 (24 January 2026) FOTN / POTN pay $100k and every other finish $25k; cards since then award
# a different mix (more finishes, fewer POTN bouts), so K is taken from the regime's own cards once there are enough
REGIME_STARTS = ("2026-01-24",)
REGIME_MIN_CARDS = 5
KINDS = ("logit", "lgbm")
DEFAULT_KIND = "logit"
# inverse L2 strength of the logistic regression (standardised features). Tested 2015-2026: C 0.01 / 0.05 / 0.2 / 1 gave
# POTN log loss 0.4987 / 0.5006 / 0.5021 / 0.5028 and FOTN 0.2150 / 0.2147 / 0.2149 / 0.2153
LOGIT_C = 0.01
TOP_N = {"fotn": 3, "potn": 4}
DISCLAIMER = ("BonusCast estimates which fights are most likely to earn the UFC's fight-night bonuses from both fighters' "
              "finishing and striking records, earlier bonuses and the card. Bonuses are chosen by the UFC on the night, "
              "so these are predictions for information and entertainment, not betting advice.")

SIDE = ["elo", "n_fights", "win_rate", "ko_rate", "sub_rate", "dec_rate", "finished_rate", "slpm", "sapm", "sig_acc",
        "sig_def", "td15", "sub15", "kd_rate", "age", "layoff", "title_fights", "main_events", "avg_fight_min",
        "distance_rate", "slpm_last3", "sapm_last3", "win_streak", "loss_streak"]
FEATURES = [
    # finishing
    "fin_sum", "fin_max", "fin_min", "ko_sum", "ko_max", "sub_sum", "sub_max", "dec_sum", "finished_sum", "finished_max",
    "kd_sum", "sub15_sum",
    # pace / striking
    "slpm_sum", "sapm_sum", "slpm_max", "sapm_max", "slpm3_sum", "sapm3_sum", "sig_acc_max", "sig_def_min", "td15_sum",
    # fight length
    "fight_min_mean", "distance_mean",
    # bonuses at earlier events
    "fotn_prev_sum", "fotn_prev_max", "potn_prev_sum", "potn_prev_max", "bonus_rate_max", "bonus_rate_sum",
    "bonus_last3_sum",
    # ratings / experience
    "elo_mean", "elo_gap", "elo_close", "n_fights_min", "n_fights_sum", "debuts", "age_mean", "age_max",
    "main_events_sum", "title_fights_sum", "win_streak_max", "loss_streak_max", "layoff_max",
    # the bout and the card
    "main_event", "co_main", "bout_order", "order_from_bottom", "rel_pos", "n_bouts", "five_rounds", "title",
    "weight_lbs", "womens", "numbered",
    # fight week (v2): fighters of the bout who missed weight at the official weigh-ins (0 / 1 / 2)
    "miss_n",
]
# fighting styles (batch 4d): each fighter's style axes and label from ``styles.py`` as of the event (own UFCStats
# bouts strictly before the event day), combined symmetrically per bout (``style_inputs``)
STYLE_INPUTS = ["sty_pace", "sty_strikers", "sty_high_pace", "sty_grapplers", "sty_sub_threat", "sty_mixed",
                "sty_grap_vs_strk", "sty_unknown"]
STRIKER_LABELS = ("striker", "pressure striker", "counter striker")
GRAPPLER_LABELS = ("wrestler", "submission grappler")
HIGH_PACE = 10.0             # significant strikes attempted per minute (about the top quarter of 2022-2025 fighters)
STYLE_REASON_PACE = 20.0     # reason lines only: "high-volume styles" from 20 attempts per minute between the two
STYLE_REASON_SUB = 2.5       # ... and "submission threats" from 2.5 attempts per 15 minutes between the two
# features of each award's scorer: POTN handles missed weight with the eligibility rule (potn_offset), not a feature.
# From BonusCast 2.5 the FOTN scorer also reads both fighters' fighting styles (tested for POTN too and left out there)
AWARD_FEATURES = {"fotn": FEATURES + STYLE_INPUTS, "potn": [c for c in FEATURES if c != "miss_n"]}
# a fighter who misses weight is ineligible for bonus money: on the bonus data (2012-2026) such a fighter won a
# Performance of the Night after a finish win 2.9% of the time against 42.7% normally, i.e. about 7% of the usual chance
MISS_POTN_FACTOR = 0.07
BASELINES = {"uniform": [], "main_event": ["main_event"], "card_position": ["main_event", "co_main", "rel_pos", "five_rounds"],
             "finish_rate": ["fin_sum"]}
FACTOR_GROUPS = {
    "slot": ["main_event", "co_main", "bout_order", "order_from_bottom", "rel_pos", "five_rounds", "title", "n_bouts",
             "numbered"],
    "finishers": ["fin_sum", "fin_max", "fin_min", "ko_sum", "ko_max", "sub_sum", "sub_max", "dec_sum", "sub15_sum"],
    "power": ["kd_sum"],
    "durability": ["finished_sum", "finished_max"],
    "pace": ["slpm_sum", "sapm_sum", "slpm_max", "sapm_max", "slpm3_sum", "sapm3_sum", "sig_acc_max", "sig_def_min",
             "td15_sum", "fight_min_mean", "distance_mean"],
    "bonus_history": ["fotn_prev_sum", "fotn_prev_max", "potn_prev_sum", "potn_prev_max", "bonus_rate_max",
                      "bonus_rate_sum", "bonus_last3_sum"],
    "close": ["elo_close", "elo_gap"],
    "experience": ["n_fights_min", "n_fights_sum", "debuts", "main_events_sum", "title_fights_sum", "elo_mean"],
    "division": ["weight_lbs", "womens"],
    "style": list(STYLE_INPUTS),
}
# career rates are shrunk toward these typical UFC values by SHRINK_FIGHTS pseudo-fights (bout_features)
SHRINK_FIGHTS = 3.0
SHRINK_PRIOR = {"ko_rate": 0.2, "sub_rate": 0.1, "dec_rate": 0.25, "finished_rate": 0.2, "kd_rate": 0.3, "slpm": 3.5,
                "sapm": 3.5, "slpm_last3": 3.5, "sapm_last3": 3.5, "sub15": 0.5, "td15": 1.3}
DIV_WEIGHT = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
              "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205, "Heavyweight": 265}


# =============================================================================================== card normalisation
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def normalise_card(scores, k: float) -> np.ndarray:
    """p_i = sigmoid(s_i + c) with the card offset c chosen so that sum(p) = k (0 < k < n; clipped into range).

    Monotone in c, so a bisection finds it; equal scores give k / n each. ``scores`` are log-odds."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return s
    s = np.where(np.isfinite(s), s, np.nanmedian(s) if np.isfinite(s).any() else 0.0)
    k = float(min(max(k, 1e-6), n - 1e-6))
    lo, hi = -60.0 - s.max(), 60.0 - s.min()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _sigmoid(s + mid).sum() > k:
            hi = mid
        else:
            lo = mid
    return _sigmoid(s + 0.5 * (lo + hi))


def normalise(scores: np.ndarray, card: np.ndarray, k: dict | pd.Series) -> np.ndarray:
    """``normalise_card`` for every card of a frame (``card`` = card id per row, ``k`` = expected awards per card)."""
    out = np.zeros(len(scores))
    idx = pd.Series(np.arange(len(scores))).groupby(np.asarray(card)).indices
    for c, rows in idx.items():
        out[rows] = normalise_card(scores[rows], float(k[c]))
    return out


# =============================================================================================== data
def _bonus_tables() -> tuple[dict[str, dict], dict[str, set], dict[str, set]]:
    """(awards by event, FOTN bout ids, POTN fighters by bout) from bonus_awards."""
    from .bonuses import awards_by_event

    ev = awards_by_event()
    fotn = {b for e in ev.values() for b in e["fotn"]}
    potn = {b: f for e in ev.values() for b, f in e["potn"].items()}
    return ev, fotn, potn


class BonusHistory:
    """Point-in-time bonus counts per fighter: FOTN / POTN at events strictly before a date."""

    def __init__(self, bouts: pd.DataFrame):
        ev, fotn, potn = _bonus_tables()
        pair = {r.bout_id: (r.fighter1_id, r.fighter2_id, r.date) for r in bouts.itertuples(index=False)}
        self.f: dict[str, list[str]] = {}
        self.p: dict[str, list[str]] = {}
        for b in fotn:
            if b in pair:
                f1, f2, d = pair[b]
                for f in (f1, f2):
                    if f:
                        self.f.setdefault(f, []).append(d)
        for b, fs in potn.items():
            if b in pair:
                for f in fs:
                    if f:
                        self.p.setdefault(f, []).append(pair[b][2])
        for dct in (self.f, self.p):
            for v in dct.values():
                v.sort()
        # each fighter's bout dates (for "bonuses in the last 3 fights")
        fb = pd.concat([bouts[["fighter1_id", "date", "bout_id"]].rename(columns={"fighter1_id": "f"}),
                        bouts[["fighter2_id", "date", "bout_id"]].rename(columns={"fighter2_id": "f"})]).dropna()
        self.fotn = fotn
        self.potn_pair = {(b, f) for b, fs in potn.items() for f in fs}
        self.fights = {f: g.sort_values("date")[["date", "bout_id"]].to_numpy().tolist() for f, g in fb.groupby("f")}
        self.start = min((e["date"] for e in ev.values()), default=None)

    def counts(self, f: str | None, when: str) -> tuple[float, float, float]:
        """(FOTN before ``when``, POTN before, bonuses in the last 3 UFC fights before)."""
        import bisect

        if not f:
            return 0.0, 0.0, 0.0
        nf = bisect.bisect_left(self.f.get(f, []), when)
        npot = bisect.bisect_left(self.p.get(f, []), when)
        last = [b for d, b in self.fights.get(f, []) if d < when][-3:]
        l3 = sum(int(b in self.fotn) + int((b, f) in self.potn_pair) for b in last)
        return float(nf), float(npot), float(l3)


# a weight miss is used only from a weigh-in report: sentences written after the fight (bonus notes, results, a miss at
# an earlier event mentioned in the article) are skipped, so the backtest sees only what was known on fight day
_NOT_WEIGH_IN = re.compile(r"bonus|of the night|won via|achieved|afterwards|his win|her win|originally|previous|earlier|"
                           r"ineligible for", re.I)


def weight_misses() -> set[tuple[str, str]]:
    """(fighter_id, event date) of every fighter who missed weight at the official weigh-ins (``fight_week``'s
    ``weight_misses``, weigh-in sentences only). Live, the fight-week step re-reads the upcoming event's article on every
    update, so the misses are in before the card starts."""
    try:
        rows = db.query("SELECT fighter_id, event_date, sentence FROM weight_misses")
    except Exception:
        return set()
    return {(r["fighter_id"], r["event_date"]) for r in rows
            if r["fighter_id"] and not _NOT_WEIGH_IN.search(r["sentence"] or "")}


def potn_offset(miss_a, miss_b, fin_a, fin_b) -> np.ndarray:
    """Log-multiplier of a bout's POTN odds for the weight-miss eligibility rule: the share of the bout's POTN chance
    that belongs to a fighter who missed weight (split by the two shrunk finish rates) is cut to MISS_POTN_FACTOR of
    itself; both missed -> MISS_POTN_FACTOR overall. The card normalisation then hands the freed share to the rest."""
    ma, mb = np.asarray(miss_a, dtype=float), np.asarray(miss_b, dtype=float)
    fa, fb = np.asarray(fin_a, dtype=float), np.asarray(fin_b, dtype=float)
    sa = np.where(fa + fb > 0, fa / np.maximum(fa + fb, 1e-9), 0.5)
    r = MISS_POTN_FACTOR
    m = np.where((ma > 0) & (mb > 0), r, 1 - ma * sa * (1 - r) - mb * (1 - sa) * (1 - r))
    return np.log(np.clip(m, 1e-3, 1.0))


# =============================================================================================== tested inputs (off)
# Computed for every training row and every live bout. The ranking, segment and highlight inputs are used by no scorer
# (AWARD_FEATURES): each was tested in the year-by-year backtest and did not clearly help (docs/METHODOLOGY.md section
# 13, "BonusCast 2.0 candidates"); to try one again, add its columns to AWARD_FEATURES. The style inputs are used by the
# FOTN scorer only (BonusCast 2.5, "batch 4d").
RANK_INPUTS = ["rank_n", "rank_best", "rank_worst", "rank_both", "rank_p4p", "title_shot"]       # research item #36
SEGMENT_INPUTS = ["main_card", "early_prelims", "segment_pos", "segment_from_bottom", "featured_prelim",
                  "main_card_opener"]                                                            # research item #38
HIGHLIGHT_INPUTS = ["highlight_sum", "highlight_max", "highlight_n", "head_kick_sum", "spin_fly_sum"]   # item #37
EXTRA_INPUTS = RANK_INPUTS + SEGMENT_INPUTS + HIGHLIGHT_INPUTS + STYLE_INPUTS
UNRANKED = 16                # rank value of a fighter outside the top 15 (0 = champion)
TITLE_SHOT_RANK = 5          # non-title bout between two top-5 fighters of the same division


def rank_inputs(snapshot, ids_a: list, ids_b: list, titles: list) -> pd.DataFrame:
    """Ranking status of each bout from the latest rankings snapshot published BEFORE the event day
    (``RankingsHistory.at(event date)``; None -> all NaN, e.g. before the Wikipedia history starts in September 2017).
    Columns: ranked fighters (0-2), best / worst rank (0 = champion, UNRANKED = outside the top 15), both ranked,
    fighters on a pound-for-pound list, and a "title-shot" bout (not a title fight, both in the same division's top 5)."""
    n = len(ids_a)
    out = {c: np.full(n, np.nan) for c in RANK_INPUTS}
    if snapshot is None:
        return pd.DataFrame(out)
    for i, (fa, fb, t) in enumerate(zip(ids_a, ids_b, titles)):
        da, ra = snapshot.rank.get(fa, (None, UNRANKED)) if fa else (None, UNRANKED)
        db_, rb = snapshot.rank.get(fb, (None, UNRANKED)) if fb else (None, UNRANKED)
        out["rank_n"][i] = float(ra < UNRANKED) + float(rb < UNRANKED)
        out["rank_best"][i], out["rank_worst"][i] = min(ra, rb), max(ra, rb)
        out["rank_both"][i] = float(ra < UNRANKED and rb < UNRANKED)
        out["rank_p4p"][i] = float(bool(fa) and fa in snapshot.p4p) + float(bool(fb) and fb in snapshot.p4p)
        out["title_shot"][i] = float(not t and da is not None and da == db_ and max(ra, rb) <= TITLE_SHOT_RANK)
    return pd.DataFrame(out)


def segment_inputs(event_id: str | None, ids_a: list, ids_b: list) -> pd.DataFrame:
    """Each bout's card segment from ESPN's schedule of the same event (``bout_start_times``: main card / prelims /
    early prelims; listed before the event and kept for past events since 2015), in card order (the rows are main
    event first). Only when ESPN lists every bout of the card, else all NaN - the existing slot features then carry
    the position alone. ESPN's bout order itself matched the stored order on every matched bout, so only the segments
    are new."""
    n = len(ids_a)
    out = {c: np.full(n, np.nan) for c in SEGMENT_INPUTS}
    rows = []
    if event_id:
        try:
            rows = db.query("SELECT fighter1_id, fighter2_id, card_segment FROM bout_start_times WHERE event_id=?", (event_id,))
        except Exception:
            rows = []
    seg = {frozenset((r["fighter1_id"], r["fighter2_id"])): r["card_segment"] for r in rows
           if r["fighter1_id"] and r["fighter2_id"] and r["card_segment"]}
    s = [seg.get(frozenset((a, b))) if a and b else None for a, b in zip(ids_a, ids_b)]
    if not n or any(x is None for x in s):
        return pd.DataFrame(out)
    pos: dict[str, int] = {}
    size = {x: s.count(x) for x in set(s)}
    for i, x in enumerate(s):
        p = pos.get(x, 0)
        pos[x] = p + 1
        out["main_card"][i] = float(x == "main")
        out["early_prelims"][i] = float(x == "prelims2")
        out["segment_pos"][i] = float(p)
        out["segment_from_bottom"][i] = float(size[x] - 1 - p)
        out["featured_prelim"][i] = float(x == "prelims1" and p == 0)
        out["main_card_opener"][i] = float(x == "main" and p == size[x] - 1)
    return pd.DataFrame(out)


_HEAD_KICK = re.compile(r"kick to head|head kick", re.I)
_SPIN = re.compile(r"spinning|wheel kick|\bspin\b", re.I)
_FLY = re.compile(r"flying|jumping|superman", re.I)


class HighlightHistory:
    """Each fighter's highlight finishes at events strictly before a date, from the UFCStats finish details of the
    ``bouts`` table: head-kick knockouts, spinning attacks (back fist, back elbow, back / wheel kick) and flying
    attacks (flying knee, flying triangle). Only wins count."""

    def __init__(self):
        try:
            rows = db.query("SELECT b.winner_id, b.method, b.details, e.date FROM bouts b JOIN events e USING(event_id) "
                            "WHERE e.status='completed' AND b.winner_id IS NOT NULL AND b.method IN ('KO/TKO','SUB') "
                            "ORDER BY e.date")
        except Exception:
            rows = []
        self.by: dict[str, tuple[list[str], list[tuple[float, float, float]]]] = {}
        for r in rows:
            det = r["details"] or ""
            hk = float(r["method"] == "KO/TKO" and bool(_HEAD_KICK.search(det)))
            sf = float(bool(_SPIN.search(det)) or bool(_FLY.search(det)))
            if not (hk or sf):
                continue
            ds, cs = self.by.setdefault(r["winner_id"], ([], []))
            prev = cs[-1] if cs else (0.0, 0.0, 0.0)
            ds.append(r["date"])
            cs.append((prev[0] + hk, prev[1] + sf, prev[2] + 1.0))

    def counts(self, f: str | None, when: str) -> tuple[float, float, float]:
        """(head-kick KOs, spinning / flying finishes, highlight finishes) of ``f`` before ``when``."""
        import bisect

        if not f or f not in self.by:
            return 0.0, 0.0, 0.0
        ds, cs = self.by[f]
        j = bisect.bisect_left(ds, when)
        return cs[j - 1] if j else (0.0, 0.0, 0.0)


def highlight_inputs(hh: HighlightHistory, ids_a: list, ids_b: list, when: str) -> pd.DataFrame:
    A = np.array([hh.counts(f, when) for f in ids_a], dtype=float).reshape(-1, 3)
    B = np.array([hh.counts(f, when) for f in ids_b], dtype=float).reshape(-1, 3)
    return pd.DataFrame({"highlight_sum": A[:, 2] + B[:, 2], "highlight_max": np.fmax(A[:, 2], B[:, 2]),
                         "highlight_n": (A[:, 2] > 0).astype(float) + (B[:, 2] > 0).astype(float),
                         "head_kick_sum": A[:, 0] + B[:, 0], "spin_fly_sum": A[:, 1] + B[:, 1]})


def style_inputs(stats, ids_a: list, ids_b: list, when: str) -> pd.DataFrame:
    """Style inputs of each bout from both fighters' ``styles.py`` profiles as of ``when`` (``stats.at``: only the
    fighters' bouts dated strictly before ``when``; None -> all NaN). Symmetric in the corners:

    * ``sty_pace``: both fighters' significant strikes attempted per minute added (striking volume);
    * ``sty_strikers``: both labelled strikers (striker / pressure striker / counter striker), 0/1;
    * ``sty_high_pace``: both strikers and both at HIGH_PACE attempts per minute or more, 0/1;
    * ``sty_grapplers``: fighters labelled wrestler or submission grappler (0-2);
    * ``sty_sub_threat``: both fighters' submission attempts per 15 minutes added;
    * ``sty_mixed``: a striker against a grappler, 0/1 (the label pair);
    * ``sty_grap_vs_strk``: the larger of (A's grappling index x B's striking index) and the reverse
      (``styles.matchup_columns``);
    * ``sty_unknown``: fighters without a style yet (under ``styles.MIN_MINUTES`` of statistics, 0-2).
    A sum / product with an unknown fighter is NaN (median-imputed by the scorer)."""
    from . import styles as _st

    n = len(ids_a)
    if stats is None:
        return pd.DataFrame({c: np.full(n, np.nan) for c in STYLE_INPUTS})
    A = pd.DataFrame([stats.at(f, when) for f in ids_a], columns=_st.STYLE_AXES)
    B = pd.DataFrame([stats.at(f, when) for f in ids_b], columns=_st.STYLE_AXES)
    la = [_st.style_label(list(r)) for r in A.to_numpy()]
    lb = [_st.style_label(list(r)) for r in B.to_numpy()]
    m = _st.matchup_columns(A, B)
    sa, sb = np.array([x in STRIKER_LABELS for x in la]), np.array([x in STRIKER_LABELS for x in lb])
    ga, gb = np.array([x in GRAPPLER_LABELS for x in la]), np.array([x in GRAPPLER_LABELS for x in lb])
    pa, pb = A["sty_att_pm"].to_numpy(dtype=float), B["sty_att_pm"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        fast = (pa >= HIGH_PACE) & (pb >= HIGH_PACE)
    return pd.DataFrame({
        "sty_pace": m["sty_pace"], "sty_strikers": (sa & sb).astype(float),
        "sty_high_pace": (sa & sb & fast).astype(float), "sty_grapplers": ga.astype(float) + gb.astype(float),
        "sty_sub_threat": A["sty_sub15"].to_numpy(dtype=float) + B["sty_sub15"].to_numpy(dtype=float),
        "sty_mixed": ((sa & gb) | (ga & sb)).astype(float),
        "sty_grap_vs_strk": np.fmax(m["a_sty_grap_vs_strk"], m["b_sty_grap_vs_strk"]) if n else np.zeros(0),
        "sty_unknown": np.array([x == "unknown" for x in la], dtype=float) + np.array([x == "unknown" for x in lb], dtype=float),
    })[STYLE_INPUTS]


def _style_stats():
    try:
        from .styles import StyleStats

        return StyleStats()
    except Exception as exc:     # pragma: no cover - a database without the statistics tables
        log.warning("BonusCast: no style statistics (%s)", exc)
        return None


def _rankings():
    try:
        from .features.context import RankingsHistory

        return RankingsHistory()
    except Exception as exc:     # pragma: no cover - a database without the rankings tables
        log.warning("BonusCast: no rankings history (%s)", exc)
        return None


def extra_inputs(ranks, hh: HighlightHistory, event_id: str | None, ids_a: list, ids_b: list, when: str,
                 titles: list, style=None) -> pd.DataFrame:
    """The tested inputs of one card (rows in card order, main event first), all point-in-time; ``style`` = a
    ``styles.StyleStats`` (None -> the style inputs are NaN)."""
    snap = None
    if ranks is not None:
        try:
            snap = ranks.at(when)
        except Exception:
            snap = None
    return pd.concat([rank_inputs(snap, ids_a, ids_b, titles), segment_inputs(event_id, ids_a, ids_b),
                      highlight_inputs(hh, ids_a, ids_b, when), style_inputs(style, ids_a, ids_b, when)],
                     axis=1)[EXTRA_INPUTS]


def _nanmean(M: np.ndarray) -> np.ndarray:
    """Column means ignoring NaN (NaN where both values are missing, without a warning)."""
    if M.shape[1] == 0:
        return np.zeros(0)
    n = np.isfinite(M).sum(axis=0)
    return np.where(n > 0, np.nansum(M, axis=0) / np.maximum(n, 1), np.nan)


def _nz(a):
    return np.asarray(a, dtype=float)


def bout_features(A: pd.DataFrame, B: pd.DataFrame, ctx: pd.DataFrame, hist_a: np.ndarray, hist_b: np.ndarray) -> pd.DataFrame:
    """Symmetric bout features from the two fighters' side frames (``fight_picks._side`` columns), their bonus
    history (rows: FOTN before, POTN before, bonuses in the last 3 fights) and the bout context."""
    na0, nb0 = np.nan_to_num(_nz(A["n_fights"])), np.nan_to_num(_nz(B["n_fights"]))

    def shrunk(F: pd.DataFrame, c: str, n: np.ndarray) -> np.ndarray:
        """A career rate pulled toward the typical UFC value by SHRINK_FIGHTS pseudo-fights: one spectacular debut
        win is weak evidence, and a debutant (no UFC fights) gets the typical value."""
        v = _nz(F[c])
        if c not in SHRINK_PRIOR:
            return v
        v = np.where(np.isfinite(v), v, 0.0)
        return (v * n + SHRINK_PRIOR[c] * SHRINK_FIGHTS) / (n + SHRINK_FIGHTS)

    def pair(c):
        return shrunk(A, c, na0), shrunk(B, c, nb0)

    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        ka, kb = pair("ko_rate")
        sa, sb = pair("sub_rate")
        fa, fb_ = ka + sa, kb + sb
        out["fin_sum"], out["fin_max"], out["fin_min"] = fa + fb_, np.fmax(fa, fb_), np.fmin(fa, fb_)
        out["ko_sum"], out["ko_max"] = ka + kb, np.fmax(ka, kb)
        out["sub_sum"], out["sub_max"] = sa + sb, np.fmax(sa, sb)
        da, db_ = pair("dec_rate")
        out["dec_sum"] = da + db_
        xa, xb = pair("finished_rate")
        out["finished_sum"], out["finished_max"] = xa + xb, np.fmax(xa, xb)
        out["kd_sum"] = np.add(*pair("kd_rate"))
        out["sub15_sum"] = np.add(*pair("sub15"))
        la, lb = pair("slpm")
        aa, ab = pair("sapm")
        out["slpm_sum"], out["sapm_sum"], out["slpm_max"], out["sapm_max"] = la + lb, aa + ab, np.fmax(la, lb), np.fmax(aa, ab)
        out["slpm3_sum"] = np.add(*pair("slpm_last3"))
        out["sapm3_sum"] = np.add(*pair("sapm_last3"))
        out["sig_acc_max"] = np.fmax(*pair("sig_acc"))
        out["sig_def_min"] = np.fmin(*pair("sig_def"))
        out["td15_sum"] = np.add(*pair("td15"))
        out["fight_min_mean"] = _nanmean(np.vstack(pair("avg_fight_min")))
        out["distance_mean"] = _nanmean(np.vstack(pair("distance_rate")))
        na, nb = pair("n_fights")
        na, nb = np.nan_to_num(na), np.nan_to_num(nb)
        out["fotn_prev_sum"] = hist_a[:, 0] + hist_b[:, 0]
        out["fotn_prev_max"] = np.fmax(hist_a[:, 0], hist_b[:, 0])
        out["potn_prev_sum"] = hist_a[:, 1] + hist_b[:, 1]
        out["potn_prev_max"] = np.fmax(hist_a[:, 1], hist_b[:, 1])
        ra = np.where(na > 0, (hist_a[:, 0] + hist_a[:, 1]) / np.maximum(na, 1), np.nan)
        rb = np.where(nb > 0, (hist_b[:, 0] + hist_b[:, 1]) / np.maximum(nb, 1), np.nan)
        out["bonus_rate_max"], out["bonus_rate_sum"] = np.fmax(ra, rb), np.nansum(np.vstack([ra, rb]), axis=0)
        out["bonus_last3_sum"] = hist_a[:, 2] + hist_b[:, 2]
        ea, eb = pair("elo")
        ea, eb = np.nan_to_num(ea, nan=1500.0), np.nan_to_num(eb, nan=1500.0)
        out["elo_mean"], out["elo_gap"] = (ea + eb) / 2, np.abs(ea - eb)
        pw = 1 / (1 + 10 ** ((eb - ea) / 400))
        out["elo_close"] = np.abs(pw - 0.5)
        out["n_fights_min"], out["n_fights_sum"] = np.fmin(na, nb), na + nb
        out["debuts"] = (na == 0).astype(float) + (nb == 0).astype(float)
        ga, gb = pair("age")
        out["age_mean"] = _nanmean(np.vstack([ga, gb]))
        out["age_max"] = np.fmax(ga, gb)
        out["main_events_sum"] = np.nan_to_num(_nz(A["main_events"])) + np.nan_to_num(_nz(B["main_events"]))
        out["title_fights_sum"] = np.nan_to_num(_nz(A["title_fights"])) + np.nan_to_num(_nz(B["title_fights"]))
        out["win_streak_max"] = np.fmax(*pair("win_streak"))
        out["loss_streak_max"] = np.fmax(*pair("loss_streak"))
        out["layoff_max"] = np.fmax(*pair("layoff"))
    X = pd.DataFrame(out)
    for c in ctx.columns:
        X[c] = ctx[c].to_numpy(dtype=float)
    if "miss_n" not in X:
        X["miss_n"] = 0.0
    return X[FEATURES]


def side_finish(F: pd.DataFrame) -> np.ndarray:
    """One fighter's shrunk UFC finish-win rate (KO + submission), as in ``bout_features``."""
    n = np.nan_to_num(_nz(F["n_fights"]))
    out = np.zeros(len(F))
    for c in ("ko_rate", "sub_rate"):
        v = np.nan_to_num(_nz(F[c]))
        out += (v * n + SHRINK_PRIOR[c] * SHRINK_FIGHTS) / (n + SHRINK_FIGHTS)
    return out


def _context_rows(bout_order, n_bouts, rounds, title, weight_class, numbered) -> dict[str, float]:
    wc = base_division(weight_class)
    n = max(int(n_bouts), 1)
    o = int(bout_order)
    return {"main_event": float(o == 0), "co_main": float(o == 1), "bout_order": float(o),
            "order_from_bottom": float(max(n - 1 - o, 0)), "rel_pos": float(o / (n - 1)) if n > 1 else 0.0,
            "n_bouts": float(n), "five_rounds": float((rounds or 3) >= 5), "title": float(bool(title)),
            "weight_lbs": float(DIV_WEIGHT.get(wc, math.nan)), "womens": float(is_womens_division(weight_class)),
            "numbered": float(bool(numbered))}


def _sides(history, ids_a, ids_b, when, wcs, phys, dob):
    from .fight_picks import _side

    st = history.state_at(when, [f for f in ids_a + ids_b if f])
    A = _side(st, ids_a, when, phys, dob, None, ids_b, None, wcs)
    B = _side(st, ids_b, when, phys, dob, None, ids_a, None, wcs)
    return A, B


def _phys():
    from .fight_picks import _phys as fp_phys

    return fp_phys()


def training_rows(history=None, start: str = TRAIN_START) -> pd.DataFrame:
    """One row per bout of every completed card with bonus data: features, targets (fotn, potn), card id, date."""
    from .features.history import FighterHistory

    history = history or FighterHistory()
    ev, fotn, potn = _bonus_tables()
    b = history.bouts
    b = b[(b["date"] >= start) & b["event_id"].isin(set(ev))].copy()
    if b.empty:
        return pd.DataFrame(columns=FEATURES + ["fotn", "potn", "card", "date", "bout_id"])
    bh = BonusHistory(history.bouts)
    wm = weight_misses()
    ranks, hh, style = _rankings(), HighlightHistory(), _style_stats()
    phys, dob = _phys()
    parts = []
    for eid, g in b.groupby("event_id", sort=False):
        d = g["date"].iloc[0]
        g = g.sort_values("bout_order")
        f1, f2 = list(g["fighter1_id"]), list(g["fighter2_id"])
        A, B = _sides(history, f1, f2, d, list(g["weight_class"]), phys, dob)
        ha = np.array([bh.counts(f, d) for f in f1]).reshape(-1, 3)
        hb = np.array([bh.counts(f, d) for f in f2]).reshape(-1, 3)
        n = len(g)
        ctx = pd.DataFrame([_context_rows(o, n, r, t, w, et == "numbered") for o, r, t, w, et in zip(
            g["bout_order"], g["scheduled_rounds"].fillna(3), g["is_title_bout"], g["weight_class"], g["event_type"])])
        ma = np.array([float((f, d) in wm) for f in f1])
        mb = np.array([float((f, d) in wm) for f in f2])
        ctx["miss_n"] = ma + mb
        X = bout_features(A, B, ctx, ha, hb)
        X["miss_a"], X["miss_b"] = ma, mb
        X["fotn"] = [int(x in fotn) for x in g["bout_id"]]
        X["potn"] = [int(x in potn) for x in g["bout_id"]]
        X["card"] = eid
        X["date"] = d
        X["bout_id"] = g["bout_id"].to_numpy()
        X["f1"], X["f2"] = f1, f2
        X["a_fin"], X["b_fin"] = side_finish(A), side_finish(B)
        E = extra_inputs(ranks, hh, eid, f1, f2, d, [bool(t) for t in g["is_title_bout"]], style)
        for c in EXTRA_INPUTS:
            X[c] = E[c].to_numpy()
        parts.append(X)
    D = pd.concat(parts, ignore_index=True).sort_values(["date", "card"], kind="stable").reset_index(drop=True)
    return D


def _regime_start(when: str) -> str | None:
    """The latest bonus-regime start on or before ``when`` (None before the first)."""
    starts = [r for r in REGIME_STARTS if r <= when]
    return max(starts) if starts else None


def _k_from(vals: np.ndarray, dates: np.ndarray, j: int, when: str, window: int, default: float) -> float:
    """Mean of the ``window`` cards before index ``j``; from a regime start on, only that regime's cards once there are
    REGIME_MIN_CARDS of them (until then the usual window, so the switch-over is never a jump to a tiny sample)."""
    reg = _regime_start(when)
    if reg is not None:
        r0 = int(np.searchsorted(dates, reg, side="left"))
        if j - r0 >= REGIME_MIN_CARDS:
            return float(vals[max(r0, j - window):j].mean())
    prev = vals[max(0, j - window):j]
    return float(prev.mean()) if len(prev) >= 5 else default


def expected_awards(D: pd.DataFrame, window: int = K_WINDOW) -> pd.DataFrame:
    """Per card (index), the expected number of FOTN / POTN bouts: the mean over the ``window`` previous cards (by
    date, strictly earlier; from a bonus-regime start only the cards of that regime, see ``_k_from``) - point-in-time,
    so it can be used in the backtest. The first cards use DEFAULT_K."""
    cards = D.groupby("card").agg(date=("date", "first"), fotn=("fotn", "sum"), potn=("potn", "sum")).sort_values("date")
    out = {}
    dates = cards["date"].to_numpy().astype(str)
    for a in ("fotn", "potn"):
        vals = cards[a].to_numpy(dtype=float)
        out[f"k_{a}"] = [_k_from(vals, dates, int(np.searchsorted(dates, dates[i], side="left")), dates[i], window,
                                 DEFAULT_K[a]) for i in range(len(cards))]
    return pd.DataFrame(out, index=cards.index)


def live_k(D: pd.DataFrame | None = None, window: int | dict[str, int] = K_WINDOW, when: str | None = None
           ) -> dict[str, float]:
    """Expected FOTN / POTN bouts of the next card: the mean of the last ``window`` cards with bonus data (of the
    current bonus regime once it has REGIME_MIN_CARDS cards). ``window`` may be one per award (``choose_k_window``)."""
    if D is None or D.empty:
        return dict(DEFAULT_K)
    cards = D.groupby("card").agg(date=("date", "first"), fotn=("fotn", "sum"), potn=("potn", "sum")).sort_values("date")
    dates = cards["date"].to_numpy().astype(str)
    when = when or date.today().isoformat()
    win = window if isinstance(window, dict) else {"fotn": window, "potn": window}
    return {a: _k_from(cards[a].to_numpy(dtype=float), dates, len(cards), max(when, dates[-1]), int(win[a]), DEFAULT_K[a])
            for a in ("fotn", "potn")}


def year_scores(D: pd.DataFrame, award: str, years) -> dict[int, pd.Series]:
    """BonusCast's log-odds scores (logistic scorer, ``AWARD_FEATURES``, the POTN eligibility rule) of the cards of
    each year in ``years``, each from a scorer fitted on the cards before 1 January of that year (index = rows of D).
    Years without cards or with fewer than K_SELECT_MIN_CARDS earlier cards are left out."""
    out: dict[int, pd.Series] = {}
    for X in years:
        tr = D[D["date"] < f"{X}-01-01"]
        te = D[D["date"].str.startswith(str(X))]
        if te.empty or tr["card"].nunique() < K_SELECT_MIN_CARDS:
            continue
        m = Scorer("logit", AWARD_FEATURES[award]).fit(tr, tr[award])
        out[int(X)] = pd.Series(card_scores(m, te, award), index=te.index)
    return out


def choose_k_window(D: pd.DataFrame, year: int, scores: dict[str, dict[int, pd.Series]] | None = None,
                    ks: dict[int, pd.DataFrame] | None = None, memo: dict | None = None) -> dict[str, int]:
    """The K window for the cards of ``year``, per award: the one of K_WINDOWS whose normalised predictions had the
    lowest bout log loss over the K_SELECT_YEARS years before ``year`` (K_WINDOW when none of them can be scored or on
    a tie). Only cards before 1 January ``year`` are used: the frame is cut there, the scores of those years come from
    scorers fitted before each of them (``year_scores``; precomputed ``scores`` may cover any years, only the inner
    years are read) and each card's K uses only earlier cards (``expected_awards``; precomputed ``ks`` per window may
    be passed for the same reason). ``memo`` caches each (award, inner year, window) loss across calls (backtest)."""
    D = D[D["date"] < f"{int(year)}-01-01"]
    inner = list(range(int(year) - K_SELECT_YEARS, int(year)))
    out = {a: K_WINDOW for a in ("fotn", "potn")}
    if D.empty:
        return out
    ks = ks or {w: expected_awards(D, w) for w in K_WINDOWS}
    for a in ("fotn", "potn"):
        sc = scores[a] if scores is not None else year_scores(D, a, inner)
        tot = {w: [0.0, 0] for w in K_WINDOWS}
        for X in inner:
            if X not in sc:
                continue
            T = None
            for w in K_WINDOWS:
                val = memo.get((a, X, w)) if memo is not None else None
                if val is None:
                    if T is None:
                        T = D.loc[sc[X].index]       # KeyError if a score belonged to a card of ``year`` or later
                    y = T[a].to_numpy(dtype=float)
                    p = np.clip(normalise(sc[X].to_numpy(), T["card"].to_numpy(), ks[w][f"k_{a}"]), 1e-6, 1 - 1e-6)
                    val = (float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), len(y))
                    if memo is not None:
                        memo[(a, X, w)] = val
                tot[w][0] += val[0]
                tot[w][1] += val[1]
        if not tot[K_WINDOW][1]:
            continue
        loss = {w: round(t / n, 12) for w, (t, n) in tot.items()}
        out[a] = min(K_WINDOWS, key=lambda w: (loss[w], w != K_WINDOW, K_WINDOWS.index(w)))
    return out


def selected_k(D: pd.DataFrame, choices: dict[int, dict[str, int]], ks: dict[int, pd.DataFrame] | None = None
               ) -> pd.DataFrame:
    """Per card, K from the window chosen for the card's year (``choices`` = {year: {award: window}}; K_WINDOW for
    a year without a choice)."""
    ks = ks or {w: expected_awards(D, w) for w in K_WINDOWS}
    cards = D.groupby("card")["date"].first()
    out = {}
    for a in ("fotn", "potn"):
        out[f"k_{a}"] = [float(ks[(choices.get(int(d[:4])) or {}).get(a, K_WINDOW)].loc[c, f"k_{a}"])
                         for c, d in cards.items()]
    return pd.DataFrame(out, index=cards.index)


# =============================================================================================== scorer
class Scorer:
    """Bout scorer for one award: L2 logistic regression (standardised, median-imputed) or LightGBM; the log-odds
    output is normalised within each card by ``normalise``."""

    def __init__(self, kind: str = "logit", features: list[str] | None = None, C: float = LOGIT_C):
        self.kind = kind
        self.features = list(FEATURES if features is None else features)
        self.C = C
        self.model = None
        self.med = None
        self.mu = None
        self.sd = None

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[self.features].astype(float).fillna(self.med)
        return ((Z - self.mu) / self.sd).to_numpy()

    def fit(self, X: pd.DataFrame, y) -> "Scorer":
        y = np.asarray(y, dtype=int)
        if not self.features:
            self.model = float(np.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6)))
            return self
        F = X[self.features].astype(float)
        self.features = [c for c in self.features if F[c].notna().any()]
        F = F[self.features]
        self.med = F.median()
        Z = F.fillna(self.med)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1.0).fillna(1.0)
        if self.kind == "lgbm":
            import lightgbm as lgb

            self.model = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=8, min_child_samples=80,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                                            random_state=7, n_jobs=1, verbose=-1)   # one thread: small data, and
            # LightGBM's default OpenMP threading can stall on a busy shared machine
            self.model.fit(F, y)
        else:
            from sklearn.linear_model import LogisticRegression

            self.model = LogisticRegression(C=self.C, max_iter=2000)
            self.model.fit(self._prep(X), y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if not self.features:
            return np.full(len(X), float(self.model))
        if self.kind == "lgbm":
            return np.asarray(self.model.predict(X[self.features].astype(float), raw_score=True), dtype=float)
        return np.asarray(self.model.decision_function(self._prep(X)), dtype=float)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-feature log-odds contributions (logistic: coef x standardised value; LightGBM: SHAP values)."""
        if not self.features:
            return pd.DataFrame(index=X.index)
        if self.kind == "lgbm":
            C = self.model.predict(X[self.features].astype(float), pred_contrib=True)
            return pd.DataFrame(np.asarray(C)[:, :-1], columns=self.features, index=X.index)
        return pd.DataFrame(self._prep(X) * self.model.coef_[0], columns=self.features, index=X.index)


# =============================================================================================== evaluation
def _topk_hits(p: np.ndarray, y: np.ndarray, k: int, rng: np.random.Generator) -> tuple[float, float]:
    """(share of the top-k bouts that won, at least one of the top-k won) with random tie-breaking."""
    k = min(k, len(p))
    order = np.lexsort((rng.random(len(p)), -p))
    top = y[order[:k]]
    return float(top.mean()), float(top.max() > 0)


def card_metrics(p: np.ndarray, y: np.ndarray, card: np.ndarray, award: str, seed: int = 0) -> dict[str, Any]:
    """Metrics of one award over many cards (cards without a winner of this award are left out of the ranking metrics)."""
    rng = np.random.default_rng(seed)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    out = {"n_bouts": int(len(p)), "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
           "brier": float(np.mean((p - y) ** 2))}
    top1, prec2, hit2, prec3, rprec, choice = [], [], [], [], [], []
    for c, rows in pd.Series(np.arange(len(p))).groupby(card).indices.items():
        pp, yy = p[rows], y[rows]
        if yy.sum() == 0:
            continue
        # top-1: expected hit with random tie-breaking among equal top scores
        mx = pp.max()
        tied = np.flatnonzero(np.isclose(pp, mx, rtol=0, atol=1e-12))
        top1.append(float(yy[tied].mean()))
        a, b = _topk_hits(pp, yy, 2, rng)
        prec2.append(a)
        hit2.append(b)
        prec3.append(_topk_hits(pp, yy, 3, rng)[0])
        rprec.append(_topk_hits(pp, yy, int(yy.sum()), rng)[0])
        choice.append(float(-np.log(max(pp[yy == 1].sum() / pp.sum(), 1e-9) / yy.sum())))
    out.update({"n_cards": len(top1), "top1": float(np.mean(top1)) if top1 else None,
                "precision_top2": float(np.mean(prec2)) if prec2 else None, "hit_top2": float(np.mean(hit2)) if hit2 else None,
                "precision_top3": float(np.mean(prec3)) if prec3 else None,
                "precision_at_k": float(np.mean(rprec)) if rprec else None,
                "choice_log_loss": float(np.mean(choice)) if choice else None})
    return out


def card_scores(model: "Scorer", X: pd.DataFrame, award: str) -> np.ndarray:
    """A scorer's log-odds for the bouts of ``X``, with the weight-miss eligibility rule for POTN (``potn_offset``;
    needs the ``miss_a`` / ``miss_b`` / ``a_fin`` / ``b_fin`` columns, else no rule)."""
    s = model.score(X)
    if award == "potn" and all(c in X for c in ("miss_a", "miss_b", "a_fin", "b_fin")):
        s = s + potn_offset(X["miss_a"], X["miss_b"], X["a_fin"], X["b_fin"])
    return s


def _fit_predict(kind: str, feats: list[str] | None, tr: pd.DataFrame, te: pd.DataFrame, award: str,
                 k: pd.DataFrame) -> np.ndarray:
    """``feats`` None = the model (the award's features + the eligibility rule); a list = a baseline (no rule)."""
    m = Scorer(kind, AWARD_FEATURES[award] if feats is None else feats).fit(tr, tr[award])
    s = card_scores(m, te, award) if feats is None else m.score(te)
    return normalise(s, te["card"].to_numpy(), k[f"k_{award}"])


def backtest(D: pd.DataFrame, first_year: int = FIRST_TEST_YEAR, progress: Callable[[float, str], None] | None = None
             ) -> dict[str, Any]:
    """Rolling origin by year: cards of year Y predicted by scorers fitted on all cards before 1 January Y."""
    progress = progress or (lambda p, m: None)
    years = sorted({int(d[:4]) for d in D["date"] if int(d[:4]) >= first_year})
    # K per card: the window chosen for each test year from the K_SELECT_YEARS years before it (choose_k_window); the
    # logistic scores of every year (each from a scorer fitted before it) serve both the choice and the logit model
    ks = {w: expected_awards(D, w) for w in K_WINDOWS}
    all_years = sorted({int(d[:4]) for d in D["date"]})
    lscores = {a: year_scores(D, a, [y for y in all_years if y >= first_year - K_SELECT_YEARS]) for a in ("fotn", "potn")}
    memo: dict = {}
    choices = {Y: choose_k_window(D, Y, lscores, ks, memo) for Y in years}
    K = selected_k(D, choices, ks)
    names = list(KINDS) + list(BASELINES)
    preds: dict[str, dict[str, list[np.ndarray]]] = {a: {n: [] for n in names} for a in ("fotn", "potn")}
    test_parts = []
    for i, Y in enumerate(years):
        tr = D[D["date"] < f"{Y}-01-01"]
        te = D[D["date"].str.startswith(str(Y))]
        if tr["card"].nunique() < 100 or te.empty:
            continue
        test_parts.append(te[["card", "date", "bout_id", "fotn", "potn", "main_event"]])
        for a in ("fotn", "potn"):
            for kind in KINDS:
                if kind == "logit" and Y in lscores[a]:     # the same fit as year_scores: reuse it
                    preds[a][kind].append(normalise(lscores[a][Y].loc[te.index].to_numpy(), te["card"].to_numpy(),
                                                    K["k_" + a]))
                else:
                    preds[a][kind].append(_fit_predict(kind, None, tr, te, a, K))
            for bname, feats in BASELINES.items():
                p = _fit_predict("logit", feats, tr, te, a, K)
                if bname == "main_event":
                    p = p + 1e-9 * te["main_event"].to_numpy()       # main event first, exactly
                preds[a][bname].append(p)
        progress((i + 1) / len(years), f"BonusCast backtest {Y}")
    if not test_parts:
        return {"available": False, "message": "Not enough cards with bonus data for a backtest."}
    T = pd.concat(test_parts, ignore_index=True)
    T["year"] = T["date"].str[:4].astype(int)
    out: dict[str, Any] = {"available": True, "years": [int(T["year"].min()), int(T["year"].max())],
                           "n_cards": int(T["card"].nunique()), "n_bouts": int(len(T)),
                           "k_windows": {int(Y): c for Y, c in choices.items() if Y in set(T["year"])}}
    per_bout = T.copy()
    for a in ("fotn", "potn"):
        comp = []
        for n in names:
            p = np.concatenate(preds[a][n])
            per_bout[f"p_{a}_{n}"] = p
            comp.append({"model": n, "baseline": n in BASELINES,
                         **card_metrics(p, T[a].to_numpy(), T["card"].to_numpy(), a)})
        out[a] = {"comparison": comp}
        best = min((c for c in comp if not c["baseline"]), key=lambda c: c["log_loss"])["model"]
        out[a]["selected_model"] = best
        out[a]["by_year"] = [{"year": int(y), **card_metrics(g[f"p_{a}_{best}"].to_numpy(), g[a].to_numpy(),
                                                            g["card"].to_numpy(), a)}
                             for y, g in per_bout.groupby("year")]
        out[a]["base_rate"] = float(T[a].mean())
        out[a]["mean_awarded_bouts_per_card"] = float(T.groupby("card")[a].sum().mean())
        # calibration of the selected model
        pb = per_bout[f"p_{a}_{best}"].to_numpy()
        edges = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 1.01]
        cal = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (pb >= lo) & (pb < hi)
            if m.sum():
                cal.append({"from": lo, "to": min(hi, 1.0), "n": int(m.sum()), "mean_p": float(pb[m].mean()),
                            "rate": float(T[a].to_numpy()[m].mean())})
        out[a]["calibration"] = cal
    out["_per_bout"] = per_bout
    return out


def public_evaluation(bt: dict[str, Any] | None) -> dict[str, Any] | None:
    """The headline numbers of the backtest (selected model and the baselines) for the payloads."""
    if not bt or not bt.get("available"):
        return None
    ev: dict[str, Any] = {"years": bt["years"], "n_cards": bt["n_cards"]}
    for a in ("fotn", "potn"):
        comp = {c["model"]: c for c in bt[a]["comparison"]}
        sel = comp[bt[a]["selected_model"]]
        keys = ("top1", "precision_top2", "hit_top2", "log_loss")
        ev[a] = {**{k: sel.get(k) for k in keys},
                 "baselines": {n: {k: comp[n].get(k) for k in keys} for n in BASELINES if n in comp}}
    return ev


# =============================================================================================== training
def _path():
    return get_settings().models_dir / "bonuscast.joblib"


def _sanitize(o):
    if isinstance(o, dict):
        return {str(k): _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def train(progress: Callable[[float, str], None] | None = None, with_backtest: bool = True) -> dict[str, Any]:
    """Build the bout rows, run the year-by-year backtest (optional), fit the production scorers, store the bundle."""
    import joblib

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    t0 = time.time()
    progress(0.02, "BonusCast training rows")
    D = training_rows()
    if D.empty or D["card"].nunique() < 50:
        from .errors import InsufficientDataError

        raise InsufficientDataError("No bonus awards stored yet - run `python -m ufcpredictor update` (Wikipedia step) "
                                    "or `python -m ufcpredictor bonuscast --fetch` first.")
    old = load()
    if not with_backtest and (old is None or old.get("version") != MODEL_VERSION):
        with_backtest = True
    if with_backtest:
        bt = backtest(D, progress=lambda p, m: progress(0.1 + 0.75 * p, m))
        per_bout = bt.pop("_per_bout", None)
        kinds = {a: bt[a]["selected_model"] for a in ("fotn", "potn")} if bt.get("available") else \
            {"fotn": DEFAULT_KIND, "potn": DEFAULT_KIND}
    else:
        bt, per_bout = old.get("backtest"), None
        kinds = old.get("kinds") or {"fotn": DEFAULT_KIND, "potn": DEFAULT_KIND}
    # the K window of the live cards: chosen like a backtest year, from the K_SELECT_YEARS years before this one
    year = int(date.today().isoformat()[:4])
    before = D[D["date"] < f"{year}-01-01"]
    k_key = f"{year}:{before['card'].nunique()}:{int(before['fotn'].sum())}:{int(before['potn'].sum())}"
    if with_backtest:
        k_windows = (bt or {}).get("k_windows", {}).get(year)
    else:       # the daily run: the earlier years' cards are unchanged -> the stored choice holds
        k_windows = (old or {}).get("k_windows") if (old or {}).get("k_windows_key") == k_key else None
    if k_windows is None:
        progress(0.86, "Choosing the BonusCast K window")
        k_windows = choose_k_window(D, year)
    progress(0.9, f"Fitting the production BonusCast scorers ({kinds})")
    models = {a: Scorer(kinds[a], AWARD_FEATURES[a]).fit(D, D[a]) for a in ("fotn", "potn")}
    explain = {a: (models[a] if kinds[a] == "logit" else Scorer("logit", AWARD_FEATURES[a]).fit(D, D[a]))
               for a in ("fotn", "potn")}
    from .bonuses import coverage

    bundle = {"models": models, "explain": explain, "kinds": kinds, "version": MODEL_VERSION, "backtest": bt,
              "evaluation": public_evaluation(bt), "k": live_k(D, k_windows), "k_windows": k_windows,
              "k_windows_key": k_key, "trained_at": db.utcnow_iso(),
              "n_cards": int(D["card"].nunique()), "n_bouts": int(len(D)), "data_until": str(D["date"].max()),
              "coverage": coverage(), "medians": D[FEATURES].median().to_dict(),
              "seconds": round(time.time() - t0, 1)}
    get_settings().models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, _path())
    if per_bout is not None:       # only a full run rewrites the report (its age tells the pipeline when it ran)
        try:
            art = get_settings().artifacts_dir
            art.mkdir(parents=True, exist_ok=True)
            rep = {**bt, "coverage": bundle["coverage"], "n_training_cards": bundle["n_cards"],
                   "n_training_bouts": bundle["n_bouts"], "generated_at": bundle["trained_at"]}
            (art / "bonuscast_backtest.json").write_text(json.dumps(_sanitize(rep), indent=1, default=str), encoding="utf-8")
            per_bout.to_csv(art / "bonuscast_backtest_bouts.csv", index=False)
        except Exception as exc:     # pragma: no cover
            log.warning("could not write the BonusCast backtest report: %s", exc)
    progress(1.0, f"BonusCast trained on {bundle['n_cards']} cards ({kinds})")
    return {"kinds": kinds, "backtest": bt, "n_cards": bundle["n_cards"], "n_bouts": bundle["n_bouts"],
            "k_windows": k_windows, "seconds": round(time.time() - t0, 1)}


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


def model_info() -> dict[str, str]:
    from . import model_names

    return {"name": model_names.NAMES["bonus"][0], "label": model_names.label("bonus")}


# =============================================================================================== reasons
def _n(rate, n) -> int:
    return int(round(float(rate) * float(n))) if rate == rate and n == n and n else 0


def reason(group: str, award: str, row: pd.Series, a: dict, b: dict) -> str | None:
    """One-line reason for a bout from its strongest positive factor group (``a`` / ``b``: name, side features)."""
    A, B = a["name"], b["name"]
    if group == "slot":
        if row["main_event"]:
            return f"Main event{' and title fight' if row['title'] else ''} over {'five' if row['five_rounds'] else 'three'} rounds"
        if row["co_main"]:
            return "Co-main event" + (", five rounds" if row["five_rounds"] else "")
        if row["five_rounds"]:
            return "Five-round fight"
        return None          # a plain main-card slot is only the fallback reason (_reasons)
    if group in ("finishers", "power"):
        parts = []
        for s in (a, b):
            n = s["n_fights"]
            fin = _n(s["ko_rate"], n) + _n(s["sub_rate"], n)
            if n and n == n and n >= 2 and fin:
                parts.append(f"{s['name']} {fin} of {int(n)}")
        if not parts:
            return None
        return "Finishers: UFC wins by KO or submission - " + ", ".join(parts)
    if group == "durability":
        s = a if (a["finished_rate"] or 0) >= (b["finished_rate"] or 0) else b
        k = _n(s["finished_rate"], s["n_fights"])
        return f"{s['name']} has been finished in {k} of {int(s['n_fights'])} UFC fights" if k else None
    if group == "pace":
        v = row["slpm_sum"]
        return f"High-output matchup: {v:.1f} significant strikes landed per minute between them" if v == v and v > 0 else None
    if group == "bonus_history":
        parts = [f"{s['name']} {int(s['bonuses'])}" for s in (a, b) if s["bonuses"]]
        if not parts:
            return None
        return "Earlier fight-night bonuses: " + ", ".join(parts)
    if group == "close":
        return "Evenly matched by Elo rating" if row["elo_close"] < 0.12 else None
    if group == "experience":
        deb = [s["name"] for s in (a, b) if not s["n_fights"]]
        if deb:
            return f"{' and '.join(deb)} {'make' if len(deb) > 1 else 'makes'} the UFC debut"
        return None
    if group == "style":
        pa, pb = a.get("att_pm", math.nan), b.get("att_pm", math.nan)
        if row.get("sty_high_pace") == 1 and pa == pa and pb == pb:
            return f"Two high-volume strikers: {A} and {B} throw {pa:.0f} and {pb:.0f} significant strikes a minute"
        if row.get("sty_strikers") == 1:
            return f"Striker vs striker: {A} and {B} both do most of their work on the feet"
        pace = row.get("sty_pace", math.nan)
        if pace == pace and pace >= STYLE_REASON_PACE:
            return f"High-volume styles: {pace:.0f} significant strikes thrown per minute between them"
        if row.get("sty_mixed") == 1:
            st_ = a if a.get("style") in STRIKER_LABELS else b
            gr_ = b if st_ is a else a
            return f"Striker vs grappler: {st_['name']} ({st_['style']}) against {gr_['name']} ({gr_['style']})"
        sub = row.get("sty_sub_threat", math.nan)
        if sub == sub and sub >= STYLE_REASON_SUB:
            return f"Submission threats: {sub:.1f} submission attempts per 15 minutes between them"
        return None
    if group == "division":
        wc = row["weight_lbs"]
        if wc == wc and wc >= 205:
            return "Heavier division: the big weight classes finish fights more often"
        if wc == wc and wc <= 135 and award == "fotn":
            return "Lighter division: fast-paced fights go the distance more often"
        return None
    return None


def _reasons(contrib: pd.DataFrame, X: pd.DataFrame, award: str, sides: list[tuple[dict, dict]]) -> list[str]:
    out = []
    for i in range(len(X)):
        row = X.iloc[i]
        groups = sorted(((float(contrib.iloc[i][[c for c in cols if c in contrib.columns]].sum()), g)
                         for g, cols in FACTOR_GROUPS.items()), reverse=True)
        txt = None
        for v, g in groups:
            if v <= 0:
                break
            txt = reason(g, award, row, *sides[i])
            if txt:
                break
        if not txt:
            txt = ("Main-card slot" if row["bout_order"] <= 4 else
                   "Its share comes mostly from the card's expected bonuses - no standout signal")
        out.append(txt)
    return out


# =============================================================================================== live
def _event_path(name: str | None, when: str | None) -> str | None:
    if not name:
        return None
    from .seo import event_slug

    return f"/predictions/{event_slug(name, when)}"


def predict_card(event: dict, bundle: dict | None = None, ctx=None, picks: dict | None = None) -> dict[str, Any]:
    """FOTN / POTN chances for every announced bout of an upcoming event."""
    from .fight_picks import _card, bout_format

    bundle = bundle or load()
    if bundle is None:
        return {"available": False, "message": "BonusCast has not been trained yet."}
    card = [r for r in (_card(event["event_id"]) if event.get("event_id") else []) if r["fighter1_name"] and r["fighter2_name"]]
    if len(card) < 2:
        return {"available": False, "message": "Not enough announced fights for bonus predictions."}
    if ctx is None:
        from .predict import live_context

        ctx = live_context()
    when = event["date"]
    # card order: the main event first, then the source's order (scheduled_bouts.bout_order)
    card = sorted(card, key=lambda r: (not r["is_main_event"], r["bout_order"]))
    ids_a = [r["fighter1_id"] for r in card]
    ids_b = [r["fighter2_id"] for r in card]
    phys, dob = _phys()
    A, B = _sides(ctx.history, ids_a, ids_b, when, [r["weight_class"] for r in card], phys, dob)
    bh = BonusHistory(ctx.history.bouts)
    ha = np.array([bh.counts(f, when) for f in ids_a]).reshape(-1, 3)
    hb = np.array([bh.counts(f, when) for f in ids_b]).reshape(-1, 3)
    try:
        champs = ctx.champs.state_at(when, ctx.ranks.at(when))
    except Exception:
        champs = {}
    n = len(card)
    rows, titles = [], []
    for i, r in enumerate(card):
        title, rd = bout_format(r["weight_class"], r["fighter1_id"], r["fighter2_id"], bool(r["is_main_event"]), champs)
        titles.append(bool(title))
        rows.append(_context_rows(i, n, rd, title, r["weight_class"], event.get("event_type") == "numbered"))
    # missed weight at the official weigh-ins (the fight-week step re-reads the event article on every update)
    wm = weight_misses()
    miss_a = np.array([float(bool(f) and (f, when) in wm) for f in ids_a])
    miss_b = np.array([float(bool(f) and (f, when) in wm) for f in ids_b])
    ctx_rows = pd.DataFrame(rows)
    ctx_rows["miss_n"] = miss_a + miss_b
    X = bout_features(A, B, ctx_rows, ha, hb)
    X["miss_a"], X["miss_b"], X["a_fin"], X["b_fin"] = miss_a, miss_b, side_finish(A), side_finish(B)
    style = _style_stats()
    E = extra_inputs(getattr(ctx, "ranks", None), HighlightHistory(), event.get("event_id"), ids_a, ids_b, when, titles,
                     style)
    for c in EXTRA_INPUTS:          # every tested input; a scorer uses only those AWARD_FEATURES lists
        X[c] = E[c].to_numpy()
    k = bundle.get("k") or DEFAULT_K
    p = {a: normalise_card(card_scores(bundle["models"][a], X, a), k[a]) for a in ("fotn", "potn")}
    names_a = [ctx.names.get(f, r["fighter1_name"]) if f else r["fighter1_name"] for f, r in zip(ids_a, card)]
    names_b = [ctx.names.get(f, r["fighter2_name"]) if f else r["fighter2_name"] for f, r in zip(ids_b, card)]

    from .styles import STYLE_AXES, style_label

    def side(F, i, nm, h, f):
        ax = style.at(f, when) if style is not None and f else [math.nan] * len(STYLE_AXES)
        return {"name": nm, "n_fights": float(np.nan_to_num(F["n_fights"].iloc[i])), "ko_rate": F["ko_rate"].iloc[i],
                "sub_rate": F["sub_rate"].iloc[i], "finished_rate": F["finished_rate"].iloc[i],
                "bonuses": float(h[i, 0] + h[i, 1]), "style": style_label(ax),
                "att_pm": float(ax[STYLE_AXES.index("sty_att_pm")])}

    sides = [(side(A, i, names_a[i], ha, ids_a[i]), side(B, i, names_b[i], hb, ids_b[i])) for i in range(n)]
    reasons = {}
    for a in ("fotn", "potn"):
        ex = bundle.get("explain", {}).get(a) or bundle["models"][a]
        try:
            reasons[a] = _reasons(ex.contributions(X), X, a, sides)
        except Exception as exc:     # reasons are a bonus: never lose the predictions over them
            log.warning("BonusCast reasons failed: %s", exc)
            reasons[a] = [None] * n
    for i in range(n):        # the eligibility rule overrides the POTN reason
        missed = [nm for nm, m in ((names_a[i], miss_a[i]), (names_b[i], miss_b[i])) if m]
        if len(missed) == 2:
            reasons["potn"][i] = "Both fighters missed weight - neither is eligible for a bonus"
        elif missed:
            reasons["potn"][i] = f"{missed[0]} missed weight - not eligible for a bonus"
    # who would most likely earn the Performance of the Night: KnockoutCast's finish chances when available
    by_pair = {}
    for bp in (picks or {}).get("bouts") or []:
        o = bp.get("outcomes") or {}
        f1, f2 = (bp.get("fighter1") or {}).get("fighter_id"), (bp.get("fighter2") or {}).get("fighter_id")
        if f1 and f2 and o:
            by_pair[frozenset((f1, f2))] = {f1: o.get("A_KO", 0) + o.get("A_SUB", 0), f2: o.get("B_KO", 0) + o.get("B_SUB", 0)}
    rank = {a: (-p[a]).argsort(kind="stable").argsort() + 1 for a in ("fotn", "potn")}
    bouts = []
    for i, r in enumerate(card):
        fa, fb = ids_a[i], ids_b[i]
        fin = by_pair.get(frozenset((fa, fb))) if fa and fb else None
        if fin:
            lean, lean_name = (fa, names_a[i]) if fin[fa] >= fin[fb] else (fb, names_b[i])
        else:
            ra = float(np.nan_to_num(A["ko_rate"].iloc[i] + A["sub_rate"].iloc[i]))
            rb = float(np.nan_to_num(B["ko_rate"].iloc[i] + B["sub_rate"].iloc[i]))
            lean, lean_name = (fa, names_a[i]) if ra >= rb else (fb, names_b[i])
        if miss_a[i] != miss_b[i]:         # only the fighter who made weight can collect the bonus
            lean, lean_name = (fb, names_b[i]) if miss_a[i] else (fa, names_a[i])
        bouts.append({"fighter1": {"fighter_id": fa, "name": names_a[i]}, "fighter2": {"fighter_id": fb, "name": names_b[i]},
                      "is_main_event": bool(r["is_main_event"]) or i == 0, "card_position": i, "title_fight": titles[i],
                      "weight_class": r["weight_class"],
                      "p_fotn": float(p["fotn"][i]), "p_potn": float(p["potn"][i]),
                      "rank_fotn": int(rank["fotn"][i]), "rank_potn": int(rank["potn"][i]),
                      "fotn_reason": reasons["fotn"][i], "potn_reason": reasons["potn"][i],
                      "potn_lean": {"fighter_id": lean, "name": lean_name},
                      "missed_weight": [nm for nm, m in ((names_a[i], miss_a[i]), (names_b[i], miss_b[i])) if m]})
    return {"available": True, "event": {"event_id": event.get("event_id"), "name": event["name"], "date": event["date"],
                                          "path": _event_path(event["name"], event["date"])},
            "expected": {"fotn": round(float(k["fotn"]), 2), "potn": round(float(k["potn"]), 2)},
            "bouts": bouts}


def live_predictions(bundle: dict | None = None) -> dict[str, Any]:
    """BonusCast predictions for every upcoming event with an announced card."""
    from .fight_picks import predict_card as fp_predict
    from .predict import live_context

    bundle = bundle or load()
    out: dict[str, Any] = {"as_of": date.today().isoformat(), "model": model_info() if bundle else None,
                           "evaluation": (bundle or {}).get("evaluation"), "events": []}
    if bundle is None:
        return out
    ctx = live_context()
    evs = db.query("SELECT * FROM events WHERE status='scheduled' AND date >= ? ORDER BY date", (date.today().isoformat(),))
    for e in evs:
        try:
            try:
                picks = fp_predict(e)
            except Exception:
                picks = None
            r = predict_card(e, bundle, ctx, picks if (picks or {}).get("available") else None)
        except Exception as exc:
            log.warning("BonusCast for %s failed: %s", e["name"], exc)
            continue
        if r.get("available"):
            out["events"].append(r)
    return out


# =============================================================================================== logging / scoring
def _pair(a: str | None, b: str | None) -> str | None:
    return "|".join(sorted((a, b))) if a and b else None


def log_predictions(live: dict[str, Any]) -> dict[str, int]:
    """The latest prediction before each card, one ``bonus_log`` row per bout (frozen once the card starts)."""
    from .live_record import _card_started, lock

    db.init_db()
    lock("bonuses", live.get("events") or [])
    now = db.utcnow_iso()
    version = (live.get("model") or {}).get("label") or f"bonuscast-{MODEL_VERSION}"
    rows = []
    for ev in live.get("events") or []:
        e = ev["event"]
        if _card_started(e):
            continue
        for b in ev["bouts"]:
            pr = _pair(b["fighter1"]["fighter_id"], b["fighter2"]["fighter_id"])
            if not pr:
                continue
            rows.append({"event_id": e["event_id"], "pair": pr, "event_name": e["name"], "event_date": e["date"],
                         "made_at": now, "fighter1_id": b["fighter1"]["fighter_id"], "fighter2_id": b["fighter2"]["fighter_id"],
                         "fighter1_name": b["fighter1"]["name"], "fighter2_name": b["fighter2"]["name"],
                         "p_fotn": b["p_fotn"], "p_potn": b["p_potn"], "rank_fotn": b["rank_fotn"],
                         "rank_potn": b["rank_potn"], "model_version": version})
    with db.session() as conn:
        db.upsert_many(conn, "bonus_log", rows, ["event_id", "pair"],
                       update_cols=["event_name", "event_date", "made_at", "fighter1_name", "fighter2_name", "p_fotn",
                                    "p_potn", "rank_fotn", "rank_potn", "model_version"])
    return {"logged": len(rows)}


def score_predictions() -> dict[str, int]:
    """Score logged bouts once the event's bonus awards are stored (matched by the two fighters, event date +-2 days)."""
    try:
        rows = db.query("SELECT rowid, * FROM bonus_log WHERE status IS NULL AND event_date <= ?", (date.today().isoformat(),))
    except Exception:
        return {"scored": 0}
    ev, fotn, potn = _bonus_tables()
    scored = gone = 0
    updates = []
    for r in rows:
        b = db.query("""SELECT b.bout_id, b.event_id FROM bouts b JOIN events e USING(event_id)
                        WHERE e.date BETWEEN date(?, '-2 day') AND date(?, '+2 day')
                          AND ((b.fighter1_id=? AND b.fighter2_id=?) OR (b.fighter1_id=? AND b.fighter2_id=?))""",
                     (r["event_date"], r["event_date"], r["fighter1_id"], r["fighter2_id"], r["fighter2_id"], r["fighter1_id"]))
        if b and b[0]["event_id"] in ev:
            updates.append({"id": r["rowid"], "status": "scored", "f": int(b[0]["bout_id"] in fotn),
                            "p": int(b[0]["bout_id"] in potn)})
            scored += 1
        elif not b and r["event_date"] < date.fromordinal(date.today().toordinal() - 10).isoformat():
            updates.append({"id": r["rowid"], "status": "not_fought", "f": None, "p": None})
            gone += 1
    with db.session() as conn:
        conn.executemany("UPDATE bonus_log SET status=:status, fotn=:f, potn=:p, scored_at=datetime('now') WHERE rowid=:id",
                         updates)
    return {"scored": scored, "not_fought": gone}


def live_summary(max_events: int = 12) -> dict[str, Any]:
    """Live record: per scored event, whether the #1 FOTN pick won FOTN and how many of the top-2 POTN picks hit."""
    try:
        rows = db.query("SELECT * FROM bonus_log WHERE status='scored' ORDER BY event_date DESC")
    except Exception:
        rows = []
    by_ev: dict[str, list[dict]] = {}
    for r in rows:
        by_ev.setdefault(r["event_id"], []).append(r)
    events = []
    for eid, rs in by_ev.items():
        if not any(r["fotn"] for r in rs) and not any(r["potn"] for r in rs):
            continue
        top_f = min(rs, key=lambda r: r["rank_fotn"] or 99)
        top_p = sorted(rs, key=lambda r: r["rank_potn"] or 99)[:2]
        events.append({"event_name": rs[0]["event_name"], "event_date": rs[0]["event_date"],
                       "fotn_pick": f"{top_f['fighter1_name']} vs. {top_f['fighter2_name']}", "fotn_p": top_f["p_fotn"],
                       "fotn_hit": bool(top_f["fotn"]),
                       "fotn_winner": next((f"{r['fighter1_name']} vs. {r['fighter2_name']}" for r in rs if r["fotn"]), None),
                       "potn_top2_hits": int(sum(r["potn"] or 0 for r in top_p))})
    events.sort(key=lambda e: e["event_date"], reverse=True)
    n = len(events)
    return {"n_events": n, "fotn_top1_hits": sum(e["fotn_hit"] for e in events),
            "potn_top2_hits": sum(e["potn_top2_hits"] for e in events), "potn_top2_picks": 2 * n,
            "recent_events": events[:max_events]}


def track() -> dict[str, Any]:
    """Daily step (``live_record.run``): score finished cards, then log today's predictions for upcoming ones."""
    out: dict[str, Any] = {"scored": score_predictions()}
    if load() is None:
        return {**out, "logged": {"error": "BonusCast is not trained (python -m ufcpredictor bonuscast)"}}
    out["logged"] = log_predictions(live_predictions())
    return out


# =============================================================================================== export payloads
def export_payloads(live: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(index.json, {event_id: <event>.json}) of the static-export contract (docs/CONTRACTS.md, "bonuses")."""
    model = live.get("model") or model_info()
    ev_pub = live.get("evaluation")
    files, idx = {}, []
    for ev in live.get("events") or []:
        e = ev["event"]
        bouts = ev["bouts"]
        top_f = sorted(bouts, key=lambda b: b["rank_fotn"])[:TOP_N["fotn"]]
        top_p = sorted(bouts, key=lambda b: b["rank_potn"])[:TOP_N["potn"]]
        files[e["event_id"]] = {
            "event": e, "as_of": live["as_of"], "model": model, "expected": ev["expected"], "bouts": bouts,
            "top_fotn": [{"fight": f"{b['fighter1']['name']} vs. {b['fighter2']['name']}", "p": b["p_fotn"],
                          "reason": b["fotn_reason"]} for b in top_f],
            "top_potn": [{"fight": f"{b['fighter1']['name']} vs. {b['fighter2']['name']}", "p": b["p_potn"],
                          "lean": b["potn_lean"]["name"], "reason": b["potn_reason"]} for b in top_p],
            "evaluation": ev_pub, "disclaimer": DISCLAIMER}
        idx.append({"event_id": e["event_id"], "name": e["name"], "date": e["date"], "bouts": len(bouts),
                    "top_fotn": files[e["event_id"]]["top_fotn"][0]["fight"] if top_f else None})
    return {"model": model, "as_of": live["as_of"], "evaluation": ev_pub, "events": idx}, files
