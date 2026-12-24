"""Fight picks: winner, method (KO/TKO, submission, decision) and round for every bout on upcoming cards.

A separate model from the headliner predictor. For a bout between fighters A and B it estimates the six outcomes

    A by KO/TKO | A by submission | A by decision | B by KO/TKO | B by submission | B by decision

(draws / no contests / DQs, ~1.5% of bouts, are left out) and, for finishes, the round. Every feature is
point-in-time - computed only from each fighter's UFC bouts *before* the fight (FighterHistory.state_at and the
sequential CareerStats / Ratings passes): Elo, record, streaks, finishing / being-finished history, striking and
grappling rates, control time, strike targets and positions, knockdowns / submission attempts absorbed, age, reach,
height, stance, layoff and experience, short-notice replacements, plus 3 vs 5 rounds, title fight, division and
women's bout.

* Missing physical data (reach / height / stance / age / home country) is imputed neutrally - weight-class median
  from the training data, orthodox, median age, not at home - so that "not on record" carries no signal (UFCStats
  only fills these in for fighters who stay around, which used to leak the result into the backtest).
* Outcome model: regularised gradient-boosted trees (LightGBM, multiclass) blended 70/30 with a multinomial
  logistic regression, both trained on both orientations of every bout (A/B swapped) and averaged over both
  orientations when predicting, so the pick never depends on which corner a fighter is listed in.
* Round: a discrete-time hazard model (RoundModel) on top of the empirical P(round | finish method, scheduled rounds)
  of the last 10 years of training data (RoundPrior): both fighters' round-1 finishing / being-finished history,
  knockdowns, durability, pace, fight time, age, the Elo gap and the division shift the prior's per-round hazards.
  Backtest round log loss given the true method -0.0066 (95% interval -0.0101 to -0.0031) against the prior; the
  most likely round is still round 1 for almost every finish (it is for ~50% of finishes, round 2 for ~30%).
* Honest evaluation: rolling-origin backtest - each year from 2015 is predicted by models trained only on earlier
  years - against two baselines (higher pre-fight Elo; the historical outcome mix). ``backtest`` also returns the
  per-bout probabilities (``_bouts``) so feature groups can be compared with ``paired_bootstrap``.
* Two variants (v5): **stats only** (the model above; also the Fight Simulator's) and **with betting odds**
  (``FightPickModel(market=True)``): on bouts with a pre-fight line (``sources/espn_odds.py``, from 2019) the stats
  model's winner probability is blended with the market's log-odds, weights chosen inside the training data.
  ``compare_variants`` scores both on identical backtest bouts. ``predict_card`` always predicts both (``stats_only``
  and ``with_odds``) and puts the published one at the top level of each bout: the version with more winners right in
  the live record (``versions.py``), the backtest's choice until there is one. Only who the favourite is leaves this
  module - never a price, an implied probability or a bookmaker.
* Fight week (v6): a fighter who stepped in on at most 14 days' notice (bout changes of the Wikipedia event
  articles, ``fight_week.py``) shifts the winner probability against them by a coefficient fitted inside the
  training data (``FightPickModel._fit_fight_week``), in both variants. Missed weight (also from the articles) was
  tested and left out.
* Method and round inputs (v7): in the with-betting-odds variant, on bouts with a total-rounds line P(decision) is
  pooled with the total's P(the bout goes the distance), and on bouts with method-of-victory odds each side's
  method shares with the odds' (``FightPickModel._fit_props_method``, weights chosen inside the training data;
  ``espn_odds.props_by_bout``). Only who wins is unchanged by it; no odds leave this module. Round-by-round pace and
  chin wear (PaceStats), cage size (UFC Apex), the home fighter in front of a live crowd, the total in the round
  model and the opening-to-closing move were tested and left out.
* v8 (KnockoutCast 4.5): FightMatrix's pre-fight rating and division rank of every fighter (``sources/fightmatrix.py``,
  group "fm_all"; they count the fights outside the UFC too), in both variants. Fighting styles and match-ups
  (``styles.py``), the judges' round scores of earlier decisions (``sources/scorecards.py``), an age curve and the
  line move as a tree input or round signal were tested and left out (groups style / cards / age2, CARDS_DEC,
  MOVE_FEATURES).
* v9 (KnockoutCast 5.0): the odds-memory rating (``odds_memory.py``), a running rating of every fighter from the closing
  odds, the one-sidedness and the result of *earlier* fights, in both variants. It decides only who wins: a second model
  with it (``win_part``) gives the winner, the model without it the method shares. It never reads the odds of the bout
  being picked. The Fight Simulator leaves it out. Closing odds go back to 2013 (``sources/odds_history.py``).
* Batch 3 tests, all left out: travel and time zones from the Wikipedia training base
  (``travel.py``, group "travel"), the Nevada commission's official weigh-in margin (``sources/nac.py``, group
  "weighin", ``WI_NIGHT``), the camp's record from the Wikipedia infobox team (``camps.py``, group "camp") and the
  referee's tendencies in a fight-night layer only (``officials.py``, group "referee", ``REF_NIGHT``).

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
from . import camps as _camps
from . import odds_memory as _odds_memory
from . import officials as _officials
from . import travel as _travel
from . import styles as _styles
from .sources import scorecards as _scorecards

log = get_logger("fight_picks")

CLASSES = ["A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC"]
METHOD_LABEL = {"KO": "KO/TKO", "SUB": "Submission", "DEC": "Decision"}
SWAP = [3, 4, 5, 0, 1, 2]          # class index after swapping corners
TRAIN_START = "2005-01-01"
FIRST_TEST_YEAR = 2015
DISCLAIMER = ("Fight picks are statistical estimates from past UFC fight data, not inside information or betting "
              "advice. MMA is unpredictable: even the model's most confident picks lose regularly, and method and "
              "round calls are right far less often than the winner.")

BASE_SIDE = ["elo", "n_fights", "win_rate", "win_streak", "loss_streak", "ko_rate", "sub_rate", "dec_rate",
             "finished_rate", "slpm", "sapm", "sig_acc", "sig_def", "td15", "td_acc", "td_def", "sub15", "kd_rate",
             "age", "reach", "height", "southpaw", "layoff", "tenure", "title_fights", "main_events", "wins_last5",
             "opp_elo_last5", "elo_peak"]
EXTRA_SIDE = ["home", "region_home", "rank", "is_champ", "avg_fight_min", "distance_rate", "late_output_ratio",
              "slpm_last3", "sapm_last3", "fights_2y", "h2h_wins", "weight_move",
              "adj_strike_off", "adj_strike_def", "adj_td_off", "adj_td_def", "glicko", "glicko_rd",
              "pre_ufc_fights", "pre_ufc_win_rate", "pre_ufc_finish_rate", "pre_ufc_ko_rate", "pre_ufc_sub_rate",
              "pre_ufc_streak", "pro_fights"]
# career statistics from bout_stats / bout_round_stats (CareerStats, point-in-time)
STATS2 = ["ctrl15", "octrl15", "ctrl_share", "head_share", "body_share", "leg_share", "dist_share", "ground_share",
          "clinch_share", "head_abs_pm", "ground_abs_pm", "kd_abs_rate", "sub_abs15", "rev15", "tot_diff_pm", "r1_share",
          "ko_loss_rate", "sub_loss_rate", "dec_loss_rate", "r1_fin_win_rate", "r1_fin_loss_rate", "avg_fin_round",
          "last_res", "last_ko_loss", "ko_loss_last3", "dwcs"]
REPL_SIDE = ["repl", "repl_days"]       # short-notice replacement (Replacements)
# fight week (v6): replacement on at most SHORT_NOTICE_DAYS days' notice. Not an input of the trees / regression (they
# did not use it: see EXCLUDED_GROUPS) but of the fight-week shift (FightPickModel._fit_fight_week)
FIGHT_WEEK_SIDE = ["short_notice"]
SHORT_NOTICE_DAYS = 14
# v7 tests: round-by-round pace and wear (PaceStats) and the home fighter in front of a live crowd (home_crowd =
# home x crowd; crowd = 0 at the UFC Apex and in the empty-arena period, see _context)
PACE_SIDE = ["rd_win_share", "late_sig_diff_pm", "pace_decay", "kd_scored_decayed", "kd_abs_decayed", "chin_wear"]
HOME_CROWD_SIDE = ["home_crowd"]
# v8 tests (docs/METHODOLOGY.md section 11, "Style, scorecards, FightMatrix and age"):
# fighting style from the fighter's own earlier UFC fights (styles.py) and the style-vs-style match-up columns
STYLE_SIDE = list(_styles.STYLE_SIDE)
# the judges' round scores of the fighter's earlier decisions (sources/scorecards.py, nlbair/ufc-data)
CARD_SIDE = list(_scorecards.CARD_SIDE)
# FightMatrix (sources/fightmatrix.py): the pre-fight rating and division rank of a fighter with a short UFC record
# (fewer than FM_MAX_UFC_FIGHTS UFC fights before the bout); NaN for everyone else
FM_SIDE = ["fm_elo", "fm_glicko", "fm_lrank", "fm_nr"]
FM_ALL_SIDE = ["fm_elo_all", "fm_lrank_all"]
FM_MAX_UFC_FIGHTS = 3
# age curve: age against the division (weight), age x wear / activity; recomputed from the imputed age (Imputer)
AGE2_SIDE = ["age_x_wt", "age_over30", "age_over34", "ufc_min", "age_wear", "age_layoff", "age_chin"]
# KnockoutCast 5.0 tests (batch 3): travel to the venue from the training base (travel.py, Wikipedia "fighting out
# of" before the bout) and the official weigh-in weight minus the division limit (Nevada commission PDFs,
# sources/nac.py; known the day before the fight, so a fight-night input)
TRAVEL_SIDE = list(_travel.TRAVEL_COLS)
WEIGHIN_SIDE = ["wi_margin"]
# the camp's record before the bout (camps.py; the Wikipedia infobox "team" of a revision before the bout)
CAMP_SIDE = list(_camps.CAMP_COLS)
# v9: the odds-memory rating (odds_memory.py): how strong the fighter looked in earlier fights - who was favoured, how
# one-sided they were, who won. Read only by the winner part of the model (FightPickModel.win_part).
OM_SIDE = list(_odds_memory.OM_SIDE)
SIDE_COLS = (BASE_SIDE + EXTRA_SIDE + STATS2 + REPL_SIDE + FIGHT_WEEK_SIDE + PACE_SIDE + HOME_CROWD_SIDE + STYLE_SIDE
             + CARD_SIDE + FM_SIDE + FM_ALL_SIDE + AGE2_SIDE + TRAVEL_SIDE + WEIGHIN_SIDE + CAMP_SIDE + OM_SIDE)
V8_SIDE = STYLE_SIDE + CARD_SIDE + FM_SIDE + FM_ALL_SIDE + AGE2_SIDE + TRAVEL_SIDE + WEIGHIN_SIDE + CAMP_SIDE
# the side columns the Fight Simulator's fighter snapshots carry: the v8 test columns stay out (the stats-only model
# does not read them, and the snapshots would only grow)
# (FightMatrix's all-fighter columns are the exception: the snapshots carry each fighter's rating after the last card
# before the snapshot date, ``fightmatrix.current_ratings``)
SIM_FM_SIDE = list(FM_ALL_SIDE)
# The odds-memory rating stays out as well: a dream fight uses the model without it (free of any betting data).
SIM_SIDE_COLS = [c for c in SIDE_COLS if c not in V8_SIDE and c not in OM_SIDE] + SIM_FM_SIDE
# the betting market (ufcpredictor/sources/espn_odds.py): the no-vig pre-fight probability that corner A wins, its
# log-odds (what the market blend uses) and whether a line exists. NaN / 0 without a line (ESPN has lines from 2019).
MARKET_COLS = ["market_p_a", "market_logit_a", "has_market"]
# v7: the total-rounds line, the six-way method-of-victory odds and the opening line (espn_odds.props_by_bout), as
# no-vig probabilities: P(over the total), the implied P(the bout goes the distance), the market's per-round finishing
# hazard, P(A by KO / SUB / DEC, B by ...), the opening-to-closing move of logit P(A wins). NaN / 0 without a line.
# Never an input of the trees / regression: only of the with-market variant's method blend, round model and winner
# blend (FightPickModel(market=True)).
PROP_COLS = ["mkt_total", "mkt_p_over", "mkt_p_distance", "mkt_log_hazard", "has_total",
             "mkt_m0", "mkt_m1", "mkt_m2", "mkt_m3", "mkt_m4", "mkt_m5", "has_method", "mkt_move_a", "has_open"]
# KnockoutCast 5.0 tests (batch 3): the referee's tendencies (officials.py), known on fight night only - read only by
# the fight-night layer (FightPickModel(ref_night=True)) and never by a prediction made days ahead
REF_COLS = list(_officials.REF_COLS)
EXTRA_CONTEXT = (["apex", "crowd", "altitude_m", "glicko_win_prob"] + MARKET_COLS + PROP_COLS + _styles.STYLE_CONTEXT
                 + REF_COLS)
TOTAL_MIN_LINE = 1.0     # totals below one round are not round totals (espn_odds.TOTAL_MIN_LINE; stored 2025 rows)

# feature groups that can be switched off (tested one by one in the backtest)
GROUPS: dict[str, list[str]] = {
    "home": ["home", "region_home"], "fight_time": ["avg_fight_min", "distance_rate"], "cardio": ["late_output_ratio"],
    "rank": ["rank", "is_champ"], "rematch": ["h2h_wins"], "weight_move": ["weight_move"],
    "form": ["slpm_last3", "sapm_last3", "fights_2y"], "venue": ["altitude_m"], "cage": ["apex"],
    "adjusted": ["adj_strike_off", "adj_strike_def", "adj_td_off", "adj_td_def"],
    "glicko": ["glicko", "glicko_rd", "glicko_win_prob"],
    "pre_ufc": ["pre_ufc_fights", "pre_ufc_win_rate", "pre_ufc_finish_rate", "pre_ufc_ko_rate", "pre_ufc_sub_rate",
                "pre_ufc_streak", "pro_fights"],
    "stats2": STATS2,
    "replacement": REPL_SIDE,
    "fight_week": FIGHT_WEEK_SIDE,
    "market": MARKET_COLS,
    "pace": PACE_SIDE,
    "home_crowd": HOME_CROWD_SIDE + ["crowd"],
    "props": PROP_COLS,
    # v8 tests; pair columns ("sty_td_edge" = a_sty_td_edge / b_sty_td_edge) count as side columns here
    "style": STYLE_SIDE + ["sty_td_edge", "sty_ctrl_edge", "sty_grap_vs_strk"] + _styles.STYLE_CONTEXT,
    "cards": CARD_SIDE,
    "fm": FM_SIDE,
    "fm_rank": ["fm_lrank", "fm_nr"],         # the rank alone (what the upcoming cards show)
    "fm_all": FM_ALL_SIDE,
    "age2": AGE2_SIDE,
    # KnockoutCast 5.0 tests (batch 3)
    "referee": REF_COLS,
    "travel": TRAVEL_SIDE,
    "weighin": WEIGHIN_SIDE,
    "camp": CAMP_SIDE,
    # v9: read by the winner part only (RATING_GROUP)
    "odds_memory": OM_SIDE,
}
RATING_GROUP = "odds_memory"
# groups left out of the production model (backtest 2015-2026, 5,819 bouts; see docs/METHODOLOGY.md section 11).
# A group is adopted only when a paired bootstrap of the per-bout outcome log loss excludes zero. venue, adjusted and
# glicko did not help in the v2 tests. stats2 (v3): -0.0061 (95% interval -0.0099 to -0.0023), adopted. replacement
# (v3): 0.0000 (-0.0009 to +0.0009) overall - better on the 331 replacement bouts, but the data only start in 2019 -
# so it stays out.
# market (v5): the stats-only model (the simulator's, and the fallback for bouts without a line) never uses it; the
# with-market model (FightPickModel(market=True)) blends it in (MARKET_BLEND).
# fight_week (v6): short notice as a tree / regression input did not help (replacement flag with the better coverage
# of v6: winner log loss -0.0003, -0.0010 to +0.0004); the model uses it through the fight-week shift instead.
# v7 tests (5,831 bouts; outcome log loss, stats only): cage (UFC Apex) -0.0001 (-0.0007 to +0.0006), pace
# (round-by-round pace and chin wear) -0.0004 (-0.0023 to +0.0015), home_crowd (home x live crowd) +0.0003 (-0.0008
# to +0.0013); none adopted. props (total-rounds / method / opening lines) never feed the trees or the regression,
# only the with-market variant's method pool (PROPS_METHOD).
# v8 tests (5,831 bouts 2015-2026; outcome log loss, stats only, against v7): fm_all (FightMatrix pre-fight rating
# and division rank of every fighter) -0.0126 (-0.0169 to -0.0086), winner +1.46 points (+0.46 to +2.45), better in
# all 12 test years: ADOPTED (KnockoutCast 4.5). Left out: style (fighting style + match-ups) -0.0008 (-0.0027 to
# +0.0013); age2 (age curve) -0.0008 (-0.0024 to +0.0008); cards (judges' round scores) +0.0003 (-0.0012 to +0.0016)
# with winner -0.51 points (-0.94 to -0.07); fm (early-career fighters only) -0.0047, superseded by fm_all; fm_rank is
# a sub-group of fm.
# KnockoutCast 5.0 tests (batch 3, against v8; docs/METHODOLOGY.md section 11, "Travel, grappling positions,
# officials, Nevada weigh-ins and camp"; outcome log loss, stats only), none adopted: travel -0.0006 (-0.0020 to
# +0.0008; with unknown bases filled by random known values +0.0002, -0.0011 to +0.0013); camp -0.0001 (-0.0017 to
# +0.0015); referee (fight-night tree model) -0.0002 (-0.0013 to +0.0010); weighin (2025-2026 only) -0.0005 (-0.0028
# to +0.0017). Left unfilled, travel / camp looked better only through "the article had the field" (survivorship).
EXCLUDED_GROUPS: tuple[str, ...] = ("venue", "adjusted", "glicko", "replacement", "fight_week", "market", "cage",
                                    "pace", "home_crowd", "props", "style", "cards", "fm", "fm_rank", "age2",
                                    "referee", "travel", "weighin", "camp")
PRE_UFC_MAX_UFC_FIGHTS = 4      # pre-UFC record used for a fighter's first 3 UFC fights


def feature_signature() -> str:
    # v4: fight-specific round model (RoundModel) - the stored backtest's round metrics must be recomputed
    # v5: two variants in the bundle - stats only and with the betting market ("+market")
    # v6: fight week - short-notice replacements (Wikipedia event articles) shift the winner probability
    # v7: the with-market variant pools its method with the total-rounds / method-of-victory odds ("+props")
    # v8: FightMatrix pre-fight rating and division rank of every fighter (group fm_all)
    # v9: closing lines since 2013 (sources/odds_history.py) and the odds-memory rating for the winner (win_part)
    return "v9:" + ",".join(sorted(set(GROUPS) - set(EXCLUDED_GROUPS))) + "+market+fightweek" + (
        "+props" if PROPS_METHOD else "")


def group_columns(groups) -> set[str]:
    cols: set[str] = set()
    for g in groups:
        for c in GROUPS[g]:
            cols |= {c} if c in EXTRA_CONTEXT else {f"a_{c}", f"b_{c}", f"d_{c}"}
    return cols


# --------------------------------------------------------------------------- features
def _method_class(method: str | None) -> str | None:
    if method == "KO/TKO":
        return "KO"
    if method == "SUB":
        return "SUB"
    if method in ("DEC_U", "DEC_S", "DEC_M"):
        return "DEC"
    return None


class Extras:
    """Point-in-time lookups for the extended features: home country / region, official rank, late-round output
    (cardio), fights in the last 2 years, previous wins over this opponent."""

    def __init__(self, ctx):
        import bisect

        from .ingest.normalize import country_region

        self._bisect = bisect
        self.region = country_region
        self.ctx = ctx
        self.nat = ctx.nat
        from .sources.pre_ufc import records
        self.pre = records()      # pro record before the UFC debut, read from the article as of the debut
        fb = ctx.history.fb[["fighter_id", "date"]].sort_values("date")
        self.dates = {f: g["date"].tolist() for f, g in fb.groupby("fighter_id")}
        b = ctx.history.bouts.dropna(subset=["fighter1_id", "fighter2_id"])
        self.h2h: dict[frozenset, list[tuple[str, str]]] = {}
        for r in b.itertuples(index=False):
            if isinstance(r.winner_id, str):
                self.h2h.setdefault(frozenset((r.fighter1_id, r.fighter2_id)), []).append((r.date, r.winner_id))
        # cardio: significant strikes per minute in rounds 3+ vs rounds 1-2, cumulative before each bout
        rows = db.query("""SELECT s.fighter_id, s.round r, s.sig_landed sig, b.round final_round, b.time_sec, e.date
                           FROM bout_round_stats s JOIN bouts b USING(bout_id) JOIN events e ON e.event_id = b.event_id
                           WHERE s.sig_landed IS NOT NULL""") if self._has_rounds() else []
        acc: dict[tuple[str, str], list[float]] = {}
        for r in rows:
            mins = 5.0 if r["r"] < (r["final_round"] or 0) else (r["time_sec"] or 300) / 60
            k = acc.setdefault((r["fighter_id"], r["date"]), [0.0, 0.0, 0.0, 0.0])
            if r["r"] <= 2:
                k[0] += r["sig"]; k[1] += mins
            else:
                k[2] += r["sig"]; k[3] += mins
        per: dict[str, list] = {}
        for (f, d), v in acc.items():
            per.setdefault(f, []).append((d, v))
        self.cardio: dict[str, tuple[list[str], np.ndarray]] = {}
        for f, lst in per.items():
            lst.sort()
            self.cardio[f] = ([d for d, _ in lst], np.cumsum(np.array([v for _, v in lst]), axis=0))

    @staticmethod
    def _has_rounds() -> bool:
        try:
            return db.query("SELECT COUNT(*) n FROM bout_round_stats")[0]["n"] > 0
        except Exception:
            return False

    def fights_2y(self, f, when):
        ds = self.dates.get(f)
        if not ds:
            return 0.0
        lo = (pd.Timestamp(when) - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
        return float(self._bisect.bisect_left(ds, when) - self._bisect.bisect_left(ds, lo))

    def late_ratio(self, f, when):
        c = self.cardio.get(f)
        if not c:
            return math.nan
        i = self._bisect.bisect_left(c[0], when) - 1
        if i < 0:
            return math.nan
        es, em, ls, lm = c[1][i]
        if em < 5 or lm < 5 or es <= 0:
            return math.nan
        return float((ls / lm) / (es / em))

    def h2h_wins(self, f, opp, when):
        if not f or not opp:
            return 0.0
        return float(sum(1 for d, w in self.h2h.get(frozenset((f, opp)), []) if d < when and w == f))

    def rank(self, f, when):
        snap = self.ctx.ranks.at(when)
        if snap is None:
            return math.nan, math.nan
        v = snap.rank.get(f)
        if v is None:
            return 16.0, 0.0
        return float(v[1]), float(v[1] == 0)


class Ratings:
    """Sequential, point-in-time ratings over every UFC bout (oldest first).

    * Opponent-adjusted rates: in each bout, what a fighter landed per minute minus what that opponent had been
      absorbing on average before the bout (offence), what the fighter absorbed minus what the opponent had been
      landing (defence, lower = better), and the same for takedowns per 15 min. A fighter's value is the running
      mean of these residuals, shrunk toward 0 with SHRINK pseudo-bouts, so few-fight samples stay modest.
    * Glicko-1: rating + rating deviation (RD). RD shrinks with every bout and grows back during inactivity (full
      uncertainty after ~5 years out), so a 3-fight fighter's rating counts for less than a veteran's.
    ``pre[(fighter_id, bout_id)]`` holds the values *before* that bout; ``state`` the values after the last one.
    """
    SHRINK = 3.0
    RD0, RD_MIN, C = 350.0, 50.0, 20.0     # C: RD growth per month of inactivity (full uncertainty after ~25 years out)
    Q = math.log(10) / 400

    def __init__(self, ctx):
        fb = ctx.history.fb
        stats = {(r.bout_id, r.fighter_id): r for r in fb[["bout_id", "fighter_id", "s_sig_l", "o_sig_l", "s_td_l", "o_td_l",
                                                           "total_time_sec"]].itertuples(index=False)}
        b = ctx.history.bouts.dropna(subset=["fighter1_id", "fighter2_id"]).sort_values(["date", "bout_order"],
                                                                                        ascending=[True, False])
        self.pre: dict[tuple[str, str], tuple] = {}
        st: dict[str, dict] = {}

        def get(f):
            return st.setdefault(f, {"n": 0, "lpm": 0.0, "apm": 0.0, "tdo": 0.0, "tda": 0.0, "off": 0.0, "dfn": 0.0,
                                     "tdoff": 0.0, "tddef": 0.0, "r": 1500.0, "rd": self.RD0, "last": None})

        lg = {"lpm": 3.3, "td": 1.3}     # league priors for opponents without history
        for r in b.itertuples(index=False):
            a, o = get(r.fighter1_id), get(r.fighter2_id)
            for f, s_ in ((r.fighter1_id, a), (r.fighter2_id, o)):
                s_["rd_now"] = self._rd_at(s_, r.date)
            self.pre[(r.fighter1_id, r.bout_id)] = self._features(a)
            self.pre[(r.fighter2_id, r.bout_id)] = self._features(o)
            # opponent-adjusted residuals
            sa, so = stats.get((r.bout_id, r.fighter1_id)), stats.get((r.bout_id, r.fighter2_id))
            mins = (sa.total_time_sec / 60) if sa is not None and sa.total_time_sec else 0
            if sa is not None and so is not None and mins >= 1 and not pd.isna(sa.s_sig_l) and not pd.isna(so.s_sig_l):
                for me, op, mine, theirs in ((a, o, sa, so), (o, a, so, sa)):
                    lpm, apm = mine.s_sig_l / mins, theirs.s_sig_l / mins
                    td_o = (mine.s_td_l or 0) / mins * 15
                    td_a = (theirs.s_td_l or 0) / mins * 15
                    op_apm = op["apm"] / op["n"] if op["n"] else lg["lpm"]
                    op_lpm = op["lpm"] / op["n"] if op["n"] else lg["lpm"]
                    op_tda = op["tda"] / op["n"] if op["n"] else lg["td"]
                    op_tdo = op["tdo"] / op["n"] if op["n"] else lg["td"]
                    me["_res"] = (lpm - op_apm, apm - op_lpm, td_o - op_tda, td_a - op_tdo, lpm, apm, td_o, td_a)
                for me in (a, o):
                    off, dfn, tdo_r, tda_r, lpm, apm, td_o, td_a = me.pop("_res")
                    me["off"] += off; me["dfn"] += dfn; me["tdoff"] += tdo_r; me["tddef"] += tda_r
                    me["lpm"] += lpm; me["apm"] += apm; me["tdo"] += td_o; me["tda"] += td_a; me["n"] += 1
            # Glicko-1 update (decisive results and draws; no contests skipped)
            if r.result in ("win", "draw"):
                s_a = 0.5 if r.result == "draw" else float(r.winner_id == r.fighter1_id)
                ra, rda, rb, rdb = a["r"], a["rd_now"], o["r"], o["rd_now"]
                a["r"], a["rd"] = self._update(ra, rda, rb, rdb, s_a)
                o["r"], o["rd"] = self._update(rb, rdb, ra, rda, 1 - s_a)
            else:
                a["rd"], o["rd"] = a["rd_now"], o["rd_now"]
            a["last"] = o["last"] = r.date
        self.state = st

    def _rd_at(self, s_, when):
        if s_["last"] is None:
            return s_["rd"]
        months = max((pd.Timestamp(when) - pd.Timestamp(s_["last"])).days / 30.44, 0)
        return min(math.sqrt(s_["rd"] ** 2 + self.C ** 2 * months), self.RD0)

    def _features(self, s_):
        k = s_["n"] + self.SHRINK
        return (s_["off"] / k, s_["dfn"] / k, s_["tdoff"] / k, s_["tddef"] / k, s_["r"], s_.get("rd_now", s_["rd"]))

    def _g(self, rd):
        return 1 / math.sqrt(1 + 3 * self.Q ** 2 * rd ** 2 / math.pi ** 2)

    def _update(self, r, rd, ro, rdo, score):
        g = self._g(rdo)
        e = 1 / (1 + 10 ** (-g * (r - ro) / 400))
        d2 = 1 / (self.Q ** 2 * g ** 2 * e * (1 - e))
        new_rd = math.sqrt(1 / (1 / rd ** 2 + 1 / d2))
        return r + self.Q * new_rd ** 2 * g * (score - e), max(new_rd, self.RD_MIN)

    def win_prob(self, ra, rda, rb, rdb):
        g = self._g(math.sqrt(rda ** 2 + rdb ** 2))
        return 1 / (1 + 10 ** (-g * (ra - rb) / 400))

    def before(self, f, bout_id):
        return self.pre.get((f, bout_id))

    def live(self, f, when):
        s_ = self.state.get(f)
        if s_ is None:
            return None
        return self._features({**s_, "rd_now": self._rd_at(s_, when)})


class CareerStats:
    """Point-in-time career statistics from ``bout_stats`` / ``bout_round_stats`` (feature group "stats2").

    One sequential pass over every fighter's UFC bouts (oldest first). Per bout the fighter's totals *before* it are
    kept (``before(fighter, bout_id)``); per fighter the totals after the last bout (``live(fighter, when)``):

    * control time for / against per 15 min and control share;
    * strike targets (head / body / leg) and positions (distance / clinch / ground) as shares of significant strikes
      landed, head and ground strikes absorbed per minute, total-strike differential per minute, reversals per 15 min,
      share of significant strikes landed in round 1;
    * knockdowns absorbed per fight, submission attempts absorbed per 15 min;
    * KO-loss, submission-loss and decision-loss rates, round-1 finish rates (won / lost), average finishing round;
    * last result, KO loss in the last fight, KO losses in the last 3 fights;
    * Dana White's Contender Series graduate (appeared on DWCS before the bout).
    Rates over minutes only use bouts with fight statistics; rates per fight use every bout.
    """
    INC = ("n", "t", "ctrl", "octrl", "sig", "head", "body", "leg", "dist", "clinch", "ground", "ohead", "oground",
           "okd", "osub", "rev", "tot", "otot", "sig_r1", "r1sig", "ko_loss", "sub_loss", "dec_loss", "r1_fin_win",
           "r1_fin_loss", "fin_any", "fin_round_sum")

    def __init__(self, ctx):
        import bisect

        self._bisect = bisect
        b = ctx.history.bouts
        cols = ["bout_id", "date", "bout_order", "winner_id", "result", "method", "round", "total_time_sec"]
        L = pd.concat([b[cols + ["fighter1_id", "fighter2_id"]].rename(columns={"fighter1_id": "fighter_id", "fighter2_id": "opp_id"}),
                       b[cols + ["fighter2_id", "fighter1_id"]].rename(columns={"fighter2_id": "fighter_id", "fighter1_id": "opp_id"})],
                      ignore_index=True)
        L = L[L["fighter_id"].notna()].copy()
        scols = ["kd", "sig_landed", "total_landed", "sub_att", "rev", "ctrl_sec", "head_landed", "body_landed",
                 "leg_landed", "distance_landed", "clinch_landed", "ground_landed"]
        st = self._read(f"SELECT bout_id, fighter_id, {', '.join(scols)} FROM bout_stats",
                        ["bout_id", "fighter_id"] + scols)
        r1 = self._read("SELECT bout_id, fighter_id, sig_landed AS r1_sig FROM bout_round_stats WHERE round = 1",
                        ["bout_id", "fighter_id", "r1_sig"])
        L = L.merge(st, on=["bout_id", "fighter_id"], how="left")
        L = L.merge(st.rename(columns={"fighter_id": "opp_id", **{c: "o_" + c for c in scols}}), on=["bout_id", "opp_id"], how="left")
        L = L.merge(r1, on=["bout_id", "fighter_id"], how="left")
        L = L.sort_values(["fighter_id", "date", "bout_order"], ascending=[True, True, False], kind="mergesort").reset_index(drop=True)
        decisive = L["result"].eq("win")
        won = decisive & L["winner_id"].eq(L["fighter_id"])
        lost = decisive & ~L["winner_id"].eq(L["fighter_id"])
        fin = L["method"].isin(["KO/TKO", "SUB"])
        has = (L["sig_landed"].notna() & L["o_sig_landed"].notna() & L["total_time_sec"].notna()).to_numpy()
        has_r1 = has & L["r1_sig"].notna().to_numpy()

        def v(col, mask=has):
            return np.where(mask, L[col].fillna(0).to_numpy(dtype=float), 0.0)

        inc = {"n": np.ones(len(L)), "t": v("total_time_sec") / 60, "ctrl": v("ctrl_sec"), "octrl": v("o_ctrl_sec"),
               "sig": v("sig_landed"), "head": v("head_landed"), "body": v("body_landed"), "leg": v("leg_landed"),
               "dist": v("distance_landed"), "clinch": v("clinch_landed"), "ground": v("ground_landed"),
               "ohead": v("o_head_landed"), "oground": v("o_ground_landed"), "okd": v("o_kd"), "osub": v("o_sub_att"),
               "rev": v("rev"), "tot": v("total_landed"), "otot": v("o_total_landed"),
               "sig_r1": v("sig_landed", has_r1), "r1sig": v("r1_sig", has_r1),
               "ko_loss": (lost & L["method"].eq("KO/TKO")).to_numpy(dtype=float),
               "sub_loss": (lost & L["method"].eq("SUB")).to_numpy(dtype=float),
               "dec_loss": (lost & L["method"].astype(str).str.startswith("DEC")).to_numpy(dtype=float),
               "r1_fin_win": (won & fin & L["round"].eq(1)).to_numpy(dtype=float),
               "r1_fin_loss": (lost & fin & L["round"].eq(1)).to_numpy(dtype=float),
               "fin_any": fin.to_numpy(dtype=float),
               "fin_round_sum": np.where(fin, L["round"].fillna(0).to_numpy(dtype=float), 0.0)}
        fid = L["fighter_id"].to_numpy(dtype=object)
        g = pd.Series(fid)
        post = {k: pd.Series(a).groupby(g, sort=False).cumsum().to_numpy() for k, a in inc.items()}
        pre = {k: post[k] - inc[k] for k in inc}
        res = np.where(won, 1.0, np.where(lost, -1.0, 0.0))
        ko = pd.Series(inc["ko_loss"])
        ko3_post = ko.groupby(g, sort=False).transform(lambda s: s.rolling(3, min_periods=1).sum()).to_numpy()
        ko3_pre = ko.groupby(g, sort=False).transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()).to_numpy()
        last_res_pre = pd.Series(res).groupby(g, sort=False).shift(1).to_numpy()
        last_ko_pre = ko.groupby(g, sort=False).shift(1).to_numpy()
        orig = self._read("SELECT fighter_id, MIN(date) AS d FROM fighter_origins WHERE origin LIKE 'dwcs%' GROUP BY fighter_id",
                          ["fighter_id", "d"])
        self.dwcs: dict[str, str] = dict(zip(orig["fighter_id"], orig["d"]))
        dates = L["date"].to_numpy(dtype=object)
        dw = np.array([float(self.dwcs.get(f, "9999") < d) for f, d in zip(fid, dates)])
        pre_m = self._derive(pre, last_res_pre, last_ko_pre, ko3_pre, dw)
        post_m = self._derive(post, res, inc["ko_loss"], ko3_post, dw)
        bids = L["bout_id"].to_numpy(dtype=object)
        self.pre = {(f, bid): pre_m[i] for i, (f, bid) in enumerate(zip(fid, bids))}
        self.post: dict[str, tuple[list[str], np.ndarray]] = {}
        for f, idx in pd.Series(np.arange(len(L))).groupby(g, sort=False):
            ix = idx.to_numpy()
            self.post[f] = (list(dates[ix]), post_m[ix])

    @staticmethod
    def _read(sql: str, cols: list[str]) -> pd.DataFrame:
        try:
            df = db.read_df(sql)
        except Exception:
            return pd.DataFrame(columns=cols)
        return df if len(df.columns) else pd.DataFrame(columns=cols)

    @staticmethod
    def _derive(c: dict, last_res, last_ko, ko3, dwcs) -> np.ndarray:
        """(n, len(STATS2)) feature matrix from cumulative totals."""
        def pos(x):
            return np.where(x > 0, x, np.nan)

        with np.errstate(divide="ignore", invalid="ignore"):
            t, n, sig, sig_r1 = pos(c["t"]), pos(c["n"]), pos(c["sig"]), pos(c["sig_r1"])
            ctrl_all = pos(c["ctrl"] + c["octrl"])
            f = {"ctrl15": c["ctrl"] / 60 / t * 15, "octrl15": c["octrl"] / 60 / t * 15, "ctrl_share": c["ctrl"] / ctrl_all,
                 "head_share": c["head"] / sig, "body_share": c["body"] / sig, "leg_share": c["leg"] / sig,
                 "dist_share": c["dist"] / sig, "ground_share": c["ground"] / sig, "clinch_share": c["clinch"] / sig,
                 "head_abs_pm": c["ohead"] / t, "ground_abs_pm": c["oground"] / t, "kd_abs_rate": c["okd"] / n,
                 "sub_abs15": c["osub"] / t * 15, "rev15": c["rev"] / t * 15, "tot_diff_pm": (c["tot"] - c["otot"]) / t,
                 "r1_share": c["r1sig"] / sig_r1, "ko_loss_rate": c["ko_loss"] / n, "sub_loss_rate": c["sub_loss"] / n,
                 "dec_loss_rate": c["dec_loss"] / n, "r1_fin_win_rate": c["r1_fin_win"] / n,
                 "r1_fin_loss_rate": c["r1_fin_loss"] / n, "avg_fin_round": c["fin_round_sum"] / pos(c["fin_any"]),
                 "last_res": last_res, "last_ko_loss": last_ko, "ko_loss_last3": ko3, "dwcs": dwcs}
        return np.column_stack([np.asarray(f[k], dtype=float) for k in STATS2])

    def _empty(self, f, when) -> np.ndarray:
        out = np.full(len(STATS2), np.nan)
        out[STATS2.index("dwcs")] = float(bool(f) and self.dwcs.get(f, "9999") < when)
        return out

    def before(self, f, bout_id, when) -> np.ndarray:
        v = self.pre.get((f, bout_id))
        return v if v is not None else self._empty(f, when)

    def live(self, f, when) -> np.ndarray:
        p = self.post.get(f) if f else None
        if p is None:
            return self._empty(f, when)
        i = self._bisect.bisect_left(p[0], when) - 1
        if i < 0:
            return self._empty(f, when)
        out = p[1][i].copy()
        out[STATS2.index("dwcs")] = float(self.dwcs.get(f, "9999") < when)
        return out


class PaceStats:
    """Round-by-round pace and wear (feature group "pace", v7 test), point-in-time from ``bout_round_stats`` /
    ``bout_stats``: every value at ``when`` uses only the fighter's bouts dated before ``when``.

    * ``rd_win_share``: share of rounds in which the fighter landed more significant strikes than the opponent
      (a tie counts half) - a judges'-eye view of who wins the rounds;
    * ``late_sig_diff_pm``: significant strikes landed minus absorbed per minute in rounds 3+ (needs 5+ minutes);
    * ``pace_decay``: significant strikes *attempted* per minute after round 1 over round 1 (output decay);
    * ``kd_scored_decayed`` / ``kd_abs_decayed``: knockdowns scored / absorbed per fight, each fight weighted by
      0.5 ** (years ago / HALF_LIFE_YEARS);
    * ``chin_wear``: the same decayed *sum* (not a rate) of knockdowns absorbed + head strikes absorbed / HEAD_PER_KD
      - accumulated recent damage."""
    HALF_LIFE_YEARS = 2.0
    HEAD_PER_KD = 50.0
    MIN_MIN = 5.0

    def __init__(self, ctx=None):
        import bisect

        self._bisect = bisect
        rows = self._read("""SELECT s.bout_id, s.fighter_id, s.round r, s.sig_landed sig, s.sig_attempted att,
                                    b.round final_round, b.time_sec, e.date,
                                    CASE WHEN s.fighter_id = b.fighter1_id THEN b.fighter2_id ELSE b.fighter1_id END opp
                             FROM bout_round_stats s JOIN bouts b USING(bout_id) JOIN events e ON e.event_id = b.event_id
                             WHERE s.sig_landed IS NOT NULL""")
        per_bout: dict[tuple[str, str], dict[str, float]] = {}
        if len(rows):
            rows["mins"] = np.where(rows["r"] < rows["final_round"].fillna(0), 5.0,
                                    rows["time_sec"].fillna(300).to_numpy(dtype=float) / 60)
            opp = rows[["bout_id", "fighter_id", "r", "sig"]].rename(columns={"fighter_id": "opp", "sig": "osig"})
            R = rows.merge(opp, on=["bout_id", "opp", "r"], how="inner")
            R["won"] = np.where(R["sig"] > R["osig"], 1.0, np.where(R["sig"] == R["osig"], 0.5, 0.0))
            late = R["r"] >= 3
            R["late_diff"] = np.where(late, R["sig"] - R["osig"], 0.0)
            R["late_min"] = np.where(late, R["mins"], 0.0)
            r1 = R["r"] == 1
            att = R["att"].fillna(R["sig"]).to_numpy(dtype=float)
            R["att1"], R["min1"] = np.where(r1, att, 0.0), np.where(r1, R["mins"], 0.0)
            R["att2"], R["min2"] = np.where(~r1, att, 0.0), np.where(~r1, R["mins"], 0.0)
            R["n_rd"] = 1.0
            agg = R.groupby(["fighter_id", "bout_id", "date"], sort=False)[
                ["won", "n_rd", "late_diff", "late_min", "att1", "min1", "att2", "min2"]].sum().reset_index()
            for r in agg.itertuples(index=False):
                per_bout[(r.fighter_id, r.bout_id)] = {"date": r.date, "won": r.won, "n_rd": r.n_rd, "ld": r.late_diff,
                                                       "lm": r.late_min, "a1": r.att1, "m1": r.min1, "a2": r.att2,
                                                       "m2": r.min2}
        st = self._read("""SELECT s.bout_id, s.fighter_id, s.kd, o.kd okd, o.head_landed ohead, e.date
                           FROM bout_stats s JOIN bouts b USING(bout_id) JOIN events e ON e.event_id = b.event_id
                           JOIN bout_stats o ON o.bout_id = s.bout_id AND o.fighter_id != s.fighter_id
                           WHERE s.kd IS NOT NULL AND o.kd IS NOT NULL""")
        per_f: dict[str, list] = {}
        for r in st.itertuples(index=False):
            pb = per_bout.pop((r.fighter_id, r.bout_id), None) or {}
            per_f.setdefault(r.fighter_id, []).append((r.date, float(r.kd), float(r.okd), float(r.ohead or 0), pb))
        for (f, _), pb in per_bout.items():          # round stats without bout totals
            per_f.setdefault(f, []).append((pb["date"], math.nan, math.nan, math.nan, pb))
        self.data: dict[str, tuple] = {}
        keys = ("won", "n_rd", "ld", "lm", "a1", "m1", "a2", "m2")
        for f, lst in per_f.items():
            lst.sort(key=lambda t: t[0])
            days = np.array([pd.Timestamp(t[0]).value // 86_400_000_000_000 for t in lst], dtype=float)
            kd = np.array([t[1] for t in lst]); okd = np.array([t[2] for t in lst]); oh = np.array([t[3] for t in lst])
            cum = np.cumsum(np.array([[t[4].get(k, 0.0) for k in keys] for t in lst]), axis=0)
            self.data[f] = ([t[0] for t in lst], days, kd, okd, oh, cum)

    @staticmethod
    def _read(sql: str) -> pd.DataFrame:
        try:
            return db.read_df(sql)
        except Exception:
            return pd.DataFrame()

    def at(self, f: str | None, when: str) -> list[float]:
        out = [math.nan] * len(PACE_SIDE)
        d = self.data.get(f) if f else None
        if d is None:
            return out
        dates, days, kd, okd, oh, cum = d
        i = self._bisect.bisect_left(dates, when)
        if i <= 0:
            return out
        won, n_rd, ld, lm, a1, m1, a2, m2 = cum[i - 1]
        t = pd.Timestamp(when).value // 86_400_000_000_000
        w = 0.5 ** ((t - days[:i]) / (365.25 * self.HALF_LIFE_YEARS))
        ok = ~np.isnan(kd[:i])
        sw = float(w[ok].sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            out[0] = won / n_rd if n_rd > 0 else math.nan
            out[1] = ld / lm if lm >= self.MIN_MIN else math.nan
            out[2] = (a2 / m2) / (a1 / m1) if m1 >= self.MIN_MIN and m2 >= self.MIN_MIN and a1 > 0 else math.nan
        if sw > 0:
            out[3] = float((w[ok] * kd[:i][ok]).sum() / sw)
            out[4] = float((w[ok] * okd[:i][ok]).sum() / sw)
            out[5] = float((w[ok] * (okd[:i][ok] + oh[:i][ok] / self.HEAD_PER_KD)).sum())
        return out


class Replacements:
    """Short-notice replacements (feature groups "replacement" and "fight_week").

    v6: first the bout changes of the Wikipedia event articles (``fight_week.FightWeek.replacement``: the fighter
    "replaced by" / who "stepped in", the notice from the date of the source cited for it; every event since 1994,
    about 70 replacement bouts a year since 2015); failing that the rules below.

    History: the ``withdrawals`` table (roster notes, since 2019) names the withdrawn fighter, the event and the
    opponent who stayed on the card; on that event the stayed opponent's bout against someone else is a replacement
    bout, the other fighter the replacement, the withdrawal's days before the event the notice. Only withdrawals up
    to MAX_DAYS before the event count. Before the first withdrawal on record the feature is unknown (NaN).
    Live (``live``): the same rule on the upcoming event's withdrawals; failing that, a bout first seen on an
    already-announced card less than LATE_DAYS before the event, the replacement being the fighter whose earlier
    pairing on that card is in the pick log.
    """
    MAX_DAYS = 45
    LATE_DAYS = 21

    def __init__(self, ctx):
        from .ingest.normalize import normalize_name

        self.norm = normalize_name
        try:
            w = db.query("SELECT event_id, fighter_id, opponent, days_before, event_date FROM withdrawals")
        except Exception:
            w = []
        self.withdrawals: dict[str, list[dict]] = {}
        for r in w:
            self.withdrawals.setdefault(r["event_id"], []).append(r)
        dates = [r["event_date"] for r in w if r["event_date"]]
        self.start: str | None = min(dates) if dates else None
        b = ctx.history.bouts
        by_event: dict[str, list[tuple]] = {}
        for r in b.itertuples(index=False):
            by_event.setdefault(r.event_id, []).append((r.bout_id, r.fighter1_id, r.fighter2_id, r.fighter1_name, r.fighter2_name))
        self.hist: dict[str, tuple[str, float]] = {}       # bout_id -> (replacement fighter_id, days of notice)
        for eid, ws in self.withdrawals.items():
            for bid, rep, days in self._match(ws, by_event.get(eid, [])):
                self.hist.setdefault(bid, (rep, days))
        from .fight_week import FightWeek

        self.fw = FightWeek()
        if self.fw.start is not None:
            self.start = min(self.start or self.fw.start, self.fw.start)

    def _match(self, ws: list[dict], bouts: list[tuple]):
        """(bout key, replacement fighter_id, days) for each withdrawal whose stayed opponent is on the card."""
        for r in ws:
            if not isinstance(r.get("opponent"), str) or r.get("days_before") is None or r["days_before"] > self.MAX_DAYS:
                continue
            o = self.norm(r["opponent"])
            hits = [x for x in bouts if o and o in (self.norm(x[3]), self.norm(x[4]))]
            if len(hits) != 1:
                continue
            key, f1, f2, n1, _ = hits[0]
            rep = f2 if self.norm(n1) == o else f1
            if rep and rep != r["fighter_id"]:
                yield key, rep, float(r["days_before"])

    def before(self, bout_id, f, when) -> tuple[float, float]:
        if self.start is None or when < self.start or not f:
            return math.nan, math.nan
        w = self.fw.replacement(f, when)
        r = self.hist.get(bout_id)
        if w[0] == 1.0:
            # the article's notice, else the withdrawal note's (the same bout change)
            return 1.0, w[1] if not math.isnan(w[1]) else (r[1] if r and r[0] == f else math.nan)
        return (1.0, r[1]) if r and r[0] == f else (0.0, math.nan)

    def live(self, event: dict, card: list[dict]) -> list[tuple[str | None, float]]:
        """Per card bout: (replacement fighter_id or None, days of notice)."""
        when = event.get("date") or ""
        rows = [(i, r["fighter1_id"], r["fighter2_id"], r["fighter1_name"], r["fighter2_name"]) for i, r in enumerate(card)]
        out: list[tuple[str | None, float]] = [(None, math.nan)] * len(card)
        for i, r in enumerate(card):          # the event article's bout changes (re-read on every data update)
            for f in (r["fighter1_id"], r["fighter2_id"]):
                rp, d = self.fw.replacement(f, when) if f else (math.nan, math.nan)
                if rp == 1.0 and out[i][0] is None:
                    out[i] = (f, d)
        for i, rep, days in self._match(self.withdrawals.get(event.get("event_id"), []), rows):
            if out[i][0] is None:
                out[i] = (rep, days)
        # late additions to an already-announced card
        try:
            seen = db.query("SELECT fighter1_id, fighter2_id, first_seen_at FROM scheduled_bouts WHERE event_id=? "
                            "AND first_seen_at IS NOT NULL", (event.get("event_id"),))
            logged = db.query("SELECT fighter1_id, fighter2_id, made_at FROM pick_log WHERE event_id=? AND kind='first'",
                              (event.get("event_id"),))
        except Exception:
            return out
        def day(v) -> pd.Timestamp | None:
            t = pd.to_datetime(str(v or "")[:10], errors="coerce", format="%Y-%m-%d")
            return None if pd.isna(t) else t

        seen_days = [day(s["first_seen_at"]) for s in seen]
        known = [t for t in seen_days if t is not None]
        event_day = day(when)
        if not known or event_day is None:
            return out
        card_first = min(known)
        for i, r in enumerate(card):
            f1, f2 = r["fighter1_id"], r["fighter2_id"]
            if out[i][0] is not None or not f1 or not f2:
                continue
            fs = [t for s, t in zip(seen, seen_days) if t is not None and {s["fighter1_id"], s["fighter2_id"]} == {f1, f2}]
            if not fs:
                continue
            first = min(fs)
            days = float((event_day - first).days)
            if days >= self.LATE_DAYS or (first - card_first).days < 7:
                continue
            # the fighter who was already booked on this card against someone else stayed; the other replaced
            stayed = {f for x in logged for f in (x["fighter1_id"], x["fighter2_id"])
                      if {x["fighter1_id"], x["fighter2_id"]} != {f1, f2} and (x["made_at"] or "")[:10] < str(first.date())}
            if (f1 in stayed) != (f2 in stayed):
                out[i] = (f2 if f1 in stayed else f1, days)
        return out


def short_notice(repl, days) -> list[float]:
    """1 for a replacement on at most SHORT_NOTICE_DAYS days' notice, 0 otherwise (also for a replacement whose
    notice is not known), NaN when replacements are not known."""
    out = []
    for r, d in zip(repl, days):
        r, d = float(r), float(d)
        out.append(math.nan if math.isnan(r) else float(r == 1.0 and not math.isnan(d) and d <= SHORT_NOTICE_DAYS))
    return out


_FEAT_IDX = {"adj_strike_off": 0, "adj_strike_def": 1, "adj_td_off": 2, "adj_td_def": 3, "glicko": 4, "glicko_rd": 5}


def _rating_cols(ratings: "Ratings | None", ids, when, bout_ids=None) -> list[dict]:
    out = []
    for i, f in enumerate(ids):
        v = None
        if ratings is not None and f:
            v = ratings.before(f, bout_ids[i]) if bout_ids is not None else ratings.live(f, when)
        if v is None:
            v = (math.nan, math.nan, math.nan, math.nan, 1500.0, Ratings.RD0)
        out.append({k: float(v[j]) for k, j in _FEAT_IDX.items()})
    return out


def _attach_sequential(frame: pd.DataFrame, ids, when: str, ratings: "Ratings | None", career: "CareerStats | None",
                       bout_ids=None, pace: "PaceStats | None" = None) -> None:
    """Add the sequential (rating / career-statistics / pace) features to a side frame, in place. With ``bout_ids``
    the values before those bouts (training), otherwise the values after each fighter's last bout before ``when``
    (pace: always the bouts dated before ``when``)."""
    if pace is not None:
        pv = np.array([pace.at(f, when) for f in ids], dtype=float).reshape(len(ids), len(PACE_SIDE))
        for j, c in enumerate(PACE_SIDE):
            frame[c] = pv[:, j]
    rc = pd.DataFrame(_rating_cols(ratings, ids, when, bout_ids))
    for c in rc.columns:
        frame[c] = rc[c].to_numpy()
    if career is not None:
        vals = np.vstack([career.before(f, bout_ids[i], when) if bout_ids is not None else career.live(f, when)
                          for i, f in enumerate(ids)]) if len(ids) else np.zeros((0, len(STATS2)))
        for j, c in enumerate(STATS2):
            frame[c] = vals[:, j]


def _side(st: pd.DataFrame, ids: list[str | None], when: str, phys: dict[str, dict], dob: dict[str, str],
          extras: "Extras | None" = None, opp_ids: list[str | None] | None = None, event_country: str | None = None,
          weight_classes: list[str | None] | None = None) -> pd.DataFrame:
    """Per-fighter point-in-time features (rows aligned with ``ids``; unknown / debuting fighters get NaNs)."""
    rows = []
    t = pd.Timestamp(when)
    for idx, f in enumerate(ids):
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
        # ---- extended features
        for c in EXTRA_SIDE:
            r.setdefault(c, math.nan)
        if extras is not None:
            nat = extras.nat.get(f) if f else None
            if nat and event_country:
                r["home"] = float(nat == event_country)
                ra, rb = extras.region(nat), extras.region(event_country)
                r["region_home"] = float(ra == rb) if ra and rb else math.nan
            r["rank"], r["is_champ"] = extras.rank(f, when) if f else (math.nan, math.nan)
            r["fights_2y"] = extras.fights_2y(f, when) if f else 0.0
            r["late_output_ratio"] = extras.late_ratio(f, when) if f else math.nan
            r["h2h_wins"] = extras.h2h_wins(f, (opp_ids or [None] * len(ids))[idx], when)
            pre = extras.pre.get(f) if f else None
            n_ufc = float(s["n_fights"]) if s is not None else 0.0
            # only while the UFC record is short: afterwards the UFC statistics say more (backtest: helps debut
            # fights by +2.6 pts, while using it for veterans added noise)
            if pre and pre["n_fights"] and n_ufc < PRE_UFC_MAX_UFC_FIGHTS:
                n_pre = float(pre["n_fights"])
                decided = n_pre - float(pre["nc"] or 0)
                r["pre_ufc_fights"] = n_pre
                r["pre_ufc_win_rate"] = float(pre["wins"]) / decided if decided else math.nan
                r["pre_ufc_finish_rate"] = (float(pre["ko_wins"]) + float(pre["sub_wins"])) / pre["wins"] if pre["wins"] else math.nan
                r["pre_ufc_ko_rate"] = float(pre["ko_wins"]) / n_pre
                r["pre_ufc_sub_rate"] = float(pre["sub_wins"]) / n_pre
                r["pre_ufc_streak"] = float(pre["streak"])
                r["pro_fights"] = n_pre + n_ufc
        if s is not None:
            n = float(s["n_fights"])
            r["avg_fight_min"] = float(s["time_sec"]) / 60 / n if n and s["time_sec"] else math.nan
            dec_losses = float(s["losses"]) - float(s["finished_losses"])
            r["distance_rate"] = (float(s["dec_wins"]) + dec_losses + float(s["draws"])) / n if n else math.nan
            r["slpm_last3"] = float(s["slpm_last3"]) if not pd.isna(s["slpm_last3"]) else math.nan
            r["sapm_last3"] = float(s["sapm_last3"]) if not pd.isna(s["sapm_last3"]) else math.nan
            if weight_classes is not None:
                now_w = DIV_WEIGHT.get((weight_classes[idx] or "").replace("Women's ", ""))
                last_w = DIV_WEIGHT.get((s["weight_class"] or "").replace("Women's ", "")) if isinstance(s["weight_class"], str) else None
                r["weight_move"] = float(now_w - last_w) if now_w and last_w else math.nan
        rows.append(r)
    return pd.DataFrame(rows, columns=SIDE_COLS)


DIV_WEIGHT = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
              "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205, "Heavyweight": 265}


# empty arenas: from the first event behind closed doors (Brasilia, 14 March 2020) to the last before full crowds
# returned (UFC 261, 24 April 2021)
NO_CROWD = ("2020-03-14", "2021-04-23")


def is_apex(city: str | None, event_type: str | None, when: str | None, country: str | None = None,
            venue: str | None = None) -> bool:
    """UFC Apex (25 ft cage, studio audience): a named venue when the source gives one, else the same proxy as the
    insights (insights_deep._apex_mask) - Las Vegas Fight Nights / TUF finales since the first Apex card on 30 May
    2020, plus the numbered Las Vegas events of the no-crowd period."""
    from .insights_deep import APEX_NUMBERED_END, APEX_START

    v = (venue or "").strip().lower()
    if v:
        return "apex" in v
    when = when or ""
    if (city or "").strip().lower() != "las vegas" or country not in (None, "United States") or when < APEX_START:
        return False
    return event_type in ("fight_night", "tuf_finale") or (event_type == "numbered" and when <= APEX_NUMBERED_END)


def has_crowd(apex: bool, when: str | None) -> bool:
    """A live crowd: not at the Apex and not in the empty-arena period (NO_CROWD)."""
    return not apex and not (NO_CROWD[0] <= (when or "") <= NO_CROWD[1])


def _context(weight_class: str | None, rounds: float, title: float, womens: float, city: str | None = None,
             event_type: str | None = None, when: str | None = None, country: str | None = None,
             venue: str | None = None) -> dict[str, float]:
    from .insights_deep import CITY_ELEVATION_M

    wc = (weight_class or "").replace("Women's ", "")
    apex = is_apex(city, event_type, when, country, venue)
    return {"weight_lbs": float(DIV_WEIGHT.get(wc, math.nan)), "five_rounds": float(rounds == 5),
            "title": float(title), "womens": float(womens), "apex": float(apex),
            "crowd": float(has_crowd(apex, when)),
            "altitude_m": float(CITY_ELEVATION_M.get((city, country), 0.0)) if city else math.nan}


MARKET_P_CLIP = (0.02, 0.98)


def market_columns(p_a) -> dict[str, np.ndarray]:
    """The market feature columns from P(corner A wins) per bout (NaN = no line)."""
    p = np.asarray(p_a, dtype=float)
    has = ~np.isnan(p)
    q = np.clip(np.where(has, p, 0.5), *MARKET_P_CLIP)
    return {"market_p_a": p, "market_logit_a": np.where(has, np.log(q / (1 - q)), 0.0), "has_market": has.astype(float)}


def market_p_a(line: tuple[str | None, float] | None, f1: str | None, f2: str | None) -> float:
    """P(fighter 1 wins) from a line ``(favourite_id or None for a pick'em, p_favourite)``; NaN when there is no line
    or its favourite is neither fighter."""
    if line is None:
        return math.nan
    fav, p = line
    if fav is None:
        return 0.5
    if fav == f1:
        return float(p)
    if fav == f2:
        return 1.0 - float(p)
    return math.nan


def prop_columns(props: list[dict | None] | None, ids_a, ids_b, rounds) -> dict[str, np.ndarray]:
    """The PROP_COLS columns from ``espn_odds._props_row`` values per bout (None = no props), oriented to corner A.

    P(the bout goes the distance) from the total: with a constant finishing hazard per round, P(over L rounds) =
    exp(-h L), so h = -ln P(over) / L and P(distance) = exp(-h R) for R scheduled rounds."""
    n = len(ids_a)
    out = {c: np.full(n, np.nan) for c in PROP_COLS}
    for c in ("has_total", "has_method", "has_open"):
        out[c] = np.zeros(n)
    out["mkt_move_a"] = np.zeros(n)
    for i, pr in enumerate(props or [None] * n):
        if not pr:
            continue
        a, b = ids_a[i], ids_b[i]
        if pr.get("p_over") is not None and (pr.get("total_rounds") or 0) >= TOTAL_MIN_LINE:
            po = min(max(float(pr["p_over"]), 0.01), 0.99)
            h = -math.log(po) / float(pr["total_rounds"])
            r = float(rounds[i]) if rounds is not None and not math.isnan(float(rounds[i])) else 3.0
            out["mkt_total"][i], out["mkt_p_over"][i] = float(pr["total_rounds"]), po
            out["mkt_p_distance"][i] = min(max(math.exp(-h * r), 0.01), 0.99)
            out["mkt_log_hazard"][i] = math.log(max(h, 1e-3))
            out["has_total"][i] = 1.0
        m = pr.get("method")
        if m and a in m and b in m:
            for k, v in enumerate(tuple(m[a]) + tuple(m[b])):
                out[f"mkt_m{k}"][i] = float(v)
            out["has_method"][i] = 1.0
        o, c = pr.get("open"), pr.get("close")
        if o and c and a in o and a in c:
            out["mkt_move_a"][i] = float(_logit(c[a]) - _logit(o[a]))
            out["has_open"][i] = 1.0
    return out


def pair_matrix(A: pd.DataFrame, B: pd.DataFrame, ctx_rows: list[dict], market=None,
                props: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Orientation A-vs-B design matrix: A's and B's features, their differences, and the bout context.

    ``market``: the betting market's P(A wins) per bout (NaN = no line); None = no lines at all. ``props``: the
    PROP_COLS columns (``prop_columns``); None = no props."""
    if any(c not in A.columns for c in SIDE_COLS) or any(c not in B.columns for c in SIDE_COLS):
        A, B = A.reindex(columns=SIDE_COLS), B.reindex(columns=SIDE_COLS)     # e.g. simulator snapshots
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
    ga, gb = A["glicko"].to_numpy(dtype=float), B["glicko"].to_numpy(dtype=float)
    rda, rdb = A["glicko_rd"].to_numpy(dtype=float), B["glicko_rd"].to_numpy(dtype=float)
    gq = 1 / np.sqrt(1 + 3 * Ratings.Q ** 2 * (rda ** 2 + rdb ** 2) / math.pi ** 2)
    out["glicko_win_prob"] = 1 / (1 + 10 ** (-gq * (ga - gb) / 400))
    out.update(_styles.matchup_columns(A, B))
    ctx = pd.DataFrame(ctx_rows)
    for c in ctx.columns:
        out[c] = ctx[c].to_numpy(dtype=float)
    out.update(market_columns(np.full(len(A), np.nan) if market is None else market))
    out.update(props if props is not None else prop_columns(None, [None] * len(A), [None] * len(A), None))
    return pd.DataFrame(out)


def _phys() -> tuple[dict, dict]:
    rows = db.query("SELECT fighter_id, height_in, reach_in, stance, dob FROM fighters")
    return {r["fighter_id"]: r for r in rows}, {r["fighter_id"]: r["dob"] for r in rows if r["dob"]}


def _market_lines() -> dict[str, tuple[str | None, float]]:
    """Pre-fight lines of completed bouts: the closing lines since 2013, ESPN's where that history has none
    (``odds_history.all_lines``); empty when there are none."""
    try:
        from .sources import odds_history

        return odds_history.all_lines()
    except Exception as exc:
        log.info("betting lines unavailable: %s", exc)
        return {}


def _market_props() -> dict[str, dict]:
    """Total-rounds / method / opening lines of completed bouts (``espn_odds.props_by_bout``); empty without."""
    try:
        from .sources import espn_odds

        return espn_odds.props_by_bout()
    except Exception as exc:
        log.info("total-rounds / method lines unavailable: %s", exc)
        return {}


def _fm_ranks() -> dict:
    """FightMatrix pre-fight rows of completed bouts (``fightmatrix.ranks_by_bout``); empty when not collected."""
    try:
        from .sources import fightmatrix

        return fightmatrix.ranks_by_bout()
    except Exception as exc:
        log.info("FightMatrix ranks unavailable: %s", exc)
        return {}


def home_crowd(home, crowd) -> np.ndarray:
    """home x crowd: 1 for a fighter at home in front of a live crowd, 0 otherwise (NaN home = unknown = 0)."""
    return np.nan_to_num(np.asarray(home, dtype=float)) * np.asarray(crowd, dtype=float)


def age_columns(age, weight_lbs, layoff, ufc_min, ko_loss_rate) -> dict[str, np.ndarray]:
    """The AGE2_SIDE columns (v8 test): age against the division (age - 30) x (weight - 160) / 100, the hinges
    max(0, age - 30) and max(0, age - 34), UFC fight minutes so far (wear), and the over-30 hinge times wear (hours
    fought), times the layoff (years) and times the KO-loss rate. NaN where an input is unknown."""
    age = np.asarray(age, dtype=float)
    o30 = np.maximum(age - 30.0, 0.0)
    o30 = np.where(np.isnan(age), np.nan, o30)
    um = np.asarray(ufc_min, dtype=float)
    return {"age_x_wt": (age - 30.0) * (np.asarray(weight_lbs, dtype=float) - 160.0) / 100.0,
            "age_over30": o30, "age_over34": np.where(np.isnan(age), np.nan, np.maximum(age - 34.0, 0.0)),
            "ufc_min": um, "age_wear": o30 * um / 60.0, "age_layoff": o30 * np.asarray(layoff, dtype=float) / 365.0,
            "age_chin": o30 * np.asarray(ko_loss_rate, dtype=float)}


def _ufc_minutes(frame: pd.DataFrame) -> np.ndarray:
    n = frame["n_fights"].to_numpy(dtype=float)
    return np.where(n > 0, frame["avg_fight_min"].to_numpy(dtype=float) * n, 0.0)


def fm_values(rows: list[dict | None], n_ufc) -> dict[str, list[float]]:
    """The FM_SIDE / FM_ALL_SIDE columns from FightMatrix rows (``fightmatrix.ranks_by_bout`` values; None = no
    row). FM_SIDE only for fighters with fewer than FM_MAX_UFC_FIGHTS UFC fights before the bout."""
    from .sources.fightmatrix import log_rank

    out: dict[str, list[float]] = {c: [] for c in FM_SIDE + FM_ALL_SIDE}
    for r, n in zip(rows, n_ufc):
        r = r or {}
        elo = float(r["elo_pre"]) if r.get("elo_pre") is not None else math.nan
        lr = log_rank(r.get("rank"))
        nr = float(bool(r.get("unranked"))) if r else math.nan
        early = not (n is not None and not math.isnan(float(n)) and float(n) >= FM_MAX_UFC_FIGHTS)
        out["fm_elo_all"].append(elo)
        out["fm_lrank_all"].append(lr)
        out["fm_elo"].append(elo if early else math.nan)
        out["fm_glicko"].append((float(r["glicko_pre"]) if r.get("glicko_pre") is not None else math.nan) if early else math.nan)
        out["fm_lrank"].append(lr if early else math.nan)
        out["fm_nr"].append(nr if early else math.nan)
    return out


def _attach_v8(frame: pd.DataFrame, ids, when: str, style: "_styles.StyleStats | None",
               cards: "_scorecards.CardStats | None", fm_rows: list[dict | None] | None,
               weight_lbs) -> None:
    """Add the v8 test columns (style, judges' cards, FightMatrix, age curve) to a side frame, in place; every
    value from information dated before ``when`` (FightMatrix: the row of this very bout, a pre-fight value)."""
    if style is not None:
        v = np.array([style.at(f, when) for f in ids], dtype=float).reshape(len(ids), len(STYLE_SIDE))
        for j, c in enumerate(STYLE_SIDE):
            frame[c] = v[:, j]
    if cards is not None:
        v = np.array([cards.at(f, when) for f in ids], dtype=float).reshape(len(ids), len(CARD_SIDE))
        for j, c in enumerate(CARD_SIDE):
            frame[c] = v[:, j]
    if fm_rows is not None:
        for c, v in fm_values(fm_rows, frame["n_fights"].to_numpy(dtype=float)).items():
            frame[c] = v
    frame["ufc_min"] = _ufc_minutes(frame)
    for c, v in age_columns(frame["age"], weight_lbs, frame["layoff"], frame["ufc_min"], frame["ko_loss_rate"]).items():
        frame[c] = v


def _wiki_bases() -> dict:
    """{(bout_id, fighter_id): "fighting out of" text before the bout} (``wiki_base.bases_by_bout``)."""
    try:
        from .sources import wiki_base

        return wiki_base.bases_by_bout()
    except Exception as exc:
        log.info("training bases unavailable: %s", exc)
        return {}


def _wiki_teams() -> dict:
    """{(bout_id, fighter_id): Wikipedia infobox camp before the bout} (``wiki_base.teams_by_bout``)."""
    try:
        from .sources import wiki_base

        return wiki_base.teams_by_bout()
    except Exception as exc:
        log.info("camps unavailable: %s", exc)
        return {}


def _nac_weighins() -> dict:
    """{(bout_id, fighter_id): Nevada commission row} (``nac.weighins_by_bout``)."""
    try:
        from .sources import nac

        return nac.weighins_by_bout()
    except Exception as exc:
        log.info("Nevada weigh-ins unavailable: %s", exc)
        return {}


def weighin_margin(weight, limit) -> np.ndarray:
    """Official weigh-in weight minus the division limit (lbs; NaN for catchweights / unknown)."""
    return np.asarray(weight, dtype=float) - np.asarray(limit, dtype=float)


def _attach_batch3(frame: pd.DataFrame, bases: list[str | None], venues: list[dict | None], when: str,
                   weights: list[float | None], weight_lbs) -> None:
    """Add the KnockoutCast 5.0 test side columns (travel, weigh-in margin) to a side frame, in place."""
    tv = np.array([_travel.travel_values(b, v, when) for b, v in zip(bases, venues)], dtype=float).reshape(len(bases), 3)
    for j, c in enumerate(TRAVEL_SIDE):
        frame[c] = tv[:, j]
    frame["wi_margin"] = weighin_margin([math.nan if w is None else w for w in weights], weight_lbs)


def _attach_rating(frame: pd.DataFrame, ids, when: str, om: "_odds_memory.OddsMemory | None", bout_ids=None) -> None:
    """Add the odds-memory rating (v9) to a side frame, in place: the state before each completed bout, else the one
    on the day ``when``."""
    if om is None:
        return
    v = [om.before(f, b) for f, b in zip(ids, bout_ids)] if bout_ids is not None else [om.at(f, when) for f in ids]
    for j, c in enumerate(OM_SIDE):
        frame[c] = [float(x[j]) for x in v]


def training_data(ctx, start: str = TRAIN_START) -> pd.DataFrame:
    """One row per completed decisive bout (orientation as listed) with features, outcome class, round, date."""
    b = ctx.history.bouts
    b = b[(b["date"] >= start) & b["fighter1_id"].notna() & b["fighter2_id"].notna()].copy()
    b["mclass"] = b["method"].map(_method_class)
    b = b[(b["result"] == "win") & b["mclass"].notna() & b["winner_id"].notna()]
    phys, dob = _phys()
    extras = Extras(ctx)
    ratings = Ratings(ctx)
    career = CareerStats(ctx)
    repl = Replacements(ctx)
    pace = PaceStats(ctx)
    style = _styles.StyleStats(ctx)
    cards = _scorecards.CardStats(ctx)
    fm = _fm_ranks()
    refs = _officials.RefereeStats()
    referee = {r["bout_id"]: r["referee"] for r in db.query("SELECT bout_id, referee FROM bouts")}
    bases, weighins, teams = _wiki_bases(), _nac_weighins(), _wiki_teams()
    camps = _camps.CampStats(teams)
    evrows = db.query("SELECT event_id, city, venue, region, country FROM events")
    ev = {r["event_id"]: (r["city"], r["venue"]) for r in evrows}
    venue_place = {r["event_id"]: _travel.place(_travel.venue_text(r["city"], r["region"], r["country"])) for r in evrows}
    lines = _market_lines()
    props = _market_props()
    om = _odds_memory.OddsMemory(lines)
    parts = []
    for d, g in b.groupby("date", sort=True):
        ids = list(pd.unique(pd.concat([g["fighter1_id"], g["fighter2_id"]])))
        st = ctx.history.state_at(d, ids)
        f1, f2, wcs = list(g["fighter1_id"]), list(g["fighter2_id"]), list(g["weight_class"])
        country = g["event_country"].iloc[0] if "event_country" in g and isinstance(g["event_country"].iloc[0], str) else None
        A = _side(st, f1, d, phys, dob, extras, f2, country, wcs)
        B = _side(st, f2, d, phys, dob, extras, f1, country, wcs)
        bids = list(g["bout_id"])
        for frame, ids_ in ((A, f1), (B, f2)):
            _attach_sequential(frame, ids_, d, ratings, career, bids, pace)
            _attach_rating(frame, ids_, d, om, bids)
            rp = [repl.before(bid, f, d) for bid, f in zip(bids, ids_)]
            frame["repl"] = [x[0] for x in rp]
            frame["repl_days"] = [x[1] for x in rp]
            frame["short_notice"] = short_notice(frame["repl"], frame["repl_days"])
        wl = [DIV_WEIGHT.get((w or "").replace("Women's ", ""), math.nan) for w in wcs]
        for frame, ids_ in ((A, f1), (B, f2)):
            _attach_v8(frame, ids_, d, style, cards, [fm.get((bid, f)) for bid, f in zip(bids, ids_)], wl)
            _attach_batch3(frame, [bases.get((bid, f)) for bid, f in zip(bids, ids_)],
                           [venue_place.get(e) for e in g["event_id"]], d,
                           [(weighins.get((bid, f)) or {}).get("weight_lbs") for bid, f in zip(bids, ids_)], wl)
            cv = np.array([camps.at(teams.get((bid, f)), d, f) for bid, f in zip(bids, ids_)],
                          dtype=float).reshape(len(bids), 2)
            for j, c in enumerate(CAMP_SIDE):
                frame[c] = cv[:, j]
        rounds = g["scheduled_rounds"].fillna(3).to_numpy()
        ctxr = [_context(w, r, t, wm, ev.get(e, (None, None))[0], et, d, country, ev.get(e, (None, None))[1])
                for w, r, t, wm, e, et in zip(g["weight_class"], rounds, g["is_title_bout"].fillna(0),
                                              g["is_womens"].fillna(0), g["event_id"], g["event_type"])]
        crowd = [c["crowd"] for c in ctxr]
        A["home_crowd"], B["home_crowd"] = home_crowd(A["home"], crowd), home_crowd(B["home"], crowd)
        mk = [market_p_a(lines.get(bid), a, b_) for bid, a, b_ in zip(bids, f1, f2)]
        pc = prop_columns([props.get(bid) for bid in bids], f1, f2, rounds)
        X = pair_matrix(A, B, ctxr, mk, pc)
        rv = np.array([refs.at(referee.get(bid), d) for bid in bids], dtype=float).reshape(len(bids), len(REF_COLS))
        for j, c in enumerate(REF_COLS):
            X[c] = rv[:, j]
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
    cols = set(X.columns)
    for c in SIDE_COLS:
        if f"a_{c}" in cols and f"b_{c}" in cols:
            S[f"a_{c}"], S[f"b_{c}"] = X[f"b_{c}"].to_numpy(), X[f"a_{c}"].to_numpy()
        if f"d_{c}" in cols:
            S[f"d_{c}"] = -X[f"d_{c}"].to_numpy()
    if "a_ko_vs_b_chin" in cols:
        S["a_ko_vs_b_chin"], S["b_ko_vs_a_chin"] = X["b_ko_vs_a_chin"].to_numpy(), X["a_ko_vs_b_chin"].to_numpy()
    for ca, cb in _styles.STYLE_SWAP:
        if ca in cols and cb in cols:
            S[ca], S[cb] = X[cb].to_numpy(), X[ca].to_numpy()
    if "elo_win_prob" in cols:
        S["elo_win_prob"] = 1 - X["elo_win_prob"].to_numpy()
    if "glicko_win_prob" in cols:
        S["glicko_win_prob"] = 1 - X["glicko_win_prob"].to_numpy()
    if "market_p_a" in cols:
        S["market_p_a"] = 1 - X["market_p_a"].to_numpy()
    if "market_logit_a" in cols:
        S["market_logit_a"] = -X["market_logit_a"].to_numpy()
    if "mkt_m0" in cols:
        for k in range(6):
            S[f"mkt_m{k}"] = X[f"mkt_m{SWAP[k]}"].to_numpy()
    if "mkt_move_a" in cols:
        S["mkt_move_a"] = -X["mkt_move_a"].to_numpy()
    return S.copy()     # de-fragment after the column swaps


FEATURES: list[str] | None = None


def _feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in ("y", "round", "date", "bout_id")]


# --------------------------------------------------------------------------- models
# Regularised trees: fewer, shallower trees, more data per leaf and stronger L2 than the v2 model (350 trees, 15
# leaves, 60 per leaf, lambda 5), which over-fitted: backtest outcome log loss -0.0111 (95% interval -0.0163 to
# -0.0060). The logistic blend added -0.0033 (-0.0058 to -0.0007) on top of the stats2 features.
LGBM_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=120, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.7, reg_lambda=20.0)
LR_WEIGHT = 0.3          # outcome probabilities = 0.7 * trees + 0.3 * multinomial logistic regression
LR_C = 0.01              # inverse L2 strength of the logistic regression (standardised features)
LR_MIN_COVERAGE = 0.3    # the regression only uses columns known for at least 30% of the training rows
# with-market model (v5): the stats-only trees + regression, and on bouts with a line their P(A wins) blended with
# the market's log-odds (FightPickModel._fit_blend; weights chosen on the last 3 years of the training data). The
# market as an input of the trees / regression (MARKET_FEATURES = True) was worse on the backtest bouts with a line
# (winner log loss 0.6202, or 0.6096 with the blend on top, against 0.6092 for the adopted stats model + blend) and
# worse on bouts without a line (+0.0021); docs/METHODOLOGY.md section 11.
MARKET_BLEND = True
MARKET_FEATURES = False
MARKET_BLEND_INNER_YEARS = 3
MARKET_BLEND_MIN_BOUTS = 200
MARKET_BLEND_C = 1.0
# fight-week shift (v6): logit P(A wins) + beta * (short_notice_A - short_notice_B), beta fitted inside the training
# data (the outcome model refitted on all but the last FIGHT_WEEK_INNER_YEARS years predicts those years; L2
# FIGHT_WEEK_L2 on beta). The trees left the replacement's lower win rate unused (short-notice replacements won 34%
# of their backtest bouts, the stats model gave them 46%); the shift: winner log loss -0.0022 (docs/METHODOLOGY.md
# section 11, "Fight week"). Fewer than FIGHT_WEEK_MIN_FLAGGED short-notice bouts to fit on: no shift.
FIGHT_WEEK = True
# v9: the winner probability comes from a second set of trees + regression that also reads the odds-memory rating; the
# method shares stay those of the model without it (with the rating the method picks were 0.4 points worse).
RATING = True
FIGHT_WEEK_INNER_YEARS = 3
FIGHT_WEEK_MIN_FLAGGED = 30
FIGHT_WEEK_L2 = 1.0
# v7 (KnockoutCast 4.0; docs/METHODOLOGY.md section 11, "Method and round inputs"). Adopted: the with-market
# variant's method pool with the total-rounds and method-of-victory odds (PROPS_METHOD; rolling origin 2015-2026,
# with-market outcome log loss -0.0059, 95% interval -0.0088 to -0.0027, method given the winner 54.1% -> 54.7%).
# Tested and left off (intervals include zero or the change is worse): the home fighter in front of a live crowd
# shifting P(A wins | decision) (HOME_DEC: outcome log loss +0.0008, +0.0002 to +0.0013) or P(A wins)
# (home_dec_mode "win": +0.0004, -0.0006 to +0.0015); the total's finishing hazard in the round model (PROPS_ROUND:
# round log loss -0.0015, -0.0041 to +0.0011, 2020-2026 finishes); the opening-to-closing move in the winner blend
# (MARKET_MOVE: winner log loss -0.0000, -0.0003 to +0.0002 on the 1,183 bouts with an opening line). Each is fitted
# inside the training data like the fight-week shift / market blend.
HOME_DEC = False
HOME_DEC_MIN_FLAGGED = 50
HOME_DEC_L2 = 1.0
PROPS_METHOD = True
PROPS_ROUND = False
PROPS_ROUND_COLS = ("mkt_log_hazard",)
PROPS_ODDS = True        # the method blend also reads the method-of-victory odds (late 2023 on), not only the total
PROPS_MIN_BOUTS = 200
PROPS_GRID = tuple(round(float(w), 2) for w in np.linspace(0, 1, 11))   # pool weights tried
MARKET_MOVE = False
MARKET_MOVE_MIN_BOUTS = 150
# v8 test: the judges' cards shift P(A wins | decision) by gamma * (jr_share_A - jr_share_B), fitted inside the
# training data like the home-crowd decision shift (CARDS_DEC); MOVE_FEATURES (with-market variant only): the
# opening-to-closing line move as an input of the trees + regression
CARDS_DEC = False
CARDS_DEC_MIN = 200
MOVE_FEATURES = False
MOVE_COLS = ("mkt_move_a", "has_open")
# KnockoutCast 5.0 test (#18): the fight-night layer - the referee's finish and KO-vs-submission tendencies
# (officials.py) shift P(decision) and each side's KO / submission split, fitted inside the training data like the
# decision shifts above; applied only to bouts whose referee is known (fight night), never to the pre-fight picks
REF_NIGHT = False
REF_NIGHT_MIN = 200
REF_NIGHT_L2 = 1.0
# KnockoutCast 5.0 test (#19): the official weigh-in margin (A minus B, lbs over the division limit) shifts P(A wins),
# fitted inside the training data like the fight-week shift; Nevada cards from 2024 only
WI_NIGHT = False
WI_NIGHT_MIN = 100
WI_NIGHT_L2 = 1.0
SEEDS = (7,)             # tree seeds averaged (backtest(..., seeds=(7, 11, 13)) for experiments)
ROUND_PRIOR_YEARS = 10   # round prior: finishes of the last 10 years before the training cutoff
ROUND_PRIOR_ALPHA = 1.0  # Laplace smoothing per scheduled round
# round model (RoundModel): fight-specific hazard on top of the prior; inputs are the mean of both fighters' values
ROUND_SIDE = ["r1_fin_win_rate", "r1_fin_loss_rate", "avg_fin_round", "ko_rate", "sub_rate", "finished_rate",
              "ko_loss_rate", "sub_loss_rate", "kd_rate", "kd_abs_rate", "slpm", "sapm", "avg_fight_min",
              "distance_rate", "dec_rate", "age", "n_fights", "r1_share", "head_abs_pm", "sub15", "sub_abs15", "td15",
              "ctrl15", "late_output_ratio", "sig_acc", "sig_def"]
ROUND_CONTEXT = ["weight_lbs", "womens", "title"]
ROUND_COLS = [f"mean_{c}" for c in ROUND_SIDE] + ["elo_gap"] + ROUND_CONTEXT
ROUND_LAMBDAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)      # L2 penalties tried (standardised inputs)
ROUND_BLEND = tuple(float(w) for w in np.linspace(0, 1, 11))  # blend weights toward the prior tried
ROUND_INNER_YEARS = 3    # the penalty and blend weight are chosen on the last 3 years of the training data
ROUND_MIN_FINISHES = 100  # fewer finishes per method (or to validate on): the prior alone
# missing physical data and home: imputed so that "not on record" carries no signal
IMPUTE_MEDIAN_BY_DIVISION = ("reach", "height")
IMPUTE_MEDIAN = ("age",)
IMPUTE_ZERO = ("southpaw", "home", "region_home")
# KnockoutCast 5.0 tests: a training base / camp exists only when the fighter's Wikipedia article (still online today)
# already had the field before the bout - articles of fighters who later flopped get deleted, so "known" would carry
# the future (survivorship). Missing values are filled neutrally: the training median for travel, a camp without a
# record (50%, no bouts) for camp, so only the values themselves can carry signal.
IMPUTE_NEUTRAL_MEDIAN = tuple(TRAVEL_SIDE)
IMPUTE_CONST = {"camp_wr": 0.5, "camp_n": 0.0}


def _lgbm(num_class: int, seed: int = 7, params: dict | None = None):
    import lightgbm as lgb

    p = {**LGBM_PARAMS, **(params or {})}
    return lgb.LGBMClassifier(objective="multiclass", num_class=num_class, random_state=seed, verbose=-1, n_jobs=2, **p)


def _full_proba(model, X: pd.DataFrame, k: int) -> np.ndarray:
    """predict_proba spread over all ``k`` classes (classes absent from the training data get probability 0)."""
    p = model.predict_proba(X)
    if p.shape[1] == k:
        return p
    out = np.zeros((len(X), k))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


class Imputer:
    """Neutral values for missing physical data, fitted on the training rows only: reach and height by the median of
    the division (weight and men's / women's), age by the median, stance orthodox, home / region not at home. The
    a_ - b_ differences are recomputed afterwards. Applied the same way when fitting and when predicting, so a fighter
    without a reach on record is treated as a typical fighter of the division, not as a likely loser."""

    MIN_DIVISION_ROWS = 20

    def fit(self, D: pd.DataFrame) -> "Imputer":
        self.by_div: dict[str, dict[str, float]] = {}
        self.median: dict[str, float] = {}
        key = self._keys(D)
        for c in IMPUTE_MEDIAN_BY_DIVISION + IMPUTE_MEDIAN + IMPUTE_NEUTRAL_MEDIAN:
            if f"a_{c}" not in D:
                continue
            vals = pd.concat([pd.Series(D[f"a_{c}"].to_numpy(dtype=float), index=key),
                              pd.Series(D[f"b_{c}"].to_numpy(dtype=float), index=key)])
            g = vals.median()
            self.median[c] = float(g) if not pd.isna(g) else math.nan
            if c in IMPUTE_MEDIAN_BY_DIVISION:
                med = vals.groupby(level=0).agg(["median", "count"])
                self.by_div[c] = {str(k): float(r["median"]) for k, r in med.iterrows() if r["count"] >= self.MIN_DIVISION_ROWS}
        return self

    @staticmethod
    def _keys(X: pd.DataFrame) -> list[str]:
        w = X["weight_lbs"].to_numpy(dtype=float) if "weight_lbs" in X else np.full(len(X), np.nan)
        wm = X["womens"].to_numpy(dtype=float) if "womens" in X else np.zeros(len(X))
        return [f"{'?' if math.isnan(a) else int(a)}|{0 if math.isnan(b) else int(b)}" for a, b in zip(w, wm)]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        key = None
        for c in IMPUTE_MEDIAN_BY_DIVISION + IMPUTE_MEDIAN + IMPUTE_ZERO + IMPUTE_NEUTRAL_MEDIAN + tuple(IMPUTE_CONST):
            if f"a_{c}" not in X or f"b_{c}" not in X:
                continue
            if c in IMPUTE_ZERO:
                fill = np.zeros(len(X))
            elif c in IMPUTE_CONST:
                fill = np.full(len(X), IMPUTE_CONST[c])
            elif c in IMPUTE_MEDIAN_BY_DIVISION:
                key = self._keys(X) if key is None else key
                g = self.median.get(c, math.nan)
                fill = np.array([self.by_div.get(c, {}).get(k, g) for k in key], dtype=float)
            else:
                fill = np.full(len(X), self.median.get(c, math.nan))
            for s in "ab":
                v = X[f"{s}_{c}"].to_numpy(dtype=float)
                X[f"{s}_{c}"] = np.where(np.isnan(v), fill, v)
            if f"d_{c}" in X:
                X[f"d_{c}"] = X[f"a_{c}"].to_numpy(dtype=float) - X[f"b_{c}"].to_numpy(dtype=float)
        # the age-curve columns follow the imputed age (a missing date of birth must not show through them)
        if "a_age_over30" in X and "a_age" in X:
            for sd in "ab":
                ac = age_columns(X[f"{sd}_age"], X["weight_lbs"] if "weight_lbs" in X else np.nan, X[f"{sd}_layoff"],
                                 X[f"{sd}_ufc_min"], X[f"{sd}_ko_loss_rate"])
                for c, v in ac.items():
                    X[f"{sd}_{c}"] = v
            for c in AGE2_SIDE:
                if f"d_{c}" in X:
                    X[f"d_{c}"] = X[f"a_{c}"].to_numpy(dtype=float) - X[f"b_{c}"].to_numpy(dtype=float)
        return X


class RoundPrior:
    """P(round | finish method, scheduled rounds): the share of KO/TKO (or submission) finishes in each round over
    the last ROUND_PRIOR_YEARS of training data, Laplace-smoothed. An earlier learned round model (a classifier over
    all features) scored worse than this prior; RoundModel builds on it instead (and falls back to it)."""

    def fit(self, D: pd.DataFrame) -> "RoundPrior":
        last = str(D["date"].max())
        lo = (pd.Timestamp(last) - pd.DateOffset(years=ROUND_PRIOR_YEARS)).strftime("%Y-%m-%d")
        W = D[(D["date"] > lo) & (D["y"] % 3 != 2) & D["round"].between(1, 5)]
        self.counts: dict[tuple[int, int], np.ndarray] = {}
        for sub in (0, 1):
            for five in (0, 1):
                g = W[((W["y"] % 3 == 1) == bool(sub)) & ((W["five_rounds"] > 0) == bool(five))]
                self.counts[(sub, five)] = np.bincount(g["round"].astype(int).to_numpy() - 1, minlength=5)[:5].astype(float)
        self.window = (lo, last)
        return self

    def proba(self, method_sub: float, rounds) -> np.ndarray:
        rounds = np.asarray(rounds, dtype=float)
        out = np.zeros((len(rounds), 5))
        for i, r in enumerate(rounds):
            n = 5 if r >= 5 else int(min(max(r, 1), 5)) if not math.isnan(r) else 3
            c = self.counts[(int(method_sub >= 0.5), int(n == 5))][:n] + ROUND_PRIOR_ALPHA
            out[i, :n] = c / c.sum()
        return out


def _rounds_n(rounds) -> np.ndarray:
    """Scheduled rounds as RoundPrior.proba reads them: 5 for 5+, NaN -> 3, else 1-5."""
    r = np.asarray(rounds, dtype=float)
    return np.where(np.isnan(r), 3, np.where(r >= 5, 5, np.clip(np.nan_to_num(r, nan=3.0), 1, 5))).astype(int)


def _hazards(p: np.ndarray) -> np.ndarray:
    """Discrete hazards h_r = P(round r) / P(round >= r), clipped away from 0 and 1."""
    surv = np.cumsum(p[:, ::-1], axis=1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(surv > 0, p / np.where(surv > 0, surv, 1.0), 1.0)
    return np.clip(h, 1e-6, 1 - 1e-6)


def _from_hazards(h: np.ndarray, n: np.ndarray) -> np.ndarray:
    """P(round r) from hazards; the last scheduled round takes whatever is left (the fight was a finish)."""
    out = np.zeros_like(h)
    surv = np.ones(len(h))
    for r in range(5):
        hr = np.where(r + 1 == n, 1.0, np.where(r + 1 > n, 0.0, h[:, r]))
        out[:, r] = surv * hr
        surv = surv * (1 - hr)
    return out


def round_features(X: pd.DataFrame, side=None, context=None, extra=()) -> np.ndarray:
    """(n, k) round-model inputs from a raw design matrix (pair_matrix): the mean of both fighters' values of
    ``side`` (default ROUND_SIDE; the winner is unknown when the round is predicted), the Elo gap, the bout
    ``context`` (default ROUND_CONTEXT) and ``extra`` bout-level columns (the with-market variant's total-rounds
    hazard)."""
    side = ROUND_SIDE if side is None else side
    context = ROUND_CONTEXT if context is None else context

    def col(c):
        return X[c].to_numpy(dtype=float) if c in X else np.full(len(X), np.nan)

    cols = [(col(f"a_{c}") + col(f"b_{c}")) / 2 for c in side]
    cols.append(np.abs(col("a_elo") - col("b_elo")))
    cols += [col(c) for c in context] + [col(c) for c in extra]
    return np.column_stack(cols) if len(X) else np.zeros((0, len(side) + 1 + len(context) + len(extra)))


class RoundModel:
    """P(round | finish method, scheduled rounds, the two fighters): a discrete-time hazard model built on RoundPrior.

    For each method (KO/TKO, submission) a logistic regression of "finished in round r, given the fight reached round
    r" with the prior's hazard as offset: logit h_r = logit h_r(prior) + z . beta, z = ROUND_COLS standardised
    (training medians for missing values, clipped at +-5 SD). beta = 0 is exactly the prior. The L2 penalty and a
    blend weight toward the prior (P = w * model + (1 - w) * prior) are chosen inside the training data: fitted on all
    but its last ROUND_INNER_YEARS years, scored (round log loss) on those. With too little data the prior is used
    as is (w = 0). ``lam`` / ``weight`` fix the two for tests."""

    def __init__(self, lam: float | None = None, weight: float | None = None, side=None, context=None, extra=()):
        self.lam_fixed, self.weight_fixed = lam, weight
        self.side = list(ROUND_SIDE if side is None else side)
        self.context = list(ROUND_CONTEXT if context is None else context)
        self.extra = list(extra or ())

    def _feats(self, X: pd.DataFrame) -> np.ndarray:
        return round_features(X, getattr(self, "side", None), getattr(self, "context", None), getattr(self, "extra", ()))

    # ---- one fit at a given penalty
    @staticmethod
    def _finishes(D: pd.DataFrame) -> pd.DataFrame:
        n = np.where(D["five_rounds"].to_numpy(dtype=float) > 0, 5, 3)
        r = D["round"].to_numpy(dtype=float)
        keep = (D["y"].to_numpy() % 3 != 2) & (r >= 1) & (r <= n)
        return D[keep]

    @staticmethod
    def _offsets(prior: "RoundPrior", sub: int, n: np.ndarray) -> np.ndarray:
        p0 = prior.proba(float(sub), n)
        h0 = _hazards(p0)
        return np.log(h0) - np.log1p(-h0)

    def _fit_beta(self, fin: pd.DataFrame, prior: "RoundPrior", lam: float) -> dict[str, Any]:
        from scipy.optimize import minimize

        Z = pd.DataFrame(self._feats(fin)).replace([np.inf, -np.inf], np.nan)
        med = Z.median().fillna(0.0)
        Zi = Z.fillna(med)
        mu = Zi.mean().fillna(0.0)
        sd = Zi.std().fillna(1.0).replace(0.0, 1.0)
        std = {"med": med.to_numpy(float), "mean": mu.to_numpy(float), "scale": sd.to_numpy(float)}
        Zs = self._standardise(self._feats(fin), std)
        sub = (fin["y"].to_numpy() % 3 == 1).astype(int)
        n = np.where(fin["five_rounds"].to_numpy(dtype=float) > 0, 5, 3)
        r = fin["round"].to_numpy(dtype=int)
        beta = {}
        for s in (0, 1):
            ix = np.where(sub == s)[0]
            off = self._offsets(prior, s, n[ix])
            # person-period rows: rounds 1 .. min(final round, last scheduled round - 1)
            rows, rr = [], []
            for j, i in enumerate(ix):
                for k in range(1, min(r[i], n[i] - 1) + 1):
                    rows.append(j); rr.append(k)
            rows_a, rr_a = np.array(rows, dtype=int), np.array(rr, dtype=int)
            Zp, o = Zs[ix][rows_a], off[rows_a, rr_a - 1]
            yv = (rr_a == r[ix][rows_a]).astype(float)

            def f(b, Zp=Zp, o=o, yv=yv):
                eta = o + Zp @ b
                return (np.sum(np.logaddexp(0, eta) - yv * eta) + lam * b @ b,
                        Zp.T @ (1 / (1 + np.exp(-eta)) - yv) + 2 * lam * b)

            beta[s] = minimize(f, np.zeros(Zs.shape[1]), jac=True, method="L-BFGS-B").x if len(rows_a) else np.zeros(Zs.shape[1])
        return {**std, "beta": beta, "cols": (list(self.side), list(self.context), list(self.extra))}

    @staticmethod
    def _standardise(Z: np.ndarray, std: dict) -> np.ndarray:
        Z = np.where(np.isfinite(Z), Z, np.nan)
        Z = np.where(np.isnan(Z), std["med"], Z)
        return np.clip((Z - std["mean"]) / std["scale"], -5, 5)

    @staticmethod
    def _proba(fit: dict | None, prior: "RoundPrior", X: pd.DataFrame, method_sub: float, rounds, weight: float) -> np.ndarray:
        n = _rounds_n(rounds)
        p0 = prior.proba(method_sub, n)
        if fit is None or weight <= 0 or not len(X):
            return p0
        z = RoundModel._standardise(round_features(X, *fit["cols"]) if "cols" in fit else round_features(X), fit) \
            @ fit["beta"][int(method_sub >= 0.5)]
        h0 = _hazards(p0)
        h = 1 / (1 + np.exp(-(np.log(h0) - np.log1p(-h0) + z[:, None])))
        return weight * _from_hazards(h, n) + (1 - weight) * p0

    # ---- fit with the penalty and blend weight chosen inside the training data
    def fit(self, D: pd.DataFrame) -> "RoundModel":
        self.prior = RoundPrior().fit(D)
        fin = self._finishes(D)
        self.fit_, self.lam, self.weight = None, None, 0.0
        if self.lam_fixed is not None:
            self.lam, self.weight = float(self.lam_fixed), float(1.0 if self.weight_fixed is None else self.weight_fixed)
        else:
            years = sorted({str(d)[:4] for d in fin["date"]})
            if len(years) <= ROUND_INNER_YEARS:
                return self
            cut = f"{years[-ROUND_INNER_YEARS]}-01-01"
            tr, va = D[D["date"] < cut], fin[fin["date"] >= cut]
            fin_tr = fin[fin["date"] < cut]
            sub_tr = fin_tr["y"].to_numpy() % 3 == 1
            if min(sub_tr.sum(), (~sub_tr).sum()) < ROUND_MIN_FINISHES or len(va) < ROUND_MIN_FINISHES:
                return self
            prior_in = RoundPrior().fit(tr)
            r = va["round"].to_numpy(dtype=int)
            sub = va["y"].to_numpy() % 3 == 1
            sched = np.where(va["five_rounds"].to_numpy(dtype=float) > 0, 5.0, 3.0)
            p0 = np.where(sub[:, None], prior_in.proba(1.0, sched), prior_in.proba(0.0, sched))
            best = (_round_ll(p0, r), None, 0.0)
            for lam in ROUND_LAMBDAS:
                f = self._fit_beta(fin_tr, prior_in, lam)
                pm = np.where(sub[:, None], self._proba(f, prior_in, va, 1.0, sched, 1.0),
                              self._proba(f, prior_in, va, 0.0, sched, 1.0))
                for w in ROUND_BLEND:
                    v = _round_ll(w * pm + (1 - w) * p0, r)
                    if v < best[0] - 1e-12:
                        best = (v, lam, float(w))
            if best[1] is None or best[2] <= 0:
                return self
            self.lam, self.weight = float(best[1]), best[2]
        self.fit_ = self._fit_beta(fin, self.prior, self.lam)
        return self

    def proba(self, X: pd.DataFrame, method_sub: float, rounds) -> np.ndarray:
        """(n, 5) P(round | finish by the method, scheduled rounds), zero beyond the scheduled rounds."""
        return self._proba(self.fit_, self.prior, X, method_sub, rounds, self.weight)

    def columns(self) -> tuple[list[str], list[str], list[str]]:
        """(side, context, extra) column names the fitted hazard coefficients refer to."""
        if self.fit_ is not None and "cols" in self.fit_:
            return self.fit_["cols"]
        return list(ROUND_SIDE), list(ROUND_CONTEXT), []


def _round_ll(p: np.ndarray, r: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(r)), r - 1], 1e-9, 1)).mean())


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _rescale_sides(p: np.ndarray, pa: np.ndarray, pa2: np.ndarray) -> np.ndarray:
    """Outcome probabilities with P(A wins) moved from ``pa`` to ``pa2``, each side keeping its method shares."""
    out = p.copy()
    out[:, :3] *= (pa2 / pa)[:, None]
    out[:, 3:] *= ((1 - pa2) / (1 - pa))[:, None]
    return out


def _shift_decision(p: np.ndarray, target: float) -> np.ndarray:
    """One bout's six probabilities with P(decision) moved to ``target`` by one common logit shift of both sides'
    decision share of their wins (bisection); each side's P(win) and KO / submission ratio are kept."""
    out = p.copy()
    target = min(max(target, 1e-4), 1 - 1e-4)
    w = np.array([p[:3].sum(), p[3:].sum()])
    if w.min() <= 0:
        return out
    q = np.clip(np.array([p[2] / w[0], p[5] / w[1]]), 1e-6, 1 - 1e-6)
    lq = np.log(q / (1 - q))
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(w @ (1 / (1 + np.exp(-(lq + mid))))) < target:
            lo = mid
        else:
            hi = mid
    q2 = 1 / (1 + np.exp(-(lq + (lo + hi) / 2)))
    for k, sd in enumerate((0, 3)):
        fin_old = p[sd] + p[sd + 1]
        fin_new = w[k] * (1 - q2[k])
        r = p[sd + 1] / fin_old if fin_old > 0 else 0.5
        out[sd], out[sd + 1], out[sd + 2] = fin_new * (1 - r), fin_new * r, w[k] * q2[k]
    return out


def _newton_shift(off: np.ndarray, s: np.ndarray, y: np.ndarray, l2: float) -> float:
    """beta of logit P = off + beta * s by L2-penalised maximum likelihood (Newton), both corner orientations."""
    off2, z, yy = np.concatenate([off, -off]), np.concatenate([s, -s]), np.concatenate([y, 1 - y])
    beta = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(off2 + beta * z)))
        step = (float(z @ (yy - p)) - l2 * beta) / (float((z * z) @ (p * (1 - p))) + l2)
        beta += step
        if abs(step) < 1e-8:
            break
    return float(beta)


def _clean_matrix(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace([np.inf, -np.inf], np.nan).clip(-1e4, 1e4)


class FightPickModel:
    """Outcome (6 classes, corner-symmetric: trees blended with a logistic regression) + round model.

    ``params`` (tree settings), ``lr_weight``, ``seeds`` and ``impute`` can be changed for experiments; the defaults
    are the production stats-only model. ``market=True`` is the with-market variant: the
    market blend (``market_blend``, on by default) and, with ``market_features=True`` (an experiment, off by default),
    the market columns as inputs of the trees and the regression. ``fight_week`` (on by default, v6) adds the
    short-notice shift (``_fit_fight_week``) to both variants."""

    def __init__(self, excluded_groups=None, seeds=None, params: dict | None = None, lr_weight: float | None = None,
                 impute: bool = True, market: bool = False, market_lr: bool = True, market_blend: bool | None = None,
                 market_features: bool | None = None, fight_week: bool | None = None, home_dec: bool | None = None,
                 props_method: bool | None = None, props_round: bool | None = None, market_move: bool | None = None,
                 round_side=None, round_context=None, home_dec_mode: str = "dec", cards_dec: bool | None = None,
                 move_features: bool | None = None, round_extra=None, ref_night: bool | None = None,
                 wi_night: bool | None = None, rating: bool | None = None):
        excl = tuple(EXCLUDED_GROUPS if excluded_groups is None else excluded_groups)
        self.fight_week = bool(FIGHT_WEEK if fight_week is None else fight_week)
        self.rating = bool(RATING if rating is None else rating)
        self.home_dec = bool(HOME_DEC if home_dec is None else home_dec)
        self.home_dec_mode = home_dec_mode
        # the betting props (total rounds, method of victory, opening line) only ever feed the with-market variant
        self.props_method = bool(PROPS_METHOD if props_method is None else props_method) and bool(market)
        self.props_round = bool(PROPS_ROUND if props_round is None else props_round) and bool(market)
        self.market_move = bool(MARKET_MOVE if market_move is None else market_move) and bool(market)
        self.cards_dec = bool(CARDS_DEC if cards_dec is None else cards_dec)
        self.ref_night = bool(REF_NIGHT if ref_night is None else ref_night)
        self.wi_night = bool(WI_NIGHT if wi_night is None else wi_night)
        self.move_features = bool(MOVE_FEATURES if move_features is None else move_features) and bool(market)
        self.round_extra = tuple(round_extra or ())
        self.round_side = list(ROUND_SIDE if round_side is None else round_side)
        self.round_context = list(ROUND_CONTEXT if round_context is None else round_context)
        self.market = bool(market)
        self.market_lr = bool(market_lr)
        self.market_blend = bool(MARKET_BLEND if market_blend is None else market_blend) and self.market
        self.market_features = bool(MARKET_FEATURES if market_features is None else market_features)
        self.excluded_groups = tuple(g for g in excl if g != "market") if market else tuple(dict.fromkeys(excl + ("market",)))
        self.seeds = tuple(SEEDS if seeds is None else seeds)
        self.params = dict(params or {})
        self.lr_weight = LR_WEIGHT if lr_weight is None else float(lr_weight)
        self.impute = impute

    def prep(self, X: pd.DataFrame) -> pd.DataFrame:
        """The model's view of a design matrix: missing physical data imputed."""
        return self.imputer.transform(X) if self.imputer is not None else X

    def fit(self, D: pd.DataFrame) -> "FightPickModel":
        self._fit_outcome(D)
        self.rounds = RoundModel(side=self.round_side, context=self.round_context,
                                 extra=tuple(PROPS_ROUND_COLS if self.props_round else ())
                                 + tuple(getattr(self, "round_extra", ()))).fit(D)
        # one inner fit (all but the last few training years) serves the shifts and the blends, fitted in the order
        # they are applied (outcome_proba): home crowd on decisions, fight week, market blend, method blend
        need = (self.fight_week or self.market_blend or self.home_dec or self.props_method or self.cards_dec
                or getattr(self, "ref_night", False) or getattr(self, "wi_night", False))
        self._fit_layers(self._inner_predictions(D) if need else None)
        self.n_train = int(len(D))
        return self

    def _fit_layers(self, inner: dict[str, Any] | None) -> None:
        """The shifts and blends on top of the outcome model, from one inner fit (``_inner_predictions``)."""
        self.fw = self.blend = self.hd = self.pm = self.cd = self.rn = self.wi = None
        if inner is not None:
            p = inner["p"]
            if getattr(self, "ref_night", False):
                self.rn = self._fit_ref_night(inner["va"], p)
                p = self._rn_p(inner["va"], p)
            if getattr(self, "wi_night", False):
                self.wi = self._fit_wi_night(inner["va"], p)
                p = self._wi_p(inner["va"], p)
            if self.home_dec:
                self.hd = self._fit_home_dec(inner["va"], p)
                p = self._hd_p(inner["va"], p)
            if getattr(self, "cards_dec", False):
                self.cd = self._fit_cards_dec(inner["va"], p)
                p = self._cd_p(inner["va"], p)
            pa = np.clip(p[:, :3].sum(axis=1), 1e-9, 1 - 1e-9)
            inner = {**inner, "p": p, "pa": pa}
            self.fw = self._fit_fight_week(inner) if self.fight_week else None
            self.blend = self._fit_blend(inner) if self.market_blend else None
            if self.props_method:
                pa2, _ = self._blend_pa(inner["va"], self._fw_pa(inner["va"], pa))
                self.pm = self._fit_props_method(inner["va"], _rescale_sides(p, pa, pa2))

    def _inner_predictions(self, D: pd.DataFrame) -> dict[str, Any] | None:
        """The outcome model refitted on all but the last few years of ``D`` (MARKET_BLEND_INNER_YEARS with a market
        blend, else FIGHT_WEEK_INNER_YEARS; both 3) and its P(A wins) on those years: {"va": bouts, "pa": P(A wins),
        "from": first validation day}."""
        years = sorted({str(d)[:4] for d in D["date"]})
        n_inner = MARKET_BLEND_INNER_YEARS if (self.market_blend or self.props_method) else FIGHT_WEEK_INNER_YEARS
        if len(years) <= n_inner:
            return None
        cut = f"{years[-n_inner]}-01-01"
        tr, va = D[D["date"] < cut], D[D["date"] >= cut]
        if len(np.unique(tr["y"])) < 6 or va.empty:
            return None
        inner = FightPickModel(self.excluded_groups, seeds=self.seeds, params=self.params, lr_weight=self.lr_weight,
                               impute=self.impute, market=self.market, market_lr=self.market_lr, market_blend=False,
                               market_features=self.market_features, fight_week=False, home_dec=False,
                               props_method=False, props_round=False, market_move=False, cards_dec=False,
                               move_features=getattr(self, "move_features", False), ref_night=False,
                               wi_night=False, rating=self.rating)
        inner._fit_outcome(tr)
        inner.blend = inner.fw = inner.hd = inner.pm = inner.cd = inner.rn = inner.wi = None
        p = inner.outcome_proba(va)
        return {"va": va, "p": p, "pa": np.clip(p[:, :3].sum(axis=1), 1e-9, 1 - 1e-9), "from": cut}

    @staticmethod
    def _fw_signal(X: pd.DataFrame) -> np.ndarray:
        """short_notice A minus B (unknown = 0); zeros when the columns are missing (e.g. the simulator)."""
        if "a_short_notice" not in X or "b_short_notice" not in X:
            return np.zeros(len(X))
        return (np.nan_to_num(X["a_short_notice"].to_numpy(dtype=float))
                - np.nan_to_num(X["b_short_notice"].to_numpy(dtype=float)))

    def _fit_fight_week(self, inner: dict[str, Any] | None) -> dict[str, Any] | None:
        """Fight-week shift: logit P(A wins) = logit P_model(A wins) + beta * (short_notice_A - short_notice_B),
        beta fitted by L2-penalised maximum likelihood (Newton) on both corner orientations of the inner validation
        bouts, the inner model's prediction as offset. None with fewer than FIGHT_WEEK_MIN_FLAGGED flagged bouts."""
        if inner is None:
            return None
        va, pa = inner["va"], inner["pa"]
        s = self._fw_signal(va)
        n_flag = int((s != 0).sum())
        if n_flag < FIGHT_WEEK_MIN_FLAGGED:
            return None
        y = (va["y"].to_numpy() < 3).astype(float)
        off = np.concatenate([_logit(pa), -_logit(pa)])
        z = np.concatenate([s, -s])
        yy = np.concatenate([y, 1 - y])
        beta = 0.0
        for _ in range(50):
            p = 1 / (1 + np.exp(-(off + beta * z)))
            g = float(z @ (yy - p)) - FIGHT_WEEK_L2 * beta
            h = float((z * z) @ (p * (1 - p))) + FIGHT_WEEK_L2
            step = g / h
            beta += step
            if abs(step) < 1e-8:
                break
        return {"beta": float(beta), "n": n_flag, "from": inner["from"]}

    def _fw_pa(self, X: pd.DataFrame, pa: np.ndarray) -> np.ndarray:
        """P(A wins) after the fight-week shift (unchanged without one or without short-notice bouts)."""
        fw = getattr(self, "fw", None)
        if not fw:
            return pa
        s = self._fw_signal(X)
        if not s.any():
            return pa
        return 1 / (1 + np.exp(-(_logit(pa) + fw["beta"] * s)))

    def _fit_outcome(self, D: pd.DataFrame) -> "FightPickModel":
        rating_cols = group_columns((RATING_GROUP,))
        drop = ((group_columns(self.excluded_groups) | set(PROP_COLS))
                - (set(MOVE_COLS) if getattr(self, "move_features", False) else set())
                | (set() if getattr(self, "market_features", True) else set(MARKET_COLS)))
        cols = [c for c in _feature_cols(D) if c not in drop]
        self.cols = [c for c in cols if c not in rating_cols]
        self.imputer = Imputer().fit(D) if self.impute else None
        Di = self.prep(D)
        X = pd.concat([Di[cols], _swap(Di)[cols]], ignore_index=True)
        y = np.concatenate([D["y"].to_numpy(), np.array(SWAP)[D["y"].to_numpy()]])
        part = self._fit_part(X, y, self.cols)
        self.outcomes, self.lr, self.lr_cols = part["outcomes"], part["lr"], part["lr_cols"]
        # the winner part (v9): the same recipe with the odds-memory rating as extra inputs
        self.win_part = (self._fit_part(X, y, cols) if self.rating and len(cols) > len(self.cols)
                         and X[[c for c in cols if c in rating_cols]].notna().any().all() else None)
        return self

    def _fit_part(self, X: pd.DataFrame, y: np.ndarray, cols: list[str]) -> dict[str, Any]:
        """The trees and the logistic regression on ``cols`` (both corner orientations in ``X``)."""
        part: dict[str, Any] = {"cols": cols, "outcomes": [_lgbm(6, s, self.params).fit(X[cols], y) for s in self.seeds],
                                "lr": None, "lr_cols": None}
        if self.lr_weight > 0 and len(np.unique(y)) == 6:
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            Xc = _clean_matrix(X[cols])
            # the market columns are known for a minority of the training bouts but are always filled (log-odds 0 = no
            # information without a line), so they skip the coverage rule
            mk = set(MARKET_COLS) if self.market_lr else set()
            part["lr_cols"] = [c for c in cols if (c in mk and c != "market_p_a") or
                               (c not in MARKET_COLS and Xc[c].notna().mean() > LR_MIN_COVERAGE)]
            part["lr"] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(C=LR_C, max_iter=500)).fit(Xc[part["lr_cols"]], y)
        return part

    def main_part(self) -> dict[str, Any]:
        """The model without the odds-memory rating (method shares; the whole model for the Fight Simulator)."""
        return {"cols": self.cols, "outcomes": self.outcomes, "lr": self.lr, "lr_cols": getattr(self, "lr_cols", None)}

    def pick_part(self, X: pd.DataFrame) -> dict[str, Any]:
        """The part that decides the winners of these bouts (and so explains the picks): the one with the rating, unless
        a fighter has none."""
        return self.win_part if self._rated(X).all() else self.main_part()

    def _fit_blend(self, inner: dict[str, Any] | None) -> dict[str, float] | None:
        """Market blend weights (a, b), chosen inside the training data: the outcome model refitted on all but the
        last MARKET_BLEND_INNER_YEARS years (``_inner_predictions``, with the fight-week shift on top) predicts the
        bouts with a line in those years, and a logistic regression without intercept (both corner orientations, so
        it stays symmetric) fits logit P(A wins) = a * logit(model's P(A wins)) + b * market log-odds. None (no
        blend) with too few lines."""
        if inner is None or "market_logit_a" not in inner["va"]:
            return None
        va, pa = inner["va"], self._fw_pa(inner["va"], inner["pa"])
        line = va["market_p_a"].notna().to_numpy()
        if line.sum() < MARKET_BLEND_MIN_BOUTS:
            return None
        from sklearn.linear_model import LogisticRegression

        va, pa = va[line], pa[line]
        cols = [_logit(pa), va["market_logit_a"].to_numpy(dtype=float)]
        move = getattr(self, "market_move", False) and "mkt_move_a" in va and \
            int((va["has_open"].to_numpy(dtype=float) > 0).sum()) >= MARKET_MOVE_MIN_BOUTS
        if move:
            cols.append(np.nan_to_num(va["mkt_move_a"].to_numpy(dtype=float)))
        Z = np.column_stack(cols)
        y = (va["y"].to_numpy() < 3).astype(float)
        lr = LogisticRegression(C=MARKET_BLEND_C, fit_intercept=False).fit(np.vstack([Z, -Z]), np.concatenate([y, 1 - y]))
        co = [float(v) for v in lr.coef_[0]]
        return {"a": co[0], "b": co[1], "c": co[2] if move else 0.0, "n": int(len(va)), "from": inner["from"]}

    def _blend_pa(self, X: pd.DataFrame, pa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(blended P(A wins), mask of the bouts with a line); unchanged without a blend or a line."""
        bl = getattr(self, "blend", None)
        if bl is None or "market_logit_a" not in X:
            return pa, np.zeros(len(pa), dtype=bool)
        has = X["has_market"].to_numpy(dtype=float) > 0 if "has_market" in X else X["market_p_a"].notna().to_numpy()
        z = bl["a"] * _logit(pa) + bl["b"] * X["market_logit_a"].to_numpy(dtype=float)
        if bl.get("c") and "mkt_move_a" in X:
            z = z + bl["c"] * np.nan_to_num(X["mkt_move_a"].to_numpy(dtype=float))
        return np.where(has, 1 / (1 + np.exp(-z)), pa), has

    @property
    def outcome(self):
        """The first tree model (for callers that expect a single estimator)."""
        return self.outcomes[0]

    def _proba_one(self, Xi: pd.DataFrame, part: dict[str, Any] | None = None) -> np.ndarray:
        part = part or self.main_part()
        p = np.mean([_full_proba(m, Xi[part["cols"]], 6) for m in part["outcomes"]], axis=0)
        if part["lr"] is not None:
            p = (1 - self.lr_weight) * p + self.lr_weight * part["lr"].predict_proba(_clean_matrix(Xi[part["lr_cols"]]))
        return p

    def _proba_both(self, Xi: pd.DataFrame, part: dict[str, Any] | None = None) -> np.ndarray:
        return (self._proba_one(Xi, part) + self._proba_one(_swap(Xi), part)[:, SWAP]) / 2

    def _rated(self, Xi: pd.DataFrame) -> np.ndarray:
        """The bouts whose two fighters both carry an odds-memory rating (never a simulated fight's)."""
        need = [f"{s}_{c}" for s in "ab" for c in OM_SIDE]
        if getattr(self, "win_part", None) is None or any(c not in Xi for c in need):
            return np.zeros(len(Xi), dtype=bool)
        return Xi[need].notna().all(axis=1).to_numpy()

    def outcome_proba(self, X: pd.DataFrame) -> np.ndarray:
        """(n, 6) averaged over both corner orientations; P(A wins) comes from the part with the odds-memory rating
        where both fighters have one (each side keeps its method shares), is then shifted for short-notice replacements
        (``_fw_pa``) and, with a market blend, re-weighted on bouts with a line (``_blend_pa``), each keeping each
        side's method shares."""
        Xi = self.prep(X)
        p = self._proba_both(Xi)
        k = self._rated(Xi)
        if k.any():
            pa = np.clip(p[:, :3].sum(axis=1), 1e-9, 1 - 1e-9)
            pw = pa.copy()
            pw[k] = np.clip(self._proba_both(Xi[k], self.win_part)[:, :3].sum(axis=1), 1e-9, 1 - 1e-9)
            p = _rescale_sides(p, pa, pw)
        p = self._rn_p(Xi, p)
        p = self._wi_p(Xi, p)
        p = self._hd_p(Xi, p)
        p = self._cd_p(Xi, p)
        if getattr(self, "blend", None) is not None or getattr(self, "fw", None):
            pa = np.clip(p[:, :3].sum(axis=1), 1e-9, 1 - 1e-9)
            pa2, _ = self._blend_pa(Xi, self._fw_pa(Xi, pa))
            p = _rescale_sides(p, pa, pa2)
        return self._pm_p(Xi, p)

    # ---- home fighter x live crowd, on decisions (v7 test)
    @staticmethod
    def _hd_signal(X: pd.DataFrame) -> np.ndarray:
        if "a_home_crowd" not in X or "b_home_crowd" not in X:
            return np.zeros(len(X))
        return (np.nan_to_num(X["a_home_crowd"].to_numpy(dtype=float))
                - np.nan_to_num(X["b_home_crowd"].to_numpy(dtype=float)))

    def _fit_home_dec(self, va: pd.DataFrame, p: np.ndarray) -> dict[str, Any] | None:
        """logit P(A wins | decision) shifted by gamma * (home_crowd_A - home_crowd_B), gamma fitted (L2, Newton, both
        orientations) on the inner validation decisions with the inner model's split as offset. ``home_dec_mode``
        "win" (an experiment) shifts logit P(A wins) instead, fitted on every inner validation bout."""
        s = self._hd_signal(va)
        y = va["y"].to_numpy()
        if getattr(self, "home_dec_mode", "dec") == "win":
            if int((s != 0).sum()) < HOME_DEC_MIN_FLAGGED:
                return None
            pa = np.clip(p[:, :3].sum(axis=1), 1e-6, 1 - 1e-6)
            beta = _newton_shift(_logit(pa), s, (y < 3).astype(float), HOME_DEC_L2)
            return {"gamma": beta, "n": int((s != 0).sum()), "mode": "win"}
        dec = y % 3 == 2
        if int((s[dec] != 0).sum()) < HOME_DEC_MIN_FLAGGED:
            return None
        q = np.clip(p[dec, 2] / np.clip(p[dec, 2] + p[dec, 5], 1e-9, None), 1e-6, 1 - 1e-6)
        beta = _newton_shift(_logit(q), s[dec], (y[dec] == 2).astype(float), HOME_DEC_L2)
        return {"gamma": beta, "n": int((s[dec] != 0).sum()), "mode": "dec"}

    def _hd_p(self, X: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        hd = getattr(self, "hd", None)
        if not hd:
            return p
        s = self._hd_signal(X)
        if not s.any():
            return p
        if hd.get("mode") == "win":
            pa = np.clip(p[:, :3].sum(axis=1), 1e-9, 1 - 1e-9)
            return _rescale_sides(p, pa, 1 / (1 + np.exp(-(_logit(pa) + hd["gamma"] * s))))
        d = p[:, 2] + p[:, 5]
        q = np.clip(p[:, 2] / np.clip(d, 1e-12, None), 1e-9, 1 - 1e-9)
        q2 = 1 / (1 + np.exp(-(_logit(q) + hd["gamma"] * s)))
        out = p.copy()
        out[:, 2], out[:, 5] = d * q2, d * (1 - q2)
        return out

    # ---- judges' cards on decisions (v8 test)
    @staticmethod
    def _cd_signal(X: pd.DataFrame) -> np.ndarray:
        """jr_share A minus B (a fighter without a scored decision counts 0.5)."""
        if "a_jr_share" not in X or "b_jr_share" not in X:
            return np.zeros(len(X))
        return (np.nan_to_num(X["a_jr_share"].to_numpy(dtype=float), nan=0.5)
                - np.nan_to_num(X["b_jr_share"].to_numpy(dtype=float), nan=0.5))

    def _fit_cards_dec(self, va: pd.DataFrame, p: np.ndarray) -> dict[str, Any] | None:
        """gamma of the cards shift on the inner validation decisions (L2, Newton, the inner split as offset)."""
        s = self._cd_signal(va)
        y = va["y"].to_numpy()
        dec = y % 3 == 2
        if int((s[dec] != 0).sum()) < CARDS_DEC_MIN:
            return None
        q = np.clip(p[dec, 2] / np.clip(p[dec, 2] + p[dec, 5], 1e-9, None), 1e-6, 1 - 1e-6)
        beta = _newton_shift(_logit(q), s[dec], (y[dec] == 2).astype(float), HOME_DEC_L2)
        return {"gamma": beta, "n": int((s[dec] != 0).sum())}

    def _cd_p(self, X: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        cd = getattr(self, "cd", None)
        if not cd:
            return p
        s = self._cd_signal(X)
        if not s.any():
            return p
        d = p[:, 2] + p[:, 5]
        q = np.clip(p[:, 2] / np.clip(d, 1e-12, None), 1e-9, 1 - 1e-9)
        q2 = 1 / (1 + np.exp(-(_logit(q) + cd["gamma"] * s)))
        out = p.copy()
        out[:, 2], out[:, 5] = d * q2, d * (1 - q2)
        return out

    # ---- fight night: the referee's tendencies (KnockoutCast 5.0 test, #18)
    @staticmethod
    def _rn_signals(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(ref_fin, ref_ko - ref_sub); zeros where the referee is unknown or the columns are missing."""
        if "ref_fin" not in X or "ref_ko" not in X or "ref_sub" not in X:
            return np.zeros(len(X)), np.zeros(len(X))
        f = np.nan_to_num(X["ref_fin"].to_numpy(dtype=float))
        k = np.nan_to_num(X["ref_ko"].to_numpy(dtype=float)) - np.nan_to_num(X["ref_sub"].to_numpy(dtype=float))
        return f, k

    def _fit_ref_night(self, va: pd.DataFrame, p: np.ndarray) -> dict[str, Any] | None:
        """logit P(decision) + g_dec * ref_fin and, within each side's finishes, logit P(KO | finish) + g_ko *
        (ref_ko - ref_sub); both fitted (L2, Newton) on the inner validation bouts with the inner model as offset."""
        s1, s2 = self._rn_signals(va)
        if int((s1 != 0).sum()) < REF_NIGHT_MIN:
            return None
        y = va["y"].to_numpy()
        dec = np.clip(p[:, 2] + p[:, 5], 1e-6, 1 - 1e-6)
        g_dec = _newton_shift(_logit(dec), s1, (y % 3 == 2).astype(float), REF_NIGHT_L2)
        fin = y % 3 != 2
        ko, sb = p[:, 0] + p[:, 3], p[:, 1] + p[:, 4]
        q = np.clip(ko / np.clip(ko + sb, 1e-12, None), 1e-6, 1 - 1e-6)
        g_ko = _newton_shift(_logit(q[fin]), s2[fin], (y[fin] % 3 == 0).astype(float), REF_NIGHT_L2)
        return {"g_dec": g_dec, "g_ko": g_ko, "n": int((s1 != 0).sum())}

    def _rn_p(self, X: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        """Outcome probabilities after the fight-night referee shift (unchanged without a fitted shift or for
        bouts whose referee is unknown); each side's P(win) is kept."""
        rn = getattr(self, "rn", None)
        if not rn:
            return p
        s1, s2 = self._rn_signals(X)
        if not (s1.any() or s2.any()):
            return p
        out = p.copy()
        for sd in (0, 3):
            fin = p[:, sd] + p[:, sd + 1]
            r = np.clip(p[:, sd] / np.clip(fin, 1e-12, None), 1e-9, 1 - 1e-9)
            r2 = 1 / (1 + np.exp(-(_logit(r) + rn["g_ko"] * s2)))
            out[:, sd], out[:, sd + 1] = fin * r2, fin * (1 - r2)
        dec = np.clip(out[:, 2] + out[:, 5], 1e-9, 1 - 1e-9)
        tgt = 1 / (1 + np.exp(-(_logit(dec) + rn["g_dec"] * s1)))
        for i in np.flatnonzero(s1):
            out[i] = _shift_decision(out[i], float(tgt[i]))
        return out

    # ---- fight night: the official weigh-in (KnockoutCast 5.0 test, #19)
    @staticmethod
    def _wi_signal(X: pd.DataFrame) -> np.ndarray:
        """wi_margin A minus B, clipped to +-5 lbs; 0 unless both weights are known."""
        if "a_wi_margin" not in X or "b_wi_margin" not in X:
            return np.zeros(len(X))
        d = X["a_wi_margin"].to_numpy(dtype=float) - X["b_wi_margin"].to_numpy(dtype=float)
        return np.clip(np.nan_to_num(d), -5.0, 5.0)

    def _fit_wi_night(self, va: pd.DataFrame, p: np.ndarray) -> dict[str, Any] | None:
        s = self._wi_signal(va)
        known = va["a_wi_margin"].notna().to_numpy() & va["b_wi_margin"].notna().to_numpy() if "a_wi_margin" in va else []
        if int(np.sum(known)) < WI_NIGHT_MIN:
            return None
        pa = np.clip(p[:, :3].sum(axis=1), 1e-6, 1 - 1e-6)
        beta = _newton_shift(_logit(pa), s, (va["y"].to_numpy() < 3).astype(float), WI_NIGHT_L2)
        return {"beta": beta, "n": int(np.sum(known))}

    def _wi_p(self, X: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        wi = getattr(self, "wi", None)
        if not wi:
            return p
        s = self._wi_signal(X)
        if not s.any():
            return p
        pa = np.clip(p[:, :3].sum(axis=1), 1e-9, 1 - 1e-9)
        return _rescale_sides(p, pa, 1 / (1 + np.exp(-(_logit(pa) + wi["beta"] * s))))

    # ---- method pool with the total-rounds / method-of-victory odds (with-market variant, v7)
    @staticmethod
    def _pm_inputs(X: pd.DataFrame, odds: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(bouts with a total, the total's P(distance), bouts with method odds, the odds' six-way probabilities);
        no method odds when ``odds`` is False."""
        def col(c, fill=0.0):
            return np.nan_to_num(X[c].to_numpy(dtype=float), nan=fill) if c in X else np.full(len(X), fill)

        ht = col("has_total") > 0
        hm = (col("has_method") > 0) & bool(odds)
        pt = np.clip(col("mkt_p_distance", 0.5), 1e-4, 1 - 1e-4)
        mk = np.column_stack([col(f"mkt_m{k}", 1 / 6) for k in range(6)])
        return ht, pt, hm, mk

    @staticmethod
    def _pool_total(p: np.ndarray, pt: np.ndarray, rows, w: float) -> np.ndarray:
        """P(decision) of ``rows`` moved to (1 - w) * model + w * the total's P(distance) (``_shift_decision``)."""
        out = p.copy()
        for i in np.flatnonzero(rows):
            out[i] = _shift_decision(p[i], (1 - w) * (p[i, 2] + p[i, 5]) + w * pt[i])
        return out

    @staticmethod
    def _pool_method(p: np.ndarray, mk: np.ndarray, rows, w: float) -> np.ndarray:
        """Each side's method shares of ``rows`` pooled with the method odds': (1 - w) * model + w * market, each
        side keeping its P(win)."""
        out = p.copy()
        for sd in (0, 3):
            pw = p[rows, sd:sd + 3].sum(axis=1, keepdims=True)
            mw = np.clip(mk[rows, sd:sd + 3].sum(axis=1, keepdims=True), 1e-9, None)
            out[rows, sd:sd + 3] = pw * ((1 - w) * p[rows, sd:sd + 3] / np.clip(pw, 1e-12, None)
                                         + w * mk[rows, sd:sd + 3] / mw)
        return out

    def _fit_props_method(self, va: pd.DataFrame, p: np.ndarray) -> dict[str, Any] | None:
        """Pool weights chosen on the inner validation bouts (grid PROPS_GRID): w_total minimises the decision log
        loss of the bouts with a total, then w_method the method-given-the-winner log loss of the bouts with method
        odds (after the total). Each needs PROPS_MIN_BOUTS bouts, else 0; None when both are 0."""
        ht, pt, hm, mk = self._pm_inputs(va, getattr(self, "props_odds", PROPS_ODDS))
        y = va["y"].to_numpy()
        dec = y % 3 == 2
        idx = np.arange(len(y))
        side = np.where(y < 3, 0, 3)
        wt = wm = 0.0
        if ht.sum() >= PROPS_MIN_BOUTS:
            def dec_ll(w):
                q = np.clip((1 - w) * (p[ht, 2] + p[ht, 5]) + w * pt[ht], 1e-6, 1 - 1e-6)
                return float(-np.mean(np.where(dec[ht], np.log(q), np.log(1 - q))))
            wt = min(PROPS_GRID, key=lambda w: (dec_ll(w), w))
        p2 = self._pool_total(p, pt, ht, wt) if wt > 0 else p
        if hm.sum() >= PROPS_MIN_BOUTS:
            def meth_ll(w):
                q = self._pool_method(p2, mk, hm, w)[hm]
                s_, i_ = side[hm], idx[: int(hm.sum())]
                cond = q[i_, s_ + y[hm] % 3] / np.clip(q[i_, s_] + q[i_, s_ + 1] + q[i_, s_ + 2], 1e-12, None)
                return float(-np.mean(np.log(np.clip(cond, 1e-9, 1))))
            wm = min(PROPS_GRID, key=lambda w: (meth_ll(w), w))
        if wt <= 0 and wm <= 0:
            return None
        return {"w_total": float(wt), "w_method": float(wm), "n_total": int(ht.sum()), "n_method": int(hm.sum())}

    def _pm_p(self, X: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        """The method pool (P(A wins) unchanged): bouts with a total get P(decision) pooled with the total's, bouts
        with method odds then each side's method shares pooled with the odds'."""
        pm = getattr(self, "pm", None)
        if not pm:
            return p
        ht, pt, hm, mk = self._pm_inputs(X, getattr(self, "props_odds", PROPS_ODDS))
        if pm["w_total"] > 0 and ht.any():
            p = self._pool_total(p, pt, ht, pm["w_total"])
        if pm["w_method"] > 0 and hm.any():
            p = self._pool_method(p, mk, hm, pm["w_method"])
        return p

    def round_proba(self, X: pd.DataFrame, method_sub: float, rounds: np.ndarray) -> np.ndarray:
        """(n, 5) P(round | finish by the method, scheduled rounds, the two fighters), zero beyond the scheduled
        rounds. ``X`` is the raw design matrix (pair_matrix), not the imputed one."""
        if isinstance(self.rounds, RoundPrior):        # models saved before the round model
            return self.rounds.proba(method_sub, rounds)
        return self.rounds.proba(X, method_sub, rounds)


# --------------------------------------------------------------------------- explanations
# readable factors: (key, label, feature base names, (display base name, format, unit text))
FACTORS: list[tuple[str, str, tuple[str, ...], tuple[str, str, str]]] = [
    ("elo", "Elo rating", ("elo", "elo_win_prob"), ("elo", "int", "")),
    ("elo_peak", "Best Elo reached", ("elo_peak",), ("elo_peak", "int", "")),
    ("experience", "UFC experience", ("n_fights", "tenure"), ("n_fights", "int", " UFC fights")),
    ("win_rate", "UFC win rate", ("win_rate",), ("win_rate", "pct", "")),
    ("streak", "Current streak", ("win_streak", "loss_streak"), ("streak", "streak", "")),
    ("form", "Recent form", ("wins_last5",), ("wins_last5", "int", " wins in last 5")),
    ("opp_quality", "Quality of recent opponents", ("opp_elo_last5",), ("opp_elo_last5", "int", " avg opponent Elo")),
    ("power", "Knockout power", ("ko_rate", "kd_rate"), ("ko_rate", "pct", " of fights won by KO")),
    ("chin", "Durability", ("finished_rate",), ("finished_rate", "pct", " of fights lost by stoppage")),
    ("power_vs_chin", "Power vs. durability match-up", ("ko_vs_chin",), ("ko_rate", "pct", " KO rate")),
    ("subs", "Submission threat", ("sub_rate", "sub15"), ("sub15", "dec2", " sub attempts / 15 min")),
    ("output", "Striking output", ("slpm", "slpm_last3"), ("slpm", "dec2", " strikes landed / min")),
    ("absorbed", "Strikes absorbed", ("sapm", "sapm_last3"), ("sapm", "dec2", " absorbed / min")),
    ("accuracy", "Striking accuracy", ("sig_acc",), ("sig_acc", "pct", "")),
    ("defence", "Striking defence", ("sig_def",), ("sig_def", "pct", "")),
    ("takedowns", "Takedown offence", ("td15", "td_acc"), ("td15", "dec2", " takedowns / 15 min")),
    ("td_defence", "Takedown defence", ("td_def",), ("td_def", "pct", "")),
    ("cardio", "Cardio (late-round output)", ("late_output_ratio",), ("late_output_ratio", "pct", " of early-round pace")),
    ("distance", "Goes the distance", ("dec_rate", "distance_rate", "avg_fight_min", "dec_loss_rate"), ("avg_fight_min", "dec1", " min average fight")),
    ("control", "Control time", ("ctrl15", "octrl15", "ctrl_share"), ("ctrl15", "dec1", " min control / 15 min")),
    ("ko_durability", "Durability vs knockouts", ("ko_loss_rate", "kd_abs_rate", "ko_loss_last3", "last_ko_loss", "head_abs_pm"),
     ("ko_loss_rate", "pct", " of fights lost by KO")),
    ("sub_defence", "Submission defence", ("sub_loss_rate", "sub_abs15"), ("sub_loss_rate", "pct", " of fights lost by submission")),
    ("strike_mix", "Where the strikes land", ("head_share", "body_share", "leg_share", "dist_share", "clinch_share",
                                              "ground_share", "ground_abs_pm"), ("dist_share", "pct", " of strikes at distance")),
    ("strike_diff", "Strike differential", ("tot_diff_pm", "rev15"), ("tot_diff_pm", "dec2", " strikes / min (landed minus absorbed)")),
    ("fast_start", "Fast starts (round-1 finishes)", ("r1_fin_win_rate", "r1_fin_loss_rate", "r1_share", "avg_fin_round"),
     ("r1_fin_win_rate", "pct", " of fights won in round 1")),
    ("last_fight", "Last result", ("last_res",), ("last_res", "result", "")),
    ("dwcs", "Contender Series graduate", ("dwcs",), ("dwcs", "yesno", "")),
    ("replacement", "Short-notice replacement", ("repl", "repl_days", "short_notice"), ("repl", "notice", "")),
    ("age", "Age", ("age",), ("age", "dec1", " years")),
    ("reach", "Reach", ("reach",), ("reach", "int", " in")),
    ("height", "Height", ("height",), ("height", "int", " in")),
    ("stance", "Stance", ("southpaw",), ("southpaw", "stance", "")),
    ("activity", "Activity / ring rust", ("layoff", "fights_2y"), ("layoff", "days", "")),
    ("ranking", "Official ranking", ("rank", "is_champ"), ("rank", "rank", "")),
    ("big_fights", "Title & main-event experience", ("title_fights", "main_events"), ("title_fights", "int", " title fights")),
    ("home", "Home crowd", ("home", "region_home"), ("home", "home", "")),
    ("h2h", "Previous meeting", ("h2h_wins",), ("h2h_wins", "int", " previous wins over this opponent")),
    ("weight_move", "Weight-class move", ("weight_move",), ("weight_move", "move", "")),
    ("pre_ufc", "Record before the UFC", ("pre_ufc_fights", "pre_ufc_win_rate", "pre_ufc_finish_rate", "pre_ufc_ko_rate",
                                          "pre_ufc_sub_rate", "pre_ufc_streak", "pro_fights"), ("pre_ufc_win_rate", "pct", " pre-UFC win rate")),
    ("adjusted", "Opponent-adjusted stats", ("adj_strike_off", "adj_strike_def", "adj_td_off", "adj_td_def"), ("adj_strike_off", "dec2", "")),
    ("glicko", "Rating certainty", ("glicko", "glicko_rd", "glicko_win_prob"), ("glicko", "int", "")),
    # v8: FightMatrix's rating / rank (hidden input): the detail says who rates higher, never a number or the source
    ("wider_mma", "Record across all of MMA", ("fm_elo_all", "fm_lrank_all", "fm_elo", "fm_glicko", "fm_lrank", "fm_nr"),
     ("fm_elo_all", "wider", "")),
    # v9: the odds-memory rating (hidden input): the detail says who rates higher and what it looks at, never a number
    ("past_rating", "Rating from earlier fights", ("om", "om_sd"), ("om", "past", "")),
    # with-market variant only; the detail names the favourite, never a price
    ("market", "Betting favourite", ("market",), ("market", "favourite", "")),
]
_BASE_TO_FACTOR = {b: f[0] for f in FACTORS for b in f[2]}


def _base(col: str) -> str | None:
    if col in ("a_ko_vs_b_chin", "b_ko_vs_a_chin"):
        return "ko_vs_chin"
    if col in ("elo_win_prob", "glicko_win_prob"):
        return col
    if col in MARKET_COLS:
        return "market"
    if col[:2] in ("a_", "b_", "d_"):
        return col[2:]
    return None          # bout context (weight class, rounds, title...): the same for both fighters


def _side_weights(proba: np.ndarray, cls: list[int]) -> np.ndarray:
    """(n, k) weight of each class score in log(P_A / P_B), linearised through the softmax: p_c / P_side, signed."""
    pa = sum(proba[:, cls.index(c)] for c in (0, 1, 2) if c in cls)
    pb = sum(proba[:, cls.index(c)] for c in (3, 4, 5) if c in cls)
    return np.column_stack([proba[:, j] / np.clip(pa if c < 3 else pb, 1e-9, None) * (1 if c < 3 else -1)
                            for j, c in enumerate(cls)])


def _contributions(model, X: pd.DataFrame) -> np.ndarray:
    """(n, n_features) contribution of each column to the log-odds that corner A wins (vs B): LightGBM's per-class
    SHAP values (averaged over the seeds) and, for the logistic part of the blend, coefficient x standardised value,
    each linearised through the softmax: d log(P_A/P_B) = sum_c (p_c/P_side) * phi_c."""
    Xi = model.prep(X)
    part = model.pick_part(Xi)
    cols = part["cols"]
    n, nf = len(X), len(cols)
    trees = np.zeros((n, nf))
    for est in part["outcomes"]:
        raw = est.predict(Xi[cols], pred_contrib=True)
        cls = [int(c) for c in est.classes_]
        arr = np.stack(raw, axis=1) if isinstance(raw, list) else np.asarray(raw).reshape(n, len(cls), nf + 1)
        w = _side_weights(est.predict_proba(Xi[cols]), cls)
        trees += np.einsum("nk,nkf->nf", w, arr[:, :, :nf]) / len(part["outcomes"])
    if part["lr"] is None:
        return _blend_contributions(model, Xi, trees, part)
    Xl = _clean_matrix(Xi[part["lr_cols"]])
    z = part["lr"][:-1].transform(Xl)                     # imputed + standardised
    lr = part["lr"][-1]
    w = _side_weights(lr.predict_proba(z), [int(c) for c in lr.classes_])
    lin = np.einsum("nk,kf->nf", w, lr.coef_) * z
    out = (1 - model.lr_weight) * trees
    idx = [cols.index(c) for c in part["lr_cols"]]
    out[:, idx] += model.lr_weight * lin
    return _blend_contributions(model, Xi, out, part)


def _explain_cols(model, part: dict[str, Any]) -> list[str]:
    """The columns ``_contributions`` reports: those of the deciding part (``pick_part``), plus the short-notice
    difference when the fight-week shift uses it and the market log-odds when only the blend uses it."""
    cols = list(part["cols"])
    if getattr(model, "fw", None) and "d_short_notice" not in cols:
        cols.append("d_short_notice")
    if getattr(model, "blend", None) is not None and "market_logit_a" not in cols:
        cols.append("market_logit_a")
    return cols


def _blend_contributions(model, Xi: pd.DataFrame, out: np.ndarray, part: dict[str, Any]) -> np.ndarray:
    """The fight-week shift adds beta * (short notice A - B) to the short-notice column. With a market blend
    (logit P = a * logit P_model + b * market log-odds): on the bouts with a line every contribution is scaled by a
    and b * market log-odds goes to the market column."""
    cols = _explain_cols(model, part)
    if len(cols) > out.shape[1]:
        out = np.column_stack([out, np.zeros((len(out), len(cols) - out.shape[1]))])
    fw = getattr(model, "fw", None)
    if fw:
        out = out.copy()
        out[:, cols.index("d_short_notice")] += fw["beta"] * model._fw_signal(Xi)
    bl = getattr(model, "blend", None)
    if bl is None:
        return out
    _, has = model._blend_pa(Xi, np.full(len(Xi), 0.5))
    j = cols.index("market_logit_a")
    out = out.copy()
    out[has] *= bl["a"]
    out[has, j] += bl["b"] * Xi["market_logit_a"].to_numpy(dtype=float)[has]
    return out


def _fmt(v: float, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if kind == "pct":
        return f"{v * 100:.0f}%"
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "dec1":
        return f"{v:.1f}"
    if kind == "dec2":
        return f"{v:.2f}"
    if kind == "days":
        return f"{v / 30.44:.0f} months out" if v >= 60 else f"{v:.0f} days out"
    if kind == "stance":
        return "southpaw" if v >= 0.5 else "orthodox"
    if kind == "home":
        return "at home" if v >= 0.5 else "away"
    if kind == "rank":
        return "champion" if v == 0 else ("unranked" if v > 15 else f"#{v:.0f}")
    if kind == "move":
        return "same division" if v == 0 else (f"up {v:.0f} lb" if v > 0 else f"down {-v:.0f} lb")
    if kind == "result":
        return "won last fight" if v > 0 else ("lost last fight" if v < 0 else "draw / no contest last time")
    if kind == "yesno":
        return "yes" if v >= 0.5 else "no"
    return f"{v}"


def explain_picks(model, X: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame, names_a: list[str], names_b: list[str],
                  pick_a: list[bool], top_for: int = 5, top_against: int = 3) -> list[dict[str, Any]]:
    """Why the model picked each winner: factors pushing towards the pick and those pulling the other way."""
    c1 = _contributions(model, X)
    c2 = _contributions(model, _swap(X))          # mirrored corners: contributions towards B -> negate
    contrib = (c1 - c2) / 2
    fac_of_col = [_BASE_TO_FACTOR.get(_base(c) or "", None) for c in _explain_cols(model, model.pick_part(X))]
    meta = {f[0]: f for f in FACTORS}
    out = []
    for i in range(len(X)):
        agg: dict[str, float] = {}
        for j, fk in enumerate(fac_of_col):
            if fk:
                agg[fk] = agg.get(fk, 0.0) + float(contrib[i, j])
        sign = 1.0 if pick_a[i] else -1.0
        winner, loser = (names_a[i], names_b[i]) if pick_a[i] else (names_b[i], names_a[i])
        mp = float(X["market_p_a"].iloc[i]) if "market_p_a" in X else math.nan
        items = []
        for fk, v in agg.items():
            imp = sign * v
            if fk == "market":
                if math.isnan(mp):          # no line: the market says nothing about this bout
                    continue
                fav = names_a[i] if mp > 0.5 else names_b[i] if mp < 0.5 else None
                detail = f"{fav} is the betting favourite" if fav else "A pick'em: neither fighter is the betting favourite"
                items.append({"key": fk, "label": meta[fk][1], "detail": detail, "impact": round(imp, 4)})
                continue
            if abs(imp) < 0.01:
                continue
            _, label, _, (disp, kind, unit) = meta[fk]
            if disp == "streak":
                def stk(F):
                    w, l_ = F["win_streak"][i], F["loss_streak"][i]
                    return "—" if math.isnan(w) else (f"won {w:.0f} in a row" if w > 0 else f"lost {l_:.0f} in a row" if l_ > 0 else "no streak")
                va, vb = stk(A), stk(B)
            elif kind == "notice":
                def notice(F):
                    r, d = (float(F[c][i]) if c in F else math.nan for c in ("repl", "repl_days"))
                    if math.isnan(r):
                        return "—"
                    if r < 0.5:
                        return "original booking"
                    return f"stepped in on {d:.0f} days' notice" if not math.isnan(d) else "stepped in on short notice"
                va, vb = notice(A), notice(B)
            elif kind == "past":
                ea, eb = (float(F_["om"][i]) if "om" in F_ else math.nan for F_ in (A, B))
                if math.isnan(ea) or math.isnan(eb) or ea == eb or 0.0 in (ea, eb):      # 0 = no earlier UFC fight
                    continue
                better = names_a[i] if ea > eb else names_b[i]
                items.append({"key": fk, "label": label, "impact": round(imp, 4),
                              "detail": f"{better} rates higher on earlier fights: results, how one-sided they were and "
                                        "who was expected to win them."})
                continue
            elif kind == "wider":
                ea = float(A["fm_elo_all"][i]) if "fm_elo_all" in A else math.nan
                eb = float(B["fm_elo_all"][i]) if "fm_elo_all" in B else math.nan
                if math.isnan(ea) or math.isnan(eb):
                    continue
                better = names_a[i] if ea > eb else names_b[i]
                items.append({"key": fk, "label": label, "impact": round(imp, 4),
                              "detail": f"{better} has the stronger record counting fights outside the UFC too."})
                continue
            else:
                va = _fmt(float(A[disp][i]), kind) if disp in A else "—"
                vb = _fmt(float(B[disp][i]), kind) if disp in B else "—"
            def u(v: str) -> str:      # unit text, singular for 1 ("1 title fight")
                if v == "—" or not unit:
                    return ""
                return unit.replace(" fights", " fight").replace(" wins", " win") if v == "1" else unit
            if va == "—" and vb == "—":
                detail = "Not enough data for either fighter."
            else:
                detail = f"{names_a[i]}: {va}{u(va)} · {names_b[i]}: {vb}{u(vb)}"
            items.append({"key": fk, "label": label, "detail": detail, "impact": round(imp, 4)})
        items.sort(key=lambda x: -abs(x["impact"]))
        ups = [x for x in items if x["impact"] > 0][:top_for]
        downs = [x for x in items if x["impact"] < 0][:top_against]
        # the with-market variant always says who the favourite is (as the last factor if it is not a top one)
        mkt = next((x for x in items if x["key"] == "market"), None)
        if mkt is not None and mkt not in ups and mkt not in downs:
            (ups if mkt["impact"] >= 0 else downs).append(mkt)
        def low(label: str) -> str:
            if label == "Betting favourite":
                return "the betting line"
            return label if label.split()[0] in ("UFC", "Elo") else label[0].lower() + label[1:]
        if ups:
            lead = ", ".join(low(x["label"]) for x in ups[:3])
            summary = f"The model leans to {winner} mainly on {lead}."
            if downs:
                summary += f" {loser}'s best case: {low(downs[0]['label'])}."
        else:
            summary = f"A near coin flip: no single factor clearly favours {winner}."
        out.append({"summary": summary, "factors_for": ups, "factors_against": downs})
    return out


# --------------------------------------------------------------------------- evaluation
PHYSICAL = ("reach", "height", "southpaw")


def _missing_physical(D: pd.DataFrame, side: str) -> np.ndarray:
    cols = [f"{side}_{c}" for c in PHYSICAL if f"{side}_{c}" in D]
    return D[cols].isna().any(axis=1).to_numpy() if cols else np.zeros(len(D), dtype=bool)


def backtest(D: pd.DataFrame, progress: Callable[[float, str], None] | None = None,
             excluded_groups=None, seeds=None, make_model: Callable[[], Any] | None = None, min_train: int = 1000,
             **model_kw) -> dict[str, Any]:
    """Rolling origin: each year from FIRST_TEST_YEAR predicted by a model trained on all earlier bouts.

    ``seeds`` (e.g. (7, 11, 13)) averages several tree seeds; ``make_model`` / ``model_kw`` build other model
    variants for experiments. The result's ``_bouts`` (a DataFrame, left out of the stored / exported evaluation)
    holds every test bout's outcome probabilities p0..p5 for ``paired_bootstrap``."""
    progress = progress or (lambda p, m: None)
    years = sorted({int(d[:4]) for d in D["date"] if int(d[:4]) >= FIRST_TEST_YEAR})
    recs = []
    miss_a, miss_b = _missing_physical(D, "a"), _missing_physical(D, "b")
    one_missing = pd.Series(miss_a != miss_b, index=D.index)
    for i, y in enumerate(years):
        tr = D[D["date"] < f"{y}-01-01"]
        te = D[D["date"].str.startswith(str(y))]
        if len(tr) < min_train or te.empty:
            continue
        m = make_model() if make_model is not None else FightPickModel(excluded_groups, seeds=seeds, **model_kw)
        m.fit(tr)
        P = m.outcome_proba(te)
        prior = np.bincount(np.concatenate([tr["y"], np.array(SWAP)[tr["y"]]]), minlength=6) / (2 * len(tr))
        sched = np.where(te["five_rounds"].to_numpy() > 0, 5.0, 3.0)
        r_ko = m.round_proba(te, 0.0, sched)        # batched: one call per method for the whole year
        r_sub = m.round_proba(te, 1.0, sched)
        for j, (ix, r) in enumerate(te.iterrows()):
            p = P[j]
            yv = int(r["y"])
            pa = p[:3].sum()
            pick_a = pa >= 0.5
            pick = int(np.argmax(p))
            # round pick (finishes only): most likely round of the most likely finish method of the pick
            rnd_hit = rnd_true = rnd_true_hit = rnd_pick = None
            if yv % 3 != 2 and 1 <= r["round"] <= 5:
                side = 0 if pick_a else 3
                meth = side + int(np.argmax(p[side:side + 2]))
                rp = (r_sub if meth % 3 == 1 else r_ko)[j]
                rnd_pick = int(np.argmax(rp) + 1)
                rnd_hit = int(rnd_pick == int(r["round"]))
                rt = (r_sub if yv % 3 == 1 else r_ko)[j]          # given the true finish method
                rnd_true = float(rt[int(r["round"]) - 1])
                rnd_true_hit = int(np.argmax(rt) + 1 == int(r["round"]))
            recs.append({"bout_id": r["bout_id"], "year": y, "y": yv, **{f"p{k}": float(p[k]) for k in range(6)},
                         "p_true": p[yv], "pa": pa, "a_won": yv < 3, "pick_a": pick_a,
                         "pick": pick, "elo_a": r["elo_win_prob"], "prior_true": prior[yv],
                         "method_true": yv % 3, "method_pred_for_winner": int(np.argmax(p[(yv // 3) * 3:(yv // 3) * 3 + 3])),
                         "round_hit": rnd_hit, "round_pick": rnd_pick, "p_round_true_method": rnd_true,
                         "round_hit_true_method": rnd_true_hit, "five": r["five_rounds"],
                         "debut": bool(r["a_n_fights"] == 0 or r["b_n_fights"] == 0),
                         "one_side_missing_physical": bool(one_missing[ix])})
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
    miss = R[R["one_side_missing_physical"]]
    out = {
        "available": True, "n_bouts": int(len(R)), "years": [int(R["year"].min()), int(R["year"].max())],
        "winner_accuracy": float(R["win_hit"].mean()),
        # fights where at least one fighter makes the UFC debut (no UFC statistics for them yet)
        "debut_bouts": int(R["debut"].sum()),
        "debut_winner_accuracy": float(R.loc[R["debut"], "win_hit"].mean()) if R["debut"].any() else None,
        "debut_winner_log_loss": float(-np.log(np.clip(np.where(R.loc[R["debut"], "a_won"], R.loc[R["debut"], "pa"],
                                                              1 - R.loc[R["debut"], "pa"]), 1e-9, 1)).mean())
        if R["debut"].any() else None,
        # leak check: exactly one fighter without reach / height / stance on record (should be near the overall rate)
        "missing_physical_bouts": int(len(miss)),
        "missing_physical_winner_accuracy": float(miss["win_hit"].mean()) if len(miss) else None,
        "elo_winner_accuracy": float(R["elo_hit"].mean()),
        "winner_log_loss": float(-np.mean(np.log(np.clip(np.where(R["a_won"], R["pa"], 1 - R["pa"]), 1e-6, 1)))),
        "exact_outcome_accuracy": float(R["exact_hit"].mean()),
        "method_accuracy_given_winner": float((R["method_pred_for_winner"] == R["method_true"]).mean()),
        "round_accuracy_finishes": float(fin["round_hit"].mean()) if len(fin) else None,
        "round_accuracy_given_method": float(fin["round_hit_true_method"].mean()) if len(fin) else None,
        "round_log_loss_given_method": float(-np.log(np.clip(fin["p_round_true_method"].astype(float), 1e-9, 1)).mean())
        if len(fin) else None,
        # how often the round pick is not round 1 (finishes), and how often those picks are right
        "round_picks_not_round1": float((fin["round_pick"] != 1).mean()) if len(fin) else None,
        "round_accuracy_not_round1": float(fin.loc[fin["round_pick"] != 1, "round_hit"].mean())
        if len(fin) and (fin["round_pick"] != 1).any() else None,
        "outcome_log_loss": float(-np.mean(np.log(np.clip(R["p_true"], 1e-6, 1)))),
        "baseline_outcome_log_loss": float(-np.mean(np.log(np.clip(R["prior_true"], 1e-6, 1)))),
        "baseline_most_common_outcome": "decision",
        "share_decisions": float((R["method_true"] == 2).mean()),
        "confidence_buckets": buckets, "by_year": by_year,
        "_bouts": R[["bout_id", "year", "y", "p0", "p1", "p2", "p3", "p4", "p5", "round_hit", "round_pick", "p_round_true_method",
                     "debut", "one_side_missing_physical"]].copy(),
    }
    return out


def public_evaluation(ev: dict[str, Any] | None) -> dict[str, Any] | None:
    """The evaluation without the private (underscore) keys such as the per-bout probabilities."""
    return None if ev is None else {k: v for k, v in ev.items() if not str(k).startswith("_")}


def paired_bootstrap(Ra: pd.DataFrame, Rb: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap of B minus A over the test bouts both backtests share (``backtest(...)["_bouts"]``).

    Returns {metric: (mean difference, 2.5th percentile, 97.5th percentile)} for winner accuracy ("d_win"), winner
    log loss ("d_win_ll") and outcome log loss ("d_out_ll"), plus the number of bouts; v7 adds the method given the
    true winner - accuracy ("d_meth") and log loss ("d_meth_ll") - the decision-or-finish log loss ("d_dec_ll") and,
    on the finishes both frames score, the round log loss given the true method ("d_round_ll", with "n_round"). A
    change is worth adopting only when the interval of the log loss excludes zero (negative = B better)."""
    pc = [f"p{k}" for k in range(6)]
    rc = ["p_round_true_method"] if "p_round_true_method" in Ra and "p_round_true_method" in Rb else []
    m = Ra[["bout_id", "y"] + pc + rc].merge(Rb[["bout_id"] + pc + rc], on="bout_id", suffixes=("_a", "_b"))
    y = m["y"].to_numpy(dtype=int)
    a_won = y < 3
    idx_n = np.arange(len(y))
    side = np.where(a_won, 0, 3)

    def parts(sfx):
        P = m[[f"{c}{sfx}" for c in pc]].to_numpy(dtype=float)
        pa = P[:, :3].sum(axis=1)
        W = np.stack([P[idx_n, side + k] for k in range(3)], axis=1)
        W = W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)
        pdec = P[:, 2] + P[:, 5]
        return {"d_win": ((pa >= 0.5) == a_won).astype(float),
                "d_win_ll": -np.log(np.clip(np.where(a_won, pa, 1 - pa), 1e-6, 1)),
                "d_out_ll": -np.log(np.clip(P[idx_n, y], 1e-6, 1)),
                "d_meth": (np.argmax(W, axis=1) == y % 3).astype(float),
                "d_meth_ll": -np.log(np.clip(W[idx_n, y % 3], 1e-6, 1)),
                "d_dec_ll": -np.log(np.clip(np.where(y % 3 == 2, pdec, 1 - pdec), 1e-6, 1))}

    A_, B_ = parts("_a"), parts("_b")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), (n_boot, len(m)))
    out: dict[str, Any] = {"n": int(len(m))}
    for name in A_:
        d = B_[name] - A_[name]
        bs = d[idx].mean(axis=1)
        out[name] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    if rc:
        ra = pd.to_numeric(m["p_round_true_method_a"], errors="coerce").to_numpy(dtype=float)
        rb = pd.to_numeric(m["p_round_true_method_b"], errors="coerce").to_numpy(dtype=float)
        ok = ~np.isnan(ra) & ~np.isnan(rb)
        if ok.sum() >= 2:
            d = (-np.log(np.clip(rb[ok], 1e-9, 1))) - (-np.log(np.clip(ra[ok], 1e-9, 1)))
            ib = rng.integers(0, int(ok.sum()), (n_boot, int(ok.sum())))
            bs = d[ib].mean(axis=1)
            out["d_round_ll"] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
            out["n_round"] = int(ok.sum())
    return out


# --------------------------------------------------------------------------- stats only vs with the market
VARIANTS = ("market", "stats")
CALIBRATION_EDGES = (0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.01)


def bout_metrics(R: pd.DataFrame) -> dict[str, Any]:
    """Accuracy, log losses, method / round and calibration of a backtest's per-bout frame (``backtest()["_bouts"]``)."""
    if R is None or not len(R):
        return {"n": 0}
    P = R[[f"p{k}" for k in range(6)]].to_numpy(dtype=float)
    y = R["y"].to_numpy(dtype=int)
    a_won = y < 3
    pa = P[:, :3].sum(axis=1)
    p_win = np.where(a_won, pa, 1 - pa)
    hit = (pa >= 0.5) == a_won
    side = np.where(a_won, 0, 3)
    meth_pred = np.argmax(np.stack([P[np.arange(len(y)), side + k] for k in range(3)], axis=1), axis=1)
    conf = np.maximum(pa, 1 - pa)
    buckets, ece = [], 0.0
    for lo, hi in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            mc, acc = float(conf[m].mean()), float(hit[m].mean())
            buckets.append({"from": lo, "to": min(hi, 1.0), "n": int(m.sum()), "mean_confidence": mc, "win_accuracy": acc})
            ece += m.sum() / len(y) * abs(mc - acc)
    fin = R["round_hit"].notna().to_numpy() if "round_hit" in R else np.zeros(len(R), dtype=bool)
    out = {"n": int(len(R)), "winner_accuracy": float(hit.mean()),
           "winner_log_loss": float(-np.log(np.clip(p_win, 1e-6, 1)).mean()),
           "winner_brier": float(((pa - a_won) ** 2).mean()),
           "outcome_log_loss": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean()),
           "method_accuracy_given_winner": float((meth_pred == y % 3).mean()),
           "exact_outcome_accuracy": float((np.argmax(P, axis=1) == y).mean()),
           "calibration_error": float(ece), "confidence_buckets": buckets}
    if fin.any():
        out["round_finishes"] = int(fin.sum())
        out["round_accuracy_finishes"] = float(R.loc[fin, "round_hit"].astype(float).mean())
        out["round_log_loss_given_method"] = float(
            -np.log(np.clip(R.loc[fin, "p_round_true_method"].astype(float), 1e-9, 1)).mean())
    return out


def favourite_metrics(R: pd.DataFrame, market_p: pd.Series) -> dict[str, Any]:
    """"Pick the betting favourite" on the bouts of ``R`` with a line: accuracy (a pick'em counts half), log loss and
    Brier score of the no-vig probability."""
    p = R["bout_id"].map(market_p).to_numpy(dtype=float)
    keep = ~np.isnan(p)
    if not keep.any():
        return {"n": 0}
    p, a_won = p[keep], (R["y"].to_numpy(dtype=int) < 3)[keep]
    hit = np.where(p == 0.5, 0.5, ((p > 0.5) == a_won).astype(float))
    return {"n": int(keep.sum()), "winner_accuracy": float(hit.mean()),
            "winner_log_loss": float(-np.log(np.clip(np.where(a_won, p, 1 - p), 1e-6, 1)).mean()),
            "winner_brier": float(((p - a_won) ** 2).mean()), "pickems": int((p == 0.5).sum())}


def _ci(t: tuple[float, float, float]) -> dict[str, float]:
    return {"mean": t[0], "lo": t[1], "hi": t[2]}


def compare_variants(D: pd.DataFrame, R_stats: pd.DataFrame, R_market: pd.DataFrame,
                     n_boot: int = 2000) -> dict[str, Any]:
    """Stats-only vs with-market backtests on identical bouts: metrics overall, on bouts with a betting line and on
    bouts without, "pick the favourite" on bouts with a line, the default (market where a line exists, else stats),
    paired bootstraps of with-market minus stats-only, and the adoption decision (``adopt_market``).

    Adopt the market variant as the default only when, on bouts with a line, its winner log loss improves with a 95%
    interval excluding zero and its outcome log loss is not significantly worse, and, on bouts without a line, neither
    log loss is significantly worse."""
    common = sorted(set(R_stats["bout_id"]) & set(R_market["bout_id"]))
    Rs = R_stats.set_index("bout_id").loc[common].reset_index()
    Rm = R_market.set_index("bout_id").loc[common].reset_index()
    mp = D.drop_duplicates("bout_id").set_index("bout_id")["market_p_a"] if "market_p_a" in D else pd.Series(dtype=float)
    line = Rs["bout_id"].map(mp).notna().to_numpy()
    Rd = Rs.copy()
    pc = [f"p{k}" for k in range(6)]
    Rd.loc[line, pc + ["round_hit", "round_pick", "p_round_true_method"]] = \
        Rm.loc[line, pc + ["round_hit", "round_pick", "p_round_true_method"]].to_numpy()
    out: dict[str, Any] = {"n_bouts": len(common), "n_with_line": int(line.sum()), "n_without_line": int((~line).sum()),
                           "first_line": str(D.loc[D["market_p_a"].notna(), "date"].min()) if line.any() else None}
    for key, mask in (("overall", np.ones(len(common), dtype=bool)), ("with_line", line), ("without_line", ~line)):
        sec = {"stats": bout_metrics(Rs[mask]), "market": bout_metrics(Rm[mask])}
        if key != "without_line":
            sec["favourite"] = favourite_metrics(Rs[mask], mp)
        if key == "overall":
            sec["default"] = bout_metrics(Rd)
        if mask.sum() >= 2:
            bs = paired_bootstrap(Rs[mask], Rm[mask], n_boot=n_boot)
            sec["market_minus_stats"] = {k: _ci(bs[k]) for k in ("d_win", "d_win_ll", "d_out_ll")}
        out[key] = sec
    wl, nl = out["with_line"].get("market_minus_stats"), out["without_line"].get("market_minus_stats")
    out["adopt_market"] = bool(wl and wl["d_win_ll"]["hi"] < 0 and wl["d_out_ll"]["lo"] <= 0
                               and (nl is None or (nl["d_win_ll"]["lo"] <= 0 and nl["d_out_ll"]["lo"] <= 0)))
    out["rule"] = ("with-market is the default when, on bouts with a line, its winner log loss improves (95% interval "
                   "below zero) and its outcome log loss is not significantly worse, and it is not significantly worse "
                   "on bouts without a line")
    return out


# --------------------------------------------------------------------------- training + serving
def _path():
    return get_settings().models_dir / "fight_picks.joblib"


def train(progress: Callable[[float, str], None] | None = None, with_backtest: bool = True) -> dict[str, Any]:
    """Fit both variants (stats only and with the betting market) on the same bouts and store them in one bundle.

    Bundle keys: ``model`` / ``evaluation`` / ``backtest_bouts`` are the stats-only model (what ``load()`` users such
    as the simulator and the track record always read); ``market_model`` / ``market_evaluation`` /
    ``market_backtest_bouts`` the with-market one; ``variants`` the comparison (``compare_variants``) and
    ``default_variant`` ("market" or "stats") the variant shown by default on bouts with a line."""
    import joblib

    from .features.builder import FeatureContext

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    ctx = FeatureContext()
    progress(0.05, "Fight-pick training data")
    D = training_data(ctx)
    old = load()
    if not with_backtest and (old is None or old.get("feature_signature") != feature_signature()):
        with_backtest = True      # the features changed: the stored accuracy no longer describes this model
    if with_backtest:
        ev = backtest(D, lambda p, m: progress(0.1 + 0.35 * p, m))
        ev_m = backtest(D, lambda p, m: progress(0.45 + 0.35 * p, m + " (with betting market)"), market=True)
        evaluation, per_bout = public_evaluation(ev), ev.get("_bouts")
        evaluation_m, per_bout_m = public_evaluation(ev_m), ev_m.get("_bouts")
        variants = compare_variants(D, per_bout, per_bout_m) if per_bout is not None and per_bout_m is not None else None
    else:
        old = old or {}
        evaluation, per_bout = old.get("evaluation"), old.get("backtest_bouts")
        evaluation_m, per_bout_m, variants = old.get("market_evaluation"), old.get("market_backtest_bouts"), old.get("variants")
    progress(0.85, "Fitting the final fight-pick models")
    model = FightPickModel().fit(D)
    market_model = FightPickModel(market=True).fit(D)
    default = "market" if (variants or {}).get("adopt_market") else "stats"
    # the per-bout backtest probabilities stay in the model file (for paired comparisons), out of the exported JSON
    bundle = {"model": model, "evaluation": evaluation, "backtest_bouts": per_bout,
              "market_model": market_model, "market_evaluation": evaluation_m, "market_backtest_bouts": per_bout_m,
              "variants": variants, "default_variant": default, "trained_at": db.utcnow_iso(),
              "n_bouts": int(len(D)), "n_bouts_with_line": int(D["has_market"].sum()) if "has_market" in D else 0,
              "data_until": str(D["date"].max()), "feature_signature": feature_signature()}
    get_settings().models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, _path())
    progress(1.0, f"Fight-pick models trained on {len(D)} bouts (default: {default})")
    return {"n_bouts": int(len(D)), "evaluation": evaluation, "market_evaluation": evaluation_m,
            "variants": variants, "default_variant": default}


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


_EXTRAS: dict[int, Extras] = {}
_RATINGS: dict[int, "Ratings"] = {}


def _live_ratings(ctx) -> "Ratings":
    key = id(ctx)
    if key not in _RATINGS:
        _RATINGS.clear()
        _RATINGS[key] = Ratings(ctx)
    return _RATINGS[key]


def _live_extras(ctx) -> Extras:
    key = id(ctx)
    if key not in _EXTRAS:
        _EXTRAS.clear()
        _EXTRAS[key] = Extras(ctx)
    return _EXTRAS[key]


_SEQ: dict[int, tuple["CareerStats", "Replacements"]] = {}
_PACE: dict[int, "PaceStats"] = {}


def _live_sequential(ctx) -> tuple["CareerStats", "Replacements"]:
    key = id(ctx)
    if key not in _SEQ:
        _SEQ.clear()
        _SEQ[key] = (CareerStats(ctx), Replacements(ctx))
    return _SEQ[key]


def _live_pace(ctx) -> "PaceStats":
    key = id(ctx)
    if key not in _PACE:
        _PACE.clear()
        _PACE[key] = PaceStats(ctx)
    return _PACE[key]


_OM: dict[int, "_odds_memory.OddsMemory"] = {}


def _live_rating(ctx) -> "_odds_memory.OddsMemory":
    key = id(ctx)
    if key not in _OM:
        _OM.clear()
        _OM[key] = _odds_memory.OddsMemory(_market_lines())
    return _OM[key]


_V8: dict[int, tuple] = {}


def _live_v8(ctx) -> tuple["_styles.StyleStats", "_scorecards.CardStats"]:
    key = id(ctx)
    if key not in _V8:
        _V8.clear()
        _V8[key] = (_styles.StyleStats(ctx), _scorecards.CardStats(ctx))
    return _V8[key]


def fm_current(fighter_ids, when: str) -> dict:
    """FightMatrix ratings fighters carry into a bout after ``when`` (``fightmatrix.current_ratings``)."""
    try:
        from .sources import fightmatrix

        return fightmatrix.current_ratings(fighter_ids, when)
    except Exception:
        return {}


def _upcoming_fm(event_id: str | None, fighter_ids=(), when: str | None = None) -> dict:
    """FightMatrix values of an upcoming card's fighters (``fightmatrix.upcoming_ranks``); empty without."""
    try:
        from .sources import fightmatrix

        return fightmatrix.upcoming_ranks(event_id or "", fighter_ids, when)
    except Exception:
        return {}


def bout_format(weight_class: str | None, f1: str | None, f2: str | None, is_main_event: bool,
                champions: dict[str, dict[str, str | None]]) -> tuple[float, float]:
    """(title fight, scheduled rounds) of an announced bout.

    A title fight whenever the current undisputed or interim champion of the bout's division is in it (co-main
    title fights included); 5 rounds for title fights and main events, otherwise 3. When the division is unknown
    (catchweight, not stated) only a main event with a champion in it counts as a title fight."""
    ids = {f for f in (f1, f2) if f}
    if weight_class in champions:
        holders = {v for v in (champions[weight_class].get("undisputed"), champions[weight_class].get("interim")) if v}
        title = bool(ids & holders)
    else:
        holders = {v for d in champions.values() for v in (d.get("undisputed"), d.get("interim")) if v}
        title = bool(ids & holders) and bool(is_main_event)
    return float(title), 5.0 if (title or is_main_event) else 3.0


def _upcoming_line(event_id: str | None, f1: str | None, f2: str | None) -> tuple[str | None, float] | None:
    """The latest pre-fight line of an announced bout (``espn_odds.upcoming_line``); None without one."""
    if not (event_id and f1 and f2):
        return None
    try:
        from .sources import espn_odds

        return espn_odds.upcoming_line(event_id, f1, f2)
    except Exception as exc:
        log.info("betting line for %s unavailable: %s", event_id, exc)
        return None


def _upcoming_props(event_id: str | None, f1: str | None, f2: str | None) -> dict | None:
    """The latest total-rounds / method / opening lines of an announced bout (``espn_odds.upcoming_props``)."""
    if not (event_id and f1 and f2):
        return None
    try:
        from .sources import espn_odds

        return espn_odds.upcoming_props(event_id, f1, f2)
    except Exception as exc:
        log.info("total-rounds / method lines for %s unavailable: %s", event_id, exc)
        return None


def _variant_predictions(model: "FightPickModel", X: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame, card: list[dict],
                         rounds: list[float], nm_a: list[str], nm_b: list[str], names_a: list[str],
                         names_b: list[str]) -> list[dict[str, Any]]:
    """One model's prediction per bout: p_fighter1_wins, pick, outcomes, p_decision / p_ko / p_sub, finish_by_round
    and why (the keys a variant carries in the picks payload)."""
    P = model.outcome_proba(X)
    R_ko = model.round_proba(X, 0.0, np.array(rounds))
    R_sub = model.round_proba(X, 1.0, np.array(rounds))
    try:
        why = explain_picks(model, X, A, B, nm_a, nm_b, [float(P[i][:3].sum()) >= 0.5 for i in range(len(card))])
    except Exception as exc:      # explanations are a bonus: never lose the picks over them
        log.warning("fight-pick explanations failed: %s", exc)
        why = [None] * len(card)
    out = []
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
        rounds_dist = {str(k + 1): float((p[0] + p[3]) * R_ko[i][k] + (p[1] + p[4]) * R_sub[i][k])
                       for k in range(int(rounds[i]))}
        out.append({
            "p_fighter1_wins": pa,
            "why": why[i],
            "pick": {"winner": names_a[i] if a_pick else names_b[i], "winner_id": r["fighter1_id"] if a_pick else r["fighter2_id"],
                     "p_win": pa if a_pick else 1 - pa, "method": METHOD_LABEL[meth_key], "p_method": float(wp[meth]),
                     "p_method_given_win": float(wp[meth] / max(wp.sum(), 1e-9)), "round": finish_round},
            "outcomes": {c: float(p[j]) for j, c in enumerate(CLASSES)},
            "p_decision": float(p[2] + p[5]), "p_ko": float(p[0] + p[3]), "p_sub": float(p[1] + p[4]),
            "finish_by_round": rounds_dist,
        })
    return out


def predict_card(event: dict) -> dict[str, Any]:
    """Picks for every announced bout of an upcoming event."""
    from .features.builder import FeatureContext   # noqa: F401
    from .predict import live_context

    bundle = load()
    if bundle is None:
        return {"available": False, "message": "The fight-pick model has not been trained yet."}
    if bundle.get("feature_signature") != feature_signature():
        return {"available": False, "message": "The fight-pick model is being retrained with new features."}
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
    extras = _live_extras(ctx)
    wcs = [r["weight_class"] for r in card]
    A = _side(st, ids_a, when, phys, dob, extras, ids_b, event.get("country"), wcs)
    B = _side(st, ids_b, when, phys, dob, extras, ids_a, event.get("country"), wcs)
    ratings = _live_ratings(ctx)
    career, repl = _live_sequential(ctx)
    pace = _live_pace(ctx)
    replacement = repl.live(event, card)
    style, cards = _live_v8(ctx)
    fm_up = _upcoming_fm(event.get("event_id"), ids_a + ids_b, when)
    wl = [DIV_WEIGHT.get((w or "").replace("Women's ", ""), math.nan) for w in wcs]
    for frame, ids_ in ((A, ids_a), (B, ids_b)):
        _attach_sequential(frame, ids_, when, ratings, career, pace=pace)
        _attach_rating(frame, ids_, when, _live_rating(ctx))
        _attach_v8(frame, ids_, when, style, cards, [fm_up.get(f) if f else None for f in ids_], wl)
        frame["repl"] = [float(rp == f) if f else math.nan for f, (rp, _) in zip(ids_, replacement)]
        frame["repl_days"] = [d if f and rp == f else math.nan for f, (rp, d) in zip(ids_, replacement)]
        frame["short_notice"] = short_notice(frame["repl"], frame["repl_days"])
    try:
        champs = ctx.champs.state_at(when, ctx.ranks.at(when))
    except Exception:
        champs = {}
    rounds, ctx_rows = [], []
    for r in card:
        title, rd = bout_format(r["weight_class"], r["fighter1_id"], r["fighter2_id"], bool(r["is_main_event"]), champs)
        rounds.append(rd)
        ctx_rows.append(_context(r["weight_class"], rd, title, float("Women" in (r["weight_class"] or "")),
                                 event.get("city"), event.get("event_type"), when, event.get("country"),
                                 event.get("venue")))
    crowd = [c["crowd"] for c in ctx_rows]
    A["home_crowd"], B["home_crowd"] = home_crowd(A["home"], crowd), home_crowd(B["home"], crowd)
    db_names = {r["fighter_id"]: r["name"] for r in db.query(
        "SELECT fighter_id, name FROM fighters WHERE fighter_id IN (%s)" % ",".join("?" * len(ids_a + ids_b)),
        tuple(ids_a + ids_b))} if ids_a else {}
    lines = [_upcoming_line(event.get("event_id"), r["fighter1_id"], r["fighter2_id"]) for r in card]
    mk = [market_p_a(ln, r["fighter1_id"], r["fighter2_id"]) for ln, r in zip(lines, card)]
    pc = prop_columns([_upcoming_props(event.get("event_id"), r["fighter1_id"], r["fighter2_id"]) for r in card],
                      ids_a, ids_b, rounds)
    X = pair_matrix(A, B, ctx_rows, mk, pc)
    has_line = [not math.isnan(v) for v in mk]
    market_model: FightPickModel | None = bundle.get("market_model")
    # both versions are always predicted (and logged), whichever one is published: the default is the version with the
    # better live record (versions.py), which can only be known if both keep being scored
    from . import versions as _versions

    default = _versions.default_version()
    use_market = market_model is not None and default == "market"
    nm_a = [ctx.names.get(r["fighter1_id"], r["fighter1_name"]) if r["fighter1_id"] else r["fighter1_name"] for r in card]
    nm_b = [ctx.names.get(r["fighter2_id"], r["fighter2_name"]) if r["fighter2_id"] else r["fighter2_name"] for r in card]
    # the name always comes from the fighter id the prediction used (a card row's text can disagree with its
    # resolved ids, e.g. a late replacement where the source listed the names in the other order)
    names_a = [(ctx.names.get(r["fighter1_id"]) or db_names.get(r["fighter1_id"]) or r["fighter1_name"]) if r["fighter1_id"]
               else r["fighter1_name"] for r in card]
    names_b = [(ctx.names.get(r["fighter2_id"]) or db_names.get(r["fighter2_id"]) or r["fighter2_name"]) if r["fighter2_id"]
               else r["fighter2_name"] for r in card]
    stats_pred = _variant_predictions(model, X, A, B, card, rounds, nm_a, nm_b, names_a, names_b)
    market_pred = (_variant_predictions(market_model, X, A, B, card, rounds, nm_a, nm_b, names_a, names_b)
                   if market_model is not None and any(has_line) else None)

    def pre_txt(fid):
        pr = extras.pre.get(fid) if fid else None
        if not pr or not pr["n_fights"]:
            return None
        txt = f"{pr['wins']}-{pr['losses']}" + (f"-{pr['draws']}" if pr["draws"] else "")
        return {"record": txt, "finishes": int(pr["ko_wins"] + pr["sub_wins"])}

    bouts = []
    for i, r in enumerate(card):
        name_a, name_b = names_a[i], names_b[i]
        odds_pred = market_pred[i] if market_pred is not None and has_line[i] else None
        variant = "market" if use_market and odds_pred is not None else "stats"
        top = odds_pred if variant == "market" else stats_pred[i]
        fav = (name_a if mk[i] > 0.5 else name_b) if has_line[i] and mk[i] != 0.5 else None
        bouts.append({
            "bout_order": r["bout_order"], "is_main_event": bool(r["is_main_event"]), "weight_class": r["weight_class"],
            "scheduled_rounds": int(rounds[i]), "title_fight": bool(ctx_rows[i]["title"]),
            "fighter1": {"fighter_id": r["fighter1_id"], "name": name_a, "elo": None if math.isnan(A["elo"][i]) else round(float(A["elo"][i]), 1),
                         "ufc_fights": int(A["n_fights"][i]) if not math.isnan(A["n_fights"][i]) else 0,
                         "pre_ufc": pre_txt(r["fighter1_id"])},
            "fighter2": {"fighter_id": r["fighter2_id"], "name": name_b, "elo": None if math.isnan(B["elo"][i]) else round(float(B["elo"][i]), 1),
                         "ufc_fights": int(B["n_fights"][i]) if not math.isnan(B["n_fights"][i]) else 0,
                         "pre_ufc": pre_txt(r["fighter2_id"])},
            # the published version's prediction (with betting odds on bouts with a line when that is the default, else
            # stats only), then both versions (with_odds: None without a betting line)
            **top,
            "variant": variant, "default_version": "market" if use_market else "stats",
            "stats_only": stats_pred[i],
            "with_odds": odds_pred,
            # who the favourite is, nothing else: no prices, probabilities or bookmakers in the exported picks
            "market": {"available": bool(has_line[i]), "favourite": fav},
            "debut": [n for n, f, k in ((name_a, r["fighter1_id"], A["n_fights"][i]), (name_b, r["fighter2_id"], B["n_fights"][i]))
                      if f is None or k == 0],
        })
    n_line = int(sum(has_line))
    from .model_names import label

    lab = label("fight")
    variants = {"default": "market" if use_market and n_line else "stats",
                "market_name": f"{lab} (with betting odds)", "stats_name": f"{lab} (stats only)",
                "with_line": n_line if market_model is not None else 0, **{k: v for k, v in _versions.public_state().items()
                                                                          if k != "default"}}
    return {"available": True, "event": {"event_id": event.get("event_id"), "name": event["name"], "date": event["date"]},
            "bouts": bouts, "model": {"trained_at": bundle["trained_at"], "n_bouts": bundle["n_bouts"],
                                      "data_until": bundle["data_until"]},
            "variants": variants,
            # backtests of both variants (the top-level one stays the stats-only model's, as before v5)
            "evaluation": public_evaluation(bundle.get("evaluation")),
            "evaluation_market": public_evaluation(bundle.get("market_evaluation")), "disclaimer": DISCLAIMER,
            "method": ("Gradient-boosted trees blended with a logistic regression, trained on every decisive UFC bout "
                       "since 2005 with point-in-time features of both fighters (Elo, record, finishing and "
                       "being-finished history, striking and grappling rates, control time, where the strikes land, "
                       "knockdowns absorbed, recent form, late-round output, average fight time, official rank, age, "
                       "reach, height, stance, layoff, home country / region, weight-class moves, previous wins over "
                       "the opponent, short-notice replacements, a rating that also counts fights outside the UFC) and "
                       "the bout context (3 or 5 rounds, title fight, division). The chance to win also reads a rating "
                       "from earlier fights: who won, how one-sided they were and who was favoured going into them. It "
                       "looks at the betting odds of a fighter's past fights, never those of the fight being picked, "
                       "and both versions of the picks use it. Missing reach / height / stance count as typical for the division. The pick is the "
                       "more likely winner; method and round are the most likely for that winner (the round from how "
                       "often finishes by that method came in each round over the last 10 years, adjusted for how "
                       "early both fighters have finished and been finished, their pace, durability, age and "
                       "division - round 1 stays the most likely round for almost every finish). Debuting fighters "
                       "have no UFC history, so their picks are weaker." + (
                           (" On bouts with a betting line the default picks also use who the betting market favours "
                            "and by how much (a second model trained the same way, with the market's pre-fight view "
                            "as one more input), and, where the market also prices how long the fight lasts and how "
                            "it ends, its view of the method; the stats-only picks never see the odds of the fight they pick."
                            if variants["default"] == "market" else
                            " The default picks never see the odds of the fight they pick. A second version, with betting "
                            "odds, also uses who the market favours in that fight and by how much; the switch above "
                            "the picks shows it.")
                           + " " + _versions.RULE if variants["with_line"] else ""))}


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


__all__ = ["train", "load", "predict_card", "upcoming_picks", "backtest", "paired_bootstrap", "training_data",
           "bout_format", "DISCLAIMER", "json"]
