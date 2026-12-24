"""MatchCast: each UFC fighter's most likely NEXT OPPONENT.

Problem
-------
For a fighter F who is not booked, at a prediction date T, every plausible opponent X is scored and the scores are
turned into a distribution over the candidates plus an explicit "other" outcome (a UFC debutant, a fighter outside
the candidate rules, a returning veteran ...):

    P(X | F, T) = exp(s_X / tau) / (exp(c) + sum_k exp(s_k / tau)),   P(other) = exp(c) / (same denominator)

This is the discrete-choice formulation of the headliner model (CardCast, ``docs/METHODOLOGY.md`` section 2) with
one choice set per (fighter, date) instead of per event. The score ``s`` comes from a conditional logit, a LightGBM row
model or the weighted average of the two (whichever has the lowest out-of-sample log loss) and ``tau`` / ``c`` from the
shared ``SoftmaxCalibrator`` fitted on a held-out year.

Candidates (same rules in the backtest and live)
-----------------------------------------------
* in the candidate pool of ``FeatureContext.pool`` (a UFC bout in the last 3 years, or ranked / champion);
* same division as F or an adjacent weight class of the same gender (moves up / down);
* still on the UFC roster at T (point-in-time roster revisions) and not booked at T: listed with another opponent in
  the roster's "next fight" notes or the rankings' "next fight" column; live also every fighter on an announced card
  (``scheduled_bouts``); in the backtest also every fighter whose real next bout took place within
  ``BOOKED_PROXY_DAYS`` of T (those cards were announced by then - the headliner model's booking proxy);
* plausibly active: a UFC bout in the last ``ACTIVE_DAYS`` days, or ranked / champion.

Examples (backtest)
-------------------
Every UFC bout since 2011 gives two examples (one per fighter). T = the earlier of (the first point-in-time listing of
the pairing in the roster notes / rankings column, minus a day) and (bout date - ``HORIZON_DAYS``). Examples where F
fought again between T and the bout (short-notice turnaround), where F was already listed against someone else at T,
or where the pairing was public more than ``MAX_LEAD_DAYS`` early are left out and counted. Every feature uses only
data published before T (``FeatureContext`` / ``history.state_at`` guarantees, the roster and rankings revisions in
force at T).
"""
from __future__ import annotations

import bisect
import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from .config import get_settings
from .ingest import normalize as N
from .ingest.normalize import DIVISION_INDEX, WOMEN_DIVISIONS, country_region
from .logging_setup import get_logger

log = get_logger("matchcast")

MODEL_VERSION = 3            # internal version -> public "MatchCast 2.0" (model_names.py); 2: cancelled pairings,
                             # title eliminators; 3: FightMatrix closeness, rivals, averaged scorers, headlines
HORIZON_DAYS = 60            # predictions are made at least this many days before the bout
MAX_LEAD_DAYS = 240          # pairings public earlier than this before the bout are left out of the backtest
BOOKED_PROXY_DAYS = 56       # backtest: a real bout within this many days of T was already announced at T
ACTIVE_DAYS = 730            # candidates: a UFC bout within 2 years (or ranked / champion)
NOTE_MAX_AGE_DAYS = 45       # roster revision older than this at T -> its notes are not used
# "Upcoming event in the fighter's country": cards held 0-45 days after T. Cards that close are public (with their
# venue) at T, and the window ends before the bout being predicted (>= HORIZON_DAYS away), so the feature never sees
# the real bout's card. The event schedule has no announcement dates, so this is the one input that is not taken
# from a dated revision.
HOME_WINDOW = (0, 45)
TRAIN_START = "2011-01-01"
FIRST_TEST_YEAR = 2015
NEG_SAMPLE = 40              # alternatives sampled per training choice set (uniform: consistent for the logit)
TOP_N = 10
UNRANKED = 20.0
CALL_MIN_DAYS = 60           # a "called it" needs the #1 prediction this many days before the bout was announced
KINDS = ("clogit", "lgbm", "blend")
BLEND = (("lgbm", 0.7), ("clogit", 0.3))      # "blend": each scorer over its calibration temperature, weighted
DEFAULT_KIND = "blend"       # scorer used when no backtest has chosen one yet
RIVAL_ELO, RIVAL_DAYS, RIVAL_FM = 40.0, 60.0, 80.0    # how fast an alternative stops being "close" (see x_rivals)

FEATURES = [
    # rankings and the title picture
    "f_rank", "x_rank", "rank_gap", "rank_diff", "both_ranked", "x_ranked", "f_ranked", "x_top5",
    "f_champ", "x_champ", "title_pair", "x_queue", "f_queue", "queue_gap",
    # ratings
    "elo_diff", "elo_gap", "elo_rank_gap", "glicko_gap", "x_elo",
    # form
    "f_win_streak", "x_win_streak", "f_loss_streak", "x_loss_streak", "both_won_last", "both_lost_last",
    "same_last_result", "x_wins_last5",
    # activity / expected return
    "f_days_since", "x_days_since", "layoff_gap", "x_layoff_ideal", "x_layoff_long", "x_fights_2y", "x_setback",
    # quality of recent opposition
    "f_opp_elo5", "x_opp_elo5", "opp_quality_gap",
    # history between the two
    "prior_meetings", "f_won_meetings", "x_won_meetings", "days_since_meeting", "last_meeting_inconclusive",
    "last_meeting_title",
    # next-fight notes (rankings column / roster notes): booked against each other before, bout fell through
    "nf_listed_before", "nf_days_since_listed",
    # geography
    "same_nationality", "same_region", "home_event_both", "x_home_event",
    # popularity
    "f_pv", "x_pv", "pv_gap",
    # MatchCast 1.5: booked before and the bout fell through (event articles), title-eliminator winner vs champion
    "cancel_before", "cancel_days_since", "cancel_main",
    "f_won_elim", "x_won_elim", "elim_title_pair",
    # common opponents
    "common_recent_opps", "x_beat_f_conqueror", "x_lost_to_f_victim", "x_last_opp_common",
    # prospect vs veteran
    "f_n_fights", "x_n_fights", "n_fights_gap", "tenure_gap", "age_gap", "both_prospects", "prospect_vs_vet",
    "x_main_events", "main_events_gap",
    # division
    "same_division", "x_heavier", "x_lighter",
    # MatchCast 2.0: FightMatrix rating / division rank (all of MMA, after the last card before T) and how many
    # candidates are about as good and as rested as X (more rivals = less likely that it is X)
    "fm_elo_gap", "fm_x_elo", "fm_rank_gap", "fm_x_rank", "x_rivals", "x_rivals_fm",
]
# Carried next to FEATURES but not read by the scorers: 1 when a booking headline names both fighters
# (sources/news.py). The headlines are dense only since 2025, too short for the scorers to learn from, so they enter as
# one weight fitted on the calibration year (``MatchCastModel.news_w``).
SIGNALS = ["nw_booking"]
NEWS_MIN_PAIRS = 25          # flagged pairs needed in the calibration year, else weight 0
NEWS_MAX_W, NEWS_L2 = 4.0, 0.002

# Feature groups added in MatchCast 1.5 (ablation in docs/METHODOLOGY.md section 12). Also tested and left out:
# Wikidata regional ties of both fighters to cards held 0-45 days ahead (worse log loss) and all-language pageviews
# (not testable yet: the pageview backfill had not reached the 95% coverage gate).
ADOPTED_1_5_GROUPS = {
    "cancelled_pairing": ["cancel_before", "cancel_days_since", "cancel_main"],
    "title_eliminator": ["f_won_elim", "x_won_elim", "elim_title_pair"],
}
# Batch-3 candidates (features/promo_signals.py, sources/contract_status.py; docs/METHODOLOGY.md section 12):
# promotional push (fight-night bonuses incl. the 2026 $25k finish bonus), dated social-media follower counts, UFC
# contract status. None helped in the rolling backtest, so the model does not use them: pair_features computes every
# column of CANDIDATE_FEATURES and returns only FEATURES (set FEATURES[:] = CANDIDATE_FEATURES to re-measure).
NEW_FEATURE_GROUPS = {
    "promo_push": ["f_bonus_2y", "x_bonus_2y", "x_bonus_per_fight", "both_bonus_2y"],
    "social_followers": ["f_followers", "x_followers", "followers_gap"],
    "contract_status": ["f_contract_last", "x_contract_last", "x_contract_resigned"],
    # batch 4d: fighting styles (styles.py profiles as of T; definitions in ``style_pair_columns``). Measured in the
    # same rolling backtest: every group raised the LightGBM log loss and lowered top-1 / top-5 - not adopted
    "style_distance": ["sty_dist", "sty_same_label", "sty_unknown_n"],
    "style_pairing": ["sty_mixed", "sty_both_grapplers", "sty_grap_vs_strk", "sty_grapple_gap"],
    "style_volume": ["sty_pace", "sty_pace_gap", "x_sty_att_pm"],
    "style_past_opp": ["sty_opp_hist_dist", "sty_opp_hist_label"],
}
STYLE_GROUPS = ("style_distance", "style_pairing", "style_volume", "style_past_opp")
# core style axes of the distances (z-scored over the fighters of the frame at T that have a profile)
STYLE_CORE = ["sty_att_pm", "sty_out_share", "sty_td_att15", "sty_ctrl_frac", "sty_sub15", "sty_dist_share"]
STYLE_MIN_AXES = 4           # a distance needs at least this many core axes known on both sides
STYLE_PAST_OPPS = 5          # F's last N opponents for the "candidate vs past opponents" columns
STYLE_STRIKERS = ("striker", "pressure striker", "counter striker")      # as bonuscast.STRIKER_LABELS
STYLE_GRAPPLERS = ("wrestler", "submission grappler")
CANDIDATE_FEATURES = FEATURES + [c for g in NEW_FEATURE_GROUPS.values() for c in g if c not in FEATURES]

DISCLAIMER = ("MatchCast estimates who each fighter is most likely to face next from rankings, ratings, form, "
              "activity, history and news notes. The UFC books fights for many reasons it does not publish "
              "(injuries, contracts, promotion), so these are probabilities, not reports.")


# =============================================================================================== listings
_RESULT_RE = re.compile(r"^\s*(win|loss|draw|nc|no contest|w|l)\b", re.I)
_EVENT_WORD = re.compile(r"\bUFC\b|\bTUF\b|Ultimate Fighter|Noche|Fight Night", re.I)
_SPLIT = re.compile(r"\s+[-–—]\s*|\s*[-–—]\s+")
_PLACEHOLDER = re.compile(r"^(tba|tbd|tbc|unknown|opponent tba|vacant|n/?a)$", re.I)


def parse_next_fight_note(note: str | None) -> tuple[str, str | None] | None:
    """('next' | 'withdrawal', opponent name or None) for a roster status note announcing a bout; None otherwise.

    'UFC 300 (Las Vegas) - Aleksandar Rakić' -> ('next', 'Aleksandar Rakić'); results ('Win - UFC 297 ...') and
    injury / suspension notes without an event are not bookings. Withdrawal notes ('(Jan 11, 2024) - Injury - Out of
    UFC 300 - X') name a bout that was booked and fell through."""
    if not note or not isinstance(note, str):
        return None
    from .withdrawals import parse_note

    w = parse_note(note)
    if w is not None:
        return ("withdrawal", _clean_opponent(w.get("opponent")))
    if _RESULT_RE.match(note):
        return None
    parts = [p.strip() for p in _SPLIT.split(note) if p and p.strip()]
    if len(parts) < 2 or not _EVENT_WORD.search(parts[0]):
        return None
    return ("next", _clean_opponent(parts[-1]))


def _clean_opponent(name: str | None) -> str | None:
    if not name:
        return None
    s = re.sub(r"\([^)]*\)|\[[^]]*\]", "", name).strip(" .;,")
    s = s.split("/")[0].strip()
    if not s or _PLACEHOLDER.match(s) or _EVENT_WORD.search(s) or len(s) > 50 or any(ch.isdigit() for ch in s):
        return None
    return s


class Listings:
    """Point-in-time "next fight" listings: the roster notes (2017+) and the rankings' next-fight column (2020+).

    * ``pair_dates[frozenset(F, X)]`` - sorted dates from which a listing of F vs X was public;
    * ``booked_at(T)`` - fighter -> listed opponent (None = booked, opponent unknown) in force at T."""

    def __init__(self, ctx, resolve: Callable[[str, str], str | None] | None = None):
        self.ctx = ctx
        self.pair_dates: dict[frozenset, list[str]] = defaultdict(list)
        self.by_fighter: dict[str, set[str]] = defaultdict(set)
        self._roster: list[tuple[str, str, dict[str, str | None]]] = []   # (snapshot_date, visible_from, F -> X)
        resolve = resolve or _name_resolver()
        self._rev = {d: ts for d, ts, _ in getattr(ctx.roster, "snaps", [])}
        try:
            rows = db.query("SELECT snapshot_date, fighter_id, status_note FROM roster_history WHERE status_note IS NOT NULL")
        except Exception:
            rows = []
        parsed: dict[str, tuple | None] = {}
        by_snap: dict[str, dict[str, str | None]] = defaultdict(dict)
        for r in rows:
            note = r["status_note"]
            if note not in parsed:
                parsed[note] = parse_next_fight_note(note)
            p = parsed[note]
            if p is None:
                continue
            kind, opp_name = p
            opp = resolve(opp_name, r["snapshot_date"]) if opp_name else None
            if opp == r["fighter_id"]:
                opp = None
            if kind == "next":
                by_snap[r["snapshot_date"]][r["fighter_id"]] = opp
            if opp:
                self._add(r["fighter_id"], opp, self._visible(r["snapshot_date"]))
        for s_date, rev_ts, _ in getattr(ctx.roster, "snaps", []):
            vis = max(s_date, _next_day(rev_ts[:10])) if rev_ts else s_date
            self._roster.append((s_date, vis, by_snap.get(s_date, {})))
        self._roster.sort(key=lambda t: t[1])
        self._roster_vis = [t[1] for t in self._roster]
        for s in ctx.ranks.snaps:
            vis = _next_day(s.published_date)
            for f, x in s.next_fight_opponent.items():
                if x and x != f:
                    self._add(f, x, vis)
        for k in self.pair_dates:
            self.pair_dates[k].sort()

    def _visible(self, snapshot_date: str) -> str:
        """First day a roster revision's notes may be used (RosterHistory.at: revision published before the cutoff)."""
        ts = self._rev.get(snapshot_date)
        return max(snapshot_date, _next_day(ts[:10])) if ts else snapshot_date

    def _add(self, f: str, x: str, when: str) -> None:
        self.pair_dates[frozenset((f, x))].append(when)
        self.by_fighter[f].add(x)
        self.by_fighter[x].add(f)

    def first_listed(self, f: str, x: str, after: str | None, until: str) -> str | None:
        """First date in (after, until] from which the pairing was listed."""
        ds = self.pair_dates.get(frozenset((f, x)))
        if not ds:
            return None
        i = bisect.bisect_right(ds, after) if after else 0
        return ds[i] if i < len(ds) and ds[i] <= until else None

    def listed_before(self, f: str, x: str, since: str | None, cutoff: str) -> str | None:
        """First listing date in [since, cutoff) (strictly before the cutoff), or None."""
        ds = self.pair_dates.get(frozenset((f, x)))
        if not ds:
            return None
        i = bisect.bisect_left(ds, since) if since else 0
        return ds[i] if i < len(ds) and ds[i] < cutoff else None

    def booked_at(self, cutoff: str, last_bout: Callable[[str, str], tuple[str | None, str | None]]) -> dict[str, str | None]:
        """Fighters listed with an upcoming bout at ``cutoff`` (roster notes + rankings column), stale listings
        (the fighter has fought since the revision, or the listed opponent is the one they last fought) dropped."""
        out: dict[str, str | None] = {}
        i = bisect.bisect_right(self._roster_vis, cutoff) - 1
        if i >= 0:
            s_date, vis, notes = self._roster[i]
            if vis <= cutoff and (pd.Timestamp(cutoff) - pd.Timestamp(s_date)).days <= NOTE_MAX_AGE_DAYS:
                for f, x in notes.items():
                    d, o = last_bout(f, cutoff)
                    if d is not None and (d >= s_date or (x is not None and o == x)):
                        continue
                    out[f] = x
        snap = self.ctx.ranks.at(cutoff)
        if snap is not None and snap.next_fight:
            res = self.ctx.ranks.events
            for f, text in snap.next_fight.items():
                ev = snap.next_fight_event.get(f)
                ev_date = res.date_of(ev) if (res is not None and ev) else None
                if ev_date is not None and ev_date < cutoff:
                    continue
                d, o = last_bout(f, cutoff)
                x = snap.next_fight_opponent.get(f)
                if d is not None and (d >= snap.published_date or (x is not None and o == x)):
                    continue
                if f not in out or (out[f] is None and x):
                    out[f] = x
        return out


def _next_day(d: str) -> str:
    return (date.fromisoformat(d[:10]) + timedelta(days=1)).isoformat()


def _name_resolver() -> Callable[[str, str], str | None]:
    """Opponent name in a note -> fighter id: exact (normalised) name / alias when unique, else the ingest index."""
    exact: dict[str, set[str]] = defaultdict(set)
    try:
        for r in db.query("SELECT fighter_id, name_norm FROM fighters"):
            exact[r["name_norm"]].add(r["fighter_id"])
        for r in db.query("SELECT alias_norm, fighter_id FROM fighter_aliases"):
            exact[r["alias_norm"]].add(r["fighter_id"])
    except Exception:
        pass
    index = None
    cache: dict[tuple[str, str], str | None] = {}

    def resolve(name: str, on: str) -> str | None:
        nonlocal index
        key = (name, on[:4])
        if key in cache:
            return cache[key]
        k = N.normalize_name(name)
        hit = exact.get(k)
        out = None
        if hit and len(hit) == 1:
            out = next(iter(hit))
        else:
            try:
                if index is None:
                    from .ingest.pipeline import load_index

                    index = load_index()
                out = index.resolve(name, on_date=on).fighter_id
            except Exception:
                out = None
        cache[key] = out
        return out

    return resolve


# =============================================================================================== data
class MatchCastData:
    """Everything the features need, loaded once (FeatureContext + listings + per-fighter bout lists + Glicko)."""

    def __init__(self, ctx=None):
        from .features.builder import FeatureContext

        self.ctx = ctx or FeatureContext()
        h = self.ctx.history
        fb = h.fb.dropna(subset=["opp_id"])
        self.bouts_of: dict[str, tuple[list[str], list[str], list[str], list[str]]] = {}
        for f, g in fb.groupby("fighter_id", sort=False):
            self.bouts_of[f] = (g["date"].tolist(), g["opp_id"].tolist(), g["res"].tolist(), g["bout_id"].tolist())
        # meetings with the winner: frozenset -> [(date, winner_id, result, method, title)]
        self.meetings: dict[frozenset, list[tuple]] = defaultdict(list)
        b = h.bouts.dropna(subset=["fighter1_id", "fighter2_id"])
        for r in b.itertuples(index=False):
            self.meetings[frozenset((r.fighter1_id, r.fighter2_id))].append(
                (r.date, r.winner_id if isinstance(r.winner_id, str) else None, r.result, r.method, int(r.is_title_bout)))
        self.listings = Listings(self.ctx)
        try:
            from .fight_picks import Ratings

            self.ratings = Ratings(self.ctx)
        except Exception as exc:          # pragma: no cover - glicko is optional
            log.warning("Glicko ratings unavailable: %s", exc)
            self.ratings = None
        from .sources.fightmatrix import RatingHistory
        from .sources.news import Headlines

        self.fm = RatingHistory()
        self.news = Headlines()
        ev = db.query("SELECT date, country FROM events WHERE country IS NOT NULL AND status != 'cancelled' ORDER BY date")
        self.ev_dates = [e["date"] for e in ev]
        self.ev_countries = [e["country"] for e in ev]
        self._frames: dict[str, pd.DataFrame] = {}
        self._styles = None

    @property
    def styles(self):
        """``styles.StyleStats`` (own UFCStats bouts strictly before each date), built on first use."""
        if self._styles is None:
            try:
                from .styles import StyleStats

                self._styles = StyleStats(self.ctx)
            except Exception as exc:      # pragma: no cover - a database without the statistics tables
                log.warning("MatchCast: no style statistics (%s)", exc)
                self._styles = False
        return self._styles or None

    # ------------------------------------------------------------------ point-in-time helpers
    def last_bout(self, f: str, cutoff: str) -> tuple[str | None, str | None]:
        """(date, opponent) of F's last bout strictly before the cutoff."""
        bo = self.bouts_of.get(f)
        if not bo:
            return None, None
        i = bisect.bisect_left(bo[0], cutoff)
        return (bo[0][i - 1], bo[1][i - 1]) if i else (None, None)

    def next_bout(self, f: str, start: str) -> tuple[str | None, str | None]:
        """(date, opponent) of F's first bout on/after ``start`` (backtest only)."""
        bo = self.bouts_of.get(f)
        if not bo:
            return None, None
        i = bisect.bisect_left(bo[0], start)
        return (bo[0][i], bo[1][i]) if i < len(bo[0]) else (None, None)

    def recent(self, f: str, cutoff: str, n: int = 3) -> list[tuple[str, str, str]]:
        """Last n (date, opponent, result) before the cutoff, most recent first."""
        bo = self.bouts_of.get(f)
        if not bo:
            return []
        i = bisect.bisect_left(bo[0], cutoff)
        return [(bo[0][k], bo[1][k], bo[2][k]) for k in range(i - 1, max(i - n, 0) - 1, -1)]

    def glicko(self, f: str, cutoff: str) -> float:
        if self.ratings is None:
            return math.nan
        bo = self.bouts_of.get(f)
        if not bo:
            return math.nan
        i = bisect.bisect_left(bo[0], cutoff)
        if i == 0:
            return math.nan
        if i < len(bo[0]):
            pre = self.ratings.pre.get((f, bo[3][i]))
            if pre is not None:
                return float(pre[4])
        st = self.ratings.state.get(f)
        return float(st["r"]) if st else math.nan

    def upcoming_countries(self, cutoff: str) -> set[str]:
        lo = (date.fromisoformat(cutoff) + timedelta(days=HOME_WINDOW[0])).isoformat()
        hi = (date.fromisoformat(cutoff) + timedelta(days=HOME_WINDOW[1])).isoformat()
        i, j = bisect.bisect_left(self.ev_dates, lo), bisect.bisect_right(self.ev_dates, hi)
        return set(self.ev_countries[i:j])

    def frame(self, cutoff: str) -> pd.DataFrame:
        """FeatureContext fighter frame at the cutoff (no booking information: MatchCast handles bookings)."""
        if cutoff not in self._frames:
            from .features.builder import EventSpec

            spec = EventSpec(None, "matchcast", (date.fromisoformat(cutoff) + timedelta(days=90)).isoformat(),
                             "fight_night", None)
            ff = self.ctx.fighter_frame(spec, cutoff, bookings={})
            ff["glicko"] = [self.glicko(f, cutoff) for f in ff.index]
            fm = np.array([self.fm.at(f, cutoff) for f in ff.index], dtype=float).reshape(len(ff), 2)
            ff["fm_elo"], ff["fm_lrank"] = fm[:, 0], fm[:, 1]
            if len(self._frames) > 64:
                self._frames.clear()
            self._frames[cutoff] = ff
        return self._frames[cutoff]


# =============================================================================================== choice sets
@dataclass
class ChoiceSets:
    """Rows = (anchor F, candidate X) pairs, contiguous per group (one group per anchor and date)."""
    X: pd.DataFrame
    group: np.ndarray            # group id per row
    anchor: np.ndarray           # F per row
    cand: np.ndarray             # X per row
    groups: pd.DataFrame = field(default_factory=pd.DataFrame)   # one row per group (meta)


def _div_key(div) -> tuple[bool, int] | None:
    if not isinstance(div, str) or div not in DIVISION_INDEX:
        return None
    return (div in WOMEN_DIVISIONS, DIVISION_INDEX[div])


def candidate_mask(ff: pd.DataFrame, unavailable: set[str]) -> np.ndarray:
    """Fighters of the frame who can be anyone's next opponent at this date."""
    ranked = ff["rank_official"].notna().to_numpy() | ((ff["is_champion"] + ff["is_interim"]).to_numpy() > 0)
    active = ff["days_since_last"].to_numpy(dtype=float) <= ACTIVE_DAYS
    roster_ok = ff["roster_off"].fillna(0).to_numpy(dtype=float) < 0.5
    free = ~ff.index.isin(list(unavailable))
    has_div = np.array([_div_key(d) is not None for d in ff["division"]])
    return (active | ranked) & roster_ok & free & has_div


def build_sets(data: MatchCastData, cutoff: str, anchors: list[str], unavailable: set[str],
               group_ids: list[Any] | None = None) -> ChoiceSets | None:
    """Choice sets of the given anchors at the cutoff (anchors must be rows of the frame)."""
    ff = data.frame(cutoff)
    pos = {f: i for i, f in enumerate(ff.index)}
    ok = candidate_mask(ff, unavailable)
    keys = [_div_key(d) for d in ff["division"]]
    by_key: dict[tuple, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        if ok[i]:
            by_key[k].append(i)
    fa, xa, ga = [], [], []
    group_ids = group_ids if group_ids is not None else anchors
    for f, g in zip(anchors, group_ids):
        i = pos.get(f)
        k = keys[i] if i is not None else None
        if k is None:
            continue
        cands = [j for d in (-1, 0, 1) for j in by_key.get((k[0], k[1] + d), []) if j != i]
        if not cands:
            continue
        fa.extend([i] * len(cands))
        xa.extend(cands)
        ga.extend([g] * len(cands))
    if not fa:
        return None
    fa, xa = np.asarray(fa), np.asarray(xa)
    X = pair_features(data, ff, fa, xa, cutoff, unavailable)
    ids = ff.index.to_numpy(dtype=object)
    return ChoiceSets(X=X, group=np.asarray(ga, dtype=object), anchor=ids[fa], cand=ids[xa])


def _col(ff: pd.DataFrame, c: str) -> np.ndarray:
    return ff[c].to_numpy(dtype=float)


def pair_features(data: MatchCastData, ff: pd.DataFrame, fa: np.ndarray, xa: np.ndarray, cutoff: str,
                  unavailable: set[str] | None = None) -> pd.DataFrame:
    """Features of (anchor row fa, candidate row xa) pairs of the frame - all known before the cutoff.
    ``unavailable``: fighters booked / off the roster at the cutoff (left out of the contender queue)."""
    n = len(fa)
    P: dict[str, np.ndarray] = {}
    champ = (_col(ff, "is_champion") + _col(ff, "is_interim")) > 0
    rank = np.where(champ, 0.0, np.nan_to_num(_col(ff, "rank_eff"), nan=UNRANKED))
    ranked = ff["rank_official"].notna().to_numpy() | champ
    has_snapshot = bool(ff["rank_official"].notna().any())
    rf, rx = rank[fa], rank[xa]
    P["f_rank"], P["x_rank"] = rf, rx
    P["rank_gap"] = np.abs(rf - rx)
    P["rank_diff"] = rx - rf
    if has_snapshot:
        P["both_ranked"] = (ranked[fa] & ranked[xa]).astype(float)
        P["x_ranked"], P["f_ranked"] = ranked[xa].astype(float), ranked[fa].astype(float)
    else:
        P["both_ranked"] = P["x_ranked"] = P["f_ranked"] = np.full(n, np.nan)
    P["x_top5"] = (rx <= 5).astype(float)
    P["f_champ"], P["x_champ"] = champ[fa].astype(float), champ[xa].astype(float)
    # contender queue: position among available non-champions of each division (rank, then Elo)
    div = ff["division"].to_numpy(dtype=object)
    elo = _col(ff, "elo")
    queue = np.full(len(ff), np.nan)
    busy = ff.index.isin(list(unavailable or ()))
    order = pd.DataFrame({"div": div, "rank": rank, "elo": -elo, "champ": champ})
    for d, g in order[~order["champ"] & ~busy].groupby("div"):
        srt = g.sort_values(["rank", "elo"], kind="stable").index.to_numpy()
        queue[srt] = np.arange(1, len(srt) + 1)
    qf, qx = queue[fa], queue[xa]
    P["x_queue"], P["f_queue"] = qx, qf
    P["queue_gap"] = np.abs(qf - qx)
    same_div = div[fa] == div[xa]
    P["title_pair"] = ((champ[fa] & same_div & (qx <= 3)) | (champ[xa] & same_div & (qf <= 3))).astype(float)
    ef, ex = elo[fa], elo[xa]
    P["elo_diff"], P["elo_gap"], P["x_elo"] = ex - ef, np.abs(ex - ef), ex
    er = _col(ff, "elo_rank_div")
    P["elo_rank_gap"] = np.abs(er[fa] - er[xa])
    gl = _col(ff, "glicko") if "glicko" in ff.columns else np.full(len(ff), np.nan)
    P["glicko_gap"] = np.abs(gl[fa] - gl[xa])
    ws, ls, lw = _col(ff, "win_streak"), _col(ff, "loss_streak"), _col(ff, "last_won")
    P["f_win_streak"], P["x_win_streak"] = ws[fa], ws[xa]
    P["f_loss_streak"], P["x_loss_streak"] = ls[fa], ls[xa]
    P["both_won_last"] = lw[fa] * lw[xa]
    P["both_lost_last"] = (1 - lw[fa]) * (1 - lw[xa])
    P["same_last_result"] = (lw[fa] == lw[xa]).astype(float)
    P["x_wins_last5"] = _col(ff, "wins_last5")[xa]
    ds = _col(ff, "days_since_last")
    P["f_days_since"], P["x_days_since"] = ds[fa], ds[xa]
    P["layoff_gap"] = np.abs(ds[fa] - ds[xa])
    at_bout = ds[xa] + HORIZON_DAYS
    P["x_layoff_ideal"] = ((at_bout >= 120) & (at_bout <= 320)).astype(float)
    P["x_layoff_long"] = (at_bout > 450).astype(float)
    P["x_fights_2y"] = _col(ff, "fights_2y")[xa]
    P["x_setback"] = _col(ff, "recent_setback")[xa]
    oe = _col(ff, "opp_elo_last5")
    P["f_opp_elo5"], P["x_opp_elo5"] = oe[fa], oe[xa]
    P["opp_quality_gap"] = np.abs(oe[fa] - oe[xa])
    nat = ff["nationality"].to_numpy(dtype=object)
    nf, nx = nat[fa], nat[xa]
    known = np.array([isinstance(a, str) and isinstance(b, str) for a, b in zip(nf, nx)])
    P["same_nationality"] = (known & (nf == nx)).astype(float)
    reg = np.array([country_region(c) if isinstance(c, str) else None for c in nat], dtype=object)
    P["same_region"] = np.array([a is not None and a == b for a, b in zip(reg[fa], reg[xa])], dtype=float)
    up = data.upcoming_countries(cutoff)
    home = np.array([isinstance(c, str) and c in up for c in nat])
    P["home_event_both"] = (P["same_nationality"].astype(bool) & home[xa]).astype(float)
    P["x_home_event"] = home[xa].astype(float)
    pv = _col(ff, "pv_3m")
    P["f_pv"], P["x_pv"] = pv[fa], pv[xa]
    P["pv_gap"] = np.abs(pv[fa] - pv[xa])
    we = _col(ff, "won_eliminator") if "won_eliminator" in ff.columns else np.full(len(ff), np.nan)
    P["f_won_elim"], P["x_won_elim"] = we[fa], we[xa]
    P["elim_title_pair"] = np.where(np.isnan(we[fa]) & np.isnan(we[xa]), np.nan,
                                    ((np.nan_to_num(we[fa]) > 0) & champ[xa] & same_div) |
                                    ((np.nan_to_num(we[xa]) > 0) & champ[fa] & same_div)).astype(float)
    # batch-3 data (NEW_FEATURE_GROUPS)
    def opt(c: str) -> np.ndarray:
        return _col(ff, c) if c in ff.columns else np.full(len(ff), np.nan)

    b2, bpf = opt("bonus_2y"), opt("bonus_per_fight")
    P["f_bonus_2y"], P["x_bonus_2y"], P["x_bonus_per_fight"] = b2[fa], b2[xa], bpf[xa]
    P["both_bonus_2y"] = np.where(np.isnan(b2[fa]) | np.isnan(b2[xa]), np.nan,
                                  ((np.nan_to_num(b2[fa]) > 0) & (np.nan_to_num(b2[xa]) > 0)).astype(float))
    fl = opt("followers_log")
    P["f_followers"], P["x_followers"] = fl[fa], fl[xa]
    P["followers_gap"] = np.abs(fl[fa] - fl[xa])
    cl, cr = opt("contract_last_fight"), opt("contract_resigned")
    P["f_contract_last"], P["x_contract_last"], P["x_contract_resigned"] = cl[fa], cl[xa], cr[xa]

    if set(FEATURES) & {c for g in STYLE_GROUPS for c in NEW_FEATURE_GROUPS[g]}:      # not adopted: only when re-measured
        P.update(style_pair_columns(data, ff, fa, xa, cutoff))

    nfi, ten, age = _col(ff, "n_fights"), _col(ff, "tenure_years"), _col(ff, "age")
    P["f_n_fights"], P["x_n_fights"] = nfi[fa], nfi[xa]
    P["n_fights_gap"] = np.abs(nfi[fa] - nfi[xa])
    P["tenure_gap"] = np.abs(ten[fa] - ten[xa])
    P["age_gap"] = np.abs(age[fa] - age[xa])
    P["both_prospects"] = ((nfi[fa] <= 3) & (nfi[xa] <= 3)).astype(float)
    P["prospect_vs_vet"] = (((nfi[fa] <= 3) & (nfi[xa] >= 10)) | ((nfi[xa] <= 3) & (nfi[fa] >= 10))).astype(float)
    me = _col(ff, "main_events")
    P["x_main_events"], P["main_events_gap"] = me[xa], np.abs(me[fa] - me[xa])
    fe, fr = opt("fm_elo"), opt("fm_lrank")
    P["fm_elo_gap"], P["fm_x_elo"] = np.abs(fe[fa] - fe[xa]), fe[xa] - fe[fa]
    P["fm_rank_gap"], P["fm_x_rank"] = np.abs(fr[fa] - fr[xa]), fr[xa]
    P["same_division"] = same_div.astype(float)
    di = np.array([DIVISION_INDEX.get(d, np.nan) if isinstance(d, str) else np.nan for d in div], dtype=float)
    P["x_heavier"] = (di[xa] > di[fa]).astype(float)
    P["x_lighter"] = (di[xa] < di[fa]).astype(float)
    # pair-specific features, filled per anchor (meetings, listings, common opponents)
    for c in ("prior_meetings", "f_won_meetings", "x_won_meetings", "last_meeting_inconclusive", "last_meeting_title",
              "nf_listed_before", "common_recent_opps", "x_beat_f_conqueror", "x_lost_to_f_victim", "x_last_opp_common"):
        P[c] = np.zeros(n)
    P["days_since_meeting"] = np.full(n, np.nan)
    P["nf_days_since_listed"] = np.full(n, np.nan)
    notes = getattr(data.ctx, "notes", None)
    known_notes = notes is not None and notes.known(cutoff)
    P["cancel_before"] = np.zeros(n) if known_notes else np.full(n, np.nan)
    P["cancel_main"] = np.zeros(n) if known_notes else np.full(n, np.nan)
    P["cancel_days_since"] = np.full(n, np.nan)
    ids = ff.index.to_numpy(dtype=object)
    tcut = pd.Timestamp(cutoff)
    # inverted index of the candidates' last-3 opponents: opponent -> [(candidate row, result, recency)]
    inv: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for j in np.unique(xa):
        for k, (_, o, r) in enumerate(data.recent(ids[j], cutoff, 3)):
            inv[o].append((int(j), r, k))
    starts = np.flatnonzero(np.r_[True, fa[1:] != fa[:-1]])
    ends = np.r_[starts[1:], n]
    P["x_rivals"], P["x_rivals_fm"], P["nw_booking"] = np.zeros(n), np.zeros(n), np.zeros(n)
    dx, mx = ds[xa], fe[xa]
    for s, e in zip(starts, ends):
        a, b, c = ex[s:e, None], dx[s:e, None], mx[s:e, None]
        P["x_rivals"][s:e] = np.nansum(np.exp(-np.abs(a - a.T) / RIVAL_ELO - np.abs(b - b.T) / RIVAL_DAYS), axis=1)
        P["x_rivals_fm"][s:e] = np.nansum(np.exp(-np.abs(c - c.T) / RIVAL_FM), axis=1)
    for s, e in zip(starts, ends):
        f = ids[fa[s]]
        row_of = {int(xa[r]): r for r in range(s, e)}
        for o in data.news.partners(f, cutoff, data.last_bout(f, cutoff)[0]):
            j = row_of.get(_pos_of(ff, o))
            if j is not None:
                P["nw_booking"][j] = 1.0
        bo = data.bouts_of.get(f)
        if bo:
            i_cut = bisect.bisect_left(bo[0], cutoff)
            for o in set(bo[1][:i_cut]):
                j = row_of.get(_pos_of(ff, o))
                if j is None:
                    continue
                ms = [m for m in data.meetings.get(frozenset((f, o)), []) if m[0] < cutoff]
                if not ms:
                    continue
                P["prior_meetings"][j] = len(ms)
                P["f_won_meetings"][j] = sum(1 for m in ms if m[1] == f)
                P["x_won_meetings"][j] = sum(1 for m in ms if m[1] == o)
                last = max(ms)
                P["days_since_meeting"][j] = (tcut - pd.Timestamp(last[0])).days
                P["last_meeting_inconclusive"][j] = float(last[2] in ("nc", "draw") or last[3] in ("DEC_S", "DEC_M", "OVERTURNED", "CNC", "DQ"))
                P["last_meeting_title"][j] = float(last[4])
        for o in data.listings.by_fighter.get(f, ()):
            j = row_of.get(_pos_of(ff, o))
            if j is None:
                continue
            ms = [m[0] for m in data.meetings.get(frozenset((f, o)), []) if m[0] < cutoff]
            first = data.listings.listed_before(f, o, max(ms) if ms else None, cutoff)
            if first is not None:
                P["nf_listed_before"][j] = 1.0
                P["nf_days_since_listed"][j] = (tcut - pd.Timestamp(first)).days
        if known_notes:
            for o in notes.by_fighter.get(f, ()):
                j = row_of.get(_pos_of(ff, o))
                if j is None:
                    continue
                ms = [m[0] for m in data.meetings.get(frozenset((f, o)), []) if m[0] < cutoff]
                cd, cm = notes.cancelled(f, o, cutoff, since=max(ms) if ms else None)
                if not math.isnan(cd):
                    P["cancel_before"][j] = 1.0
                    P["cancel_days_since"][j] = cd
                    P["cancel_main"][j] = cm
        for _, o, rf_ in data.recent(f, cutoff, 3):
            for j_row, rx_, k in inv.get(o, ()):
                j = row_of.get(j_row)
                if j is None:
                    continue
                P["common_recent_opps"][j] += 1
                if rf_ == "L" and rx_ == "W":
                    P["x_beat_f_conqueror"][j] = 1.0
                if rf_ == "W" and rx_ == "L":
                    P["x_lost_to_f_victim"][j] = 1.0
                if k == 0:
                    P["x_last_opp_common"][j] = 1.0
    return pd.DataFrame({c: np.asarray(P[c], dtype=np.float32) for c in [*FEATURES, *SIGNALS]})


def _style_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise RMS difference of standardised axes (NaN where fewer than STYLE_MIN_AXES are known on both)."""
    d = (a - b) ** 2
    k = np.sum(~np.isnan(d), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(np.nansum(d, axis=1) / np.maximum(k, 1))
    out[k < STYLE_MIN_AXES] = np.nan
    return out


def style_pair_columns(data: MatchCastData, ff: pd.DataFrame, fa: np.ndarray, xa: np.ndarray,
                       cutoff: str) -> dict[str, np.ndarray]:
    """Fighting-style columns of (F, X) pairs (batch 4d, ``NEW_FEATURE_GROUPS`` style_*). Every profile is
    ``styles.StyleStats.at(fighter, date)``: the fighter's own UFCStats bouts dated strictly before the date.

    * scaling: each STYLE_CORE axis z-scored with the mean / std over the frame's fighters with a profile at T;
    * ``sty_dist``: RMS difference of F's and X's standardised core axes; ``sty_same_label``: same style label
      (NaN unless both known); ``sty_unknown_n``: F, X without a profile (0-2);
    * ``sty_mixed``: striker label vs grappler label; ``sty_both_grapplers``; ``sty_grap_vs_strk``: the larger of
      grappling index x the other's striking index (``styles.matchup_columns``); ``sty_grapple_gap``;
    * ``sty_pace``: both fighters' significant strikes attempted per minute added; ``sty_pace_gap``; ``x_sty_att_pm``;
    * F's last STYLE_PAST_OPPS opponents before T, each profile as of the date of that bout:
      ``sty_opp_hist_dist`` = distance of X from their mean (standardised with the T scaling),
      ``sty_opp_hist_label`` = share of them (known labels) with X's label (NaN when X or all of them are unknown).
    All NaN without style statistics."""
    from . import styles as _st

    n = len(fa)
    cols = [c for g in STYLE_GROUPS for c in NEW_FEATURE_GROUPS[g]]
    stats = data.styles
    if stats is None or not n:
        return {c: np.full(n, np.nan) for c in cols}
    ids = ff.index.to_numpy(dtype=object)
    AX = np.array([stats.at(f, cutoff) for f in ids], dtype=float).reshape(len(ids), len(_st.STYLE_AXES))
    ax_i = {a: i for i, a in enumerate(_st.STYLE_AXES)}
    core = [ax_i[a] for a in STYLE_CORE]
    lab = np.array([_st.style_label(list(r)) for r in AX], dtype=object)
    known = lab != "unknown"
    C = AX[:, core]
    if known.sum() >= 2:
        mu = np.nanmean(C[known], axis=0)
        sd = np.nanstd(C[known], axis=0)
    else:
        mu, sd = np.zeros(len(core)), np.ones(len(core))
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Z = (C - mu) / sd
    P: dict[str, np.ndarray] = {}
    P["sty_dist"] = _style_dist(Z[fa], Z[xa])
    kf, kx = known[fa], known[xa]
    P["sty_same_label"] = np.where(kf & kx, (lab[fa] == lab[xa]).astype(float), np.nan)
    P["sty_unknown_n"] = (~kf).astype(float) + (~kx).astype(float)
    strk = np.array([x in STYLE_STRIKERS for x in lab])
    grap = np.array([x in STYLE_GRAPPLERS for x in lab])
    P["sty_mixed"] = ((strk[fa] & grap[xa]) | (grap[fa] & strk[xa])).astype(float)
    P["sty_both_grapplers"] = (grap[fa] & grap[xa]).astype(float)
    g, st_ = AX[:, ax_i["sty_grapple"]], AX[:, ax_i["sty_strike"]]
    P["sty_grap_vs_strk"] = np.maximum(g[fa] * st_[xa], g[xa] * st_[fa])     # NaN when either side is unknown
    P["sty_grapple_gap"] = np.abs(g[fa] - g[xa])
    pm = AX[:, ax_i["sty_att_pm"]]
    P["sty_pace"] = pm[fa] + pm[xa]
    P["sty_pace_gap"] = np.abs(pm[fa] - pm[xa])
    P["x_sty_att_pm"] = pm[xa]
    # F's past opponents, each as of the bout against F
    hist_d, hist_l = np.full(n, np.nan), np.full(n, np.nan)
    starts = np.flatnonzero(np.r_[True, fa[1:] != fa[:-1]])
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends):
        opps = data.recent(ids[fa[s]], cutoff, STYLE_PAST_OPPS)
        oax = [stats.at(o, d) for d, o, _ in opps]
        olab = [_st.style_label(a) for a in oax]
        ok = [i for i, l in enumerate(olab) if l != "unknown"]
        if not ok:
            continue
        OZ = (np.array([oax[i] for i in ok], dtype=float)[:, core] - mu) / sd
        with np.errstate(invalid="ignore"):
            m = np.nanmean(OZ, axis=0) if len(ok) > 1 else OZ[0]
        xs = xa[s:e]
        hist_d[s:e] = _style_dist(Z[xs], np.broadcast_to(m, (len(xs), len(core))))
        share = {L: sum(olab[i] == L for i in ok) / len(ok) for L in set(olab[i] for i in ok)}
        hist_l[s:e] = np.array([share.get(lab[j], 0.0) if known[j] else np.nan for j in xs])
    P["sty_opp_hist_dist"], P["sty_opp_hist_label"] = hist_d, hist_l
    return P


def _pos_of(ff: pd.DataFrame, fid: str) -> int | None:
    try:
        return int(ff.index.get_loc(fid))
    except KeyError:
        return None


# =============================================================================================== examples
def historical_examples(data: MatchCastData, start: str = TRAIN_START, end: str | None = None,
                        progress: Callable[[float, str], None] | None = None) -> tuple[ChoiceSets, dict[str, int]]:
    """Two choice sets per completed bout since ``start`` (see module docstring)."""
    progress = progress or (lambda p, m: None)
    b = data.ctx.history.bouts.dropna(subset=["fighter1_id", "fighter2_id"])
    b = b[b["date"] >= start]
    if end:
        b = b[b["date"] < end]
    skipped: dict[str, int] = defaultdict(int)
    todo: dict[str, list[dict]] = defaultdict(list)
    for r in b.itertuples(index=False):
        for f, y in ((r.fighter1_id, r.fighter2_id), (r.fighter2_id, r.fighter1_id)):
            prev, _ = data.last_bout(f, r.date)
            if prev is None:
                skipped["debut"] += 1
                continue
            t = (date.fromisoformat(r.date) - timedelta(days=HORIZON_DAYS)).isoformat()
            ann = data.listings.first_listed(f, y, prev, r.date)
            if ann is not None:
                t = min(t, (date.fromisoformat(ann) - timedelta(days=1)).isoformat())
            if (date.fromisoformat(r.date) - date.fromisoformat(t)).days > MAX_LEAD_DAYS:
                skipped["listed_very_early"] += 1
                continue
            if prev >= t:
                skipped["short_notice"] += 1
                continue
            todo[t].append({"anchor": f, "opponent": y, "bout_date": r.date, "bout_id": r.bout_id,
                            "event_id": r.event_id, "weight_class": r.weight_class, "cutoff": t,
                            "announced_from": ann, "is_title": int(r.is_title_bout)})
    parts, metas = [], []
    cutoffs = sorted(todo)
    for n_done, t in enumerate(cutoffs):
        ff = data.frame(t)
        booked = data.listings.booked_at(t, data.last_bout)
        end_proxy = (date.fromisoformat(t) + timedelta(days=BOOKED_PROXY_DAYS)).isoformat()
        busy = set(booked)
        anchors, gids, rows = [], [], []
        for ex in todo[t]:
            f = ex["anchor"]
            if f in booked:
                skipped["booked_other_at_T"] += 1
                continue
            if f not in ff.index:
                skipped["anchor_not_in_pool"] += 1
                continue
            gid = f"{ex['bout_id']}:{f}"
            anchors.append(f)
            gids.append(gid)
            rows.append({**ex, "group": gid})
        if not anchors:
            continue
        for x in ff.index:
            d, o = data.next_bout(x, t)
            if d is not None and d <= end_proxy:
                busy.add(x)
        # the anchors' own real opponents never count as busy because of the anchor's bout (it is >= T + 60 days)
        cs = build_sets(data, t, anchors, busy, gids)
        if cs is None:
            continue
        parts.append(cs)
        metas.extend(rows)
        if n_done % 50 == 0:
            progress(n_done / max(len(cutoffs), 1), f"MatchCast examples {n_done}/{len(cutoffs)} dates")
    if not parts:
        raise ValueError("no MatchCast examples")
    X = pd.concat([p.X for p in parts], ignore_index=True)
    group = np.concatenate([p.group for p in parts])
    anchor = np.concatenate([p.anchor for p in parts])
    cand = np.concatenate([p.cand for p in parts])
    meta = pd.DataFrame(metas).set_index("group")
    present = set(pd.unique(group))
    meta = meta[meta.index.isin(present)]
    opp = meta["opponent"].reindex(group).to_numpy(dtype=object)
    y = (cand == opp).astype(np.int8)
    meta["in_candidates"] = pd.Series(y, index=group).groupby(level=0).max().reindex(meta.index).astype(bool)
    meta["n_candidates"] = pd.Series(1, index=group).groupby(level=0).sum().reindex(meta.index)
    cs = ChoiceSets(X=X, group=group, anchor=anchor, cand=cand, groups=meta)
    cs.y = y   # type: ignore[attr-defined]
    return cs, dict(skipped)


# =============================================================================================== models
def _subset(cs: ChoiceSets, mask_rows: np.ndarray) -> ChoiceSets:
    out = ChoiceSets(X=cs.X[mask_rows].reset_index(drop=True), group=cs.group[mask_rows], anchor=cs.anchor[mask_rows],
                     cand=cs.cand[mask_rows], groups=cs.groups[cs.groups.index.isin(set(cs.group[mask_rows]))])
    out.y = cs.y[mask_rows]   # type: ignore[attr-defined]
    return out


def _sample_alternatives(cs: ChoiceSets, k: int, seed: int) -> np.ndarray:
    """Row mask: the positive of every group + k uniformly sampled negatives (all rows when the set is smaller)."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(cs.group), dtype=bool)
    keep[cs.y == 1] = True
    starts = np.flatnonzero(np.r_[True, cs.group[1:] != cs.group[:-1]])
    ends = np.r_[starts[1:], len(cs.group)]
    for s, e in zip(starts, ends):
        neg = np.arange(s, e)[cs.y[s:e] == 0]
        if len(neg) <= k:
            keep[neg] = True
        else:
            keep[rng.choice(neg, size=k, replace=False)] = True
    return keep


BASELINES = ("closest_rank", "highest_elo", "random")


def baseline_scores(name: str, X: pd.DataFrame) -> np.ndarray:
    if name == "closest_rank":      # closest in the rankings, then closest in Elo
        return -(X["rank_gap"].to_numpy(dtype=float) + X["elo_gap"].fillna(500).to_numpy(dtype=float) / 1000.0)
    if name == "highest_elo":
        return X["x_elo"].fillna(1500).to_numpy(dtype=float)
    return np.zeros(len(X))


def _tilt(p: np.ndarray, po: np.ndarray, z: np.ndarray, code: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities with the odds of the flagged candidates multiplied by exp(w), each choice set renormalised."""
    q = p * np.exp(w * z)
    s = np.bincount(code, q) + po
    return q / s[code], po / s


class MatchCastModel:
    """Scorer (conditional logit, LightGBM rows, or the weighted average of both: ``BLEND``) + softmax calibrator with
    the "other" outcome."""

    def __init__(self, kind: str = "clogit"):
        self.kind = kind
        self.parts: list[MatchCastModel] = []        # "blend" only
        self.model = None
        self.cal = None
        self.news_w = 0.0            # log-odds a booking headline naming both fighters adds to the pair
        self.features = list(FEATURES)

    def _make(self):
        from .models import ConditionalLogit, LGBMBinary

        if self.kind == "clogit":
            return ConditionalLogit(l2=1.0, outside_option=False, posterior=False)
        if self.kind == "lgbm":
            return LGBMBinary(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                              early_stopping_rounds=40)
        raise ValueError(self.kind)

    def fit(self, train: ChoiceSets, calib: ChoiceSets, seed: int = 7) -> "MatchCastModel":
        from .models import SoftmaxCalibrator

        if self.kind == "blend":
            return self.from_parts([MatchCastModel(k).fit(train, calib, seed) for k, _ in BLEND], calib)
        self.features = [c for c in FEATURES if train.X[c].notna().any()]   # e.g. pageviews when not collected
        keep = _sample_alternatives(train, NEG_SAMPLE, seed)
        tr = _subset(train, keep)
        pos_groups = set(tr.group[tr.y == 1])
        m = np.isin(tr.group, list(pos_groups))
        tr = _subset(tr, m)
        self.model = self._make()
        if self.kind == "lgbm":
            kv = _sample_alternatives(calib, NEG_SAMPLE, seed + 1)
            va = _subset(calib, kv)
            self.model.fit(tr.X[self.features], tr.y, tr.group, X_val=va.X[self.features], y_val=va.y,
                           groups_val=va.group)
        else:
            self.model.fit(tr.X[self.features], tr.y, tr.group)
        self.cal = SoftmaxCalibrator().fit(self.score(calib.X), calib.y, calib.group)
        self.news_w = self._fit_news(calib)
        return self

    def from_parts(self, parts: list["MatchCastModel"], calib: ChoiceSets) -> "MatchCastModel":
        """The blend of two fitted scorers (in the order of ``BLEND``), calibrated again on ``calib``."""
        from .models import SoftmaxCalibrator

        self.parts = list(parts)
        self.features = list(dict.fromkeys(c for m in parts for c in m.features))
        self.cal = SoftmaxCalibrator().fit(self.score(calib.X), calib.y, calib.group)
        self.news_w = self._fit_news(calib)
        return self

    def _fit_news(self, calib: ChoiceSets) -> float:
        """The headline weight that fits the calibration year best (never negative; 0 with too few headlines)."""
        z = calib.X["nw_booking"].to_numpy(dtype=float) if "nw_booking" in calib.X else np.zeros(len(calib.X))
        if (z > 0).sum() < NEWS_MIN_PAIRS:
            return 0.0
        from scipy.optimize import minimize_scalar

        p, po = self.cal.transform(self.score(calib.X), calib.group)
        code = np.cumsum(np.r_[True, calib.group[1:] != calib.group[:-1]]) - 1
        hit = np.bincount(code, calib.y) > 0

        def loss(w: float) -> float:
            q, qo = _tilt(p, po, z, code, w)
            t = np.where(hit, np.bincount(code, q * calib.y), qo)
            return float(-np.log(np.clip(t, 1e-9, 1)).mean() + NEWS_L2 * w * w)

        return float(minimize_scalar(loss, bounds=(0.0, NEWS_MAX_W), method="bounded").x)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if getattr(self, "parts", None):
            return sum(w * m.score(X) / max(m.cal.T_ or 1.0, 1e-9) for m, (_, w) in zip(self.parts, BLEND))
        return np.asarray(self.model.score(X[self.features]), dtype=float)

    def predict(self, X: pd.DataFrame, group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, po = self.cal.transform(self.score(X), group)
        if getattr(self, "news_w", 0.0) and "nw_booking" in X:
            code = np.cumsum(np.r_[True, group[1:] != group[:-1]]) - 1
            p, po = _tilt(p, po, X["nw_booking"].to_numpy(dtype=float), code, self.news_w)
        return p, po

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        if getattr(self, "parts", None):
            C = sum(w * m.contributions(X).reindex(columns=self.features).fillna(0.0) for m, (_, w) in zip(self.parts, BLEND))
        else:
            C = self.model.contributions(X[self.features]).reindex(columns=self.features).fillna(0.0)
        C = C / max(self.cal.T_ or 1.0, 1e-9)
        if getattr(self, "news_w", 0.0) and "nw_booking" in X:
            C["nw_booking"] = self.news_w * X["nw_booking"].to_numpy(dtype=float)
        return C


def _calibrated_baseline(name: str, calib: ChoiceSets, test: ChoiceSets) -> tuple[np.ndarray, np.ndarray]:
    from .models import SoftmaxCalibrator
    from .models.base import GroupIndex, group_softmax

    if name == "random":
        share_other = 1.0 - float(calib.groups["in_candidates"].mean())
        gi = GroupIndex.from_groups(test.group)
        p_other = np.full(gi.n_groups, share_other)
        p = (1 - share_other) / gi.sizes[gi.row_group]
        return p, p_other
    cal = SoftmaxCalibrator().fit(baseline_scores(name, calib.X), calib.y, calib.group)
    return cal.transform(baseline_scores(name, test.X), test.group)


# =============================================================================================== evaluation
def group_outcomes(p: np.ndarray, p_other: np.ndarray, cs: ChoiceSets) -> pd.DataFrame:
    """Per group: probability of the real opponent (or of "other"), its rank (None = outside the candidates)."""
    from .models.base import GroupIndex

    gi = GroupIndex.from_groups(cs.group)
    out = []
    for g in range(gi.n_groups):
        s, n = gi.starts[g], gi.sizes[g]
        pp, yy = p[s:s + n], cs.y[s:s + n]
        hit = np.flatnonzero(yy == 1)
        if len(hit):
            pt = pp[hit[0]]
            greater = int((pp > pt).sum())
            ties = int((pp == pt).sum()) - 1
            rank = 1 + greater + ties / 2.0
            out.append((gi.ids[g], float(pt), rank, n, greater, ties))
        else:
            out.append((gi.ids[g], float(p_other[g]), None, n, None, None))
    R = pd.DataFrame(out, columns=["group", "p_true", "rank", "n_cand", "greater", "ties"]).set_index("group")
    return R


def _topk(R: pd.DataFrame, k: int) -> float:
    """Top-k accuracy with random tie-breaking (expected hit); outside the candidates = miss."""
    hits = []
    for rank, g, t in zip(R["rank"], R["greater"], R["ties"]):
        if rank is None or (isinstance(rank, float) and math.isnan(rank)):
            hits.append(0.0)
            continue
        g, t = int(g), int(t)
        if g >= k:
            hits.append(0.0)
        else:
            hits.append(min(1.0, (k - g) / (t + 1)))
    return float(np.mean(hits)) if hits else math.nan


def summarize(R: pd.DataFrame) -> dict[str, Any]:
    if not len(R):
        return {"n": 0}
    return {"n": int(len(R)), "top1": _topk(R, 1), "top3": _topk(R, 3), "top5": _topk(R, 5),
            "log_loss": float(-np.log(np.clip(R["p_true"].to_numpy(dtype=float), 1e-6, 1)).mean()),
            "in_candidates": float(R["rank"].notna().mean()), "mean_candidates": float(R["n_cand"].mean())}


def backtest(cs: ChoiceSets, kinds: tuple[str, ...] = KINDS, first_year: int = FIRST_TEST_YEAR,
             last_year: int | None = None, progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Rolling origin by year of the prediction date: for test year Y the scorer is trained on prediction dates
    before Y-1 and calibrated on Y-1, using only bouts that took place before 1 January Y."""
    progress = progress or (lambda p, m: None)
    meta = cs.groups
    t_year = pd.Series(meta["cutoff"].str[:4].astype(int).to_numpy(), index=meta.index)
    bout_date = meta["bout_date"]
    last_year = last_year or int(t_year.max())
    years = [y for y in range(first_year, last_year + 1) if (t_year == y).any()]
    row_year = t_year.reindex(cs.group).to_numpy()
    row_bout = bout_date.reindex(cs.group).to_numpy(dtype=object)
    results: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for i, Y in enumerate(years):
        known = row_bout < f"{Y}-01-01"
        tr = _subset(cs, known & (row_year <= Y - 2))
        ca = _subset(cs, known & (row_year == Y - 1))
        te = _subset(cs, row_year == Y)
        if int(tr.y.sum()) < 20 or int(ca.y.sum()) < 5 or not len(te.group):
            continue          # too little history to train / calibrate for this year
        fitted: dict[str, MatchCastModel] = {}
        for k in sorted(kinds, key=lambda k: k == "blend"):          # the blend reuses its two scorers
            if k == "blend" and all(b in fitted for b, _ in BLEND):
                m = MatchCastModel(k).from_parts([fitted[b] for b, _ in BLEND], ca)
            else:
                m = MatchCastModel(k).fit(tr, ca)
            fitted[k] = m
            p, po = m.predict(te.X, te.group)
            R = group_outcomes(p, po, te)
            R["year"] = Y
            results[k].append(R)
        for bname in BASELINES:
            p, po = _calibrated_baseline(bname, ca, te)
            R = group_outcomes(p, po, te)
            R["year"] = Y
            results[bname].append(R)
        progress((i + 1) / len(years), f"MatchCast backtest {Y}")
    allR = {k: pd.concat(v) for k, v in results.items() if v}
    comp = []
    for k, R in allR.items():
        comp.append({"model": k, **summarize(R)})
    model_rows = [c for c in comp if c["model"] in kinds]
    best = min(model_rows, key=lambda c: c["log_loss"])["model"] if model_rows else kinds[0]
    Rb = allR[best].join(meta[["anchor", "weight_class", "cutoff", "bout_date"]])
    ff_rank = _anchor_ranked(cs)
    Rb["anchor_ranked"] = ff_rank.reindex(Rb.index).to_numpy()
    by_year = [{"year": int(y), **summarize(g)} for y, g in Rb.groupby("year")]
    by_div = [{"division": d, **summarize(g)} for d, g in Rb.groupby("weight_class")]
    by_ranked = [{"anchor": lab, **summarize(Rb[Rb["anchor_ranked"] == key])}
                 for key, lab in ((1.0, "ranked (incl. champions)"), (0.0, "unranked"))]
    base_by_ranked = {}
    for k, R in allR.items():
        R2 = R.copy()
        R2["anchor_ranked"] = ff_rank.reindex(R2.index).to_numpy()
        base_by_ranked[k] = {"ranked": summarize(R2[R2["anchor_ranked"] == 1.0]),
                             "unranked": summarize(R2[R2["anchor_ranked"] == 0.0])}
    horizon = (pd.to_datetime(Rb["bout_date"]) - pd.to_datetime(Rb["cutoff"])).dt.days
    out = {"selected_model": best, "years": [years[0], years[-1]] if years else None, "comparison": comp,
           "by_year": by_year, "by_division": sorted(by_div, key=lambda r: -r["n"]), "by_anchor_rank": by_ranked,
           "by_anchor_rank_all_models": base_by_ranked,
           "horizon_days_median": int(horizon.median()) if len(horizon) else HORIZON_DAYS,
           "horizon_days_mean": float(horizon.mean()) if len(horizon) else float(HORIZON_DAYS)}
    out["_per_group"] = Rb
    return out


def _anchor_ranked(cs: ChoiceSets) -> pd.Series:
    """1 if the anchor was ranked (or champion) at its prediction date, 0 if not, NaN without rankings data."""
    m = cs.groups
    f_ranked = pd.Series(cs.X["f_ranked"].to_numpy(dtype=float), index=cs.group)
    return f_ranked.groupby(level=0).first().reindex(m.index)


def public_evaluation(bt: dict[str, Any] | None) -> dict[str, Any] | None:
    if not bt:
        return None
    sel = next((c for c in bt["comparison"] if c["model"] == bt["selected_model"]), None)
    if not sel:
        return None
    return {"top1": sel["top1"], "top3": sel["top3"], "top5": sel["top5"], "n": sel["n"],
            "horizon_days": bt.get("horizon_days_median", HORIZON_DAYS), "log_loss": sel["log_loss"],
            "years": bt.get("years"),
            "baselines": {c["model"]: {"top1": c["top1"], "top3": c["top3"], "top5": c["top5"], "log_loss": c["log_loss"]}
                          for c in bt["comparison"] if c["model"] in BASELINES}}


# =============================================================================================== training
def _path():
    return get_settings().models_dir / "matchcast.joblib"


def train(progress: Callable[[float, str], None] | None = None, with_backtest: bool = True,
          data: MatchCastData | None = None) -> dict[str, Any]:
    """Build the examples, run the rolling backtest (optional), fit the production model and store the bundle."""
    import joblib

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    t0 = time.time()
    data = data or MatchCastData()
    progress(0.02, "MatchCast examples")
    cs, skipped = historical_examples(data, progress=lambda p, m: progress(0.02 + 0.3 * p, m))
    old = load()
    if not with_backtest and old is not None and old.get("version") != MODEL_VERSION:
        with_backtest = True      # the model changed: the stored accuracy no longer describes it
    old = old or {"kind": DEFAULT_KIND}
    if with_backtest:
        bt = backtest(cs, progress=lambda p, m: progress(0.35 + 0.5 * p, m))
        per_group = bt.pop("_per_group")
        kind = bt["selected_model"]
        bt["skipped_examples"] = skipped
        bt["n_examples"] = int(len(cs.groups))
        bt["candidate_recall"] = float(cs.groups["in_candidates"].mean())
        bt["mean_candidates"] = float(cs.groups["n_candidates"].mean())
    else:
        bt, per_group, kind = old.get("backtest"), None, old.get("kind", DEFAULT_KIND)
    progress(0.88, f"Fitting the production MatchCast model ({kind})")
    last = cs.groups["cutoff"].max()
    cal_start = (date.fromisoformat(last) - timedelta(days=365)).isoformat()
    row_cut = cs.groups["cutoff"].reindex(cs.group).to_numpy(dtype=object)
    tr = _subset(cs, row_cut < cal_start)
    ca = _subset(cs, row_cut >= cal_start)
    model = MatchCastModel(kind).fit(tr, ca)
    bundle = {"model": model, "kind": kind, "version": MODEL_VERSION, "backtest": bt,
              "evaluation": public_evaluation(bt), "trained_at": db.utcnow_iso(), "n_examples": int(len(cs.groups)),
              "data_until": str(cs.groups["bout_date"].max()), "seconds": round(time.time() - t0, 1)}
    get_settings().models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, _path())
    if per_group is not None:      # only a full run rewrites the report (its age tells the pipeline when it ran)
        try:
            art = get_settings().artifacts_dir
            art.mkdir(parents=True, exist_ok=True)
            (art / "matchcast_backtest.json").write_text(json.dumps(_sanitize(bt), indent=1, default=str), encoding="utf-8")
            per_group.to_csv(art / "matchcast_backtest_groups.csv")
        except Exception as exc:     # pragma: no cover
            log.warning("could not write the MatchCast backtest report: %s", exc)
    progress(1.0, f"MatchCast trained on {len(cs.groups)} choice sets ({kind})")
    return {"kind": kind, "backtest": bt, "n_examples": int(len(cs.groups)), "seconds": round(time.time() - t0, 1)}


def _sanitize(o):
    if isinstance(o, dict):
        return {str(k): _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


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

    return {"name": model_names.NAMES["matchcast"][0], "label": model_names.label("matchcast")}


# =============================================================================================== live
def _scheduled_bookings(today: str) -> dict[str, dict]:
    """fighter -> announced bout on an upcoming card (scheduled_bouts)."""
    try:
        rows = db.query("""SELECT s.*, e.date AS event_date, e.name AS event_name FROM scheduled_bouts s
                           JOIN events e ON e.event_id = s.event_id
                           WHERE e.date >= ? AND e.status = 'scheduled' ORDER BY e.date, s.source""", (today,))
    except Exception:
        rows = []
    out: dict[str, dict] = {}
    for r in rows:
        for f, o, oname in ((r["fighter1_id"], r["fighter2_id"], r["fighter2_name"]),
                            (r["fighter2_id"], r["fighter1_id"], r["fighter1_name"])):
            if f and f not in out:
                out[f] = {"opponent": oname, "opponent_id": o, "event": r["event_name"], "event_id": r["event_id"],
                          "date": r["event_date"], "source": r["source"]}
    return out


def _event_path(name: str | None, when: str | None) -> str | None:
    if not name:
        return None
    from .seo import event_slug

    return f"/predictions/{event_slug(name, when)}"


def active_roster(ff: pd.DataFrame) -> list[str]:
    """Fighters on the current roster (roster_status); without roster data, those active in the last 2 years."""
    try:
        rows = db.query("SELECT fighter_id FROM roster_status WHERE on_roster = 1")
    except Exception:
        rows = []
    if rows:
        return sorted({r["fighter_id"] for r in rows})
    return sorted(ff.index[ff["days_since_last"] <= ACTIVE_DAYS])


def live_predictions(data: MatchCastData | None = None, bundle: dict | None = None,
                     with_factors: bool = True, today: str | None = None, keep_all: bool = False) -> dict[str, Any]:
    """MatchCast for every active roster fighter: booked fighters keep their bout, the others get a ranked list.

    ``keep_all`` adds ``p_all`` ({opponent_id: p} over every candidate, not only the top ``TOP_N``) to each unbooked
    fighter's record - used by the internal benchmark log only; the predictions themselves are unchanged."""
    from .predict import live_cutoff
    from .sources import roster

    t0 = time.time()
    bundle = bundle or load()
    if bundle is None:
        raise RuntimeError("MatchCast is not trained yet (python -m ufcpredictor matchcast)")
    if data is None:
        from .predict import live_context

        data = MatchCastData(live_context())
    today = today or date.today().isoformat()
    cutoff = live_cutoff() if today == date.today().isoformat() else _next_day(today)
    ff = data.frame(cutoff)
    sched = _scheduled_bookings(today)
    listed = data.listings.booked_at(cutoff, data.last_bout)
    names = data.ctx.names
    booked: dict[str, dict] = {}
    for f, b in sched.items():
        booked[f] = {**b, "event_path": _event_path(b["event"], b["date"])}
    for f, x in listed.items():
        if f not in booked:
            booked[f] = {"opponent": names.get(x) if x else None, "opponent_id": x, "event": None, "event_id": None,
                         "date": None, "event_path": None, "source": "rankings / roster 'next fight' notes"}
    try:
        horizon = (date.fromisoformat(today) + timedelta(days=HORIZON_DAYS)).isoformat()
        unavailable = set(roster.unavailable(horizon))
    except Exception:
        unavailable = set()
    roster_ids = active_roster(ff)
    anchors = [f for f in roster_ids if f not in booked and f in ff.index and f not in unavailable]
    cs = build_sets(data, cutoff, anchors, set(booked) | unavailable)
    model: MatchCastModel = bundle["model"]
    preds: dict[str, dict] = {}
    if cs is not None:
        p, po = model.predict(cs.X, cs.group)
        from .models.base import GroupIndex

        gi = GroupIndex.from_groups(cs.group)
        contrib = None
        for g in range(gi.n_groups):
            s, n = int(gi.starts[g]), int(gi.sizes[g])
            order = np.argsort(-p[s:s + n], kind="stable")[:TOP_N]
            rows = s + order
            preds[str(gi.ids[g])] = {"rows": rows, "p": p[rows], "p_other": float(po[g])}
            if keep_all:
                preds[str(gi.ids[g])]["all"] = {str(cs.cand[s + i]): float(p[s + i]) for i in range(n)}
        if with_factors:
            all_rows = np.concatenate([v["rows"] for v in preds.values()]) if preds else np.zeros(0, dtype=int)
            C = model.contributions(cs.X.iloc[all_rows]) if len(all_rows) else None
            contrib = {int(r): C.iloc[i] for i, r in enumerate(all_rows)} if C is not None else {}
    fighters = {}
    for f in roster_ids:
        info = _fighter_info(data, ff, f, cutoff)
        rec = {"fighter": info, "booked": None, "candidates": [], "p_other": None}
        if f in booked:
            b = booked[f]
            rec["booked"] = {"opponent": b.get("opponent"), "opponent_id": b.get("opponent_id"), "event": b.get("event"),
                             "event_path": b.get("event_path"), "date": b.get("date")}
        elif f in preds:
            pr = preds[f]
            for r, pv in zip(pr["rows"], pr["p"]):
                x = cs.cand[r]
                xi = _fighter_info(data, ff, x, cutoff)
                fac = explain(cs.X.iloc[r], contrib.get(int(r)) if with_factors and contrib else None, info, xi,
                              data, f, x, cutoff)
                rec["candidates"].append({"opponent_id": x, "name": xi["name"], "division": xi["division"],
                                          "rank": xi["rank"], "ufc_record": xi["ufc_record"], "p": float(pv), **fac})
            rec["p_other"] = pr["p_other"]
            if keep_all:
                rec["p_all"] = pr.get("all", {})
        fighters[f] = rec
    return {"as_of": db.utcnow_iso(), "cutoff": cutoff, "fighters": fighters, "seconds": round(time.time() - t0, 1),
            "model": model_info(), "evaluation": bundle.get("evaluation")}


def _fighter_info(data: MatchCastData, ff: pd.DataFrame, f: str, cutoff: str) -> dict[str, Any]:
    st = data.ctx.history.state_at(cutoff, [f])
    s = st.iloc[0] if len(st) else None
    r = ff.loc[f] if f in ff.index else None
    rank = None
    if r is not None:
        if r["is_champion"] > 0 or r["is_interim"] > 0:
            rank = 0
        elif not pd.isna(r["rank_official"]):
            rank = int(r["rank_official"])
    rec = None
    last = None
    if s is not None:
        rec = f"{int(s['wins'])}-{int(s['losses'])}-{int(s['draws'])}" + (f" ({int(s['ncs'])} NC)" if s["ncs"] else "")
        last = {"date": s["date"], "event": s["event_name"], "opponent": s["opp_name"],
                "opponent_id": s["opp_id"] if isinstance(s["opp_id"], str) else None, "result": s["res"],
                "method": s["method"] if isinstance(s["method"], str) else None}
    div = r["division"] if r is not None and isinstance(r["division"], str) else (
        s["division"] if s is not None and isinstance(s.get("division"), str) else None)
    return {"fighter_id": f, "name": data.ctx.names.get(f, f), "division": div, "rank": rank, "ufc_record": rec,
            "last_fight": last, "is_champion": bool(r is not None and (r["is_champion"] > 0 or r["is_interim"] > 0)),
            "win_streak": int(s["win_streak"]) if s is not None else 0,
            "loss_streak": int(s["loss_streak"]) if s is not None else 0,
            "elo": None if s is None else float(s["post_elo"]),
            "days_since": None if s is None else int((pd.Timestamp(cutoff) - s["date_ts"]).days),
            "n_fights": int(s["n_fights"]) if s is not None else 0,
            "nationality": data.ctx.nat.get(f),
            "pageviews": None if r is None or pd.isna(r["pv_3m"]) else int(round(math.expm1(float(r["pv_3m"]))))}


# =============================================================================================== explanations
FACTOR_GROUPS = {
    "rank": ["f_rank", "x_rank", "rank_gap", "rank_diff", "both_ranked", "x_ranked", "f_ranked", "x_top5", "x_queue",
             "f_queue", "queue_gap"],
    "title": ["f_champ", "x_champ", "title_pair", "f_won_elim", "x_won_elim", "elim_title_pair"],
    "elo": ["elo_diff", "elo_gap", "elo_rank_gap", "glicko_gap", "x_elo"],
    "form": ["f_win_streak", "x_win_streak", "f_loss_streak", "x_loss_streak", "both_won_last", "both_lost_last",
             "same_last_result", "x_wins_last5"],
    "activity": ["f_days_since", "x_days_since", "layoff_gap", "x_layoff_ideal", "x_layoff_long", "x_fights_2y", "x_setback"],
    "opposition": ["f_opp_elo5", "x_opp_elo5", "opp_quality_gap"],
    "rematch": ["prior_meetings", "f_won_meetings", "x_won_meetings", "days_since_meeting", "last_meeting_inconclusive",
                "last_meeting_title"],
    "news": ["nf_listed_before", "nf_days_since_listed", "cancel_before", "cancel_days_since", "cancel_main", "nw_booking"],
    "geo": ["same_nationality", "same_region", "home_event_both", "x_home_event"],
    "popularity": ["f_pv", "x_pv", "pv_gap"],
    "common": ["common_recent_opps", "x_beat_f_conqueror", "x_lost_to_f_victim", "x_last_opp_common"],
    "experience": ["f_n_fights", "x_n_fights", "n_fights_gap", "tenure_gap", "age_gap", "both_prospects",
                   "prospect_vs_vet", "x_main_events", "main_events_gap"],
    "division": ["same_division", "x_heavier", "x_lighter"],
    "wider_mma": ["fm_elo_gap", "fm_x_elo", "fm_rank_gap", "fm_x_rank"],
    "options": ["x_rivals", "x_rivals_fm"],
}
FACTOR_MIN = 0.05
FM_CLOSE = 150.0             # rating gap up to which two fighters count as "similar" in the explanations


def _rank_txt(r: int | None) -> str:
    return "champion" if r == 0 else (f"#{r}" if r is not None else "unranked")


def _months(days: int | None) -> str:
    if days is None:
        return "?"
    m = max(int(round(days / 30.44)), 0)
    return f"{m} month{'s' if m != 1 else ''}"


def _streak(i: dict) -> str:
    if i["win_streak"] >= 2:
        return f"{i['win_streak']}-fight win streak"
    if i["loss_streak"] >= 2:
        return f"lost {i['loss_streak']} in a row"
    return "won last fight" if i["win_streak"] == 1 else ("lost last fight" if i["loss_streak"] == 1 else "draw / no contest last")


def factor_text(group: str, row: pd.Series, fi: dict, xi: dict, data: MatchCastData, f: str, x: str,
                cutoff: str, positive: bool) -> tuple[str, str] | None:
    """(label, detail) of one factor group for the pair, in plain language."""
    fn, xn = fi["name"], xi["name"]
    if group == "rank":
        rf, rx = fi["rank"], xi["rank"]
        if rf is None and rx is None:
            return ("Neither is ranked", f"{fn} and {xn} are both outside the top 15.")
        detail = f"{fn} is {_rank_txt(rf)} and {xn} is {_rank_txt(rx)} in the rankings."
        if rf == 0 and rx is not None:
            return (f"Champion vs the #{rx} contender" if rx else "Champion vs champion", detail)
        if rx == 0 and rf is not None:
            return (f"#{rf} contender vs the champion", detail)
        if rf is None or rx is None:
            return (f"{_rank_txt(rf).capitalize()} vs {_rank_txt(rx)}", detail)
        if row["rank_gap"] <= 3:
            return (f"Ranked #{rf} vs #{rx} - close in the rankings", detail)
        return (f"Ranked #{rf} vs #{rx}" + ("" if positive else " - far apart in the rankings"), detail)
    if group == "title":
        if row.get("elim_title_pair", 0) > 0:
            champ, chal = (fn, xn) if fi["is_champion"] else (xn, fn)
            return ("Title eliminator winner vs the champion",
                    f"{chal} won a bout billed as a title eliminator; {champ} holds the belt.")
        if row["title_pair"] > 0:
            champ, chal, r = (fn, xn, xi["rank"]) if fi["is_champion"] else (xn, fn, fi["rank"])
            rk = f" (#{r})" if r else ""
            return (f"Title picture: champion vs a top available contender{rk}",
                    f"{champ} holds the belt and {chal} is one of the three best-ranked contenders who are not booked.")
        if xi["is_champion"]:
            return ("Opponent is the champion", f"{xn} holds the title; a title shot usually goes to a top contender.")
        if fi["is_champion"]:
            return ("Champion's next defense", f"{fn} is champion: defenses usually come against the top available contenders.")
        return None
    if group == "elo":
        ef, ex = fi["elo"], xi["elo"]
        if ef is None or ex is None:
            return None
        d = abs(ex - ef)
        lab = "Similar Elo rating" if d < 60 else (f"Elo {int(round(ef))} vs {int(round(ex))}" if positive
                                                   else f"Elo gap of {int(round(d))} points")
        return (lab, f"Elo {int(round(ef))} ({fn}) vs {int(round(ex))} ({xn}).")
    if group == "form":
        if row["both_won_last"] > 0:
            lab = "Both coming off wins"
        elif row["both_lost_last"] > 0:
            lab = "Both coming off losses"
        else:
            lab = "Recent form"
        return (lab, f"{fn}: {_streak(fi)}; {xn}: {_streak(xi)}.")
    if group == "activity":
        a, b = fi["days_since"], xi["days_since"]
        if a is None or b is None:
            return None
        if row["x_layoff_long"] > 0:
            return (f"{xn} has been out {_months(b)}", f"Last fought {_months(b)} ago; long layoffs make a booking less likely.")
        if abs(a - b) <= 90:
            return ("Similar timelines", f"{fn} last fought {_months(a)} ago, {xn} {_months(b)} ago.")
        return (f"Last fought {_months(a)} and {_months(b)} ago", f"{fn} last fought {_months(a)} ago, {xn} {_months(b)} ago.")
    if group == "opposition":
        return ("Similar level of recent opposition" if row["opp_quality_gap"] < 60 else "Recent opposition",
                "Average Elo of the last five opponents: "
                f"{int(round(row['f_opp_elo5']))} ({fn}) vs {int(round(row['x_opp_elo5']))} ({xn}).")
    if group == "rematch":
        n = int(row["prior_meetings"])
        if n == 0:
            return None
        fw, xw = int(row["f_won_meetings"]), int(row["x_won_meetings"])
        ms = [m for m in data.meetings.get(frozenset((f, x)), []) if m[0] < cutoff]
        yr = max(ms)[0][:4] if ms else "?"
        if n == 1:
            res = f"{fn} won" if fw else (f"{xn} won" if xw else "no winner")
            return (f"Rematch: {res} the first fight ({yr})", f"They met in {yr}.")
        return (f"Rematch: {'split' if fw == xw else 'series'} {fw}-{xw}", f"They have met {n} times, last in {yr}.")
    if group == "news":
        if row.get("nw_booking", 0) > 0:
            day = data.news.booked_pair(f, x, cutoff, data.last_bout(f, cutoff)[0])
            on = f" ({date.fromisoformat(day):%B} {int(day[8:])})" if day else ""
            return ("Named together in a booking headline", f"An MMA news headline put {fn} and {xn} in the same fight{on}. "
                    "It is not official.")
        if row["nf_listed_before"] <= 0 and row.get("cancel_before", 0) > 0:
            d = row.get("cancel_days_since")
            ago = f", {_months(int(d))} ago" if d is not None and not pd.isna(d) else ""
            return ("Booked before, the bout fell through", f"{fn} vs {xn} was booked for a UFC card{ago} "
                    f"({'as the main event; ' if row.get('cancel_main', 0) > 0 else ''}Wikipedia event article) "
                    "and has not happened yet. Fights that fall through are often rebooked.")
        if row["nf_listed_before"] <= 0:
            return None
        return ("Mentioned as next opponent in news", f"{fn} vs {xn} was listed as a booked fight before "
                f"(rankings / roster notes, {_months(int(row['nf_days_since_listed']))} ago) and has not happened yet.")
    if group == "geo":
        if row["home_event_both"] > 0:
            return (f"Both from {fi['nationality']}, with a UFC event there coming up",
                    "The UFC often books local fighters against each other on home cards.")
        if row["same_nationality"] > 0:
            return (f"Both from {fi['nationality']}", "Fighters of the same country are booked together a little more often.")
        if row["same_region"] > 0:
            return ("Same region", f"{fi['nationality'] or '?'} and {xi['nationality'] or '?'}.")
        if row["x_home_event"] > 0:
            return (f"UFC event in {xi['nationality']} coming up", f"{xn} could headline a home card.")
        return None
    if group == "popularity":
        a, b = fi["pageviews"], xi["pageviews"]
        if a is None or b is None:
            return None
        return ("Similar profile" if row["pv_gap"] < 0.7 else "Different profile",
                f"About {a:,} vs {b:,} Wikipedia views a month.")
    if group == "common":
        if row["x_beat_f_conqueror"] > 0:
            return (f"{xn} beat someone who beat {fn}", "A common opponent links them.")
        if row["x_lost_to_f_victim"] > 0:
            return (f"{xn} lost to someone {fn} beat", "A common opponent links them.")
        if row["common_recent_opps"] > 0:
            return ("Common recent opponent", "They fought the same opponent in their last three fights.")
        return None
    if group == "experience":
        a, b = fi["n_fights"], xi["n_fights"]
        if row["prospect_vs_vet"] > 0:
            return (f"Prospect vs veteran ({a} vs {b} UFC fights)", "The UFC rarely matches newcomers with veterans.")
        lab = "Similar experience" if abs(a - b) <= 4 else "Different experience"
        return (f"{lab} ({a} vs {b} UFC fights)", f"{fn} has {a} UFC fights, {xn} {b}.")
    if group == "wider_mma":          # FightMatrix is a hidden input: who is close, never a value or the source
        gap = row.get("fm_elo_gap")
        if gap is None or pd.isna(gap) or (gap < FM_CLOSE) != positive:      # never "similar" as a reason against
            return None
        return ("Similar level across all of MMA" if positive else "Different level across all of MMA",
                f"{fn} and {xn} rate {'close together' if positive else 'apart'} when fights outside the UFC count too.")
    if group == "options":
        return ("Few similar options" if positive else "Many similar options",
                f"{'Few' if positive else 'Many'} other available fighters are about as good and as rested as {xn}.")
    if group == "division":
        if row["same_division"] > 0:
            return ("Same division", f"Both compete at {fi['division']}.")
        return (f"Different division ({xi['division']})", f"{xn} competes at {xi['division']}: one of them would change weight class.")
    return None


def explain(row: pd.Series, contrib: pd.Series | None, fi: dict, xi: dict, data: MatchCastData, f: str, x: str,
            cutoff: str) -> dict[str, Any]:
    """summary + factors_for / factors_against from the model contributions grouped into plain-language factors."""
    scores: dict[str, float] = {}
    if contrib is not None:
        for g, cols in FACTOR_GROUPS.items():
            scores[g] = float(sum(contrib.get(c, 0.0) for c in cols))
        # one factor for the title picture / rankings (both describe the same ranks)
        if row["title_pair"] > 0:
            scores["title"] += scores.pop("rank")
        else:
            scores["rank"] += scores.pop("title")
    pro, con = [], []
    for g, v in sorted(scores.items(), key=lambda kv: -abs(kv[1])):
        if abs(v) < FACTOR_MIN:
            continue
        t = factor_text(g, row, fi, xi, data, f, x, cutoff, v > 0)
        if t is None:
            continue
        item = {"label": t[0], "detail": t[1]}
        (pro if v > 0 else con).append(item)
    pro, con = pro[:4], con[:3]
    if pro:
        keep = (fi["name"], xi["name"], "Elo", "UFC")
        parts = [p["label"] if p["label"].startswith(keep) else p["label"][0].lower() + p["label"][1:] for p in pro[:2]]
        summary = f"{xi['name']} fits {fi['name']}'s next booking: " + " and ".join(parts) + "."
    else:
        summary = f"{xi['name']} is a plausible opponent for {fi['name']}, without a strong reason in the data."
    return {"summary": summary, "factors_for": pro, "factors_against": con}


# =============================================================================================== logging
def log_predictions(live: dict[str, Any]) -> dict[str, int]:
    """One ``nextfight_log`` row per fighter per day, written only when the prediction changed."""
    db.init_db()
    today = date.today().isoformat()
    version = (live.get("model") or {}).get("label") or f"matchcast-{MODEL_VERSION}"
    last = {r["fighter_id"]: r for r in db.query(
        """SELECT l.* FROM nextfight_log l JOIN (SELECT fighter_id, MAX(made_at) m FROM nextfight_log GROUP BY fighter_id) t
           ON t.fighter_id = l.fighter_id AND t.m = l.made_at""")}
    rows = []
    for f, rec in live["fighters"].items():
        if rec["booked"] or not rec["candidates"]:
            continue
        top5 = [{"opponent_id": c["opponent_id"], "p": round(c["p"], 4)} for c in rec["candidates"][:5]]
        r1 = top5[0]["opponent_id"]
        prev = last.get(f)
        if prev is not None and prev["rank1_opponent_id"] == r1 and \
                [t["opponent_id"] for t in json.loads(prev["top5"] or "[]")] == [t["opponent_id"] for t in top5]:
            continue        # unchanged since the last logged day (today's row, if any, is overwritten on change)
        rows.append({"fighter_id": f, "made_at": today, "rank1_opponent_id": r1, "top5": json.dumps(top5),
                     "p1": float(top5[0]["p"]), "model_version": version})
    with db.session() as conn:
        db.upsert_many(conn, "nextfight_log", rows, ["fighter_id", "made_at"])
    return {"logged": len(rows), "fighters": len(live["fighters"])}


def score_calls() -> dict[str, int]:
    """Bouts that appeared in ``scheduled_bouts``: a "called it" when MatchCast's #1 for either fighter named the
    opponent at least CALL_MIN_DAYS before the bout was first seen (and after that fighter's previous bout)."""
    try:
        sched = db.query("""SELECT s.fighter1_id f1, s.fighter2_id f2, MIN(s.first_seen_at) seen, s.event_id,
                                   MAX(e.name) event_name, MAX(e.date) event_date
                            FROM scheduled_bouts s LEFT JOIN events e ON e.event_id = s.event_id
                            WHERE s.fighter1_id IS NOT NULL AND s.fighter2_id IS NOT NULL AND s.first_seen_at IS NOT NULL
                            GROUP BY s.fighter1_id, s.fighter2_id, s.event_id""")
    except Exception:
        return {"calls": 0}
    found = []
    for b in sched:
        seen = b["seen"][:10]
        latest = (date.fromisoformat(seen) - timedelta(days=CALL_MIN_DAYS)).isoformat()
        for f, x in ((b["f1"], b["f2"]), (b["f2"], b["f1"])):
            prev = db.query("""SELECT MAX(e.date) d FROM bouts bb JOIN events e USING(event_id)
                               WHERE e.status='completed' AND e.date < ? AND (bb.fighter1_id=? OR bb.fighter2_id=?)""",
                            (seen, f, f))[0]["d"] or "0000"
            hit = db.query("""SELECT made_at, p1 FROM nextfight_log WHERE fighter_id=? AND rank1_opponent_id=?
                              AND made_at <= ? AND made_at > ? ORDER BY made_at LIMIT 1""", (f, x, latest, prev))
            if hit:
                h = hit[0]
                found.append({"fighter_id": f, "opponent_id": x, "predicted_at": h["made_at"], "announced_at": seen,
                              "days_early": (date.fromisoformat(seen) - date.fromisoformat(h["made_at"])).days,
                              "rank": 1, "p": h["p1"], "event_id": b["event_id"], "event_name": b["event_name"],
                              "event_date": b["event_date"]})
    with db.session() as conn:
        for r in found:
            conn.execute("""INSERT OR IGNORE INTO nextfight_calls(fighter_id, opponent_id, predicted_at, announced_at,
                            days_early, rank, p, event_id, event_name, event_date, scored_at)
                            VALUES (:fighter_id, :opponent_id, :predicted_at, :announced_at, :days_early, :rank, :p,
                            :event_id, :event_name, :event_date, datetime('now'))""", r)
    return {"calls": len(found)}


def calls() -> list[dict[str, Any]]:
    """The "called it" achievements (newest announcement first), with names."""
    try:
        rows = db.query("SELECT * FROM nextfight_calls ORDER BY announced_at DESC, fighter_id")
    except Exception:
        return []
    names = {r["fighter_id"]: r["name"] for r in db.query("SELECT fighter_id, name FROM fighters")}
    return [{"fighter": names.get(r["fighter_id"], r["fighter_id"]), "fighter_id": r["fighter_id"],
             "opponent": names.get(r["opponent_id"], r["opponent_id"]), "opponent_id": r["opponent_id"],
             "predicted_at": r["predicted_at"], "announced_at": r["announced_at"], "days_early": r["days_early"],
             "rank": r["rank"], "p": r["p"], "event": r["event_name"], "event_date": r["event_date"]} for r in rows]


def track(train_if_missing: bool = False) -> dict[str, Any]:
    """Daily step (``live_record.run``): score new announcements against the log, then log today's predictions.
    The model itself is trained by ``python -m ufcpredictor matchcast`` (a separate pipeline step)."""
    out: dict[str, Any] = {"scored": score_calls()}
    if load() is None:
        if not train_if_missing:
            return {**out, "logged": {"error": "MatchCast is not trained (python -m ufcpredictor matchcast)"}}
        train(with_backtest=False)
    t0 = time.time()
    live = live_predictions(with_factors=False, keep_all=True)
    out["logged"] = log_predictions(live)
    try:   # internal benchmark log (market_benchmark.py): today's probability of each logged question; never exported
        from .market_benchmark import snapshot_matchcast

        out["hidden_benchmark"] = snapshot_matchcast(live)
    except Exception as exc:
        log.warning("hidden benchmark snapshot skipped: %s", exc)
    out["seconds"] = round(time.time() - t0, 1)
    return out


# =============================================================================================== export payloads
def popularity(months: int = 12) -> dict[str, int]:
    """English Wikipedia page views per fighter over the last ``months`` stored months (only orders the
    "who will they fight next" list - not a model input). Empty when the tables are missing."""
    try:
        last = db.query("SELECT MAX(month) AS m FROM pageviews")[0]["m"]
        if not last:
            return {}
        y, m = map(int, last.split("-"))
        k = y * 12 + (m - 1) - (months - 1)
        since = f"{k // 12:04d}-{k % 12 + 1:02d}"
        rows = db.query("""SELECT w.fighter_id AS f, SUM(p.views) AS v FROM wiki_titles w
                           JOIN pageviews p ON p.wiki_title = w.wiki_title WHERE p.month >= ? GROUP BY w.fighter_id""", (since,))
        return {r["f"]: int(r["v"] or 0) for r in rows}
    except Exception as exc:  # noqa: BLE001 - the list still works in division order
        log.warning("MatchCast popularity order unavailable: %s", exc)
        return {}


def export_payloads(live: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(index.json, {fighter_id: <fighter>.json}) of the static-export contract (docs/CONTRACTS.md)."""
    ev = live.get("evaluation") or {}
    evaluation = {"top1": ev.get("top1"), "top3": ev.get("top3"), "top5": ev.get("top5"), "n": ev.get("n"),
                  "horizon_days": ev.get("horizon_days", HORIZON_DAYS)}
    model = live.get("model") or model_info()
    idx_rows, files = [], {}
    for f, rec in live["fighters"].items():
        fi = rec["fighter"]
        top = rec["candidates"][0] if rec["candidates"] else None
        idx_rows.append({"fighter_id": f, "name": fi["name"], "division": fi["division"], "rank": fi["rank"],
                         "booked": rec["booked"] is not None,
                         "top": {"opponent_id": top["opponent_id"], "name": top["name"], "p": top["p"]} if top else None})
        files[f] = {"fighter": {k: fi[k] for k in ("fighter_id", "name", "division", "rank", "ufc_record", "last_fight")},
                    "booked": rec["booked"], "as_of": live["as_of"], "model": model,
                    "candidates": [{k: c[k] for k in ("opponent_id", "name", "division", "rank", "ufc_record", "p",
                                                      "summary", "factors_for", "factors_against")}
                                   for c in rec["candidates"][:TOP_N]],
                    "p_other": rec["p_other"], "evaluation": evaluation, "disclaimer": DISCLAIMER}
    # champions first, then the most-followed fighters (Wikipedia page views, last 12 months), then by division and rank
    pop = popularity()
    idx_rows.sort(key=lambda r: (r["rank"] != 0, -pop.get(r["fighter_id"], 0), r["division"] or "~",
                                 r["rank"] if r["rank"] is not None else 99, r["name"]))
    index = {"model": model, "as_of": live["as_of"], "evaluation": evaluation, "fighters": idx_rows}
    return index, files
