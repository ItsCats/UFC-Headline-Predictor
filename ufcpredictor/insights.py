"""Stats explorer: aggregate views over the UFC history stored in the database.

Answers questions such as "which countries produce the best fighters?", "which weight
division has the most knockouts?", "how has the sport changed per year?" and "who holds
the records?". Everything is derived from the DB tables (``events``, ``bouts``,
``bout_stats``, ``fighters``, ``rankings_snapshots`` / ``ranking_entries``) – never from
the network – and every public function returns a JSON-safe ``dict``:

* ``filters``      – the filters that were applied (echo),
* ``definitions``  – plain-English definition of every computed number,
* ``note``         – ``None`` or an explanation when the result is empty,
* ``warnings``     – data-coverage caveats (e.g. missing nationalities),
* ``data_as_of``   – date of the newest completed bout in the database,
* plus the function-specific payload (``countries``, ``divisions``, ``years``, ...).

Conventions shared by all functions
-----------------------------------
* Only bouts of **completed** events are used.
* *Decisive bout* = a bout with a winner (``result == 'win'``). Draws and no contests
  (``nc``, which includes overturned results and "could not continue") are excluded from
  every method rate (KO/TKO rate, finish rate, ...), so those rates sum to 1 over
  KO/TKO + SUB + decision + DQ + other.
* *Scored bout* = decisive or draw (i.e. everything but no contests). Fight-time and
  per-minute statistics use scored bouts.
* Win rates exclude draws and no contests: ``wins / (wins + losses)``.
* Elo ratings come from :func:`ufcpredictor.features.elo.compute_elo` over the full UFC
  history (filters never change the ratings themselves, only which bouts/fighters are shown).

The heavy lifting (loading tables, Elo, the per-fighter "appearance" table) happens once
per database state and is cached in-process, keyed on a cheap fingerprint of the DB
(row counts + max dates), so repeated API calls cost a few pandas group-bys.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from . import db
from .config import get_settings
from .errors import DataValidationError
from .features.elo import BASE as ELO_BASE
from .features.elo import compute_elo
from .ingest.normalize import DIVISIONS, OTHER_WEIGHTS, canonical_country, canonical_division
from .logging_setup import get_logger

COMPONENT = "insights"
log = get_logger(__name__)

# ----------------------------------------------------------------------------- parameters
ACTIVE_DAYS = 730                 # "active" = fought in the UFC within 2 years of the reference date
PRIOR_STRENGTH = 20               # Beta-prior strength (pseudo-bouts) of the shrunk country win rate
SCORE_TOP_N = 5                   # country score = mean Elo of the top-5 active fighters
TOP_FIGHTERS_N = 3                # top fighters listed per country
FINISH_RATE_MIN_FIGHTS = 8        # leaders('finish_rate') minimum UFC bouts
HIGHLIGHT_MIN_DECISIVE = 30       # highlights only consider divisions with >= 30 decisive bouts
MIN_STAT_BOUTS = 10               # per-minute / per-fight stat rates need >= 10 bouts with that stat
META_SWITCH_DATE = "2026-06-20"   # UFC's Meta rankings are the official list from this date
RANKINGS_SOURCE_PRIORITY = {"ufc.com": 0, "wikipedia": 1, "octagon": 2}
RANKINGS_MAX_LAG_DAYS = 45        # a source's latest snapshot must be within 45 days of the newest one
MAX_LIMIT = 500
USA = "United States"
DECISION_METHODS = ("DEC_U", "DEC_S", "DEC_M")
NC_METHODS = ("CNC", "OVERTURNED")
METHOD_ORDER = ["KO/TKO", "SUB", "DEC_U", "DEC_S", "DEC_M", "DQ", "OTHER", "CNC", "OVERTURNED"]
METHOD_LABELS = {
    "KO/TKO": "KO/TKO",
    "SUB": "Submission",
    "DEC_U": "Unanimous decision",
    "DEC_S": "Split decision",
    "DEC_M": "Majority decision",
    "DQ": "Disqualification",
    "OTHER": "Other",
    "CNC": "Could not continue (no contest)",
    "OVERTURNED": "Overturned (no contest)",
    "DRAW": "Draw",
    "NC": "No contest",
    "UNKNOWN": "Unknown",
}
DIVISION_ORDER = list(DIVISIONS) + sorted(OTHER_WEIGHTS)

LEADER_CATEGORIES: dict[str, str] = {
    "wins": "UFC wins.",
    "ko_wins": "UFC wins by KO/TKO.",
    "sub_wins": "UFC wins by submission.",
    "title_fight_wins": "Wins in UFC title bouts (undisputed or interim).",
    "main_events": "Bouts fought as the main event (bout_order 0) of a UFC card.",
    "fights": "UFC bouts fought (all results, no contests included).",
    "win_streak": ("Longest run of consecutive UFC wins in the selected years. A loss or a draw (in any division) "
                   "ends a streak; no contests are skipped (they neither extend nor end it). With a division filter "
                   "only the wins in that division are counted."),
    "elo_peak": "Highest Elo rating reached after any UFC bout in the selected years.",
    "elo_current": ("Elo rating after the fighter's latest UFC bout, active fighters only: fought within 2 years "
                    "of the reference date and - for the current view - still on the UFC roster (retired and "
                    "released fighters are left out)."),
    "finish_rate": (f"Share of the fighter's UFC wins that came by KO/TKO or submission; minimum "
                    f"{FINISH_RATE_MIN_FIGHTS} UFC bouts (ties broken by number of finishes)."),
    "sig_strikes_landed": "Significant strikes landed (UFCStats per-fight totals; bouts without this stat are skipped).",
    "takedowns_landed": "Takedowns landed (UFCStats per-fight totals; bouts without this stat are skipped).",
    "knockdowns": "Knockdowns scored (UFCStats per-fight totals; bouts without this stat are skipped).",
}

_COMMON_DEFS = {
    "completed_bouts": "Only bouts of completed UFC events stored in the database are counted.",
    "decisive_bout": ("A bout with a winner (result 'win'). Draws and no contests (incl. overturned results and "
                      "'could not continue') are excluded from all method rates."),
    "scored_bout": "Decisive bouts plus draws, i.e. every bout except no contests.",
    "year_filters": "since_year / until_year are inclusive and refer to the event date.",
}

_EMPTY_NOTE = ("No completed UFC bouts in the database yet - run a data update "
               "(Data Sources page or `python -m ufcpredictor update`).")
_NO_MATCH_NOTE = "No completed bouts match the selected filters."


# ============================================================================ JSON helpers
def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to Python types; NaN/inf/NA -> None."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        if pd.isna(obj):
            return None
        return obj.strftime("%Y-%m-%d")
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _rate(num: Any, den: Any, nd: int = 4) -> float | None:
    """``num / den`` rounded, or ``None`` when the denominator is 0/missing."""
    try:
        num, den = float(num), float(den)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(den) or den <= 0 or not math.isfinite(num):
        return None
    return round(num / den, nd)


def _round(x: Any, nd: int) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _rate_cols(num: pd.Series, den: pd.Series, nd: int = 4, scale: float = 1.0) -> pd.Series:
    """Vectorised ``num / den * scale`` with NaN where den <= 0."""
    num = num.astype(float)
    den = den.astype(float)
    out = (num / den.where(den > 0)) * scale
    return out.round(nd)


# ============================================================================ cached data
@dataclass
class _Rankings:
    snapshot_id: int
    source: str
    published_at: str
    system: str | None
    entries: pd.DataFrame          # division, rank, is_champion, is_interim, fighter_id, fighter_name, nationality

    @property
    def label(self) -> str:
        sys_part = f" ({self.system} rankings)" if self.system else ""
        return f"{self.source} {self.published_at[:10]}{sys_part}"


@dataclass
class _Data:
    key: tuple
    bouts: pd.DataFrame            # one row per completed bout, chronological
    apps: pd.DataFrame             # one row per (bout, fighter) appearance, chronological
    fighters: pd.DataFrame         # index fighter_id: name, nationality, division, last_date, elo_current, w/l/d/nc
    latest_date: str | None
    rankings: _Rankings | None
    built_seconds: float

    @property
    def empty(self) -> bool:
        return self.bouts.empty


_cache_lock = threading.Lock()
_cache: _Data | None = None


def clear_cache() -> None:
    """Forget the cached tables (call after a data update; the fingerprint normally catches it anyway)."""
    global _cache
    with _cache_lock:
        _cache = None


def _fingerprint() -> tuple:
    """Cheap DB-state key: counts + max dates/timestamps of the tables insights reads.

    Also includes column counts / totals that change when rows are updated in place without a new
    ``retrieved_at`` (e.g. entity resolution filling fighter ids, a stats backfill filling ``kd``).
    """
    sql = """SELECT
        (SELECT COUNT(*) FROM bouts), (SELECT MAX(retrieved_at) FROM bouts),
        (SELECT COUNT(fighter1_id) + COUNT(fighter2_id) || ':' || COUNT(winner_id) || ':' || COUNT(weight_class)
           FROM bouts),
        (SELECT COUNT(*) FROM events), (SELECT MAX(date) FROM events WHERE status='completed'),
        (SELECT COUNT(*) FROM fighters), (SELECT COUNT(nationality) FROM fighters),
        (SELECT TOTAL(LENGTH(nationality)) FROM fighters), (SELECT MAX(retrieved_at) FROM fighters),
        (SELECT COUNT(*) FROM events WHERE status='completed'), (SELECT MAX(retrieved_at) FROM events),
        (SELECT COUNT(*) || ':' || COUNT(kd) || ':' || TOTAL(kd) || ':' || TOTAL(sig_landed) || ':' || TOTAL(td_landed)
           FROM bout_stats),
        (SELECT COUNT(*) FROM rankings_snapshots), (SELECT MAX(snapshot_id) FROM rankings_snapshots),
        (SELECT MAX(published_at) || ':' || MIN(published_at) FROM rankings_snapshots),
        (SELECT COUNT(*) FROM ranking_entries), (SELECT COUNT(fighter_id) FROM ranking_entries)"""
    with db.reader() as conn:
        row = tuple(conn.execute(sql).fetchone())
    return (str(get_settings().db_path),) + row


def _get_data() -> _Data:
    global _cache
    key = _fingerprint()
    with _cache_lock:
        if _cache is not None and _cache.key == key:
            return _cache
        data = _build(key)
        _cache = data
        return data


def _str_or_none(s: pd.Series) -> pd.Series:
    """Object series with empty strings / NA mapped to None (pandas 2 and 3 safe)."""
    s = s.astype(object)
    return s.where(s.notna() & (s.astype(str).str.strip() != ""), None)


def _build(key: tuple) -> _Data:
    t0 = time.perf_counter()
    bouts = db.read_df(
        """SELECT b.bout_id, b.event_id, e.date, e.name AS event_name, e.country AS event_country, e.event_type,
                  b.bout_order, b.is_main_event, b.fighter1_id, b.fighter2_id, b.fighter1_name, b.fighter2_name,
                  b.winner_id, b.result, b.method, b.round, b.time_sec, b.total_time_sec, b.scheduled_rounds,
                  b.weight_class, b.is_title_bout, b.is_interim_title, b.is_womens
           FROM bouts b JOIN events e ON e.event_id = b.event_id
           WHERE e.status = 'completed' AND e.date IS NOT NULL""")
    stats = db.read_df(
        "SELECT bout_id, fighter_id, kd, sig_landed, sig_attempted, td_landed, td_attempted, sub_att, ctrl_sec "
        "FROM bout_stats")
    fighters = db.read_df("SELECT fighter_id, name, nationality FROM fighters")

    bouts = _prepare_bouts(bouts, stats)
    elo = _compute_elo(bouts)
    apps = _prepare_apps(bouts, stats, elo, fighters)
    fighter_tbl = _prepare_fighters(apps, fighters)
    latest = str(bouts["date"].max()) if not bouts.empty else None
    try:
        rankings = _load_rankings()
    except Exception as exc:  # rankings are optional context; never break the stats explorer
        log.warning("insights: could not load the current rankings snapshot (%s: %s); champions / ranked counts "
                    "will be empty", type(exc).__name__, exc, exc_info=get_settings().debug)
        rankings = None
    secs = time.perf_counter() - t0
    log.info("insights: built tables (%d bouts, %d appearances, %d fighters, rankings=%s) in %.2fs",
             len(bouts), len(apps), len(fighter_tbl), rankings.label if rankings else "none", secs)
    return _Data(key, bouts, apps, fighter_tbl, latest, rankings, secs)


def _prepare_bouts(bouts: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    for c in ("is_title_bout", "is_interim_title", "is_womens", "is_main_event", "bout_order"):
        bouts[c] = pd.to_numeric(bouts[c], errors="coerce").fillna(0).astype(int)
    for c in ("round", "time_sec", "total_time_sec", "scheduled_rounds"):
        bouts[c] = pd.to_numeric(bouts[c], errors="coerce").astype(float)
    for c in ("fighter1_id", "fighter2_id", "winner_id", "result", "method", "weight_class", "event_country",
              "event_type", "event_name", "fighter1_name", "fighter2_name"):
        bouts[c] = _str_or_none(bouts[c])
    bouts["date"] = bouts["date"].astype(str).str[:10]
    # drop rows whose event date is not a real YYYY-MM-DD date (string max/compare logic relies on it)
    valid = pd.to_datetime(bouts["date"], format="%Y-%m-%d", errors="coerce").notna()
    if not bool(valid.all()):
        bad = bouts.loc[~valid, "event_id"].unique()
        log.warning("insights: ignoring %d bouts of %d events with an invalid date (e.g. %s)",
                    int((~valid).sum()), len(bad), ", ".join(map(str, bad[:3])))
        bouts = bouts[valid.to_numpy()]
    bouts = bouts.sort_values(["date", "event_id", "bout_order"], ascending=[True, True, False], kind="mergesort")
    bouts = bouts.reset_index(drop=True)
    bouts["seq"] = np.arange(len(bouts))
    bouts["year"] = pd.to_numeric(bouts["date"].str[:4], errors="coerce").fillna(0).astype(int)

    res = bouts["result"]
    meth = bouts["method"]
    decisive = (res == "win").to_numpy(dtype=bool)
    draw = (res == "draw").to_numpy(dtype=bool)
    m = meth.to_numpy(dtype=object)
    is_ko = decisive & (m == "KO/TKO")
    is_sub = decisive & (m == "SUB")
    is_dec = decisive & np.isin(m, DECISION_METHODS)
    is_dq = decisive & (m == "DQ")
    is_other = decisive & ~(is_ko | is_sub | is_dec | is_dq)
    bouts["is_decisive"] = decisive.astype(int)
    bouts["is_draw"] = draw.astype(int)
    bouts["is_nc"] = (~(decisive | draw)).astype(int)
    bouts["is_scored"] = (decisive | draw).astype(int)
    bouts["is_ko"] = is_ko.astype(int)
    bouts["is_sub"] = is_sub.astype(int)
    bouts["is_dec"] = is_dec.astype(int)
    bouts["is_dq"] = is_dq.astype(int)
    bouts["is_other_win"] = is_other.astype(int)
    bouts["is_finish"] = (is_ko | is_sub).astype(int)
    rnd = bouts["round"].to_numpy(dtype=float)
    bouts["is_r1_finish"] = ((is_ko | is_sub) & (rnd == 1)).astype(int)
    # outcome category used for the method split
    split = np.where(decisive, np.where(np.isin(m, METHOD_ORDER[:7]), m, "OTHER"), np.where(draw, "DRAW", "NC"))
    bouts["split"] = split.astype(object)

    # fight time (scored bouts with a known, positive total time)
    tsec = bouts["total_time_sec"].to_numpy(dtype=float)
    time_ok = (decisive | draw) & np.isfinite(tsec) & (tsec > 0)
    bouts["t_ok"] = time_ok.astype(int)
    bouts["t_min"] = np.where(time_ok, tsec / 60.0, 0.0)

    # per-bout stat totals (both fighters). Coverage differs per column (e.g. knockdowns are missing
    # for many bouts), so each statistic is only used where BOTH fighters have a value for it.
    stat_cols = (("sig_landed", "sig"), ("td_landed", "td"), ("kd", "kd"))
    if not stats.empty:
        st = stats.copy()
        spec = {}
        for c, short in stat_cols:
            st[c] = pd.to_numeric(st[c], errors="coerce")
            spec[f"n_{short}"] = (c, "count")
            spec[f"sum_{short}"] = (c, "sum")
        agg = st.groupby("bout_id").agg(**spec)
        bouts = bouts.merge(agg, how="left", left_on="bout_id", right_index=True)
    else:
        for _, short in stat_cols:
            bouts[f"n_{short}"] = 0.0
            bouts[f"sum_{short}"] = 0.0
    t_min = bouts["t_min"].to_numpy(dtype=float)
    for _, short in (("sig_landed", "sig"), ("td_landed", "td")):
        ok = time_ok & (bouts[f"n_{short}"].fillna(0).to_numpy(dtype=float) >= 2)
        bouts[f"{short}_ok"] = ok.astype(int)
        bouts[f"{short}_min"] = np.where(ok, t_min, 0.0)
        bouts[f"{short}_tot"] = np.where(ok, bouts[f"sum_{short}"].fillna(0).to_numpy(dtype=float), 0.0)
    # knockdowns per fight: scored bouts with knockdown data for both fighters (time not required)
    kd_ok = (decisive | draw) & (bouts["n_kd"].fillna(0).to_numpy(dtype=float) >= 2)
    bouts["kd_ok"] = kd_ok.astype(int)
    bouts["kd_tot"] = np.where(kd_ok, bouts["sum_kd"].fillna(0).to_numpy(dtype=float), 0.0)
    return bouts


def _compute_elo(bouts: pd.DataFrame) -> pd.DataFrame:
    cols = ["bout_id", "date", "event_id", "bout_order", "fighter1_id", "fighter2_id", "winner_id",
            "result", "method", "is_title_bout"]
    if bouts.empty:
        return pd.DataFrame(columns=["bout_id", "fighter_id", "pre_elo", "post_elo", "expected"])
    df = bouts[cols].copy()
    # compute_elo scores any result other than 'nc'/'draw' as a decision for winner_id (fighter1 loses
    # when it is missing): bouts with an unknown result must not move ratings, so treat them as no contests
    df["result"] = df["result"].where(df["result"].isin(["win", "draw", "nc"]), "nc")
    rows = compute_elo(df)
    return rows[["bout_id", "fighter_id", "pre_elo", "post_elo", "expected"]]


def _prepare_apps(bouts: pd.DataFrame, stats: pd.DataFrame, elo: pd.DataFrame,
                  fighters: pd.DataFrame) -> pd.DataFrame:
    keep = ["bout_id", "event_id", "event_name", "date", "year", "seq", "bout_order", "is_main_event",
            "weight_class", "is_title_bout", "is_interim_title", "result", "method", "round", "split",
            "is_decisive", "is_draw", "winner_id"]
    a = bouts[keep + ["fighter1_id", "fighter2_id", "fighter1_name", "fighter2_name"]]
    side1 = a.rename(columns={"fighter1_id": "fighter_id", "fighter2_id": "opp_id",
                              "fighter1_name": "bout_name", "fighter2_name": "opp_name"})
    side2 = a.rename(columns={"fighter2_id": "fighter_id", "fighter1_id": "opp_id",
                              "fighter2_name": "bout_name", "fighter1_name": "opp_name"})
    side1 = side1.assign(side=0)
    side2 = side2.assign(side=1)
    apps = pd.concat([side1, side2], ignore_index=True)
    apps = apps[apps["fighter_id"].notna()]
    apps = apps.sort_values(["seq", "side"], kind="mergesort").reset_index(drop=True)

    fid = apps["fighter_id"].to_numpy(dtype=object)
    opp = apps["opp_id"].to_numpy(dtype=object)
    win = apps["winner_id"].to_numpy(dtype=object)
    decisive = apps["is_decisive"].to_numpy(dtype=bool)
    draw = apps["is_draw"].to_numpy(dtype=bool)
    is_w = decisive & (win == fid)
    is_l = decisive & ~is_w & (win == opp) & pd.notna(opp)
    apps["outcome"] = np.select([is_w, is_l, draw], ["W", "L", "D"], default="NC").astype(object)
    apps["w"] = is_w.astype(int)
    apps["l"] = is_l.astype(int)
    apps["d"] = draw.astype(int)
    apps["nc"] = (~(is_w | is_l | draw)).astype(int)
    split = apps["split"].to_numpy(dtype=object)
    apps["ko_w"] = (is_w & (split == "KO/TKO")).astype(int)
    apps["sub_w"] = (is_w & (split == "SUB")).astype(int)
    apps["dec_w"] = (is_w & np.isin(split, DECISION_METHODS)).astype(int)
    title = apps["is_title_bout"].to_numpy(dtype=bool)
    interim = apps["is_interim_title"].to_numpy(dtype=bool)
    apps["title_w"] = (is_w & title).astype(int)
    apps["und_title_w"] = (is_w & title & ~interim).astype(int)
    apps["prior_fights"] = apps.groupby("fighter_id", sort=False).cumcount()

    if not stats.empty:
        st = stats[["bout_id", "fighter_id", "kd", "sig_landed", "td_landed"]].copy()
        for c in ("kd", "sig_landed", "td_landed"):
            st[c] = pd.to_numeric(st[c], errors="coerce")
        st = st.drop_duplicates(["bout_id", "fighter_id"])
        apps = apps.merge(st, how="left", on=["bout_id", "fighter_id"])
    else:
        for c in ("kd", "sig_landed", "td_landed"):
            apps[c] = np.nan
    if not elo.empty:
        e = elo.drop_duplicates(["bout_id", "fighter_id"])
        apps = apps.merge(e, how="left", on=["bout_id", "fighter_id"])
    else:
        for c in ("pre_elo", "post_elo", "expected"):
            apps[c] = np.nan
    for c in ("pre_elo", "post_elo", "expected"):
        apps[c] = pd.to_numeric(apps[c], errors="coerce").astype(float)

    nat = fighters[["fighter_id", "nationality"]].drop_duplicates("fighter_id").copy()
    nat["nationality"] = _str_or_none(nat["nationality"])
    apps = apps.merge(nat, how="left", on="fighter_id")
    apps["nationality"] = _str_or_none(apps["nationality"])
    return apps.sort_values(["seq", "side"], kind="mergesort").reset_index(drop=True)


def _prepare_fighters(apps: pd.DataFrame, fighters: pd.DataFrame) -> pd.DataFrame:
    if apps.empty:
        return pd.DataFrame(columns=["name", "nationality", "division", "last_date", "elo_current",
                                     "wins", "losses", "draws", "nc", "fights"])
    g = apps.groupby("fighter_id", sort=False)
    out = g.agg(bout_name=("bout_name", "last"), last_date=("date", "last"), elo_current=("post_elo", "last"),
                wins=("w", "sum"), losses=("l", "sum"), draws=("d", "sum"), nc=("nc", "sum"),
                fights=("bout_id", "size"))
    div_apps = apps[apps["weight_class"].isin(DIVISIONS)]
    out["division"] = div_apps.groupby("fighter_id", sort=False)["weight_class"].last()
    f = fighters.drop_duplicates("fighter_id").set_index("fighter_id")
    out["name"] = _str_or_none(f["name"].reindex(out.index)) if not f.empty else None
    out["name"] = out["name"].where(out["name"].notna(), out["bout_name"])
    nat = f["nationality"].reindex(out.index) if not f.empty else pd.Series(None, index=out.index, dtype=object)
    out["nationality"] = _str_or_none(nat)
    out["division"] = _str_or_none(out["division"])
    return out.drop(columns=["bout_name"])


def _load_rankings() -> _Rankings | None:
    """Pick the current rankings snapshot.

    Each source's newest snapshot competes if it is no more than ``RANKINGS_MAX_LAG_DAYS``
    older than the newest snapshot overall; among those the source preference is
    ufc.com > wikipedia > octagon. Snapshots published on/after ``META_SWITCH_DATE`` use the
    Meta ranking system when present (the unprefixed divisions); earlier ones use the media
    rankings (stored with a ``media:`` prefix when both systems are present).
    """
    snaps = db.read_df("SELECT snapshot_id, source, published_at, system FROM rankings_snapshots")
    if snaps.empty:
        return None
    snaps["published_at"] = snaps["published_at"].astype(str)
    snaps["pub_day"] = pd.to_datetime(snaps["published_at"].str[:10], format="%Y-%m-%d", errors="coerce")
    if snaps["pub_day"].isna().any():
        log.warning("insights: ignoring %d rankings snapshot(s) with an unparseable published_at",
                    int(snaps["pub_day"].isna().sum()))
        snaps = snaps[snaps["pub_day"].notna()]
        if snaps.empty:
            return None
    snaps = snaps.sort_values(["published_at", "snapshot_id"], kind="mergesort")
    newest = snaps["pub_day"].max()
    latest = snaps.groupby("source", sort=False).tail(1).copy()
    latest["age"] = (newest - latest["pub_day"]).dt.days
    latest["prio"] = [RANKINGS_SOURCE_PRIORITY.get(s, 9) for s in latest["source"]]
    cand = latest.sort_values(["prio", "published_at"], ascending=[True, False], kind="mergesort")
    fresh = cand[cand["age"] <= RANKINGS_MAX_LAG_DAYS]
    stale = cand[cand["age"] > RANKINGS_MAX_LAG_DAYS].sort_values("published_at", ascending=False)
    for s in pd.concat([fresh, stale]).itertuples(index=False):
        ent = db.read_df(
            "SELECT division, rank, is_champion, is_interim, fighter_id, fighter_name, nationality "
            "FROM ranking_entries WHERE snapshot_id = ?", (int(s.snapshot_id),))
        if ent.empty:
            continue
        ent["division"] = ent["division"].astype(str)
        is_media_prefixed = ent["division"].str.startswith("media:")
        sys_str = str(s.system or "")
        plain = ent[~is_media_prefixed].copy()
        media = ent[is_media_prefixed].copy()
        media["division"] = media["division"].str[len("media:"):]
        if s.published_at[:10] >= META_SWITCH_DATE or media.empty:
            primary, fallback = plain, media
            system = "meta" if "meta" in sys_str else ("media" if "media" in sys_str else None)
        else:
            primary, fallback = media, plain
            system = "media"
        primary = primary[primary["division"].isin(DIVISIONS)]
        # a division missing from the preferred ranking system is taken from the other one
        fallback = fallback[fallback["division"].isin(DIVISIONS) & ~fallback["division"].isin(primary["division"])]
        use = pd.concat([primary, fallback], ignore_index=True) if not fallback.empty else primary
        if use.empty:
            continue
        for c in ("is_champion", "is_interim", "rank"):
            use[c] = pd.to_numeric(use[c], errors="coerce").fillna(0).astype(int)
        use["fighter_id"] = _str_or_none(use["fighter_id"])
        use["nationality"] = _str_or_none(use["nationality"])
        return _Rankings(int(s.snapshot_id), str(s.source), str(s.published_at), system, use.reset_index(drop=True))
    return None


# ============================================================================ filters
def _parse_year(value: Any, name: str) -> int | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        y = int(value)
    except (TypeError, ValueError):
        raise DataValidationError(f"{name} must be a year like 2015, got {value!r}", component=COMPONENT,
                                  hint="Use a four-digit year or leave the filter empty.") from None
    if not 1990 <= y <= 2100:
        raise DataValidationError(f"{name}={y} is outside the supported range 1990-2100", component=COMPONENT,
                                  hint="Use a four-digit year between 1993 and the current year.")
    return y


def _parse_division(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("all", "any", "*"):
        return None
    for d in DIVISION_ORDER:
        if text.lower() == d.lower():
            return d
    canon = canonical_division(text)
    if canon in DIVISION_ORDER:
        return canon
    raise DataValidationError(f"Unknown division {value!r}", component=COMPONENT,
                              hint="Use one of: " + ", ".join(DIVISION_ORDER) + ".",
                              details={"allowed": DIVISION_ORDER})


def _parse_int(value: Any, name: str, default: int, lo: int = 0, hi: int = 10_000) -> int:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return default
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise DataValidationError(f"{name} must be an integer, got {value!r}", component=COMPONENT,
                                  hint=f"Use a whole number between {lo} and {hi}.") from None
    if not lo <= v <= hi:
        raise DataValidationError(f"{name}={v} is outside {lo}..{hi}", component=COMPONENT,
                                  hint=f"Use a whole number between {lo} and {hi}.")
    return v


def _filters(since_year: Any, until_year: Any, division: Any) -> tuple[int | None, int | None, str | None]:
    s = _parse_year(since_year, "since_year")
    u = _parse_year(until_year, "until_year")
    if s is not None and u is not None and s > u:
        raise DataValidationError(f"since_year ({s}) is after until_year ({u})", component=COMPONENT,
                                  hint="Swap the two years or clear one of them.")
    return s, u, _parse_division(division)


def _window(df: pd.DataFrame, since: int | None, until: int | None, division: str | None) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    if since is not None:
        mask &= df["year"].to_numpy() >= since
    if until is not None:
        mask &= df["year"].to_numpy() <= until
    if division is not None:
        mask &= (df["weight_class"] == division).to_numpy(dtype=bool)
    return df[mask] if not mask.all() else df


def _reference_date(data: _Data, until: int | None) -> str | None:
    """Date used for 'active' and 'current Elo': newest bout up to ``until_year`` (all divisions)."""
    if data.empty:
        return None
    if until is None:
        return data.latest_date
    d = data.bouts.loc[data.bouts["year"] <= until, "date"]
    return str(d.max()) if not d.empty else None


def _state_as_of(data: _Data, ref: str | None) -> pd.DataFrame:
    """Per fighter: Elo after their last bout on/before ``ref`` and whether they are active then."""
    if ref is None or data.apps.empty:
        return pd.DataFrame(columns=["elo", "last_date", "active"])
    a = data.apps if ref >= (data.latest_date or "") else data.apps[data.apps["date"] <= ref]
    st = a.groupby("fighter_id", sort=False).agg(elo=("post_elo", "last"), last_date=("date", "last"))
    cutoff = (pd.Timestamp(ref) - pd.Timedelta(days=ACTIVE_DAYS)).strftime("%Y-%m-%d")
    st["active"] = st["last_date"] >= cutoff
    if ref >= (data.latest_date or ""):
        # "active" today also means still under contract: retired / released fighters (no longer on the UFC
        # roster, sources/roster.py) are not active even if their last bout was recent
        try:
            from .sources import roster

            gone = {f for f, v in roster.unavailable().items() if v and v.get("code") != "suspended"}
        except Exception:
            gone = set()
        if gone:
            st.loc[st.index.isin(list(gone)), "active"] = False
    return st


def _base(data: _Data | None, filters: dict, definitions: dict, note: str | None = None,
          warnings: list[str] | None = None) -> dict:
    return {
        "filters": filters,
        "definitions": {**_COMMON_DEFS, **definitions},
        "note": note,
        "warnings": list(warnings or []),
        "data_as_of": data.latest_date if data is not None else None,
    }


def _nationality_warning(data: _Data) -> list[str]:
    if data.fighters.empty:
        return []
    known = int(data.fighters["nationality"].notna().sum())
    total = len(data.fighters)
    if known == 0:
        return ["No fighter nationalities are stored yet, so country statistics are unavailable "
                "(nationalities come from Wikipedia rankings, ESPN and Sherdog during a data update)."]
    if known / total < 0.8:
        return [f"Nationality is known for only {known} of {total} UFC fighters ({known / total:.0%}); "
                "country statistics cover those fighters only."]
    return []


def _fighter_ref(data: _Data, fighter_id: str | None, name: str | None = None) -> dict | None:
    if fighter_id is None and not name:
        return None
    nat = None
    if fighter_id is not None and fighter_id in data.fighters.index:
        row = data.fighters.loc[fighter_id]
        name = row["name"] or name
        nat = row["nationality"]
    return {"fighter_id": fighter_id, "name": name, "nationality": nat}


def _champions(data: _Data) -> dict[str, dict]:
    """division -> {champion: ref|None, interim: ref|None} from the current rankings snapshot."""
    out: dict[str, dict] = {}
    rk = data.rankings
    if rk is None:
        return out
    e = rk.entries
    for div, g in e.groupby("division", sort=False):
        champ = g[(g["is_champion"] == 1) & (g["is_interim"] == 0)]
        interim = g[g["is_interim"] == 1]
        c = champ.iloc[0] if not champ.empty else None
        i = interim.iloc[0] if not interim.empty else None
        out[str(div)] = {
            "champion": _fighter_ref(data, c["fighter_id"], c["fighter_name"]) if c is not None else None,
            "interim": _fighter_ref(data, i["fighter_id"], i["fighter_name"]) if i is not None else None,
        }
    return out


def _rankings_info(data: _Data) -> dict | None:
    rk = data.rankings
    if rk is None:
        return None
    return {"source": rk.source, "published_at": rk.published_at, "system": rk.system, "label": rk.label}


# ============================================================================ bout aggregates
_SUM_COLS = ["is_decisive", "is_draw", "is_nc", "is_ko", "is_sub", "is_dec", "is_dq", "is_other_win", "is_finish",
             "is_r1_finish", "is_title_bout", "is_main_event", "t_ok", "t_min", "sig_ok", "sig_min", "sig_tot",
             "td_ok", "td_min", "td_tot", "kd_ok", "kd_tot"]


def _agg_bouts(b: pd.DataFrame, by: str | None) -> pd.DataFrame:
    """Counts + rates per group (``by`` column) or for the whole frame (``by=None``)."""
    if by is None:
        sums = b[_SUM_COLS].sum().to_frame().T
        sums["bouts"] = len(b)
    else:
        g = b.groupby(by, sort=True)
        sums = g[_SUM_COLS].sum()
        sums["bouts"] = g.size()
    out = pd.DataFrame(index=sums.index)
    out["bouts"] = sums["bouts"].astype(int)
    out["decisive_bouts"] = sums["is_decisive"].astype(int)
    out["draws"] = sums["is_draw"].astype(int)
    out["no_contests"] = sums["is_nc"].astype(int)
    out["ko_tko"] = sums["is_ko"].astype(int)
    out["submissions"] = sums["is_sub"].astype(int)
    out["decisions"] = sums["is_dec"].astype(int)
    out["dq"] = sums["is_dq"].astype(int)
    out["other_wins"] = sums["is_other_win"].astype(int)
    out["first_round_finishes"] = sums["is_r1_finish"].astype(int)
    dec = sums["is_decisive"]
    out["ko_tko_rate"] = _rate_cols(sums["is_ko"], dec)
    out["sub_rate"] = _rate_cols(sums["is_sub"], dec)
    out["decision_rate"] = _rate_cols(sums["is_dec"], dec)
    out["finish_rate"] = _rate_cols(sums["is_finish"], dec)
    out["first_round_finish_rate"] = _rate_cols(sums["is_r1_finish"], dec)
    out["avg_fight_minutes"] = _rate_cols(sums["t_min"], sums["t_ok"], 2)
    enough = {k: sums[f"{k}_ok"] >= MIN_STAT_BOUTS for k in ("sig", "td", "kd")}
    out["sig_strikes_landed_per_min"] = _rate_cols(sums["sig_tot"], 2 * sums["sig_min"], 3).where(enough["sig"])
    out["takedowns_per_15"] = _rate_cols(sums["td_tot"], 2 * sums["td_min"], 3, scale=15.0).where(enough["td"])
    out["knockdowns_per_fight"] = _rate_cols(sums["kd_tot"], sums["kd_ok"], 3).where(enough["kd"])
    out["title_bouts"] = sums["is_title_bout"].astype(int)
    out["main_events"] = sums["is_main_event"].astype(int)
    out["bouts_with_strike_stats"] = sums["sig_ok"].astype(int)
    out["bouts_with_takedown_stats"] = sums["td_ok"].astype(int)
    out["bouts_with_knockdown_stats"] = sums["kd_ok"].astype(int)
    return out


_BOUT_RATE_DEFS = {
    "ko_tko_rate": "KO/TKO wins / decisive bouts.",
    "sub_rate": "Submission wins / decisive bouts.",
    "decision_rate": "Wins by decision (unanimous, split or majority) / decisive bouts. Drawn decisions are excluded.",
    "finish_rate": "(KO/TKO + submission) / decisive bouts.",
    "first_round_finish_rate": "Bouts finished by KO/TKO or submission in round 1 / decisive bouts.",
    "avg_fight_minutes": "Mean total fight time in minutes over scored bouts with a known time.",
    "sig_strikes_landed_per_min": ("Significant strikes landed per fighter per minute: total sig. strikes landed by both "
                                   "fighters / (2 x fight minutes), over scored bouts with a known time and strike "
                                   "stats for both fighters (bouts_with_strike_stats)."),
    "takedowns_per_15": ("Takedowns landed per fighter per 15 minutes, over scored bouts with a known time and "
                         "takedown stats for both fighters (bouts_with_takedown_stats)."),
    "knockdowns_per_fight": ("Knockdowns by both fighters combined per bout, over scored bouts with knockdown data for "
                             "both fighters (bouts_with_knockdown_stats); None when no bout has knockdown data."),
    "title_bouts": "Bouts for a UFC title (undisputed or interim).",
    "stat_minimum": (f"sig_strikes_landed_per_min, takedowns_per_15 and knockdowns_per_fight are None when fewer "
                     f"than {MIN_STAT_BOUTS} bouts have the underlying statistic."),
}


def _stat_coverage_warnings(b: pd.DataFrame) -> list[str]:
    """Warn when a per-bout statistic is available for under half of the scored bouts."""
    scored = int(b["is_scored"].sum()) if not b.empty else 0
    if scored == 0:
        return []
    out = []
    for col, label in (("sig_ok", "significant-strike"), ("td_ok", "takedown"), ("kd_ok", "knockdown")):
        n = int(b[col].sum())
        if n < 0.5 * scored:
            out.append(f"{label.capitalize()} data is available for only {n} of {scored} scored bouts; "
                       f"the related rates use those bouts only.")
    return out


# ============================================================================ overview
def overview(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
             min_fights: int = 0) -> dict:
    """Headline totals: events, bouts, fighters, countries, date range, method split and finish rate.

    ``min_fights`` is accepted for API symmetry and ignored (overview has no fighter-level threshold).
    """
    since, until, div = _filters(since_year, until_year, division)
    flt = {"since_year": since, "until_year": until, "division": div}
    data = _get_data()
    defs = {
        **{k: _BOUT_RATE_DEFS[k] for k in ("finish_rate", "ko_tko_rate", "sub_rate", "decision_rate",
                                           "avg_fight_minutes")},
        "events": "Completed events with at least one bout matching the filters.",
        "fighters": "Distinct fighters with at least one matching UFC bout.",
        "countries": "Distinct (known) nationalities among those fighters.",
        "host_countries": "Distinct countries that hosted those events.",
        "method_split": ("Every matching bout once: decisive bouts by method, plus draws and no contests "
                         "(share = count / all bouts)."),
        "nationality_coverage": "Share of the fighters whose nationality is known.",
        "highlights": "Quick answers computed from the divisions, countries and leaders views with the same filters.",
    }
    empty_payload = {"totals": {}, "date_range": None, "method_split": [], "finish_rate": None, "highlights": []}
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), **empty_payload})
    b = _window(data.bouts, since, until, div)
    if b.empty:
        return _jsonable({**_base(data, flt, defs, _NO_MATCH_NOTE), **empty_payload})
    a = _window(data.apps, since, until, div)
    agg = _agg_bouts(b, None).to_dict("records")[0]
    fighter_ids = a["fighter_id"].unique()
    nats = data.fighters["nationality"].reindex(fighter_ids)
    totals = {
        "events": int(b["event_id"].nunique()),
        "bouts": int(len(b)),
        "decisive_bouts": int(agg["decisive_bouts"]),
        "draws": int(agg["draws"]),
        "no_contests": int(agg["no_contests"]),
        "fighters": int(len(fighter_ids)),
        "fighters_known_nationality": int(nats.notna().sum()),
        "nationality_coverage": _rate(nats.notna().sum(), len(fighter_ids)),
        "countries": int(nats.dropna().nunique()),
        "host_countries": int(b.drop_duplicates("event_id")["event_country"].dropna().nunique()),
        "title_bouts": int(agg["title_bouts"]),
        "finish_rate": agg["finish_rate"],
        "ko_tko_rate": agg["ko_tko_rate"],
        "sub_rate": agg["sub_rate"],
        "decision_rate": agg["decision_rate"],
        "avg_fight_minutes": agg["avg_fight_minutes"],
        "first_event": str(b["date"].min()),
        "last_event": str(b["date"].max()),
    }
    counts = b["split"].value_counts()
    split = []
    for m in METHOD_ORDER[:7] + ["DRAW", "NC"]:
        n = int(counts.get(m, 0))
        if n:
            split.append({"method": m, "label": METHOD_LABELS[m], "count": n, "share": _rate(n, len(b))})
    out = {
        **_base(data, flt, defs, warnings=_nationality_warning(data)),
        "totals": totals,
        "date_range": {"start": totals["first_event"], "end": totals["last_event"]},
        "method_split": split,
        "finish_rate": agg["finish_rate"],
        "rankings": _rankings_info(data),
        "highlights": _highlights(since, until, div),
    }
    return _jsonable(out)


def _highlights(since: int | None, until: int | None, div: str | None) -> list[dict]:
    hl: list[dict] = []
    try:
        dv = divisions(since_year=since, until_year=until, division=div)["divisions"]
        big = [d for d in dv if d.get("is_canonical") and (d.get("decisive_bouts") or 0) >= HIGHLIGHT_MIN_DECISIVE]
        for key, col, label in (("most_ko_division", "ko_tko_rate", "Highest KO/TKO rate"),
                                ("most_sub_division", "sub_rate", "Highest submission rate"),
                                ("most_decisions_division", "decision_rate", "Most fights going to the judges")):
            cands = [d for d in big if d.get(col) is not None]
            if cands:
                best = max(cands, key=lambda d: d[col])
                hl.append({"key": key, "label": label, "subject": best["division"], "value": best[col],
                           "detail": f"{best[col]:.1%} of {best['decisive_bouts']} decisive bouts"})
        if big:
            best = max(big, key=lambda d: d["ko_tko"])
            hl.append({"key": "most_kos_division_count", "label": "Most KO/TKOs (count)", "subject": best["division"],
                       "value": best["ko_tko"], "detail": f"{best['ko_tko']} KO/TKO wins"})
        cs = countries(since_year=since, until_year=until, division=div)["countries"]
        if cs:
            top = cs[0]
            hl.append({"key": "best_country", "label": "Best fighters (country score)", "subject": top["country"],
                       "value": top["score"],
                       "detail": f"mean Elo of top-{SCORE_TOP_N} active fighters {top['score']}"})
            most = max(cs, key=lambda c: c["wins"])
            hl.append({"key": "most_wins_country", "label": "Most UFC wins (country)", "subject": most["country"],
                       "value": most["wins"], "detail": f"{most['wins']} wins by {most['fighters']} fighters"})
        lw = leaders("wins", limit=1, since_year=since, until_year=until, division=div)["leaders"]
        if lw:
            hl.append({"key": "most_wins_fighter", "label": "Most UFC wins (fighter)", "subject": lw[0]["name"],
                       "value": lw[0]["value"], "detail": lw[0]["detail"]})
    except DataValidationError:
        raise
    except Exception as exc:  # highlights are a nicety; never break the overview
        log.warning("insights: highlights failed: %s", exc, exc_info=get_settings().debug)
    return hl


# ============================================================================ countries
def countries(since_year: int | None = None, min_fighters: int = 3, min_fights: int = 0,
              until_year: int | None = None, division: str | None = None) -> dict:
    """Per-nationality comparison ("which countries have the best fighters?").

    ``min_fighters``: countries with fewer distinct fighters are left out of the ranking (listed in
    ``excluded``). ``min_fights``: a fighter only counts towards a country if they have at least this
    many UFC bouts matching the filters.
    """
    since, until, div = _filters(since_year, until_year, division)
    min_fighters = _parse_int(min_fighters, "min_fighters", 3, 1, 10_000)
    min_fights = _parse_int(min_fights, "min_fights", 0, 0, 1_000)
    flt = {"since_year": since, "until_year": until, "division": div,
           "min_fighters": min_fighters, "min_fights": min_fights}
    data = _get_data()
    defs = {
        "country": "The fighter's nationality (canonical country name) as stored in the fighters table.",
        "fighters": "Distinct fighters of the country with matching UFC bouts (and >= min_fights of them).",
        "ufc_bouts": "Bout appearances of those fighters (a bout between two fighters of the same country counts twice).",
        "win_rate": "wins / (wins + losses); draws and no contests excluded.",
        "win_rate_shrunk": (f"Bayesian-shrunk win rate: (wins + {PRIOR_STRENGTH} x p0) / (wins + losses + "
                            f"{PRIOR_STRENGTH}), a Beta prior worth {PRIOR_STRENGTH} bouts centred on p0 = the pooled "
                            "win rate of all fighters with a known nationality (see prior_win_rate). Small samples "
                            "are pulled towards p0."),
        "finish_rate": "(KO/TKO wins + submission wins) / wins - the share of the country's wins that were finishes.",
        "ko_rate": "KO/TKO wins / wins.",
        "sub_rate": "Submission wins / wins.",
        "champions_ever": ("Distinct fighters who won a UFC title bout (undisputed OR interim) in the selected years; "
                           "undisputed_champions_ever counts undisputed title-bout wins only."),
        "title_fight_wins": "Wins in UFC title bouts (undisputed or interim).",
        "active_fighters": (f"Fighters still on the UFC roster whose latest UFC bout (any division) is within {ACTIVE_DAYS} days of the "
                            "reference date (newest bout in the database, or in until_year when set)."),
        "mean_elo_active": "Mean Elo of the active fighters (Elo after their latest bout up to the reference date).",
        "score": (f"Ranking score for 'best fighters' = mean Elo of the country's top {SCORE_TOP_N} active fighters; "
                  f"empty slots (fewer than {SCORE_TOP_N} active fighters) are filled with the {ELO_BASE:.0f} Elo "
                  "baseline, so one star cannot carry a tiny country. Countries are sorted by score, then "
                  "win_rate_shrunk."),
        "top_fighters": f"The {TOP_FIGHTERS_N} highest-rated active fighters (Elo at the reference date).",
        "ranked_now": ("Distinct fighters of the country in the current divisional rankings (champions included; "
                       "pound-for-pound lists excluded). Ignores the year filters."),
        "champions_now": "Current undisputed or interim champions of the country (current rankings snapshot).",
        "excluded": "Countries below min_fighters (not ranked, to avoid tiny-sample noise).",
        "unknown_nationality": "Fighters / bout appearances with no known nationality (not in any country).",
    }
    payload_empty = {"countries": [], "excluded": {"count": 0, "countries": []},
                     "unknown_nationality": {"fighters": 0, "ufc_bouts": 0}, "prior_win_rate": None,
                     "reference_date": None}
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), **payload_empty})
    a = _window(data.apps, since, until, div)
    if min_fights > 0 and not a.empty:
        n = a.groupby("fighter_id", sort=False)["bout_id"].transform("size")
        a = a[n.to_numpy() >= min_fights]
    if a.empty:
        return _jsonable({**_base(data, flt, defs, _NO_MATCH_NOTE), **payload_empty})
    warnings = _nationality_warning(data)
    known = a[a["nationality"].notna()]
    unknown = a[a["nationality"].isna()]
    unk = {"fighters": int(unknown["fighter_id"].nunique()), "ufc_bouts": int(len(unknown))}
    ref = _reference_date(data, until)
    if known.empty:
        note = "No fighters with a known nationality match the filters."
        return _jsonable({**_base(data, flt, defs, note, warnings), **payload_empty,
                          "unknown_nationality": unk, "reference_date": ref})

    g = known.groupby("nationality", sort=True)
    agg = g.agg(fighters=("fighter_id", "nunique"), ufc_bouts=("bout_id", "size"), wins=("w", "sum"),
                losses=("l", "sum"), draws=("d", "sum"), no_contests=("nc", "sum"), ko_wins=("ko_w", "sum"),
                sub_wins=("sub_w", "sum"), dec_wins=("dec_w", "sum"), title_fight_wins=("title_w", "sum"),
                main_event_appearances=("is_main_event", "sum"))
    agg["champions_ever"] = known[known["title_w"] == 1].groupby("nationality")["fighter_id"].nunique()
    agg["undisputed_champions_ever"] = known[known["und_title_w"] == 1].groupby("nationality")["fighter_id"].nunique()
    tot_w, tot_l = float(agg["wins"].sum()), float(agg["losses"].sum())
    p0 = tot_w / (tot_w + tot_l) if (tot_w + tot_l) > 0 else 0.5
    agg["win_rate"] = _rate_cols(agg["wins"], agg["wins"] + agg["losses"])
    agg["win_rate_shrunk"] = ((agg["wins"] + PRIOR_STRENGTH * p0) /
                              (agg["wins"] + agg["losses"] + PRIOR_STRENGTH)).round(4)
    agg["finish_rate"] = _rate_cols(agg["ko_wins"] + agg["sub_wins"], agg["wins"])
    agg["ko_rate"] = _rate_cols(agg["ko_wins"], agg["wins"])
    agg["sub_rate"] = _rate_cols(agg["sub_wins"], agg["wins"])

    # per (country, fighter) with Elo / activity at the reference date
    per_f = known.groupby(["nationality", "fighter_id"], sort=False).agg(wins=("w", "sum"), losses=("l", "sum"),
                                                                          draws=("d", "sum")).reset_index()
    state = _state_as_of(data, ref)
    per_f = per_f.join(state, on="fighter_id")
    per_f["active"] = per_f["active"].eq(True)
    act = per_f[per_f["active"] & per_f["elo"].notna()].sort_values(["elo", "fighter_id"], ascending=[False, True],
                                                                     kind="mergesort")
    ga = act.groupby("nationality", sort=False)
    agg["active_fighters"] = per_f[per_f["active"]].groupby("nationality")["fighter_id"].nunique()
    agg["mean_elo_active"] = ga["elo"].mean().round(1)
    top_n = act.groupby("nationality", sort=False).head(SCORE_TOP_N).groupby("nationality")["elo"].agg(["sum", "size"])
    score = (top_n["sum"] + (SCORE_TOP_N - top_n["size"]) * ELO_BASE) / SCORE_TOP_N
    agg["score"] = score.reindex(agg.index).fillna(ELO_BASE).round(1)
    for c in ("champions_ever", "undisputed_champions_ever", "active_fighters"):
        agg[c] = agg[c].fillna(0).astype(int)

    top_lists: dict[str, list[dict]] = {}
    for r in act.groupby("nationality", sort=False).head(TOP_FIGHTERS_N).itertuples(index=False):
        f = data.fighters.loc[r.fighter_id] if r.fighter_id in data.fighters.index else None
        top_lists.setdefault(r.nationality, []).append({
            "fighter_id": r.fighter_id, "name": f["name"] if f is not None else None,
            "elo": _round(r.elo, 1), "division": f["division"] if f is not None else None,
            "wins": int(r.wins), "losses": int(r.losses), "draws": int(r.draws),
        })

    ranked, champs_now = _ranked_by_country(data, div)
    agg["ranked_now"] = pd.Series(ranked, dtype=float).reindex(agg.index).fillna(0).astype(int)
    agg["champions_now"] = pd.Series(champs_now, dtype=float).reindex(agg.index).fillna(0).astype(int)

    small = agg[agg["fighters"] < min_fighters]
    big = agg[agg["fighters"] >= min_fighters].copy()
    big = big.reset_index().sort_values(["score", "win_rate_shrunk", "fighters", "nationality"],
                                        ascending=[False, False, False, True], kind="mergesort")
    big["rank"] = np.arange(1, len(big) + 1)
    cols = ["rank", "nationality", "score", "fighters", "ufc_bouts", "wins", "losses", "draws", "no_contests",
            "win_rate", "win_rate_shrunk", "finish_rate", "ko_rate", "sub_rate", "ko_wins", "sub_wins", "dec_wins",
            "champions_ever", "undisputed_champions_ever", "title_fight_wins", "main_event_appearances",
            "active_fighters", "mean_elo_active", "ranked_now", "champions_now"]
    rows = []
    for rec in big[cols].to_dict("records"):
        rec["country"] = rec.pop("nationality")
        rec["top_fighters"] = top_lists.get(rec["country"], [])
        rows.append(rec)
    excluded = {"count": int(len(small)),
                "countries": [{"country": c, "fighters": int(r["fighters"]), "ufc_bouts": int(r["ufc_bouts"])}
                              for c, r in small.sort_values("fighters", ascending=False).iterrows()]}
    note = None if rows else f"No country has at least {min_fighters} fighters matching the filters."
    out = {**_base(data, flt, defs, note, warnings), "countries": rows, "excluded": excluded,
           "unknown_nationality": unk, "prior_win_rate": round(p0, 4), "prior_strength": PRIOR_STRENGTH,
           "reference_date": ref, "rankings": _rankings_info(data)}
    return _jsonable(out)


def _ranked_by_country(data: _Data, div: str | None) -> tuple[dict[str, int], dict[str, int]]:
    rk = data.rankings
    if rk is None:
        return {}, {}
    e = rk.entries if div is None else rk.entries[rk.entries["division"] == div]
    if e.empty:
        return {}, {}
    fid = e["fighter_id"]
    nat_db = data.fighters["nationality"].reindex(fid.fillna("").to_numpy()).to_numpy(dtype=object)
    nat_entry = np.array([canonical_country(x) if x else None for x in e["nationality"]], dtype=object)
    nat = np.where(pd.notna(nat_db), nat_db, nat_entry)
    keyv = np.where(fid.notna().to_numpy(), fid.to_numpy(dtype=object),
                    ("name:" + e["fighter_name"].astype(str)).to_numpy(dtype=object))
    df = pd.DataFrame({"nat": nat, "key": keyv, "champ": ((e["is_champion"] == 1) | (e["is_interim"] == 1)).to_numpy()})
    df = df[pd.notna(df["nat"])]
    ranked = df.groupby("nat")["key"].nunique().to_dict()
    champs = df[df["champ"]].groupby("nat")["key"].nunique().to_dict()
    return ranked, champs


# ============================================================================ divisions
def divisions(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
              min_fights: int = 0) -> dict:
    """Per-division style profile ("which weight division gets the most KOs?").

    ``min_fights`` is accepted for API symmetry and ignored.
    """
    since, until, div = _filters(since_year, until_year, division)
    flt = {"since_year": since, "until_year": until, "division": div}
    data = _get_data()
    defs = {
        **_BOUT_RATE_DEFS,
        "division": ("Canonical weight class of the bout (8 men's + 4 women's divisions, then Catch Weight / "
                     "Open Weight). Bouts without a weight class are not shown (see unknown_division_bouts)."),
        "bouts": "All matching bouts (decisive + draws + no contests).",
        "fighters": "Distinct fighters who fought in the division in the selected years.",
        "current_champion": ("Undisputed champion in the current rankings snapshot (see rankings); interim_champion "
                             "likewise. Not affected by the year filters."),
        "highlights": (f"Only the 12 official divisions with at least {HIGHLIGHT_MIN_DECISIVE} decisive bouts are "
                       "considered (Catch Weight / Open Weight are listed but excluded)."),
    }
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), "divisions": [], "highlights": [],
                          "unknown_division_bouts": 0, "rankings": None})
    b = _window(data.bouts, since, until, div)
    champs = _champions(data)
    agg = _agg_bouts(b, "weight_class") if not b.empty else _agg_bouts(b.iloc[:0], None).iloc[:0]
    a = _window(data.apps, since, until, div)
    nf = a.groupby("weight_class")["fighter_id"].nunique() if not a.empty else pd.Series(dtype=int)
    agg_rec = dict(zip(agg.index, agg.to_dict("records"), strict=True))
    rows = []
    for d in DIVISION_ORDER:
        if div is not None and d != div:
            continue
        has = d in agg.index
        if not has and d not in champs:
            continue
        rec: dict[str, Any] = {"division": d, "is_womens": d.startswith("Women's"), "is_canonical": d in DIVISIONS}
        if has:
            rec.update(agg_rec[d])
        else:
            rec.update({c: (0 if pd.api.types.is_integer_dtype(agg.dtypes[c]) else None) for c in agg.columns})
            for c in ("bouts", "decisive_bouts", "draws", "no_contests", "ko_tko", "submissions", "decisions", "dq",
                      "other_wins", "first_round_finishes", "title_bouts", "main_events", "bouts_with_strike_stats",
                      "bouts_with_takedown_stats", "bouts_with_knockdown_stats"):
                rec[c] = 0
        rec["fighters"] = int(nf.get(d, 0))
        ch = champs.get(d, {})
        rec["current_champion"] = ch.get("champion")
        rec["interim_champion"] = ch.get("interim")
        rows.append(rec)
    hl = []
    # Catch Weight / Open Weight are not divisions (Open Weight = the 1990s tournament era, mostly without
    # rounds): they stay in the table but never "win" a highlight
    big = [r for r in rows if r["is_canonical"] and r["decisive_bouts"] >= HIGHLIGHT_MIN_DECISIVE]
    for col, label in (("ko_tko_rate", "Highest KO/TKO rate"), ("ko_tko", "Most KO/TKOs (count)"),
                       ("sub_rate", "Highest submission rate"), ("decision_rate", "Highest decision rate"),
                       ("first_round_finish_rate", "Most first-round finishes (rate)"),
                       ("sig_strikes_landed_per_min", "Most striking action (sig. strikes per minute)"),
                       ("takedowns_per_15", "Most wrestling (takedowns per 15 min)"),
                       ("avg_fight_minutes", "Longest fights on average")):
        c = [r for r in big if r.get(col) is not None and not (isinstance(r[col], float) and math.isnan(r[col]))]
        if c:
            best = max(c, key=lambda r: r[col])
            hl.append({"metric": col, "label": label, "division": best["division"], "value": best[col]})
    unknown_div = int(_window(data.bouts, since, until, None)["weight_class"].isna().sum()) if div is None else 0
    note = None if rows else _NO_MATCH_NOTE
    out = {**_base(data, flt, defs, note, _stat_coverage_warnings(b)), "divisions": rows, "highlights": hl,
           "unknown_division_bouts": unknown_div, "rankings": _rankings_info(data)}
    return _jsonable(out)


# ============================================================================ trends
def trends(division: str | None = None, since_year: int | None = None, until_year: int | None = None,
           min_fights: int = 0) -> dict:
    """Year-by-year evolution of the sport (``min_fights`` accepted for API symmetry and ignored)."""
    since, until, div = _filters(since_year, until_year, division)
    flt = {"since_year": since, "until_year": until, "division": div}
    data = _get_data()
    defs = {
        **{k: _BOUT_RATE_DEFS[k] for k in ("finish_rate", "ko_tko_rate", "sub_rate", "decision_rate",
                                           "avg_fight_minutes", "sig_strikes_landed_per_min", "takedowns_per_15",
                                           "knockdowns_per_fight", "title_bouts")},
        "ko_rate": "Alias of ko_tko_rate.",
        "events": "Completed events that year with at least one matching bout.",
        "share_events_outside_usa": ("Events held outside the United States / events with a known host country "
                                     "(same events as 'events')."),
        "fighters": "Distinct fighters with a matching bout that year.",
        "countries_represented": "Distinct known nationalities among those fighters.",
    }
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), "years": []})
    b = _window(data.bouts, since, until, div)
    if b.empty:
        return _jsonable({**_base(data, flt, defs, _NO_MATCH_NOTE), "years": []})
    agg = _agg_bouts(b, "year")
    ev = b.drop_duplicates("event_id")[["year", "event_id", "event_country"]]
    known = ev["event_country"].notna()
    outside = known & (ev["event_country"] != USA)
    evg = pd.DataFrame({"year": ev["year"], "known": known.astype(int), "outside": outside.astype(int)})
    eva = evg.groupby("year").agg(events=("year", "size"), known=("known", "sum"), outside=("outside", "sum"))
    a = _window(data.apps, since, until, div)
    fa = a.groupby("year").agg(fighters=("fighter_id", "nunique"), countries_represented=("nationality", "nunique"))
    agg = agg.join(eva).join(fa)
    agg["share_events_outside_usa"] = _rate_cols(agg["outside"], agg["known"])
    agg["events_outside_usa"] = agg["outside"].astype(int)
    agg["ko_rate"] = agg["ko_tko_rate"]
    agg = agg.drop(columns=["known", "outside"])
    years = [{"year": int(y), **rec} for y, rec in zip(agg.index, agg.to_dict("records"), strict=True)]
    warns = _nationality_warning(data) + _stat_coverage_warnings(b)
    return _jsonable({**_base(data, flt, defs, warnings=warns), "years": years})


# ============================================================================ leaders
def leaders(category: str, limit: int = 20, since_year: int | None = None, until_year: int | None = None,
            division: str | None = None, min_fights: int | None = None) -> dict:
    """Record holders for one ``category`` (see :data:`LEADER_CATEGORIES`)."""
    cat = str(category or "").strip().lower()
    if cat not in LEADER_CATEGORIES:
        raise DataValidationError(f"Unknown leaders category {category!r}", component=COMPONENT,
                                  hint="Use one of: " + ", ".join(LEADER_CATEGORIES) + ".",
                                  details={"allowed": list(LEADER_CATEGORIES)})
    since, until, div = _filters(since_year, until_year, division)
    limit = _parse_int(limit, "limit", 20, 1, MAX_LIMIT)
    default_min = FINISH_RATE_MIN_FIGHTS if cat == "finish_rate" else 0
    mf = _parse_int(min_fights, "min_fights", default_min, 0, 1_000)
    if cat == "finish_rate":
        mf = max(mf, FINISH_RATE_MIN_FIGHTS)
    flt = {"since_year": since, "until_year": until, "division": div, "min_fights": mf, "limit": limit}
    data = _get_data()
    defs = {
        "value": LEADER_CATEGORIES[cat],
        "fights": "UFC bouts matching the filters (all results).",
        "record": "W-L-D over the matching bouts (no contests not shown).",
        "rank": "Competition ranking: tied values share a rank.",
        "min_fights": "Fighters need at least this many matching UFC bouts to be listed.",
        "active": f"Latest UFC bout within {ACTIVE_DAYS} days of the reference date.",
    }
    base = {"category": cat, "categories": list(LEADER_CATEGORIES), "category_descriptions": LEADER_CATEGORIES}
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), **base, "leaders": []})
    a = _window(data.apps, since, until, div)
    if a.empty:
        return _jsonable({**_base(data, flt, defs, _NO_MATCH_NOTE), **base, "leaders": []})
    g = a.groupby("fighter_id", sort=False)
    per = g.agg(fights=("bout_id", "size"), wins=("w", "sum"), losses=("l", "sum"), draws=("d", "sum"),
                ko_wins=("ko_w", "sum"), sub_wins=("sub_w", "sum"), title_fight_wins=("title_w", "sum"),
                main_events=("is_main_event", "sum"), knockdowns=("kd", "sum"),
                sig_strikes_landed=("sig_landed", "sum"), takedowns_landed=("td_landed", "sum"))
    ref = _reference_date(data, until)
    state = _state_as_of(data, ref)
    per = per.join(state, how="left")
    per["active"] = per["active"].eq(True)
    if mf > 0:
        per = per[per["fights"] >= mf]
    extra: dict[str, dict] = {}
    secondary: list[tuple[str, bool]] = []
    if cat in ("wins", "ko_wins", "sub_wins", "title_fight_wins", "main_events", "fights", "knockdowns",
               "sig_strikes_landed", "takedowns_landed"):
        per["value"] = per[cat].astype(float)
        per = per[per["value"] > 0]
        if cat != "fights":
            secondary = [("fights", True)]
    elif cat == "finish_rate":
        per["finishes"] = per["ko_wins"] + per["sub_wins"]
        per["value"] = _rate_cols(per["finishes"], per["wins"])
        per = per[per["value"].notna()]
        secondary = [("finishes", False), ("fights", False)]
    elif cat == "elo_peak":
        aa = a[a["post_elo"].notna()]
        if not aa.empty:
            idx = aa.groupby("fighter_id", sort=False)["post_elo"].idxmax()
            pk = aa.loc[idx, ["fighter_id", "post_elo", "date"]].set_index("fighter_id")
            per = per.join(pk.rename(columns={"post_elo": "value", "date": "peak_date"}), how="inner")
            per["value"] = per["value"].round(1)
            extra = {f: {"peak_date": d} for f, d in per["peak_date"].items()}
        else:
            per = per.iloc[:0].assign(value=np.nan)
    elif cat == "elo_current":
        per = per[per["active"] & per["elo"].notna()].copy()
        per["value"] = per["elo"].round(1)
        extra = {f: {"last_fight": d} for f, d in per["last_date"].items()}
    elif cat == "win_streak":
        # streaks run over ALL of the fighter's bouts in the year window, so a loss in another division
        # still ends a streak; with a division filter only the wins in that division are counted
        streaks = _longest_streaks(_window(data.apps, since, until, None), div)
        per = per.join(streaks, how="inner")
        per = per[per["value"] > 0]
        extra = {f: {"start": s, "end": e, "ongoing": bool(o)} for f, s, e, o in
                 zip(per.index, per["streak_start"], per["streak_end"], per["ongoing"], strict=True)}
        secondary = [("fights", True)]
    warnings: list[str] = []
    stat_col = {"knockdowns": "kd", "sig_strikes_landed": "sig_landed", "takedowns_landed": "td_landed"}.get(cat)
    if stat_col is not None:
        cov = float(a[stat_col].notna().mean())
        if cov < 0.9:
            warnings.append(f"Only {cov:.0%} of the matching bout appearances have '{stat_col}' data; totals "
                            "undercount fighters whose bouts lack it.")
    if per.empty:
        return _jsonable({**_base(data, flt, defs, "No fighters qualify for this category with these filters.",
                                  warnings), **base, "leaders": [], "reference_date": ref})
    per = per.reset_index()
    names = data.fighters["name"].reindex(per["fighter_id"]).to_numpy(dtype=object)
    per["name"] = names
    per["name_sort"] = per["name"].astype(str).str.lower()
    sort_cols = ["value"] + [c for c, _ in secondary] + ["name_sort", "fighter_id"]
    asc = [False] + [s for _, s in secondary] + [True, True]
    per = per.sort_values(sort_cols, ascending=asc, kind="mergesort")
    per["rank"] = per["value"].rank(method="min", ascending=False).astype(int)
    per = per.head(limit)
    rows = []
    for r in per.itertuples(index=False):
        f = data.fighters.loc[r.fighter_id]
        value = float(r.value)
        if cat not in ("finish_rate", "elo_peak", "elo_current"):
            value = int(round(value))
        rec = {"rank": int(r.rank), "fighter_id": r.fighter_id, "name": f["name"], "nationality": f["nationality"],
               "division": f["division"], "value": value, "fights": int(r.fights), "wins": int(r.wins),
               "losses": int(r.losses), "draws": int(r.draws),
               "record": f"{int(r.wins)}-{int(r.losses)}-{int(r.draws)}", "active": bool(r.active)}
        info = extra.get(r.fighter_id, {})
        rec["info"] = info
        rec["detail"] = _leader_detail(cat, rec, info, r)
        rows.append(rec)
    out = {**_base(data, flt, defs, warnings=warnings), **base, "leaders": rows, "reference_date": ref}
    return _jsonable(out)


def _leader_detail(cat: str, rec: dict, info: dict, r: Any) -> str:
    rec_s = f"UFC record {rec['record']} in {rec['fights']} bout{'s' if rec['fights'] != 1 else ''}"
    if cat == "win_streak":
        tail = " (ongoing)" if info.get("ongoing") else ""
        return f"{rec['value']} straight wins, {info.get('start')} to {info.get('end')}{tail}"
    if cat == "elo_peak":
        return f"Peak {rec['value']:.1f} on {info.get('peak_date')}; {rec_s}"
    if cat == "elo_current":
        return f"Last fight {info.get('last_fight')}; {rec_s}"
    if cat == "finish_rate":
        return f"{int(r.finishes)} finishes in {rec['wins']} wins; {rec_s}"
    return rec_s


def _longest_streaks(a: pd.DataFrame, division: str | None = None) -> pd.DataFrame:
    """Longest win streak per fighter in the (chronological) appearance frame ``a``.

    ``a`` should hold all divisions: any loss or draw ends a streak, no contests are skipped.
    With ``division`` set, only wins in that division are counted (wins elsewhere neither count
    nor break the streak).
    """
    x = a[a["outcome"] != "NC"][["fighter_id", "date", "outcome", "weight_class"]]
    if x.empty:
        return pd.DataFrame(columns=["value", "streak_start", "streak_end", "ongoing"])
    is_w = (x["outcome"] == "W").to_numpy()
    breaker = pd.Series((~is_w).astype(int), index=x.index)
    run_id = breaker.groupby(x["fighter_id"].to_numpy(), sort=False).cumsum()
    counted = is_w if division is None else is_w & (x["weight_class"] == division).to_numpy(dtype=bool)
    w = x[counted].assign(run=run_id[counted].to_numpy())
    if w.empty:
        return pd.DataFrame(columns=["value", "streak_start", "streak_end", "ongoing"])
    runs = w.groupby(["fighter_id", "run"], sort=False).agg(value=("date", "size"), streak_start=("date", "first"),
                                                            streak_end=("date", "last")).reset_index()
    last_run = run_id.groupby(x["fighter_id"].to_numpy(), sort=False).last()
    last_is_w = pd.Series(is_w, index=x.index).groupby(x["fighter_id"].to_numpy(), sort=False).last()
    runs = runs.sort_values(["fighter_id", "value", "streak_end"], ascending=[True, False, False], kind="mergesort")
    best = runs.drop_duplicates("fighter_id").set_index("fighter_id")
    best["ongoing"] = (best["run"] == last_run.reindex(best.index)) & last_is_w.reindex(best.index).astype(bool)
    return best[["value", "streak_start", "streak_end", "ongoing"]]


# ============================================================================ methods x round
def methods_by_round(division: str | None = None, since_year: int | None = None, until_year: int | None = None,
                     min_fights: int = 0) -> dict:
    """Matrix of how bouts ended (method) x the round they ended in, plus finish-timing views.

    ``min_fights`` is accepted for API symmetry and ignored.
    """
    since, until, div = _filters(since_year, until_year, division)
    flt = {"since_year": since, "until_year": until, "division": div}
    data = _get_data()
    defs = {
        "matrix": ("matrix[i][j] = number of bouts with method methods[i] that ended in round rounds[j]. All results "
                   "are included (a drawn decision is counted under its decision type; CNC / OVERTURNED are no "
                   "contests). Bouts with unknown method or round are counted in 'unknown'."),
        "finishes_by_round": ("Per round: KO/TKO and submission wins ending in that round; share_of_finishes = "
                              "finishes in the round / all finishes; finish_hazard = finishes in the round / scored "
                              "bouts that reached the round (round >= r)."),
        "finish_minute": ("KO/TKO + submission wins by the minute of the round in which they happened (minute 1 = "
                          "0:00-1:00, minute 2 = 1:01-2:00, ..., minute 5 = 4:01-5:00, so end-of-round stoppages "
                          "at 5:00 count in minute 5). '6+' = after 5:00 (early UFC rounds were longer)."),
    }
    empty = {"methods": [], "method_labels": [], "rounds": [], "matrix": [], "totals_by_method": [],
             "totals_by_round": [], "finishes_by_round": [], "finish_minute": [], "unknown": 0}
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), **empty})
    b = _window(data.bouts, since, until, div)
    ok = b["method"].notna() & b["round"].notna() & (b["round"] >= 1)
    known = b[ok]
    if known.empty:
        return _jsonable({**_base(data, flt, defs, _NO_MATCH_NOTE), **empty, "unknown": int((~ok).sum())})
    meth = known["method"].where(known["method"].isin(METHOD_ORDER), "OTHER")
    rnd = known["round"].astype(int)
    ct = pd.crosstab(meth, rnd)
    rounds = sorted(int(r) for r in ct.columns)
    methods = [m for m in METHOD_ORDER if m in ct.index]
    ct = ct.reindex(index=methods, columns=rounds, fill_value=0)
    matrix = ct.to_numpy(dtype=int).tolist()

    fin = known[known["is_finish"] == 1]
    scored = known[known["is_scored"] == 1]
    total_fin = len(fin)
    fbr = []
    for r in rounds:
        fr = fin[fin["round"] == r]
        reached = int((scored["round"] >= r).sum())
        n = len(fr)
        fbr.append({"round": r, "ko_tko": int((fr["is_ko"] == 1).sum()), "submissions": int((fr["is_sub"] == 1).sum()),
                    "finishes": n, "share_of_finishes": _rate(n, total_fin), "bouts_reaching_round": reached,
                    "finish_hazard": _rate(n, reached)})
    ft = fin["time_sec"]
    ft = ft[ft.notna() & (ft >= 0)]
    # minute k covers ((k-1):00, k:00]; a stoppage recorded at exactly 5:00 (end of a five-minute round)
    # therefore belongs to minute 5, not to "6+"
    minute = np.clip(np.ceil(ft.to_numpy(dtype=float) / 60.0).astype(int), 1, 6)
    mc = pd.Series(minute).value_counts()
    fmin = [{"minute": (str(m) if m < 6 else "6+"), "finishes": int(mc.get(m, 0)),
             "share": _rate(mc.get(m, 0), len(minute))} for m in range(1, 7) if m < 6 or mc.get(6, 0)]
    out = {
        **_base(data, flt, defs),
        "methods": methods,
        "method_labels": [METHOD_LABELS[m] for m in methods],
        "rounds": rounds,
        "matrix": matrix,
        "totals_by_method": [int(x) for x in ct.sum(axis=1).tolist()],
        "totals_by_round": [int(x) for x in ct.sum(axis=0).tolist()],
        "finishes_by_round": fbr,
        "finish_minute": fmin,
        "unknown": int((~ok).sum()),
    }
    return _jsonable(out)


# ============================================================================ upsets
def upsets(limit: int = 20, since_year: int | None = None, until_year: int | None = None,
           division: str | None = None, min_fights: int = 0) -> dict:
    """Biggest Elo upsets: decisive bouts where the winner's pre-fight Elo win probability was lowest.

    ``min_fights``: both fighters must have had at least this many earlier UFC bouts (filters out
    upsets driven by an unrated debutant's default rating).
    """
    since, until, div = _filters(since_year, until_year, division)
    limit = _parse_int(limit, "limit", 20, 1, MAX_LIMIT)
    mf = _parse_int(min_fights, "min_fights", 0, 0, 1_000)
    flt = {"since_year": since, "until_year": until, "division": div, "min_fights": mf, "limit": limit}
    data = _get_data()
    defs = {
        "winner_win_prob": ("Winner's pre-fight win probability from Elo ratings before the bout "
                            "(1 / (1 + 10^((loser_elo - winner_elo) / 400))). Lower = bigger upset."),
        "winner_elo / loser_elo": "Pre-fight Elo ratings.",
        "prior_fights": "Earlier UFC bouts of the fighter at the time of the bout.",
        "underdog_win_rate": ("Share of decisive bouts between differently-rated fighters won by the lower-rated "
                              "fighter (excluding no contests and draws)."),
        "eligible_bouts": "Decisive bouts matching the filters where both fighters have an Elo rating.",
    }
    if data.empty:
        return _jsonable({**_base(data, flt, defs, _EMPTY_NOTE), "upsets": [], "summary": None})
    a = _window(data.apps, since, until, div)
    w = a[(a["outcome"] == "W") & a["pre_elo"].notna()]
    lo = a[(a["outcome"] == "L") & a["pre_elo"].notna()][["bout_id", "fighter_id", "pre_elo", "post_elo",
                                                          "prior_fights", "bout_name"]]
    m = w.merge(lo, on="bout_id", suffixes=("", "_l"))
    if mf > 0:
        m = m[(m["prior_fights"] >= mf) & (m["prior_fights_l"] >= mf)]
    if m.empty:
        return _jsonable({**_base(data, flt, defs, _NO_MATCH_NOTE), "upsets": [], "summary": None})
    diff = m["pre_elo"] - m["pre_elo_l"]
    uneven = diff.abs() > 1e-9
    summary = {"eligible_bouts": int(len(m)), "underdog_wins": int((diff[uneven] < 0).sum()),
               "underdog_win_rate": _rate((diff[uneven] < 0).sum(), uneven.sum())}
    m = m.sort_values(["expected", "date", "bout_id"], ascending=[True, False, True], kind="mergesort").head(limit)
    rows = []
    bouts_idx = data.bouts.set_index("bout_id")
    for i, r in enumerate(m.itertuples(index=False), start=1):
        bt = bouts_idx.loc[r.bout_id]
        wf = _fighter_ref(data, r.fighter_id, r.bout_name)
        lf = _fighter_ref(data, r.fighter_id_l, r.bout_name_l)
        rows.append({
            "rank": i, "bout_id": r.bout_id, "date": r.date, "event": r.event_name, "event_id": r.event_id,
            "division": r.weight_class,
            "winner": wf["name"], "winner_id": r.fighter_id, "winner_nationality": wf["nationality"],
            "loser": lf["name"], "loser_id": r.fighter_id_l, "loser_nationality": lf["nationality"],
            "winner_win_prob": _round(r.expected, 4), "winner_elo": _round(r.pre_elo, 1),
            "loser_elo": _round(r.pre_elo_l, 1), "elo_gap": _round(r.pre_elo_l - r.pre_elo, 1),
            "winner_prior_fights": int(r.prior_fights), "loser_prior_fights": int(r.prior_fights_l),
            "method": r.method, "round": None if pd.isna(r.round) else int(r.round),
            "time_sec": None if pd.isna(bt["time_sec"]) else int(bt["time_sec"]),
            "is_title_bout": bool(r.is_title_bout), "is_main_event": bool(r.is_main_event),
        })
    out = {**_base(data, flt, defs), "upsets": rows, "summary": summary}
    return _jsonable(out)


__all__ = [
    "overview", "countries", "divisions", "trends", "leaders", "methods_by_round", "upsets",
    "clear_cache", "LEADER_CATEGORIES",
]
