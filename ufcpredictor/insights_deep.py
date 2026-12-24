"""Deep-dive analytics for the stats explorer (Insights page sections beyond the basic views).

Companion of :mod:`ufcpredictor.insights`: it reuses that module's cached bout / appearance tables,
Elo ratings, filters and response conventions (``filters``, ``definitions``, ``note``, ``warnings``,
``data_as_of``) and adds the detailed tables it needs:

* every ``bout_stats`` column for both fighters of each appearance (striking targets / positions,
  attempts, control time, reversals, ...),
* ``bout_round_stats`` (round-by-round totals) joined with the opponent's round,
* fighter attributes (date of birth, height, reach, stance),
* bout details (finishing technique text, referee, time format) and the host city.

Public views (each returns a JSON-safe dict; every number is computed from the database and comes
with its sample size):

``fighter_stats``  per-fighter career rate leaderboards (minimum-sample rules per metric)
``geography``      countries / regions: style, home vs away, debut, titles, per-capita, head-to-head
``striking``       accuracy, targets, positions, knockdowns, differential, leg-kick accumulation, KO techniques
``grappling``      takedowns, control vs decisions, submission techniques, chokes vs joint locks, reversals
``rounds``         fight time, round-by-round fatigue, championship rounds, late finishes, coasting
``events``         card position, event type, UFC Apex vs arenas, altitude, turnaround / layoffs, rematches
``physical``       reach / height advantage, stances, age curve, age gaps, champions' age
``judging``        decision types, split decisions, Elo favourites vs underdogs, home judging, referees

The only external data is the World Bank population (``sources.worldbank``, cached 30 days) used for
"fighters per million inhabitants"; when it is unavailable that column is empty and a warning says so.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import db
from . import insights as I
from .config import get_settings
from .ingest.normalize import DIVISIONS, country_region
from .logging_setup import get_logger

log = get_logger(__name__)

# ----------------------------------------------------------------------------- parameters
FS_MIN_BOUTS = 7                  # fighter leaderboards: minimum UFC bouts with the statistic
FS_LIMIT = 25
GEO_MIN_FIGHTERS = 5              # geography tables: minimum distinct fighters per country
H2H_MIN_BOUTS = 15                # head-to-head cells need >= 15 bouts
CELL_MIN = 30                     # generic minimum sample for a table cell (division x age bracket, ...)
REFEREE_MIN_BOUTS = 75
ALLOC_MIN_SIG = 20                # strike-allocation buckets: appearance must land >= 20 sig. strikes
STD_FORMATS = ("3 Rnd (5-5-5)", "5 Rnd (5-5-5-5-5)")
ROUND_SEC = 300.0
APEX_START = "2020-05-30"         # first UFC event at the UFC Apex (UFC Fight Night: Woodley vs. Burns)
APEX_NUMBERED_END = "2021-06-30"  # numbered Las Vegas events were held at the Apex during the no-crowd period
NOT_AVAILABLE = [
    "Who the betting favourite was (the favourite / underdog here is the fighter with the higher / lower Elo rating).",
    "Judges' individual scorecards (only the decision type - unanimous / split / majority - is stored).",
    "Performance bonuses, weigh-in misses and short-notice replacements.",
    "Strike types such as jabs vs power punches, counter-strikes and exchange-level data "
    "(UFCStats only records significant strikes by target and position).",
    "Takedown types, guard passes and scrambles (only takedowns landed / attempted, control time and reversals).",
    "Venue names for past Las Vegas events (UFC Apex is identified by city, date and event type).",
]

# approximate host-city elevations (metres above sea level) from the cities' Wikipedia articles;
# every UFC host city at >= 1,000 m in the database is listed, plus a few well-known lower ones for reference
CITY_ELEVATION_M: dict[tuple[str, str], int] = {
    ("Mexico City", "Mexico"): 2240,
    ("Broomfield", "United States"): 1650,
    ("Albuquerque", "United States"): 1619,
    ("Rio Rancho", "United States"): 1612,
    ("Denver", "United States"): 1609,
    ("Casper", "United States"): 1560,
    ("Salt Lake City", "United States"): 1288,
    ("Brasilia", "Brazil"): 1172,
    ("Calgary", "Canada"): 1045,
    ("Curitiba", "Brazil"): 934,
    ("Belo Horizonte", "Brazil"): 852,
    ("Boise", "United States"): 824,
    ("Sao Paulo", "Brazil"): 760,
    ("Las Vegas", "United States"): 610,
}
HIGH_ALTITUDE_M = 1500
MODERATE_ALTITUDE_M = 1000


# ============================================================================ cached data
@dataclass
class _Deep:
    key: tuple
    apps: pd.DataFrame      # one row per (bout, fighter): outcome, Elo, own + opponent stats, attributes
    rounds: pd.DataFrame    # one row per (bout, fighter, round) of standard-format bouts, with opponent's round
    bouts: pd.DataFrame     # insights bouts + details / referee / time format / city / elevation
    built_seconds: float


_lock = threading.Lock()
_cache: _Deep | None = None
_pop_lock = threading.Lock()
_pop_cache: tuple[float, dict | None, str | None] | None = None
POP_RETRY_SECONDS = 3600.0

STAT_COLS = ["kd", "sig_landed", "sig_attempted", "total_landed", "total_attempted", "td_landed", "td_attempted",
             "sub_att", "rev", "ctrl_sec", "head_landed", "body_landed", "leg_landed", "distance_landed",
             "clinch_landed", "ground_landed"]


def clear_cache() -> None:
    global _cache, _pop_cache
    with _lock:
        _cache = None
    with _pop_lock:
        _pop_cache = None


def _fingerprint() -> tuple:
    sql = """SELECT
        (SELECT COUNT(*) || ':' || TOTAL(sig_landed) || ':' || TOTAL(leg_landed) || ':' || TOTAL(ctrl_sec)
           FROM bout_round_stats),
        (SELECT TOTAL(head_landed) || ':' || TOTAL(ctrl_sec) || ':' || TOTAL(sig_attempted) || ':' || TOTAL(rev)
           || ':' || TOTAL(td_attempted) FROM bout_stats),
        (SELECT COUNT(dob) || ':' || COUNT(height_in) || ':' || COUNT(reach_in) || ':' || COUNT(stance) FROM fighters),
        (SELECT COUNT(details) || ':' || COUNT(referee) || ':' || COUNT(time_format) FROM bouts),
        (SELECT COUNT(city) FROM events)"""
    with db.reader() as conn:
        row = tuple(conn.execute(sql).fetchone())
    return I._fingerprint() + row


def _get() -> tuple[I._Data, _Deep]:
    global _cache
    data = I._get_data()
    key = _fingerprint()
    with _lock:
        if _cache is not None and _cache.key == key:
            return data, _cache
        _cache = _build(key, data)
        return data, _cache


def _num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def _build(key: tuple, data: I._Data) -> _Deep:
    t0 = time.perf_counter()
    b = data.bouts.copy()
    extra = db.read_df("SELECT b.bout_id, b.details, b.referee, b.time_format, e.city FROM bouts b "
                       "JOIN events e ON e.event_id = b.event_id")
    for c in ("details", "referee", "time_format", "city"):
        extra[c] = I._str_or_none(extra[c])
    b = b.merge(extra.drop_duplicates("bout_id"), how="left", on="bout_id")
    b["std_format"] = b["time_format"].isin(STD_FORMATS)
    elev = [CITY_ELEVATION_M.get((c, k)) if c else None for c, k in zip(b["city"], b["event_country"], strict=True)]
    b["elevation_m"] = pd.Series(elev, index=b.index, dtype=float)
    b["is_apex"] = _apex_mask(b)

    stats = db.read_df("SELECT " + ", ".join(["bout_id", "fighter_id"] + STAT_COLS) + " FROM bout_stats")
    stats = _num(stats.drop_duplicates(["bout_id", "fighter_id"]), STAT_COLS)
    fat = db.read_df("SELECT fighter_id, dob, height_in, reach_in, stance FROM fighters").drop_duplicates("fighter_id")
    fat = _num(fat, ["height_in", "reach_in"])
    fat["dob"] = pd.to_datetime(fat["dob"].astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    fat["stance"] = I._str_or_none(fat["stance"])
    # plausibility: obviously broken body measurements are treated as unknown
    fat.loc[~fat["height_in"].between(55, 90), "height_in"] = np.nan
    fat.loc[~fat["reach_in"].between(55, 95), "reach_in"] = np.nan

    keep = ["bout_id", "event_id", "event_name", "date", "year", "seq", "bout_order", "is_main_event", "weight_class",
            "is_title_bout", "is_interim_title", "result", "method", "round", "split", "winner_id", "fighter_id",
            "opp_id", "bout_name", "opp_name", "side", "outcome", "w", "l", "d", "nc", "ko_w", "sub_w", "dec_w",
            "prior_fights", "pre_elo", "post_elo", "expected", "nationality"]
    a = data.apps[keep].copy()
    bcols = ["bout_id", "time_sec", "total_time_sec", "scheduled_rounds", "t_ok", "t_min", "event_country",
             "event_type", "is_finish", "is_ko", "is_sub", "is_dec", "is_scored", "is_decisive", "details", "referee",
             "time_format", "std_format", "city", "elevation_m", "is_apex"]
    a = a.merge(b[bcols], how="left", on="bout_id")
    a = a.merge(stats, how="left", on=["bout_id", "fighter_id"])
    ost = stats.rename(columns={"fighter_id": "opp_id", **{c: f"o_{c}" for c in STAT_COLS}})
    a = a.merge(ost, how="left", on=["bout_id", "opp_id"])
    a["has_stats"] = a["sig_landed"].notna() & a["o_sig_landed"].notna()
    # attributes of both fighters (age at the bout)
    f = fat.set_index("fighter_id")
    day = pd.to_datetime(a["date"], format="%Y-%m-%d", errors="coerce")
    for prefix, col in (("", "fighter_id"), ("o_", "opp_id")):
        ids = a[col].fillna("").to_numpy(dtype=object)
        dob = f["dob"].reindex(ids).to_numpy()
        a[f"{prefix}age"] = ((day.to_numpy() - dob) / np.timedelta64(1, "D")) / 365.25
        a[f"{prefix}height"] = f["height_in"].reindex(ids).to_numpy()
        a[f"{prefix}reach"] = f["reach_in"].reindex(ids).to_numpy()
        a[f"{prefix}stance"] = f["stance"].reindex(ids).to_numpy()
    for c in ("age", "o_age"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
        a.loc[~a[c].between(16, 60), c] = np.nan
    nat = data.fighters["nationality"]
    a["opp_nationality"] = I._str_or_none(pd.Series(nat.reindex(a["opp_id"].fillna("").to_numpy()).to_numpy(),
                                                    index=a.index, dtype=object))
    a["region"] = [country_region(x) if x else None for x in a["nationality"]]
    a["opp_region"] = [country_region(x) if x else None for x in a["opp_nationality"]]
    a["event_region"] = [country_region(x) if x else None for x in a["event_country"]]
    opp_elo = a[["bout_id", "fighter_id", "pre_elo", "prior_fights"]].rename(
        columns={"fighter_id": "opp_id", "pre_elo": "o_pre_elo", "prior_fights": "o_prior_fights"})
    a = a.merge(opp_elo.drop_duplicates(["bout_id", "opp_id"]), how="left", on=["bout_id", "opp_id"])
    # days since the fighter's previous UFC bout (any division, all years)
    a = a.sort_values(["seq", "side"], kind="mergesort").reset_index(drop=True)
    day = pd.to_datetime(a["date"], format="%Y-%m-%d", errors="coerce")
    a["days_since_prev"] = day.groupby(a["fighter_id"].to_numpy(), sort=False).diff().dt.days
    a["finish_w"] = a["ko_w"] + a["sub_w"]

    rounds = _build_rounds(b, a)
    secs = time.perf_counter() - t0
    log.info("insights_deep: built tables (%d appearances, %d round rows) in %.2fs", len(a), len(rounds), secs)
    return _Deep(key, a, rounds, b, secs)


def _apex_mask(b: pd.DataFrame) -> pd.Series:
    vegas = b["city"].fillna("").str.strip().str.lower().eq("las vegas") & b["event_country"].eq("United States")
    since = b["date"] >= APEX_START
    fn = b["event_type"].isin(["fight_night", "tuf_finale"])
    covid_numbered = b["event_type"].eq("numbered") & (b["date"] <= APEX_NUMBERED_END)
    return (vegas & since & (fn | covid_numbered)).astype(bool)


def _build_rounds(b: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    r = db.read_df("SELECT " + ", ".join(["bout_id", "fighter_id", "round"] + STAT_COLS) + " FROM bout_round_stats")
    if r.empty:
        return pd.DataFrame(columns=["bout_id", "fighter_id", "round", "dur_min"] + STAT_COLS +
                            [f"o_{c}" for c in STAT_COLS])
    r = _num(r.drop_duplicates(["bout_id", "fighter_id", "round"]), STAT_COLS + ["round"])
    info = a[["bout_id", "fighter_id", "opp_id", "outcome", "w", "l", "weight_class", "year", "date",
              "is_title_bout", "event_type", "city", "elevation_m", "is_apex", "std_format", "method", "is_dec",
              "is_finish", "is_scored", "is_decisive", "scheduled_rounds"]].copy()
    bi = b[["bout_id", "round", "time_sec"]].rename(columns={"round": "end_round"})
    info = info.merge(bi, how="left", on="bout_id")
    r = r.merge(info, how="inner", on=["bout_id", "fighter_id"])
    r = r[r["std_format"].astype(bool) & r["end_round"].notna()]
    o = r[["bout_id", "fighter_id", "round"] + STAT_COLS].rename(
        columns={"fighter_id": "opp_id", **{c: f"o_{c}" for c in STAT_COLS}})
    r = r.merge(o, how="inner", on=["bout_id", "opp_id", "round"])
    rd = r["round"].to_numpy(dtype=float)
    end = r["end_round"].to_numpy(dtype=float)
    ts = pd.to_numeric(r["time_sec"], errors="coerce").to_numpy(dtype=float)
    dur = np.where(rd < end, ROUND_SEC, np.where(rd == end, ts, np.nan))
    r["dur_min"] = dur / 60.0
    r = r[np.isfinite(r["dur_min"].to_numpy(dtype=float)) & (r["dur_min"] > 0) & (r["round"] <= end)]
    # the 5-round format = scheduled 5 rounds (title fights / main events); 3 otherwise
    r["fmt_rounds"] = np.where(r["scheduled_rounds"].fillna(3) >= 5, 5, 3)
    return r.reset_index(drop=True)


# ============================================================================ population (World Bank)
def _population() -> tuple[dict | None, str | None]:
    """(population map or None, warning or None); network failures are cached for an hour."""
    global _pop_cache
    with _pop_lock:
        now = time.time()
        if _pop_cache is not None and (_pop_cache[1] is not None or now - _pop_cache[0] < POP_RETRY_SECONDS):
            return _pop_cache[1], _pop_cache[2]
        try:
            from .sources import worldbank

            pop = worldbank.load_population()
            res = (now, pop, None)
        except Exception as exc:  # optional context: never break the view
            log.warning("insights_deep: World Bank population unavailable (%s: %s)", type(exc).__name__, exc,
                        exc_info=get_settings().debug)
            res = (now, None, "Population data (World Bank API) could not be loaded, so 'fighters per million' "
                              "is empty.")
        _pop_cache = res
        return res[1], res[2]


# ============================================================================ helpers
def _ctx(since_year: Any, until_year: Any, division: Any) -> tuple[dict, I._Data, _Deep | None, int | None,
                                                                    int | None, str | None]:
    since, until, div = I._filters(since_year, until_year, division)
    flt = {"since_year": since, "until_year": until, "division": div}
    data = I._get_data()
    if data.empty:
        return flt, data, None, since, until, div
    data, deep = _get()
    return flt, data, deep, since, until, div


def _empty(data: I._Data, flt: dict, defs: dict, payload: dict, note: str | None = None) -> dict:
    return I._jsonable({**I._base(data, flt, defs, note or (I._EMPTY_NOTE if data.empty else I._NO_MATCH_NOTE)),
                        **payload})


def _wl_stats(x: pd.DataFrame) -> dict:
    """W-L summary over appearances: n decisive appearances, wins, win rate, Elo-expected rate, excess."""
    x = x[(x["w"] + x["l"]) > 0]
    n = len(x)
    wins = int(x["w"].sum()) if n else 0
    out: dict[str, Any] = {"n": n, "wins": wins, "losses": n - wins, "win_rate": I._rate(wins, n)}
    e = x["expected"]
    ok = e.notna()
    if ok.any():
        exp = float(e[ok].mean())
        out["elo_expected"] = round(exp, 4)
        out["vs_elo"] = round(float(x.loc[ok, "w"].mean()) - exp, 4)
    else:
        out["elo_expected"] = None
        out["vs_elo"] = None
    return out


def _wl_groups(x: pd.DataFrame, by: str | list[str], order: list | None = None, min_n: int = 0,
               label: str = "group") -> list[dict]:
    x = x[(x["w"] + x["l"]) > 0]
    if x.empty:
        return []
    rows = []
    groups = dict(tuple(x.groupby(by, sort=False, observed=True, dropna=True)))
    keys = order if order is not None else sorted(groups, key=lambda k: str(k))
    for k in keys:
        g = groups.get(k)
        if g is None or len(g) < min_n:
            continue
        rows.append({label: k if not isinstance(k, tuple) else list(k), **_wl_stats(g)})
    return rows


def _bins(values: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(values, bins=edges, labels=labels, right=False).astype(object)


def _ratio(num: float, den: float, nd: int = 4, scale: float = 1.0) -> float | None:
    r = I._rate(num, den, 8)
    return None if r is None else round(r * scale, nd)


def _corr(x: pd.Series, y: pd.Series) -> float | None:
    ok = x.notna() & y.notna()
    if ok.sum() < 30:
        return None
    xv, yv = x[ok].astype(float), y[ok].astype(float)
    if xv.std() == 0 or yv.std() == 0:
        return None
    return round(float(np.corrcoef(xv, yv)[0, 1]), 4)


def _div_order(values) -> list[str]:
    present = set(v for v in values if v)
    return [d for d in I.DIVISION_ORDER if d in present]


def _scored(a: pd.DataFrame) -> pd.DataFrame:
    return a[a["is_scored"] == 1]


def _stat_sums(x: pd.DataFrame) -> dict:
    """Aggregate striking / grappling rates over appearances with stats (each fighter's own output).

    Coverage differs per column (e.g. control time and target / position splits are missing for some early
    bouts), so every rate only uses the appearances where its own column is known.
    """
    t = x[x["t_ok"] == 1]

    def tot(col: str, frame: pd.DataFrame = x) -> float:
        return float(frame[col].sum())

    def per_min(col: str, scale: float = 1.0, nd: int = 3) -> float | None:
        ok = t[t[col].notna()]
        return _ratio(ok[col].sum(), ok["t_min"].sum(), nd, scale)

    def share(cols: list[str], col: str) -> float | None:
        ok = x[x[cols].notna().all(axis=1)]
        return _ratio(ok[col].sum(), ok[cols].to_numpy(dtype=float).sum())

    def acc(num: str, den: str) -> float | None:
        ok = x[x[num].notna() & x[den].notna()]
        return _ratio(ok[num].sum(), ok[den].sum())

    tgt = ["head_landed", "body_landed", "leg_landed"]
    pos = ["distance_landed", "clinch_landed", "ground_landed"]
    ck = t[t["ctrl_sec"].notna()]
    kd = x[x["kd"].notna() & x["sig_landed"].notna()]
    sw = x[x["sub_att"].notna()]
    return {
        "bouts": int(x["bout_id"].nunique()),
        "fighter_minutes": round(float(t["t_min"].sum()), 1),
        "sig_per_min": per_min("sig_landed"),
        "sig_attempted_per_min": per_min("sig_attempted"),
        "sig_accuracy": acc("sig_landed", "sig_attempted"),
        "head_share": share(tgt, "head_landed"), "body_share": share(tgt, "body_landed"),
        "leg_share": share(tgt, "leg_landed"),
        "distance_share": share(pos, "distance_landed"), "clinch_share": share(pos, "clinch_landed"),
        "ground_share": share(pos, "ground_landed"),
        "kd_per_100_sig": _ratio(tot("kd", kd), tot("sig_landed", kd), 3, 100.0),
        "kd_per_15": per_min("kd", 15.0),
        "clinch_per_min": per_min("clinch_landed"),
        "ground_per_min": per_min("ground_landed"),
        "td_per_15": per_min("td_landed", 15.0),
        "td_attempts_per_15": per_min("td_attempted", 15.0),
        "td_accuracy": acc("td_landed", "td_attempted"),
        "sub_att_per_15": per_min("sub_att", 15.0),
        "rev_per_15": per_min("rev", 15.0),
        "ctrl_share": _ratio(ck["ctrl_sec"].sum(), ck["t_min"].sum() * 60.0),
        "sub_wins": int(sw["sub_w"].sum()),
        "sub_attempts": int(sw["sub_att"].sum()),
        "sub_conversion": _ratio(sw["sub_w"].sum(), sw["sub_att"].sum()),
    }


def _stat_table(x: pd.DataFrame, by: str, order: list | None, min_bouts: int, label: str) -> list[dict]:
    rows = []
    groups = dict(tuple(x.groupby(by, sort=False)))
    keys = order if order is not None else sorted(groups)
    for k in keys:
        g = groups.get(k)
        if g is None:
            continue
        s = _stat_sums(g)
        if s["bouts"] < min_bouts:
            continue
        rows.append({label: k, **s})
    return rows


_STAT_DEFS = {
    "sig_per_min": "Significant strikes landed per fighter per minute (UFCStats totals / fight minutes).",
    "sig_accuracy": "Significant strikes landed / attempted.",
    "head_share / body_share / leg_share": "Share of landed significant strikes aimed at the head / body / legs.",
    "distance_share / clinch_share / ground_share": ("Share of landed significant strikes thrown at distance / in "
                                                     "the clinch / on the ground."),
    "kd_per_100_sig": "Knockdowns per 100 significant strikes landed.",
    "kd_per_15": "Knockdowns per fighter per 15 minutes.",
    "td_per_15": "Takedowns landed per fighter per 15 minutes.",
    "td_accuracy": "Takedowns landed / attempted.",
    "sub_att_per_15": "Submission attempts per fighter per 15 minutes.",
    "sub_conversion": ("Submission wins / submission attempts (UFCStats counts the finishing hold as an attempt, so "
                       "this is the share of attempts that ended the fight)."),
    "ctrl_share": "Control time / fight time, per fighter (one fighter's share of the clock spent in control).",
    "rev_per_15": "Reversals (sweeps from bottom to top) per fighter per 15 minutes.",
    "bouts": "Distinct bouts in the group with statistics for both fighters.",
}


# ============================================================================ fighter leaderboards
# key, label, group, higher_is_better, format, definition
FS_METRICS: list[tuple[str, str, str, bool, str, str]] = [
    ("slpm", "Sig. strikes landed per minute", "Striking", True, "dec2",
     "Significant strikes landed / fight minutes."),
    ("sapm", "Fewest sig. strikes absorbed per minute", "Striking", False, "dec2",
     "Opponents' significant strikes landed / fight minutes (lower is better)."),
    ("striking_diff", "Striking differential per minute", "Striking", True, "dec2",
     "(Sig. strikes landed - sig. strikes absorbed) / fight minutes."),
    ("sig_accuracy", "Striking accuracy", "Striking", True, "pct",
     "Significant strikes landed / attempted."),
    ("sig_defense", "Striking defence", "Striking", True, "pct",
     "1 - opponents' significant strikes landed / attempted."),
    ("kd_per_100_sig", "Knockdowns per 100 sig. strikes landed", "Striking", True, "dec2",
     "Knockdowns / significant strikes landed x 100 (min. 200 sig. strikes landed)."),
    ("kd_per_15", "Knockdowns per 15 minutes", "Striking", True, "dec2", "Knockdowns / fight minutes x 15."),
    ("head_share", "Head-strike share", "Striking", True, "pct", "Head strikes / (head + body + leg) landed."),
    ("body_share", "Body-strike share", "Striking", True, "pct", "Body strikes / (head + body + leg) landed."),
    ("leg_share", "Leg-strike share", "Striking", True, "pct", "Leg strikes / (head + body + leg) landed."),
    ("distance_share", "Distance-striking share", "Striking", True, "pct",
     "Strikes landed at distance / (distance + clinch + ground) landed."),
    ("clinch_share", "Clinch-striking share", "Striking", True, "pct",
     "Strikes landed in the clinch / (distance + clinch + ground) landed."),
    ("ground_share", "Ground-striking share", "Striking", True, "pct",
     "Strikes landed on the ground / (distance + clinch + ground) landed."),
    ("td_per_15", "Takedowns per 15 minutes", "Grappling", True, "dec2", "Takedowns landed / fight minutes x 15."),
    ("td_accuracy", "Takedown accuracy", "Grappling", True, "pct",
     "Takedowns landed / attempted (min. 20 attempts)."),
    ("td_defense", "Takedown defence", "Grappling", True, "pct",
     "1 - opponents' takedowns landed / attempted (min. 20 opponent attempts)."),
    ("sub_att_per_15", "Submission attempts per 15 minutes", "Grappling", True, "dec2",
     "Submission attempts / fight minutes x 15."),
    ("sub_conversion", "Submission conversion", "Grappling", True, "pct",
     "Submission wins / submission attempts (min. 8 attempts)."),
    ("ctrl_share", "Control-time share", "Grappling", True, "pct",
     "Seconds in control / seconds fought."),
    ("ctrl_absorbed_share", "Least controlled", "Grappling", False, "pct",
     "Seconds the opponents spent in control / seconds fought (lower is better)."),
    ("rev_per_15", "Reversals per 15 minutes", "Grappling", True, "dec2", "Reversals / fight minutes x 15."),
    ("avg_fight_minutes", "Shortest average fight time", "Pace & finishing", False, "min",
     "Mean fight length in minutes over the fighter's scored UFC bouts (lower first)."),
    ("avg_finish_minutes", "Fastest finisher (avg. finish time)", "Pace & finishing", False, "min",
     "Mean total fight time of the fighter's KO/TKO and submission wins (min. 3 finishes; lower first)."),
    ("finish_rate_all", "Finish rate (of all bouts)", "Pace & finishing", True, "pct",
     "KO/TKO + submission wins / all decisive bouts of the fighter."),
    ("decision_rate", "Most decisions (share of bouts going the distance)", "Pace & finishing", True, "pct",
     "Bouts won or lost by decision / scored bouts."),
]
_FS_EXTRA_MIN = {"kd_per_100_sig": ("sig_l", 200, "sig. strikes landed"),
                 "td_accuracy": ("td_a", 20, "takedown attempts"),
                 "td_defense": ("o_td_a", 20, "opponent takedown attempts"),
                 "sub_conversion": ("sub_a", 8, "submission attempts"),
                 "avg_finish_minutes": ("fin_n", 3, "finishes")}


def fighter_stats(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
                  min_fights: int | None = None, limit: int = FS_LIMIT) -> dict:
    """Per-fighter career-rate leaderboards (top ``limit`` per metric, ``min_fights`` bouts with the stat)."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    limit = I._parse_int(limit, "limit", FS_LIMIT, 1, 100)
    mf = I._parse_int(min_fights, "min_fights", FS_MIN_BOUTS, 1, 1_000)
    flt.update({"min_fights": mf, "limit": limit})
    defs = {
        "minimum_sample": (f"A fighter needs at least {mf} UFC bouts (matching the filters) with the statistic - "
                           "UFCStats per-fight totals for both fighters and a known fight time - to be ranked. "
                           "Some metrics add a volume minimum, shown under each leaderboard."),
        "fight_minutes": "Sum of the fight times of the qualifying bouts (both fighters' statistics present).",
        "rank": "Competition ranking (ties share a rank); ties are listed by larger sample first.",
        "median": "Median value among all qualified fighters (the typical UFC fighter on this metric).",
        **{m[0]: m[5] for m in FS_METRICS},
        "fastest_finishes": "The quickest KO/TKO and submission wins by total fight time (all eras).",
    }
    payload = {"metrics": [], "fastest_finishes": []}
    if deep is None:
        return _empty(data, flt, defs, payload)
    a = _scored(I._window(deep.apps, since, until, div))
    if a.empty:
        return _empty(data, flt, defs, payload)
    st = a[a["has_stats"] & (a["t_ok"] == 1)]
    st = st.assign(ctrl_min=st["t_min"].where(st["ctrl_sec"].notna()),
                   o_ctrl_min=st["t_min"].where(st["o_ctrl_sec"].notna()))
    g = st.groupby("fighter_id", sort=False)
    s = g.agg(stat_bouts=("bout_id", "size"), minutes=("t_min", "sum"), sig_l=("sig_landed", "sum"),
              sig_a=("sig_attempted", "sum"), o_sig_l=("o_sig_landed", "sum"), o_sig_a=("o_sig_attempted", "sum"),
              kd=("kd", "sum"), head=("head_landed", "sum"), body=("body_landed", "sum"), leg=("leg_landed", "sum"),
              dist=("distance_landed", "sum"), clinch=("clinch_landed", "sum"), ground=("ground_landed", "sum"),
              td_l=("td_landed", "sum"), td_a=("td_attempted", "sum"), o_td_l=("o_td_landed", "sum"),
              o_td_a=("o_td_attempted", "sum"), sub_a=("sub_att", "sum"), rev=("rev", "sum"),
              ctrl=("ctrl_sec", "sum"), o_ctrl=("o_ctrl_sec", "sum"), sub_w_st=("sub_w", "sum"),
              ctrl_min=("ctrl_min", "sum"), o_ctrl_min=("o_ctrl_min", "sum"))
    allb = a.groupby("fighter_id", sort=False).agg(bouts=("bout_id", "size"), t_n=("t_ok", "sum"),
                                                   t_sum=("t_min", "sum"), wins=("w", "sum"), losses=("l", "sum"),
                                                   draws=("d", "sum"), fin_w=("finish_w", "sum"),
                                                   dec_n=("is_dec", "sum"), draws_dec=("d", "sum"))
    fin = a[(a["finish_w"] == 1) & (a["t_ok"] == 1)].groupby("fighter_id", sort=False)["t_min"].agg(["size", "mean"])
    per = allb.join(s, how="left")
    per["fin_n"] = fin["size"].reindex(per.index).fillna(0)
    per["fin_mean"] = fin["mean"].reindex(per.index)
    for c in s.columns:
        per[c] = per[c].fillna(0)
    m = per["minutes"].where(per["minutes"] > 0)
    tgt = per["head"] + per["body"] + per["leg"]
    pos = per["dist"] + per["clinch"] + per["ground"]
    val: dict[str, pd.Series] = {
        "slpm": per["sig_l"] / m, "sapm": per["o_sig_l"] / m, "striking_diff": (per["sig_l"] - per["o_sig_l"]) / m,
        "sig_accuracy": per["sig_l"] / per["sig_a"].where(per["sig_a"] > 0),
        "sig_defense": 1 - per["o_sig_l"] / per["o_sig_a"].where(per["o_sig_a"] > 0),
        "kd_per_100_sig": per["kd"] / per["sig_l"].where(per["sig_l"] > 0) * 100,
        "kd_per_15": per["kd"] / m * 15,
        "head_share": per["head"] / tgt.where(tgt > 0), "body_share": per["body"] / tgt.where(tgt > 0),
        "leg_share": per["leg"] / tgt.where(tgt > 0),
        "distance_share": per["dist"] / pos.where(pos > 0), "clinch_share": per["clinch"] / pos.where(pos > 0),
        "ground_share": per["ground"] / pos.where(pos > 0),
        "td_per_15": per["td_l"] / m * 15,
        "td_accuracy": per["td_l"] / per["td_a"].where(per["td_a"] > 0),
        "td_defense": 1 - per["o_td_l"] / per["o_td_a"].where(per["o_td_a"] > 0),
        "sub_att_per_15": per["sub_a"] / m * 15,
        "sub_conversion": (per["sub_w_st"].clip(upper=per["sub_a"])) / per["sub_a"].where(per["sub_a"] > 0),
        "ctrl_share": per["ctrl"] / (per["ctrl_min"].where(per["ctrl_min"] > 0) * 60),
        "ctrl_absorbed_share": per["o_ctrl"] / (per["o_ctrl_min"].where(per["o_ctrl_min"] > 0) * 60),
        "rev_per_15": per["rev"] / m * 15,
        "avg_fight_minutes": per["t_sum"] / per["t_n"].where(per["t_n"] > 0),
        "avg_finish_minutes": per["fin_mean"],
        "finish_rate_all": per["fin_w"] / (per["wins"] + per["losses"]).where((per["wins"] + per["losses"]) > 0),
        "decision_rate": (per["dec_n"]) / per["bouts"].where(per["bouts"] > 0),
    }
    base_ok = per["stat_bouts"] >= mf
    names = data.fighters["name"]
    metrics = []
    for key, label, group, hib, fmt, desc in FS_METRICS:
        v = val[key]
        ok = (per["bouts"] >= mf) if key in ("avg_fight_minutes", "avg_finish_minutes", "finish_rate_all",
                                             "decision_rate") else base_ok
        rule = f">= {mf} bouts" + ("" if key in ("avg_fight_minutes", "avg_finish_minutes", "finish_rate_all",
                                                   "decision_rate") else " with statistics")
        if key in _FS_EXTRA_MIN:
            col, n, what = _FS_EXTRA_MIN[key]
            ok &= per[col] >= n
            rule += f" and >= {n} {what}"
        q = per[ok & v.notna()].assign(value=v[ok & v.notna()])
        if q.empty:
            metrics.append({"key": key, "label": label, "group": group, "higher_is_better": hib, "format": fmt,
                            "description": desc, "rule": rule, "qualified": 0, "median": None, "leaders": []})
            continue
        sample = q["stat_bouts"] if key not in ("avg_fight_minutes", "avg_finish_minutes", "finish_rate_all",
                                                "decision_rate") else q["bouts"]
        q = q.assign(sample=sample, name_sort=names.reindex(q.index).astype(str).str.lower())
        q = q.sort_values(["value", "sample", "name_sort"], ascending=[not hib, False, True], kind="mergesort")
        rk = q["value"].round(6).rank(method="min", ascending=not hib).astype(int)
        top = q.head(limit)
        leaders = []
        for fid, r in top.iterrows():
            fr = data.fighters.loc[fid] if fid in data.fighters.index else None
            leaders.append({
                "rank": int(rk.loc[fid]), "fighter_id": fid, "name": fr["name"] if fr is not None else None,
                "nationality": fr["nationality"] if fr is not None else None,
                "division": fr["division"] if fr is not None else None,
                "value": _round(r["value"], 4), "bouts": int(r["bouts"]), "stat_bouts": int(r["stat_bouts"]),
                "minutes": _round(r["minutes"], 1),
                "record": f"{int(r['wins'])}-{int(r['losses'])}-{int(r['draws'])}",
                "detail": _fs_detail(key, r),
            })
        metrics.append({"key": key, "label": label, "group": group, "higher_is_better": hib, "format": fmt,
                        "description": desc, "rule": rule, "qualified": int(len(q)),
                        "median": _round(q["value"].median(), 4), "leaders": leaders})
    # fastest finishes (bouts)
    bw = I._window(deep.bouts, since, until, div)
    ff = bw[(bw["is_finish"] == 1) & (bw["t_ok"] == 1)].sort_values(["total_time_sec", "date"], kind="mergesort")
    fastest = []
    for r in ff.head(limit).itertuples(index=False):
        win_is_1 = r.winner_id == r.fighter1_id
        fastest.append({
            "bout_id": r.bout_id, "date": r.date, "event": r.event_name, "division": r.weight_class,
            "winner": r.fighter1_name if win_is_1 else r.fighter2_name,
            "winner_id": r.fighter1_id if win_is_1 else r.fighter2_id,
            "loser": r.fighter2_name if win_is_1 else r.fighter1_name,
            "loser_id": r.fighter2_id if win_is_1 else r.fighter1_id,
            "method": r.method, "technique": _clean_detail(r.details), "seconds": int(r.total_time_sec),
        })
    warns = I._stat_coverage_warnings(I._window(data.bouts, since, until, div))
    out = {**I._base(data, flt, defs, warnings=warns), "metrics": metrics, "fastest_finishes": fastest,
           "groups": ["Striking", "Grappling", "Pace & finishing"]}
    return I._jsonable(out)


def _round(x: Any, nd: int) -> float | None:
    return I._round(x, nd)


def _fs_detail(key: str, r: pd.Series) -> str:
    mins = f"{r['minutes']:.0f} min in {int(r['stat_bouts'])} bouts"
    if key in ("slpm", "sig_accuracy"):
        return f"{int(r['sig_l']):,} of {int(r['sig_a']):,} sig. strikes landed; {mins}"
    if key in ("sapm", "sig_defense"):
        return f"Absorbed {int(r['o_sig_l']):,} of {int(r['o_sig_a']):,} opponent attempts; {mins}"
    if key == "striking_diff":
        return f"Landed {int(r['sig_l']):,}, absorbed {int(r['o_sig_l']):,}; {mins}"
    if key in ("kd_per_100_sig", "kd_per_15"):
        return f"{int(r['kd'])} knockdowns, {int(r['sig_l']):,} sig. strikes landed; {mins}"
    if key in ("head_share", "body_share", "leg_share"):
        return f"Head {int(r['head']):,} / body {int(r['body']):,} / leg {int(r['leg']):,} landed"
    if key in ("distance_share", "clinch_share", "ground_share"):
        return f"Distance {int(r['dist']):,} / clinch {int(r['clinch']):,} / ground {int(r['ground']):,} landed"
    if key in ("td_per_15", "td_accuracy"):
        return f"{int(r['td_l'])} of {int(r['td_a'])} takedowns; {mins}"
    if key == "td_defense":
        return f"Stopped {int(r['o_td_a'] - r['o_td_l'])} of {int(r['o_td_a'])} opponent attempts"
    if key in ("sub_att_per_15", "sub_conversion"):
        return f"{int(r['sub_w_st'])} submission wins from {int(r['sub_a'])} attempts; {mins}"
    if key in ("ctrl_share", "ctrl_absorbed_share"):
        return f"Controlled {r['ctrl'] / 60:.0f} min, was controlled {r['o_ctrl'] / 60:.0f} min; {mins}"
    if key == "rev_per_15":
        return f"{int(r['rev'])} reversals; {mins}"
    if key == "avg_finish_minutes":
        return f"{int(r['fin_n'])} finishes; UFC record {int(r['wins'])}-{int(r['losses'])}-{int(r['draws'])}"
    return f"{int(r['bouts'])} bouts; UFC record {int(r['wins'])}-{int(r['losses'])}-{int(r['draws'])}"


def _clean_detail(text: Any) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    return re.sub(r"(?<=[a-z])Technical Submission$", " (technical)", text.strip())


# ============================================================================ geography
def geography(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
              min_fighters: int = GEO_MIN_FIGHTERS, min_fights: int = 0) -> dict:
    """Countries and regions: style, home vs away, debuts, titles, per-capita output, head-to-head."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    min_fighters = I._parse_int(min_fighters, "min_fighters", GEO_MIN_FIGHTERS, 1, 10_000)
    flt["min_fighters"] = min_fighters
    defs = {
        "country": "Fighter nationality (canonical country) from the fighters table.",
        "region": ("Region grouping of countries used elsewhere in this app (North America, Latin America, Europe, "
                   "CIS & Caucasus, Middle East & North Africa, Africa, Asia, Oceania). Dagestani fighters are "
                   "stored as Russia, so they are part of CIS & Caucasus."),
        "win_rate": "wins / (wins + losses) over the bout appearances; vs_elo = win_rate - mean Elo win "
                    "probability before those bouts (positive = better than the ratings expected).",
        "finish_share / ko_share / sub_share": ("Share of the group's wins that came by KO/TKO + submission / "
                                                "KO/TKO / submission. 'Submission capital' = highest sub_share."),
        "avg_fight_minutes": "Mean fight length of the group's scored bouts (a bout of two compatriots counts twice).",
        "title_record": "Wins / losses in UFC title bouts (undisputed or interim).",
        "debut_record": "Result of each fighter's first UFC bout.",
        "foreign_win_rate": ("Record against opponents of another known nationality (regions: another region) - "
                             "the fairest country comparison, since bouts between compatriots always add one win and "
                             "one loss."),
        "home_record / away_record": ("Record against foreign opponents in events held in the fighter's own country "
                                      "(region) / elsewhere (events with a known host country)."),
        "champions": "Distinct fighters who won a UFC title bout (undisputed or interim) in the selected years.",
        "champion_age": "Mean age at each champion's first title-bout win in the selected years (date of birth known).",
        "fighters_per_million": ("Distinct UFC fighters of the country in the selected years per million inhabitants "
                                 "(latest World Bank population, indicator SP.POP.TOTL)."),
        "home_advantage": ("Bouts where exactly one fighter is from the host country: that fighter's record. "
                           "Split by how the bout ended (decision types vs finishes)."),
        "travel": ("Bouts where one fighter fights in their own region and the opponent comes from another region: "
                   "the 'local-region' fighter's record (a continent-level travel proxy)."),
        "head_to_head": (f"Cross-region / cross-country bouts: row group's wins over the column group; cells with "
                         f"fewer than {H2H_MIN_BOUTS} bouts are left empty."),
        "minimum_sample": f"Countries need at least {min_fighters} distinct fighters (smaller ones listed separately).",
    }
    payload = {"countries": [], "regions": [], "region_h2h": {"regions": [], "cells": []},
               "country_h2h": {"countries": [], "cells": []}, "home_advantage": None, "travel": None,
               "excluded": []}
    if deep is None:
        return _empty(data, flt, defs, payload)
    a = I._window(deep.apps, since, until, div)
    if min_fights and int(min_fights) > 0:
        n = a.groupby("fighter_id", sort=False)["bout_id"].transform("size")
        a = a[n.to_numpy() >= int(min_fights)]
    if a.empty:
        return _empty(data, flt, defs, payload)
    warnings = list(I._nationality_warning(data))
    pop, pop_warn = _population()
    if pop_warn:
        warnings.append(pop_warn)
    k = a[a["nationality"].notna()]
    countries = _geo_rows(k, "nationality", pop)
    big = [r for r in countries if r["fighters"] >= min_fighters]
    small = [{"country": r["group"], "fighters": r["fighters"], "bouts": r["bouts"]}
             for r in countries if r["fighters"] < min_fighters]
    for r in big:
        r["country"] = r.pop("group")
        r["region"] = country_region(r["country"])
    big.sort(key=lambda r: (-r["bouts"], r["country"]))
    kr = a[a["region"].notna()]
    regions = _geo_rows(kr, "region", None)
    for r in regions:
        r["region"] = r.pop("group")
    regions.sort(key=lambda r: -r["bouts"])

    def h2h(col: str, ocol: str, keys: list[str]) -> list[dict]:
        x = a[a[col].isin(keys) & a[ocol].isin(keys) & (a[col] != a[ocol]) & ((a["w"] + a["l"]) > 0)]
        cells = []
        for (r1, r2), g in x.groupby([col, ocol], sort=False):
            n = len(g)
            wins = int(g["w"].sum())
            cells.append({"row": r1, "col": r2, "n": n, "wins": wins,
                          "win_rate": I._rate(wins, n) if n >= H2H_MIN_BOUTS else None})
        return cells

    reg_keys = [r["region"] for r in regions]
    top_c = [r["country"] for r in sorted(big, key=lambda r: -r["bouts"])[:10]]
    home = _home_advantage(a)
    travel = _travel(a)
    note = None if big else f"No country has at least {min_fighters} fighters matching the filters."
    out = {**I._base(data, flt, defs, note, warnings), "countries": big, "regions": regions,
           "region_h2h": {"regions": reg_keys, "cells": h2h("region", "opp_region", reg_keys)},
           "country_h2h": {"countries": top_c, "cells": h2h("nationality", "opp_nationality", top_c)},
           "home_advantage": home, "travel": travel, "excluded": small,
           "population_source": "World Bank API (SP.POP.TOTL), latest year per country" if pop else None}
    return I._jsonable(out)


def _geo_rows(k: pd.DataFrame, col: str, pop: dict | None) -> list[dict]:
    rows = []
    if k.empty:
        return rows
    dec = (k["w"] + k["l"]) > 0
    for key, g in k.groupby(col, sort=False):
        gd = g[dec.loc[g.index]]
        wins, losses = int(gd["w"].sum()), int(gd["l"].sum())
        e = gd["expected"].dropna()
        sc = g[g["t_ok"] == 1]
        tb = gd[gd["is_title_bout"] == 1]
        deb = gd[gd["prior_fights"] == 0]
        known_host = gd["event_country"].notna()
        if col == "region":
            home_mask = known_host & (gd["event_region"] == gd["region"])
        else:
            home_mask = known_host & (gd["event_country"] == gd["nationality"])
        # home / away records leave out bouts between compatriots (always one win and one loss)
        foreign = gd["opp_nationality"].notna() & (gd["opp_nationality"] != gd["nationality"]) if col != "region" \
            else gd["opp_region"].notna() & (gd["opp_region"] != gd["region"])
        hm, aw = gd[home_mask & foreign], gd[known_host & ~home_mask & foreign]
        fx = gd[foreign]
        tw = g[(g["w"] == 1) & (g["is_title_bout"] == 1)].sort_values("seq")
        first_tw = tw.drop_duplicates("fighter_id")
        fighters = int(g["fighter_id"].nunique())
        rec: dict[str, Any] = {
            "group": key, "fighters": fighters, "bouts": int(len(g)), "wins": wins, "losses": losses,
            "draws": int(g["d"].sum()), "win_rate": I._rate(wins, wins + losses),
            "vs_elo": round(float(gd.loc[e.index, "w"].mean() - e.mean()), 4) if len(e) else None,
            "foreign_n": int(len(fx)), "foreign_win_rate": I._rate(fx["w"].sum(), len(fx)),
            "ko_wins": int(g["ko_w"].sum()), "sub_wins": int(g["sub_w"].sum()), "dec_wins": int(g["dec_w"].sum()),
            "ko_share": I._rate(g["ko_w"].sum(), wins), "sub_share": I._rate(g["sub_w"].sum(), wins),
            "finish_share": I._rate(g["finish_w"].sum(), wins),
            "finished_rate": I._rate(gd[gd["l"] == 1]["is_finish"].sum(), losses),
            "avg_fight_minutes": I._rate(sc["t_min"].sum(), len(sc), 2),
            "title_wins": int(tb["w"].sum()), "title_losses": int(tb["l"].sum()),
            "title_win_rate": I._rate(tb["w"].sum(), len(tb)),
            "debut_wins": int(deb["w"].sum()), "debut_losses": int(deb["l"].sum()),
            "debut_win_rate": I._rate(deb["w"].sum(), len(deb)),
            "home_wins": int(hm["w"].sum()), "home_losses": int(hm["l"].sum()),
            "home_win_rate": I._rate(hm["w"].sum(), len(hm)),
            "away_wins": int(aw["w"].sum()), "away_losses": int(aw["l"].sum()),
            "away_win_rate": I._rate(aw["w"].sum(), len(aw)),
            "champions": int(first_tw["fighter_id"].nunique()),
            "champion_age": _round(first_tw["age"].mean(), 1) if first_tw["age"].notna().any() else None,
            "champion_age_n": int(first_tw["age"].notna().sum()),
        }
        if pop is not None and col != "region":
            p = pop.get(key)
            rec["population"] = p["population"] if p else None
            rec["population_year"] = p["year"] if p else None
            rec["fighters_per_million"] = round(fighters / (p["population"] / 1e6), 3) if p else None
        rows.append(rec)
    return rows


def _home_advantage(a: pd.DataFrame) -> dict | None:
    known = a["nationality"].notna() & a["opp_nationality"].notna() & a["event_country"].notna()
    h = a[known & (a["nationality"] == a["event_country"]) & (a["opp_nationality"] != a["event_country"])]
    if h.empty:
        return None
    out = {"overall": _wl_stats(h)}
    meth = np.select([h["method"].eq("DEC_U"), h["method"].eq("DEC_S"), h["method"].eq("DEC_M"),
                      h["is_ko"].eq(1), h["is_sub"].eq(1)],
                     ["Unanimous decision", "Split decision", "Majority decision", "KO/TKO", "Submission"], "Other")
    out["by_method"] = _wl_groups(h.assign(m=meth), "m", ["KO/TKO", "Submission", "Unanimous decision",
                                                          "Split decision", "Majority decision"], label="method")
    out["by_host"] = sorted(_wl_groups(h, "event_country", min_n=15, label="host"), key=lambda r: -r["n"])
    era = _era(h["year"])
    out["by_era"] = _wl_groups(h.assign(era=era), "era", ERA_LABELS, label="era")
    return out


def _travel(a: pd.DataFrame) -> dict | None:
    ok = a["region"].notna() & a["opp_region"].notna() & a["event_region"].notna()
    t = a[ok & (a["region"] == a["event_region"]) & (a["opp_region"] != a["event_region"])]
    if t.empty:
        return None
    return {"overall": _wl_stats(t),
            "by_event_region": sorted(_wl_groups(t, "event_region", min_n=15, label="region"), key=lambda r: -r["n"]),
            "by_visitor_region": sorted(_wl_groups(t.assign(v=t["opp_region"]), "v", min_n=15, label="region"),
                                        key=lambda r: -r["n"])}


ERA_EDGES = [1990, 2001, 2006, 2011, 2016, 2021, 2100]
ERA_LABELS = ["1993-2000", "2001-2005", "2006-2010", "2011-2015", "2016-2020", "2021-"]


def _era(years: pd.Series) -> pd.Series:
    return pd.cut(years.astype(int), bins=ERA_EDGES, labels=ERA_LABELS, right=False).astype(object)


# ============================================================================ striking
KO_STRIKE_PATTERNS = [("Punch", r"punch|fist"), ("Kick", r"kick"), ("Knee", r"knee"), ("Elbow", r"elbow"),
                      ("Slam", r"slam"), ("Stoppage (cut / doctor / injury)", r"cut|doctor|injur|retire|corner")]
KO_TARGET_PATTERNS = [("Head", r"head"), ("Body", r"body"), ("Leg", r"leg")]
KO_POSITION_PATTERNS = [("Distance", r"at distance|flying|spinning"), ("Clinch", r"clinch"),
                        ("Ground", r"ground|mount|back control|guard|side control|half guard|north|turtle")]


def _classify(text: Any, patterns: list[tuple[str, str]], other: str = "Other / unspecified") -> str:
    if not isinstance(text, str) or not text:
        return "Unknown"
    t = text.lower()
    for label, pat in patterns:
        if re.search(pat, t):
            return label
    return other


def striking(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
             min_fights: int = 0) -> dict:
    """Striking: by division / year, targets & positions vs outcome, differential, knockdowns, leg kicks, KOs."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    defs = {
        **_STAT_DEFS,
        "differential": ("Decisive bouts: the fighter who landed more significant strikes, by margin. win_rate = "
                         "share of those bouts the out-landing fighter won; decision_win_rate = same, restricted "
                         "to bouts that went to the judges."),
        "knockdowns": ("Decisive bouts with knockdown data: the fighter with more knockdowns, by margin; "
                       "first_round_knockdown = scored a knockdown in round 1 without suffering one in it "
                       "(round-by-round data)."),
        "allocation": (f"Appearances landing >= {ALLOC_MIN_SIG} significant strikes, grouped by the share of those "
                       "strikes at a target / in a position: win rate and KO/TKO-win rate. Correlation only - e.g. "
                       "fighters on top land more ground strikes because they are winning."),
        "leg_kicks": ("Bouts that reached round 3 (standard 5-minute rounds, round-by-round data). Fighters grouped "
                      "by leg strikes landed in rounds 1-2; opp_r3_vs_r1 = the opponent's significant strikes per "
                      "minute in round 3 / in round 1 - 1 (negative = the opponent slowed down). baseline = all "
                      "fighters."),
        "ko_techniques": ("KO/TKO wins classified from the UFCStats finish description ('Punch to Head At "
                          "Distance' -> punch / head / distance)."),
        "by_year": "Same striking rates per calendar year (years with >= 20 bouts with statistics).",
    }
    payload = {"by_division": [], "by_year": [], "overall": None, "differential": [], "knockdowns": None,
               "allocation": {}, "leg_kicks": None, "ko_techniques": None}
    if deep is None:
        return _empty(data, flt, defs, payload)
    a = I._window(deep.apps, since, until, div)
    st = _scored(a)
    st = st[st["has_stats"]]
    if st.empty:
        return _empty(data, flt, defs, payload)
    overall = _stat_sums(st)
    by_div = _stat_table(st, "weight_class", _div_order(st["weight_class"].unique()), 20, "division")
    by_year = _stat_table(st, "year", sorted(st["year"].unique()), 20, "year")
    dec = st[(st["w"] + st["l"]) > 0]
    # differential
    diff = dec["sig_landed"] - dec["o_sig_landed"]
    out_l = dec[diff > 0].assign(margin=_bins(diff[diff > 0], [1, 10, 20, 40, 1e9],
                                              ["1-9", "10-19", "20-39", "40+"]))
    diff_rows = []
    for lab in ["1-9", "10-19", "20-39", "40+", "Any"]:
        g = out_l if lab == "Any" else out_l[out_l["margin"] == lab]
        d = g[g["is_dec"] == 1]
        diff_rows.append({"margin": lab, **_wl_stats(g), "decision_n": int(len(d)),
                          "decision_win_rate": I._rate(d["w"].sum(), len(d))})
    # knockdowns
    kd = dec[dec["kd"].notna() & dec["o_kd"].notna()]
    km = kd["kd"] - kd["o_kd"]
    kmore = kd[km > 0].assign(m=np.where(km[km > 0] >= 3, "3+", km[km > 0].astype(int).astype(str)))
    kd_rows = _wl_groups(kmore, "m", ["1", "2", "3+"], label="margin")
    r1 = deep.rounds
    r1 = I._window(r1, since, until, div)
    r1 = r1[(r1["round"] == 1) & ((r1["w"] + r1["l"]) > 0)]
    r1kd = r1[(r1["kd"] > 0) & (r1["o_kd"] == 0)]
    knock = {"more_knockdowns": _wl_stats(kd[km > 0]), "by_margin": kd_rows,
             "first_round_knockdown": _wl_stats(r1kd.assign(expected=np.nan)),
             "first_round_knockdown_ko_r1": I._rate(((r1kd["w"] == 1) & (r1kd["method"] == "KO/TKO") &
                                                     (r1kd["end_round"] == 1)).sum(), len(r1kd)),
             "scored_knockdown_but_lost": int(((kd["kd"] > 0) & (kd["l"] == 1)).sum()),
             "bouts_with_knockdown_data": int(kd["bout_id"].nunique())}
    # allocation buckets
    al = dec[dec["sig_landed"] >= ALLOC_MIN_SIG]
    tgt = al["head_landed"] + al["body_landed"] + al["leg_landed"]
    pos = al["distance_landed"] + al["clinch_landed"] + al["ground_landed"]
    alloc = {}
    specs = {"head": ("head_landed", tgt, [0, .5, .65, .8, 1.01], ["<50%", "50-65%", "65-80%", "80%+"]),
             "body": ("body_landed", tgt, [0, .1, .2, .3, 1.01], ["<10%", "10-20%", "20-30%", "30%+"]),
             "leg": ("leg_landed", tgt, [0, .05, .15, .25, 1.01], ["<5%", "5-15%", "15-25%", "25%+"]),
             "distance": ("distance_landed", pos, [0, .5, .7, .85, 1.01], ["<50%", "50-70%", "70-85%", "85%+"]),
             "clinch": ("clinch_landed", pos, [0, .05, .15, .25, 1.01], ["<5%", "5-15%", "15-25%", "25%+"]),
             "ground": ("ground_landed", pos, [0, .05, .15, .3, 1.01], ["<5%", "5-15%", "15-30%", "30%+"])}
    for k, (col, den, edges, labels) in specs.items():
        share = al[col] / den.where(den > 0)
        x = al.assign(bucket=_bins(share, edges, labels))
        rows = []
        for lab in labels:
            g = x[x["bucket"] == lab]
            if g.empty:
                continue
            rows.append({"bucket": lab, **_wl_stats(g), "ko_win_rate": I._rate(g["ko_w"].sum(), len(g)),
                         "finish_win_rate": I._rate(g["finish_w"].sum(), len(g))})
        alloc[k] = rows
    leg = _leg_kicks(I._window(deep.rounds, since, until, div))
    ko = _ko_techniques(I._window(deep.bouts, since, until, div))
    warns = I._stat_coverage_warnings(I._window(data.bouts, since, until, div))
    out = {**I._base(data, flt, defs, warnings=warns), "overall": overall, "by_division": by_div, "by_year": by_year,
           "differential": diff_rows, "knockdowns": knock, "allocation": alloc, "leg_kicks": leg, "ko_techniques": ko}
    return I._jsonable(out)


def _pivot_rounds(r: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """(bout, fighter) x round -> wide columns like ``sig_landed_r1``."""
    p = r.pivot_table(index=["bout_id", "fighter_id"], columns="round", values=cols, aggfunc="sum")
    p.columns = [f"{c}_r{int(rd)}" for c, rd in p.columns]
    return p


def _leg_kicks(r: pd.DataFrame) -> dict | None:
    r = r[r["end_round"] >= 3]
    if r.empty:
        return None
    r = r[r["round"] <= 3]
    p = _pivot_rounds(r, ["leg_landed", "o_sig_landed", "sig_landed", "dur_min"])
    need = ["leg_landed_r1", "leg_landed_r2", "o_sig_landed_r1", "o_sig_landed_r3", "dur_min_r1", "dur_min_r3"]
    if any(c not in p.columns for c in need):
        return None
    p = p.dropna(subset=need)
    info = r.drop_duplicates(["bout_id", "fighter_id"]).set_index(["bout_id", "fighter_id"])[["w", "l", "is_dec"]]
    p = p.join(info)
    p["leg12"] = p["leg_landed_r1"] + p["leg_landed_r2"]
    p["bucket"] = _bins(p["leg12"], [0, 3, 6, 10, 15, 1e9], ["0-2", "3-5", "6-9", "10-14", "15+"])

    def summ(g: pd.DataFrame, label: str) -> dict:
        r1 = g["o_sig_landed_r1"].sum() / g["dur_min_r1"].sum() if g["dur_min_r1"].sum() > 0 else np.nan
        r3 = g["o_sig_landed_r3"].sum() / g["dur_min_r3"].sum() if g["dur_min_r3"].sum() > 0 else np.nan
        dd = g[(g["w"] + g["l"]) > 0]
        return {"bucket": label, "n": int(len(g)), "opp_r1_per_min": _round(r1, 3), "opp_r3_per_min": _round(r3, 3),
                "opp_r3_vs_r1": _round(r3 / r1 - 1, 4) if r1 and np.isfinite(r1) and r1 > 0 else None,
                "win_rate": I._rate(dd["w"].sum(), len(dd)), "decisive_n": int(len(dd))}

    rows = [summ(p[p["bucket"] == b], b) for b in ["0-2", "3-5", "6-9", "10-14", "15+"] if (p["bucket"] == b).any()]
    return {"buckets": rows, "baseline": summ(p, "All")}


def _ko_techniques(b: pd.DataFrame) -> dict | None:
    k = b[b["is_ko"] == 1]
    if k.empty:
        return None
    det = k["details"]
    strike = det.map(lambda t: _classify(t, KO_STRIKE_PATTERNS))
    target = det.map(lambda t: _classify(t, KO_TARGET_PATTERNS))
    pos = det.map(lambda t: _classify(t, KO_POSITION_PATTERNS))
    n = len(k)

    def counts(s: pd.Series) -> list[dict]:
        vc = s.value_counts()
        return [{"label": lab, "count": int(c), "share": I._rate(c, n)} for lab, c in vc.items()]

    era = _era(k["year"])
    by_era = []
    for e in ERA_LABELS:
        m = (era == e).to_numpy()
        if m.sum() == 0:
            continue
        vc = strike[m].value_counts()
        by_era.append({"era": e, "n": int(m.sum()),
                       **{lab: I._rate(vc.get(lab, 0), m.sum()) for lab, _ in KO_STRIKE_PATTERNS}})
    top = det.map(_clean_detail).value_counts().head(15)
    return {"n": n, "with_details": int(det.notna().sum()), "strike": counts(strike), "target": counts(target),
            "position": counts(pos), "by_era": by_era, "strike_labels": [lab for lab, _ in KO_STRIKE_PATTERNS],
            "top_descriptions": [{"label": lab, "count": int(c), "share": I._rate(c, n)} for lab, c in top.items()]}


# ============================================================================ grappling
CHOKE_RE = r"choke|guillotine|strangle|necktie|gogoplata|anaconda|d.?arce|arm triangle|ezekiel|von flue|triangle"
JOINT_RE = (r"armbar|arm bar|kimura|americana|keylock|key lock|heel hook|kneebar|knee bar|ankle|toe hold|calf slicer|"
            r"omoplata|wrist|achilles|shoulder lock|leg lock|straight arm|armlock|arm lock")


def _sub_family(text: Any) -> str:
    if not isinstance(text, str) or not text:
        return "Unknown"
    t = text.lower()
    if re.search(r"triangle armbar|armbar|arm bar", t):
        return "Joint lock"
    if re.search(CHOKE_RE, t):
        return "Choke"
    if re.search(JOINT_RE, t):
        return "Joint lock"
    return "Other"


def _sub_technique(text: Any) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    t = re.sub(r"Technical Submission$", "", text.strip())
    t = re.split(r"\s+(?:From|On|After|In|Standing|Off)\b", t, maxsplit=1)[0].strip()
    t = re.sub(r"\s+", " ", t)
    return t.title() if t else None


SUB_POSITIONS = [("Back control", r"back control|from back"), ("Mount", r"mount"),
                 ("Bottom guard", r"bottom guard|bottom half guard|from bottom|from guard"),
                 ("Side control", r"side control"), ("Half guard", r"half guard"), ("Standing", r"standing"),
                 ("After a drop to guard", r"after drop|drop to"), ("Front headlock", r"front headlock"),
                 ("Ground (unspecified)", r"on ground")]


def grappling(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
              min_fights: int = 0) -> dict:
    """Grappling: takedowns, control vs decisions, submissions (techniques, chokes vs joint locks), reversals."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    defs = {
        **{k: v for k, v in _STAT_DEFS.items() if not k.startswith(("head", "distance", "kd"))},
        "control_decisions": ("Bouts that went to the judges with control-time data: the fighter with more control "
                              "time, split by whether they also out-landed the opponent on significant strikes. "
                              "'More control, fewer strikes' answers 'does control without strikes win decisions?'."),
        "control_margin": "Same decisions grouped by the control-time margin (minutes) and the strike differential sign.",
        "takedown_decisions": "Decisions: the fighter with more takedowns, by margin.",
        "submissions": ("Submission wins classified from the UFCStats finish description: technique (position "
                        "words removed), family (choke / joint lock / other: neck cranks, strikes, scarf holds...) "
                        "and position."),
        "choke_vs_joint_by_year": "Submission wins per year by family.",
    }
    payload = {"overall": None, "by_division": [], "by_year": [], "control_decisions": None, "control_margin": [],
               "takedown_decisions": [], "submissions": None}
    if deep is None:
        return _empty(data, flt, defs, payload)
    a = I._window(deep.apps, since, until, div)
    st = _scored(a)
    st = st[st["has_stats"]]
    if st.empty:
        return _empty(data, flt, defs, payload)
    overall = _stat_sums(st)
    overall["bouts_with_reversal"] = int(st[(st["rev"] > 0)]["bout_id"].nunique())
    by_div = _stat_table(st, "weight_class", _div_order(st["weight_class"].unique()), 20, "division")
    by_year = _stat_table(st, "year", sorted(st["year"].unique()), 20, "year")
    d = st[(st["is_dec"] == 1) & ((st["w"] + st["l"]) > 0) & st["ctrl_sec"].notna() & st["o_ctrl_sec"].notna()]
    more = d[d["ctrl_sec"] > d["o_ctrl_sec"]]
    sd = more["sig_landed"] - more["o_sig_landed"]
    cd = {"more_control": _wl_stats(more),
          "more_control_more_strikes": _wl_stats(more[sd > 0]),
          "more_control_fewer_strikes": _wl_stats(more[sd < 0]),
          "more_control_equal_strikes": _wl_stats(more[sd == 0]),
          "decisions_with_control_data": int(d["bout_id"].nunique())}
    cm = (more["ctrl_sec"] - more["o_ctrl_sec"]) / 60.0
    more = more.assign(cbin=_bins(cm, [0, 1, 3, 6, 1e9], ["<1 min", "1-3 min", "3-6 min", "6+ min"]),
                       sgn=np.where(sd > 0, "Out-landed", np.where(sd < 0, "Out-struck", "Even")))
    margin_rows = []
    for cb in ["<1 min", "1-3 min", "3-6 min", "6+ min"]:
        g = more[more["cbin"] == cb]
        row = {"margin": cb, **_wl_stats(g)}
        for s, key in (("Out-landed", "outlanded"), ("Out-struck", "outstruck")):
            gs = g[g["sgn"] == s]
            row[f"{key}_n"] = int(len(gs))
            row[f"{key}_win_rate"] = I._rate(gs["w"].sum(), len(gs))
        margin_rows.append(row)
    dt = st[(st["is_dec"] == 1) & ((st["w"] + st["l"]) > 0)]
    tm = dt["td_landed"] - dt["o_td_landed"]
    tmore = dt[tm > 0].assign(m=np.where(tm[tm > 0] >= 3, "3+", tm[tm > 0].astype(int).astype(str)))
    td_rows = [{"margin": "Any", **_wl_stats(tmore)}] + _wl_groups(tmore, "m", ["1", "2", "3+"], label="margin")
    subs = _submissions(I._window(deep.bouts, since, until, div), st)
    warns = I._stat_coverage_warnings(I._window(data.bouts, since, until, div))
    out = {**I._base(data, flt, defs, warnings=warns), "overall": overall, "by_division": by_div, "by_year": by_year,
           "control_decisions": cd, "control_margin": margin_rows, "takedown_decisions": td_rows,
           "submissions": subs}
    return I._jsonable(out)


def _submissions(b: pd.DataFrame, st: pd.DataFrame) -> dict | None:
    s = b[b["is_sub"] == 1]
    if s.empty:
        return None
    tech = s["details"].map(_sub_technique)
    fam = s["details"].map(_sub_family)
    pos = s["details"].map(lambda t: _classify(t, SUB_POSITIONS, "Unspecified"))
    n = len(s)
    df = pd.DataFrame({"tech": tech, "fam": fam, "round": s["round"], "t": s["total_time_sec"], "year": s["year"],
                       "div": s["weight_class"]})
    techs = []
    for t, g in df[df["tech"].notna()].groupby("tech"):
        techs.append({"technique": t, "family": g["fam"].iloc[0], "count": int(len(g)), "share": I._rate(len(g), n),
                      "avg_round": _round(g["round"].mean(), 2), "avg_minutes": _round(g["t"].mean() / 60, 2)})
    techs.sort(key=lambda r: -r["count"])
    by_year = []
    for y, g in df.groupby("year"):
        vc = g["fam"].value_counts()
        by_year.append({"year": int(y), "n": int(len(g)), "Choke": int(vc.get("Choke", 0)),
                        "Joint lock": int(vc.get("Joint lock", 0)), "Other": int(vc.get("Other", 0)),
                        "Unknown": int(vc.get("Unknown", 0)),
                        "choke_share": I._rate(vc.get("Choke", 0), vc.get("Choke", 0) + vc.get("Joint lock", 0))})
    by_era = []
    era = _era(df["year"])
    for e in ERA_LABELS:
        g = df[(era == e).to_numpy()]
        if g.empty:
            continue
        vc = g["fam"].value_counts()
        known = vc.get("Choke", 0) + vc.get("Joint lock", 0)
        by_era.append({"era": e, "n": int(len(g)), "choke_share": I._rate(vc.get("Choke", 0), known),
                       "joint_share": I._rate(vc.get("Joint lock", 0), known)})
    fam_c = fam.value_counts()
    pos_c = pos.value_counts()
    return {"n": n, "attempts": int(st["sub_att"].sum()), "sub_wins_with_stats": int(st["sub_w"].sum()),
            "conversion": _ratio(st["sub_w"].sum(), st["sub_att"].sum()),
            "family": [{"label": k, "count": int(v), "share": I._rate(v, n)} for k, v in fam_c.items()],
            "position": [{"label": k, "count": int(v), "share": I._rate(v, n)} for k, v in pos_c.items()],
            "techniques": techs[:20], "by_year": by_year, "by_era": by_era}


# ============================================================================ rounds & time
def rounds(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
           min_fights: int = 0) -> dict:
    """Fight time, round-by-round output (fatigue), championship rounds, late finishes, coasting."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    defs = {
        "fight_time_by_division": ("Per division: mean fight minutes (scored bouts), share of scored bouts going "
                                   "the distance (decision or drawn decision), mean time of finishes."),
        "round_profile": ("Round-by-round output per fighter from UFCStats round totals, standard 5-minute rounds "
                          "only. 'Decisions' uses bouts that went the full distance (no selection by finishes); "
                          "'All bouts' uses every round fought, with per-minute rates over the actual round time."),
        "championship_rounds": ("Scheduled 5-round bouts: rounds 1-3 vs rounds 4-5 (decisions only for output; all "
                                "5-round bouts for the finish hazard = finishes in the round / bouts reaching it)."),
        "late_finishes": ("Finishes (KO/TKO + submission) of standard-format bouts by the minute of the round in "
                          "which they happened; 'last 10 seconds' = 4:50-4:59 (a uniform spread would put 3.3% there). "
                          "A uniform spread would put 20% in each minute. Stoppages recorded at exactly 5:00 "
                          "(at_bell: mostly doctor / corner stoppages between rounds) count in minute 5."),
        "coasting": ("Bouts that reached round 3 with round data: the fighter who out-landed the opponent (sig. "
                     "strikes) in BOTH rounds 1 and 2. r3_output_change = their round-3 sig. strikes per minute vs "
                     "their round 1-2 average; won_r3 = share who also out-landed the opponent in round 3; "
                     "win_rate = how often they won the bout. 'Trailing' = out-landed in both rounds 1 and 2."),
        "round1_winner": "Fighter who out-landed the opponent in round 1: share of decisive bouts they won.",
    }
    payload = {"fight_time_by_division": [], "round_profile": {}, "championship_rounds": None,
               "late_finishes": None, "coasting": None}
    if deep is None:
        return _empty(data, flt, defs, payload)
    b = I._window(deep.bouts, since, until, div)
    if b.empty:
        return _empty(data, flt, defs, payload)
    ft = []
    for d in _div_order(b["weight_class"].unique()) + ["All"]:
        g = b if d == "All" else b[b["weight_class"] == d]
        sc = g[g["t_ok"] == 1]
        if len(sc) < 10:
            continue
        fin = sc[sc["is_finish"] == 1]
        dist = sc[(sc["is_dec"] == 1) | ((sc["is_draw"] == 1) & sc["method"].isin(I.DECISION_METHODS))]
        three = sc[sc["scheduled_rounds"] == 3]
        ft.append({"division": d, "bouts": int(len(sc)), "avg_minutes": _round(sc["t_min"].mean(), 2),
                   "avg_minutes_3rd": _round(three["t_min"].mean(), 2) if len(three) >= 10 else None,
                   "distance_share": I._rate(len(dist), len(sc)),
                   "avg_finish_minutes": _round(fin["t_min"].mean(), 2) if len(fin) else None,
                   "r1_finish_share": I._rate((sc["is_r1_finish"] == 1).sum(), len(sc))})
    r = I._window(deep.rounds, since, until, div)
    profile = {}
    for fmt in (3, 5):
        rf = r[r["fmt_rounds"] == fmt]
        profile[str(fmt)] = {"decisions": _round_profile(rf[rf["is_dec"] == 1], fmt),
                             "all": _round_profile(rf, fmt)}
    champ = _championship(r, b)
    late = _late_finishes(b)
    coast = _coasting(r)
    out = {**I._base(data, flt, defs), "fight_time_by_division": ft, "round_profile": profile,
           "championship_rounds": champ, "late_finishes": late, "coasting": coast}
    return I._jsonable(out)


def _round_sums(g: pd.DataFrame) -> dict:
    mins = float(g["dur_min"].sum())
    tgt = g["head_landed"].sum() + g["body_landed"].sum() + g["leg_landed"].sum()
    return {"fighter_rounds": int(len(g)), "bouts": int(g["bout_id"].nunique()),
            "sig_per_min": _ratio(g["sig_landed"].sum(), mins, 3),
            "sig_attempted_per_min": _ratio(g["sig_attempted"].sum(), mins, 3),
            "total_per_min": _ratio(g["total_landed"].sum(), mins, 3),
            "sig_accuracy": _ratio(g["sig_landed"].sum(), g["sig_attempted"].sum()),
            "head_share": _ratio(g["head_landed"].sum(), tgt), "leg_share": _ratio(g["leg_landed"].sum(), tgt),
            "td_attempts_per_15": _ratio(g["td_attempted"].sum(), mins, 3, 15.0),
            "td_accuracy": _ratio(g["td_landed"].sum(), g["td_attempted"].sum()),
            "kd_per_15": _ratio(g["kd"].sum(), mins, 3, 15.0),
            "ctrl_share": _ratio(g["ctrl_sec"].sum(), mins * 60.0)}


def _round_profile(rf: pd.DataFrame, fmt: int) -> list[dict]:
    rows = []
    for rd in range(1, fmt + 1):
        g = rf[rf["round"] == rd]
        if len(g) < 20:
            continue
        rows.append({"round": rd, **_round_sums(g)})
    return rows


def _championship(r: pd.DataFrame, b: pd.DataFrame) -> dict | None:
    five = r[(r["fmt_rounds"] == 5) & (r["is_dec"] == 1)]
    out: dict[str, Any] = {}
    if len(five):
        e = five[five["round"] <= 3]
        l5 = five[five["round"] >= 4]
        out["early"] = _round_sums(e) if len(e) else None
        out["late"] = _round_sums(l5) if len(l5) else None
    hz = []
    for fmt in (3, 5):
        g = b[(b["std_format"]) & (b["scheduled_rounds"] == fmt) & (b["is_scored"] == 1) & b["round"].notna()]
        for rd in range(1, fmt + 1):
            reached = int((g["round"] >= rd).sum())
            fin = int(((g["round"] == rd) & (g["is_finish"] == 1)).sum())
            if reached:
                hz.append({"format": fmt, "round": rd, "bouts_reaching": reached, "finishes": fin,
                           "finish_hazard": I._rate(fin, reached)})
    out["finish_hazard"] = hz
    return out if (out.get("early") or hz) else None


def _late_finishes(b: pd.DataFrame) -> dict | None:
    f = b[(b["is_finish"] == 1) & b["std_format"] & b["time_sec"].notna() & b["round"].notna()]
    if f.empty:
        return None
    t = f["time_sec"].to_numpy(dtype=float)
    minute = np.clip(np.ceil(np.maximum(t, 1) / 60.0), 1, 5).astype(int)
    rows = []
    for m in range(1, 6):
        n = int((minute == m).sum())
        rows.append({"minute": m, "finishes": n, "share": I._rate(n, len(f))})
    by_round = []
    for rd in sorted(f["round"].dropna().unique()):
        g = f[f["round"] == rd]
        tt = g["time_sec"].to_numpy(dtype=float)
        by_round.append({"round": int(rd), "finishes": int(len(g)),
                         "last_minute_share": I._rate((tt > 240).sum(), len(g)),
                         "first_minute_share": I._rate((tt <= 60).sum(), len(g))})
    return {"n": int(len(f)), "by_minute": rows, "last_minute": int((t > 240).sum()),
            "last_minute_share": I._rate((t > 240).sum(), len(f)),
            "last_10_seconds": int(((t >= 290) & (t < 300)).sum()),
            "last_10_seconds_share": I._rate(((t >= 290) & (t < 300)).sum(), len(f)),
            "at_bell": int((t >= 300).sum()), "first_minute_share": I._rate((t <= 60).sum(), len(f)),
            "ko_last_minute_share": I._rate(((t > 240) & (f["is_ko"] == 1)).sum(), (f["is_ko"] == 1).sum()),
            "sub_last_minute_share": I._rate(((t > 240) & (f["is_sub"] == 1)).sum(), (f["is_sub"] == 1).sum()),
            "by_round": by_round}


def _coasting(r: pd.DataFrame) -> dict | None:
    r = r[(r["end_round"] >= 3) & (r["round"] <= 3)]
    if r.empty:
        return None
    p = _pivot_rounds(r, ["sig_landed", "o_sig_landed", "dur_min"])
    need = [f"{c}_r{i}" for c in ("sig_landed", "o_sig_landed", "dur_min") for i in (1, 2, 3)]
    if any(c not in p.columns for c in need):
        return None
    p = p.dropna(subset=need)
    info = r.drop_duplicates(["bout_id", "fighter_id"]).set_index(["bout_id", "fighter_id"])[["w", "l"]]
    p = p.join(info)

    def summ(g: pd.DataFrame) -> dict:
        early = (g["sig_landed_r1"].sum() + g["sig_landed_r2"].sum()) / (g["dur_min_r1"].sum() + g["dur_min_r2"].sum())
        late = g["sig_landed_r3"].sum() / g["dur_min_r3"].sum() if g["dur_min_r3"].sum() > 0 else np.nan
        oe = (g["o_sig_landed_r1"].sum() + g["o_sig_landed_r2"].sum()) / (g["dur_min_r1"].sum() + g["dur_min_r2"].sum())
        ol = g["o_sig_landed_r3"].sum() / g["dur_min_r3"].sum() if g["dur_min_r3"].sum() > 0 else np.nan
        dd = g[(g["w"] + g["l"]) > 0]
        return {"n": int(len(g)), "r12_per_min": _round(early, 3), "r3_per_min": _round(late, 3),
                "r3_output_change": _round(late / early - 1, 4) if early > 0 else None,
                "opp_r3_output_change": _round(ol / oe - 1, 4) if oe > 0 else None,
                "won_r3": I._rate((g["sig_landed_r3"] > g["o_sig_landed_r3"]).sum(), len(g)),
                "win_rate": I._rate(dd["w"].sum(), len(dd)), "decisive_n": int(len(dd))}

    lead = p[(p["sig_landed_r1"] > p["o_sig_landed_r1"]) & (p["sig_landed_r2"] > p["o_sig_landed_r2"])]
    trail = p[(p["sig_landed_r1"] < p["o_sig_landed_r1"]) & (p["sig_landed_r2"] < p["o_sig_landed_r2"])]
    r1w = r[(r["round"] == 1) & (r["sig_landed"] > r["o_sig_landed"]) & ((r["w"] + r["l"]) > 0)]
    return {"leaders": summ(lead), "trailing": summ(trail), "all": summ(p),
            "round1_winner": {"n": int(len(r1w)), "win_rate": I._rate(r1w["w"].sum(), len(r1w))}}


# ============================================================================ events & venues
CARD_LABELS = ["Main event", "Co-main event", "Bouts 3-5", "Bouts 6+"]


def events(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
           min_fights: int = 0) -> dict:
    """Card position, event type, UFC Apex vs arenas, altitude, turnaround / layoffs, rematches."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    elev_txt = ", ".join(f"{c} {m:,} m" for (c, _), m in sorted(CITY_ELEVATION_M.items(), key=lambda kv: -kv[1]))
    defs = {
        **{k: I._BOUT_RATE_DEFS[k] for k in ("finish_rate", "ko_tko_rate", "sub_rate", "decision_rate",
                                             "first_round_finish_rate", "avg_fight_minutes",
                                             "sig_strikes_landed_per_min", "takedowns_per_15")},
        "card_position": ("Position on the card from the top (bout_order 0 = main event, 1 = co-main, 2-4 = the rest "
                          "of a typical 5-bout main card, 5+ = lower bouts, mostly prelims). Main-card length varies "
                          "by event, so 'Bouts 3-5' vs 'Bouts 6+' is a proxy for main card vs prelims."),
        "underdog_win_rate": "Share of decisive bouts won by the fighter with the lower pre-fight Elo rating.",
        "mean_elo": "Mean pre-fight Elo of the fighters in the group.",
        "apex": (f"UFC Apex proxy: Fight Nights / TUF finales in Las Vegas since {APEX_START} plus numbered Las Vegas "
                 f"events until {APEX_NUMBERED_END} (no-crowd period). Venue names are not stored, so this is "
                 "inferred from city, date and event type. Compared with all other events since the Apex opened "
                 "and with Las Vegas events before it. The Apex used the smaller 25-ft cage for most events."),
        "altitude": (f"Host-city elevation (approximate, from the cities' Wikipedia articles): {elev_txt}. "
                     f"High = >= {HIGH_ALTITUDE_M:,} m, moderate = {MODERATE_ALTITUDE_M:,}-{HIGH_ALTITUDE_M - 1:,} "
                     "m, everything else counts as lower. r3_vs_r1 = significant strikes per minute in round 3 / "
                     "round 1 - 1 (bouts reaching round 3), a cardio proxy."),
        "turnaround": ("Days since the fighter's previous UFC bout (any division; UFC bouts only, so time spent in "
                       "other promotions counts as a layoff). vs_elo = win rate - Elo-expected win rate."),
        "ring_rust": "Layoffs of at least 12 / 18 / 24 months vs fighters returning within a year.",
        "rematches": ("Pairs of fighters who met more than once in the UFC. prev_winner_win_rate = in the next "
                      "meeting, share won by the winner of the previous meeting (both meetings decisive). "
                      "Immediate = neither fighter had another UFC bout in between."),
        "event_type": "numbered = UFC xxx pay-per-view cards, fight_night, tuf_finale, special (e.g. early events).",
    }
    payload = {"card_position": [], "event_types": [], "apex": [], "altitude": [], "altitude_cities": [],
               "turnaround": [], "ring_rust": [], "rematches": None}
    if deep is None:
        return _empty(data, flt, defs, payload)
    b = I._window(deep.bouts, since, until, div)
    a = I._window(deep.apps, since, until, div)
    if b.empty:
        return _empty(data, flt, defs, payload)
    def card(df: pd.DataFrame) -> np.ndarray:
        bo = df["bout_order"].to_numpy()
        return np.select([bo == 0, bo == 1, bo <= 4], CARD_LABELS[:3], CARD_LABELS[3])
    card_rows = _bout_groups(b.assign(g=card(b)), a.assign(g=card(a)), "g", CARD_LABELS)
    et_rows = _bout_groups(b.assign(g=b["event_type"].fillna("unknown")),
                           a.assign(g=a["event_type"].fillna("unknown")), "g",
                           [x for x in ("numbered", "fight_night", "tuf_finale", "special", "unknown")
                            if x in set(b["event_type"].fillna("unknown"))])
    # Apex vs others
    since_apex = b["date"] >= APEX_START
    bg = np.where(b["is_apex"], "UFC Apex (Las Vegas)", np.where(since_apex, "Other venues since mid-2020",
                  np.where(b["city"].eq("Las Vegas"), "Las Vegas arenas before mid-2020", "Other")))
    ag = np.where(a["is_apex"], "UFC Apex (Las Vegas)", np.where(a["date"] >= APEX_START, "Other venues since mid-2020",
                  np.where(a["city"].eq("Las Vegas"), "Las Vegas arenas before mid-2020", "Other")))
    apex_rows = _bout_groups(b.assign(g=bg), a.assign(g=ag), "g", ["UFC Apex (Las Vegas)", "Other venues since mid-2020",
                                                                    "Las Vegas arenas before mid-2020"],
                             rounds=I._window(deep.rounds, since, until, div).assign(
                                 g=lambda x: np.where(x["is_apex"], "UFC Apex (Las Vegas)",
                                                      np.where(x["date"] >= APEX_START, "Other venues since mid-2020",
                                                               np.where(x["city"].eq("Las Vegas"),
                                                                        "Las Vegas arenas before mid-2020", "Other")))))
    # altitude
    def tier(e: pd.Series) -> np.ndarray:
        v = e.to_numpy(dtype=float)
        return np.where(v >= HIGH_ALTITUDE_M, "High altitude (>= 1,500 m)",
                        np.where(v >= MODERATE_ALTITUDE_M, "Moderate (1,000-1,499 m)", "Lower (< 1,000 m)"))
    tiers = ["High altitude (>= 1,500 m)", "Moderate (1,000-1,499 m)", "Lower (< 1,000 m)"]
    rr = I._window(deep.rounds, since, until, div)
    alt_rows = _bout_groups(b.assign(g=tier(b["elevation_m"])), a.assign(g=tier(a["elevation_m"])), "g", tiers,
                            rounds=rr.assign(g=tier(rr["elevation_m"])))
    cities = []
    hb = b[b["elevation_m"] >= MODERATE_ALTITUDE_M]
    for (c, k), g in hb.groupby(["city", "event_country"]):
        agg = I._agg_bouts(g, None).to_dict("records")[0]
        cities.append({"city": c, "country": k, "elevation_m": int(CITY_ELEVATION_M[(c, k)]),
                       "events": int(g["event_id"].nunique()), "bouts": int(len(g)),
                       "finish_rate": agg["finish_rate"], "avg_fight_minutes": agg["avg_fight_minutes"]})
    cities.sort(key=lambda r: -r["elevation_m"])
    # turnaround / ring rust
    t = a[a["days_since_prev"].notna()]
    labels = ["< 3 months", "3-6 months", "6-9 months", "9-12 months", "12-18 months", "18-24 months", "24+ months"]
    tb = _bins(t["days_since_prev"], [0, 91, 182, 274, 365, 548, 730, 1e9], labels)
    turn = _wl_groups(t.assign(g=tb), "g", labels, label="gap")
    for row in turn:
        g = t[(tb == row["gap"]).to_numpy()]
        row["median_days"] = _round(g["days_since_prev"].median(), 0)
    rust = []
    active = t[t["days_since_prev"] < 365]
    rust.append({"layoff": "Returned within 12 months", **_wl_stats(active)})
    for mo, d in ((12, 365), (18, 548), (24, 730)):
        rust.append({"layoff": f"{mo}+ months", **_wl_stats(t[t["days_since_prev"] >= d])})
    rematch = _rematches(data, deep, since, until, div)
    out = {**I._base(data, flt, defs), "card_position": card_rows, "event_types": et_rows, "apex": apex_rows,
           "altitude": alt_rows, "altitude_cities": cities, "turnaround": turn, "ring_rust": rust,
           "rematches": rematch}
    return I._jsonable(out)


def _bout_groups(b: pd.DataFrame, a: pd.DataFrame, col: str, order: list[str],
                 rounds: pd.DataFrame | None = None) -> list[dict]:
    rows = []
    for k in order:
        g = b[b[col] == k]
        if g.empty:
            continue
        rec = {"group": k, **I._agg_bouts(g, None).to_dict("records")[0]}
        rec["events"] = int(g["event_id"].nunique())
        ga = a[a[col] == k]
        st = ga[ga["has_stats"] & (ga["t_ok"] == 1) & (ga["is_scored"] == 1)]
        ck = st[st["ctrl_sec"].notna()]
        rec["ctrl_share"] = _ratio(ck["ctrl_sec"].sum(), ck["t_min"].sum() * 60.0)
        rec["sig_accuracy"] = _ratio(st["sig_landed"].sum(), st["sig_attempted"].sum())
        dec = ga[(ga["w"] + ga["l"]) > 0]
        dec = dec[dec["pre_elo"].notna() & dec["o_pre_elo"].notna() & (dec["pre_elo"] != dec["o_pre_elo"])]
        under = dec[dec["pre_elo"] < dec["o_pre_elo"]]
        rec["underdog_win_rate"] = I._rate(under["w"].sum(), len(under))
        rec["mean_elo"] = _round(ga["pre_elo"].mean(), 1)
        rec["finish_rate_3rd"] = None
        three = g[(g["scheduled_rounds"] == 3)]
        if three["is_decisive"].sum() >= 20:
            rec["finish_rate_3rd"] = I._rate(three["is_finish"].sum(), three["is_decisive"].sum())
        if rounds is not None:
            rg = rounds[(rounds[col] == k) & (rounds["end_round"] >= 3)]
            r1, r3 = rg[rg["round"] == 1], rg[rg["round"] == 3]
            a1 = _ratio(r1["sig_landed"].sum(), r1["dur_min"].sum(), 4)
            a3 = _ratio(r3["sig_landed"].sum(), r3["dur_min"].sum(), 4)
            rec["r3_vs_r1"] = _round(a3 / a1 - 1, 4) if a1 and a3 is not None else None
            rec["r3_bouts"] = int(r3["bout_id"].nunique())
        rows.append(rec)
    return rows


def _rematches(data: I._Data, deep: _Deep, since: int | None, until: int | None, div: str | None) -> dict | None:
    b = deep.bouts[deep.bouts["fighter1_id"].notna() & deep.bouts["fighter2_id"].notna()].copy()
    if b.empty:
        return None
    b["pair"] = [tuple(sorted((x, y))) for x, y in zip(b["fighter1_id"], b["fighter2_id"], strict=True)]
    b = b.sort_values("seq", kind="mergesort")
    b["meeting"] = b.groupby("pair", sort=False).cumcount() + 1
    b["prev_winner"] = b.groupby("pair", sort=False)["winner_id"].shift(1)
    b["prev_decisive"] = b.groupby("pair", sort=False)["is_decisive"].shift(1)
    b["prev_method"] = b.groupby("pair", sort=False)["split"].shift(1)
    b["prev_seq"] = b.groupby("pair", sort=False)["seq"].shift(1)
    # immediate = neither fighter fought anybody else between the two meetings
    ap = data.apps[["fighter_id", "seq"]]
    cnt = ap.groupby("fighter_id")["seq"].apply(lambda s: np.sort(s.to_numpy()))
    def between(fid: str, lo: float, hi: float) -> int:
        arr = cnt.get(fid)
        if arr is None or not np.isfinite(lo):
            return 0
        return int(np.searchsorted(arr, hi, "left") - np.searchsorted(arr, lo, "right"))
    rm = b[b["meeting"] >= 2]
    rm = I._window(rm, since, until, div)
    if rm.empty:
        return {"rematch_bouts": 0, "summary": None, "by_meeting": [], "by_prev_method": [], "series": []}
    imm = [between(f1, ps, s) == 0 and between(f2, ps, s) == 0
           for f1, f2, ps, s in zip(rm["fighter1_id"], rm["fighter2_id"], rm["prev_seq"], rm["seq"], strict=True)]
    rm = rm.assign(immediate=imm)
    ok = rm[(rm["prev_decisive"] == 1) & (rm["is_decisive"] == 1)]
    ok = ok.assign(prev_won=(ok["winner_id"] == ok["prev_winner"]).astype(int))

    def summ(g: pd.DataFrame, **extra: Any) -> dict:
        return {**extra, "n": int(len(g)), "prev_winner_wins": int(g["prev_won"].sum()),
                "prev_winner_win_rate": I._rate(g["prev_won"].sum(), len(g)),
                "finish_rate": I._rate(g["is_finish"].sum(), len(g))}

    by_meet = [summ(ok[ok["meeting"] == 2], meeting="2nd meeting"),
               summ(ok[ok["meeting"] >= 3], meeting="3rd+ meeting")]
    prevm = np.where(ok["prev_method"].isin(["KO/TKO", "SUB"]), "Previous bout was a finish",
                     np.where(ok["prev_method"].isin(I.DECISION_METHODS), "Previous bout was a decision", "Other"))
    by_prev = [summ(ok[prevm == lab], previous=lab) for lab in
               ("Previous bout was a finish", "Previous bout was a decision") if (prevm == lab).any()]
    by_imm = [summ(ok[ok["immediate"]], timing="Immediate rematch"),
              summ(ok[~ok["immediate"]], timing="Later rematch")]
    title = [summ(ok[ok["is_title_bout"] == 1], kind="Title rematches"),
             summ(ok[ok["is_title_bout"] == 0], kind="Non-title rematches")]
    allb = I._window(deep.bouts, since, until, div)
    series = []
    pc = b.groupby("pair").size()
    multi = pc[pc >= 3].index
    for p in multi:
        g = b[b["pair"] == p]
        if g.empty or I._window(g, since, until, div).empty:
            continue
        n1 = g["fighter1_name"].iloc[0] if g["fighter1_id"].iloc[0] == p[0] else g["fighter2_name"].iloc[0]
        n2 = g["fighter2_name"].iloc[0] if g["fighter1_id"].iloc[0] == p[0] else g["fighter1_name"].iloc[0]
        w1 = int((g["winner_id"] == p[0]).sum())
        w2 = int((g["winner_id"] == p[1]).sum())
        series.append({"fighter_a": data.fighters["name"].get(p[0], n1) or n1, "fighter_a_id": p[0],
                       "fighter_b": data.fighters["name"].get(p[1], n2) or n2, "fighter_b_id": p[1],
                       "meetings": int(len(g)), "a_wins": w1, "b_wins": w2,
                       "other": int(len(g) - w1 - w2), "first": str(g["date"].min()), "last": str(g["date"].max())})
    series.sort(key=lambda r: (-r["meetings"], r["last"]), reverse=False)
    return {"rematch_bouts": int(len(rm)), "summary": summ(ok, label="All rematches"), "by_meeting": by_meet,
            "by_prev_method": by_prev, "by_timing": by_imm, "by_title": title,
            "rematch_finish_rate": I._rate(rm["is_finish"].sum(), rm["is_decisive"].sum()),
            "overall_finish_rate": I._rate(allb["is_finish"].sum(), allb["is_decisive"].sum()),
            "series": series[:30]}


# ============================================================================ physical & age
AGE_EDGES = [0, 24, 27, 30, 33, 36, 39, 100]
AGE_LABELS = ["<= 23", "24-26", "27-29", "30-32", "33-35", "36-38", "39+"]


def physical(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
             min_fights: int = 0) -> dict:
    """Reach / height advantages, stance match-ups, age curve, age gaps, champions' age, body measurements."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    defs = {
        "reach / height advantage": ("Decisive bouts where both measurements are known: the fighter with the longer "
                                     "reach (taller) and their win rate, by the size of the advantage in inches."),
        "controlled": ("Reach advantage among bouts where the heights differ by <= 1 inch, and height advantage "
                       "among bouts where the reaches differ by <= 1 inch - which one matters on its own."),
        "correlation": ("Pearson correlation of the reach / height difference with winning (1/0) and with the "
                        "significant-strike differential per minute; computed over both fighters of each bout."),
        "stance": ("Match-ups between different stances (fighters table: Orthodox / Southpaw / Switch): win rate of "
                   "the first-named stance. 'Southpaw share' = share of bout appearances by southpaws per era."),
        "age_curve": ("Win rate by age at the bout (date of birth known); vs_elo = win rate - Elo-expected win "
                      "rate, i.e. how the age group does relative to its ratings."),
        "age_by_division": f"Win rate by age bracket per division (cells with fewer than {CELL_MIN} bouts empty).",
        "age_gap": "Decisive bouts with both ages known: win rate of the younger fighter by the age gap in years.",
        "champion_age": ("Age at winning a UFC title bout (undisputed or interim, incl. defences); first_title_age = "
                         "age at the fighter's first title-bout win."),
        "measurements": "Mean height, reach and reach minus height (ape index) of the fighters per division.",
        "age_by_year": "Mean age of the fighters in each year's bouts.",
    }
    payload = {"reach": None, "height": None, "stance": None, "age_curve": [], "age_by_division": [],
               "age_gap": [], "champions": None, "measurements": [], "age_by_year": []}
    if deep is None:
        return _empty(data, flt, defs, payload)
    a = I._window(deep.apps, since, until, div)
    if a.empty:
        return _empty(data, flt, defs, payload)
    dec = a[(a["w"] + a["l"]) > 0]

    def adv(col: str, other: str) -> dict:
        x = dec[dec[col].notna() & dec[f"o_{col}"].notna()]
        diff = (x[col] - x[f"o_{col}"]).round(0)
        pos = x[diff > 0]
        lab = _bins(diff[diff > 0], [1, 3, 5, 7, 1e9], ['1-2"', '3-4"', '5-6"', '7"+'])
        rows = [{"advantage": "Any", **_wl_stats(pos)}] + _wl_groups(pos.assign(g=lab), "g",
                                                                     ['1-2"', '3-4"', '5-6"', '7"+'], label="advantage")
        od = (x[other] - x[f"o_{other}"]).abs()
        ctrl = x[(diff > 0) & (od <= 1)]
        sd = x[x["has_stats"] & (x["t_ok"] == 1)]
        spm = (sd["sig_landed"] - sd["o_sig_landed"]) / sd["t_min"].where(sd["t_min"] > 0)
        return {"bins": rows, "equal": int((diff == 0).sum() // 2), "controlled": _wl_stats(ctrl),
                "corr_win": _corr(x[col] - x[f"o_{col}"], x["w"].astype(float)),
                "corr_sig_diff": _corr(sd[col] - sd[f"o_{col}"], spm),
                "bouts": int(x["bout_id"].nunique())}

    reach = adv("reach", "height")
    height = adv("height", "reach")
    # stance
    s = dec[dec["stance"].isin(["Orthodox", "Southpaw", "Switch"]) & dec["o_stance"].isin(["Orthodox", "Southpaw",
                                                                                            "Switch"])]
    mu = []
    for s1, s2 in (("Southpaw", "Orthodox"), ("Switch", "Orthodox"), ("Switch", "Southpaw")):
        g = s[(s["stance"] == s1) & (s["o_stance"] == s2)]
        mu.append({"matchup": f"{s1} vs {s2}", "stance": s1, "opponent": s2, **_wl_stats(g)})
    same = {k: int(((s["stance"] == k) & (s["o_stance"] == k)).sum() // 2) for k in ("Orthodox", "Southpaw", "Switch")}
    sp_era = []
    sa = a[a["stance"].notna()]
    for e in ERA_LABELS:
        g = sa[(_era(sa["year"]) == e).to_numpy()]
        if len(g) < 50:
            continue
        sp = g[(g["stance"] == "Southpaw") & (g["o_stance"] == "Orthodox") & ((g["w"] + g["l"]) > 0)]
        sp_era.append({"era": e, "appearances": int(len(g)), "southpaw_share": I._rate((g["stance"] == "Southpaw").sum(),
                                                                                       len(g)),
                       "switch_share": I._rate((g["stance"] == "Switch").sum(), len(g)),
                       "southpaw_vs_orthodox_n": int(len(sp)),
                       "southpaw_vs_orthodox_win_rate": I._rate(sp["w"].sum(), len(sp))})
    stance = {"matchups": mu, "same_stance_bouts": same, "by_era": sp_era,
              "southpaw_vs_orthodox_by_division": _wl_groups(
                  s[(s["stance"] == "Southpaw") & (s["o_stance"] == "Orthodox")], "weight_class",
                  _div_order(s["weight_class"].unique()), min_n=CELL_MIN, label="division")}
    # age
    ag = dec[dec["age"].notna()]
    br = _bins(ag["age"], AGE_EDGES, AGE_LABELS)
    curve = _wl_groups(ag.assign(g=br), "g", AGE_LABELS, label="age")
    by_div = []
    for d in _div_order(ag["weight_class"].unique()):
        gd = ag[ag["weight_class"] == d]
        cells = {}
        for lab in AGE_LABELS:
            g = gd[(br.loc[gd.index] == lab).to_numpy()]
            cells[lab] = {"n": int(len(g)), "win_rate": I._rate(g["w"].sum(), len(g)) if len(g) >= CELL_MIN else None}
        by_div.append({"division": d, "n": int(len(gd)), "cells": cells,
                       "mean_age": _round(gd["age"].mean(), 1)})
    gap_x = dec[dec["age"].notna() & dec["o_age"].notna()]
    gd_ = gap_x["o_age"] - gap_x["age"]
    young = gap_x[gd_ > 0]
    glab = _bins(gd_[gd_ > 0], [0, 2, 4, 6, 8, 100], ["0-2 yrs", "2-4 yrs", "4-6 yrs", "6-8 yrs", "8+ yrs"])
    gap = [{"gap": "Any", **_wl_stats(young)}] + _wl_groups(young.assign(g=glab), "g",
                                                          ["0-2 yrs", "2-4 yrs", "4-6 yrs", "6-8 yrs", "8+ yrs"],
                                                          label="gap")
    # champions
    tw = a[(a["w"] == 1) & (a["is_title_bout"] == 1) & a["age"].notna()]
    first = tw.sort_values("seq").drop_duplicates("fighter_id")
    champs_div = []
    for d in _div_order(tw["weight_class"].unique()) + ["All"]:
        g = tw if d == "All" else tw[tw["weight_class"] == d]
        f1 = first if d == "All" else first[first["weight_class"] == d]
        champs_div.append({"division": d, "title_wins": int(len(g)), "mean_age": _round(g["age"].mean(), 1),
                           "median_age": _round(g["age"].median(), 1), "first_title_n": int(len(f1)),
                           "first_title_age": _round(f1["age"].mean(), 1) if len(f1) else None})
    champs_era = []
    for e in ERA_LABELS:
        g = tw[(_era(tw["year"]) == e).to_numpy()]
        if len(g):
            champs_era.append({"era": e, "title_wins": int(len(g)), "mean_age": _round(g["age"].mean(), 1)})

    def who(df: pd.DataFrame) -> list[dict]:
        return [{"fighter_id": r.fighter_id, "name": data.fighters["name"].get(r.fighter_id, r.bout_name),
                 "age": _round(r.age, 1), "date": r.date, "division": r.weight_class, "event": r.event_name}
                for r in df.itertuples(index=False)]

    champions = {"by_division": champs_div, "by_era": champs_era,
                 "youngest": who(tw.sort_values("age").drop_duplicates("fighter_id").head(10)),
                 "oldest": who(tw.sort_values("age", ascending=False).drop_duplicates("fighter_id").head(10))}
    # measurements per division (each fighter once per division)
    meas = []
    md = a.drop_duplicates(["fighter_id", "weight_class"])
    for d in _div_order(md["weight_class"].unique()):
        g = md[md["weight_class"] == d]
        both = g[g["height"].notna() & g["reach"].notna()]
        if len(both) < 10:
            continue
        meas.append({"division": d, "fighters": int(len(both)), "height_in": _round(both["height"].mean(), 1),
                     "reach_in": _round(both["reach"].mean(), 1),
                     "ape_index_in": _round((both["reach"] - both["height"]).mean(), 2),
                     "mean_age": _round(a[(a["weight_class"] == d)]["age"].mean(), 1)})
    aby = []
    for y, g in a[a["age"].notna()].groupby("year"):
        if len(g) >= 40:
            aby.append({"year": int(y), "appearances": int(len(g)), "mean_age": _round(g["age"].mean(), 2)})
    cov = a["age"].notna().mean() if len(a) else 0
    warns = []
    if cov < 0.9:
        warns.append(f"Date of birth is known for {cov:.0%} of the bout appearances; age statistics use those only.")
    rc = dec["reach"].notna().mean() if len(dec) else 0
    if rc < 0.9:
        warns.append(f"Reach is known for {rc:.0%} of the decisive bout appearances (mostly missing for early-era "
                     "fighters); reach statistics use bouts where both reaches are known.")
    out = {**I._base(data, flt, defs, warnings=warns), "reach": reach, "height": height, "stance": stance,
           "age_curve": curve, "age_by_division": by_div, "age_brackets": AGE_LABELS, "age_gap": gap,
           "champions": champions, "measurements": meas, "age_by_year": aby}
    return I._jsonable(out)


# ============================================================================ judging & Elo
GAP_LABELS = ["50-55%", "55-60%", "60-65%", "65-70%", "70-80%", "80%+"]


def judging(since_year: int | None = None, until_year: int | None = None, division: str | None = None,
            min_fights: int = 0) -> dict:
    """Decision types, split decisions, Elo favourites vs underdogs, home fighters in decisions, referees."""
    flt, data, deep, since, until, div = _ctx(since_year, until_year, division)
    defs = {
        "decisions": ("Bouts that went to the judges (unanimous / split / majority, including drawn decisions). "
                      "split_share = split decisions / all decisions."),
        "elo_favourite": ("The favourite is the fighter with the higher pre-fight Elo rating, not the betting "
                          "favourite. underdog_win_rate = share of decisive bouts won by the lower-rated fighter; "
                          "both fighters need at least one earlier UFC bout (debutants have a default rating)."),
        "calibration": ("Bouts grouped by the favourite's Elo win probability: expected = mean probability, "
                        "actual = share the favourite won."),
        "underdog_methods": "How underdog and favourite wins ended.",
        "home_decisions": ("Bouts with exactly one fighter from the host country: that fighter's win rate in "
                           "unanimous decisions, split decisions and finishes - a home-judging proxy (individual "
                           "scorecards are not available)."),
        "referees": f"Referees with at least {REFEREE_MIN_BOUTS} bouts in the selection.",
        "not_available": "Data the owner asked about that public UFC statistics do not contain.",
    }
    payload = {"decisions_by_division": [], "decisions_by_era": [], "decisions_by_year": [], "elo": None,
               "home_decisions": [], "referees": [], "not_available": NOT_AVAILABLE}
    if deep is None:
        return _empty(data, flt, defs, payload)
    b = I._window(deep.bouts, since, until, div)
    a = I._window(deep.apps, since, until, div)
    if b.empty:
        return _empty(data, flt, defs, payload)

    def dec_row(g: pd.DataFrame) -> dict:
        m = g["method"]
        d = g[m.isin(I.DECISION_METHODS) & (g["is_scored"] == 1)]
        n = len(d)
        return {"bouts": int(len(g)), "decisions": n, "unanimous": int((d["method"] == "DEC_U").sum()),
                "split": int((d["method"] == "DEC_S").sum()), "majority": int((d["method"] == "DEC_M").sum()),
                "drawn_decisions": int((d["is_draw"] == 1).sum()),
                "split_share": I._rate((d["method"] == "DEC_S").sum(), n),
                "majority_share": I._rate((d["method"] == "DEC_M").sum(), n),
                "decision_share": I._rate(n, (g["is_scored"] == 1).sum())}

    by_div = [{"division": d, **dec_row(b[b["weight_class"] == d])} for d in _div_order(b["weight_class"].unique())]
    by_div.append({"division": "All", **dec_row(b)})
    era = _era(b["year"])
    by_era = [{"era": e, **dec_row(b[(era == e).to_numpy()])} for e in ERA_LABELS if (era == e).any()]
    by_year = [{"year": int(y), **dec_row(g)} for y, g in b.groupby("year")]
    # Elo favourite / underdog (one row per bout: the favourite's appearance)
    x = a[((a["w"] + a["l"]) > 0) & a["pre_elo"].notna() & a["o_pre_elo"].notna() & (a["prior_fights"] >= 1) &
          (a["o_prior_fights"] >= 1) & (a["pre_elo"] > a["o_pre_elo"])]
    elo = None
    if not x.empty:
        x = x.assign(fav_won=x["w"])
        und = 1 - x["fav_won"]

        def ur(g: pd.DataFrame) -> dict:
            return {"n": int(len(g)), "underdog_wins": int((1 - g["fav_won"]).sum()),
                    "underdog_win_rate": I._rate((1 - g["fav_won"]).sum(), len(g)),
                    "favourite_expected": _round(g["expected"].mean(), 4)}

        by_d = [{"division": d, **ur(x[x["weight_class"] == d])} for d in _div_order(x["weight_class"].unique())
                if (x["weight_class"] == d).sum() >= CELL_MIN]
        xe = _era(x["year"])
        by_e = [{"era": e, **ur(x[(xe == e).to_numpy()])} for e in ERA_LABELS if (xe == e).sum() >= CELL_MIN]
        gl = _bins(x["expected"], [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.01], GAP_LABELS)
        cal = []
        for lab in GAP_LABELS:
            g = x[(gl == lab).to_numpy()]
            if len(g):
                cal.append({"bucket": lab, "n": int(len(g)), "expected": _round(g["expected"].mean(), 4),
                            "actual": I._rate(g["fav_won"].sum(), len(g))})
        meth = []
        for who_, mask in (("Underdog wins", und == 1), ("Favourite wins", und == 0)):
            g = x[mask.to_numpy()]
            n = len(g)
            meth.append({"winner": who_, "n": n, "ko_share": I._rate((g["is_ko"] == 1).sum(), n),
                         "sub_share": I._rate((g["is_sub"] == 1).sum(), n),
                         "decision_share": I._rate((g["is_dec"] == 1).sum(), n),
                         "split_share": I._rate((g["method"] == "DEC_S").sum(), n)})
        kinds = [{"kind": "Title bouts", **ur(x[x["is_title_bout"] == 1])},
                 {"kind": "Main events (non-title)", **ur(x[(x["bout_order"] == 0) & (x["is_title_bout"] == 0)])},
                 {"kind": "Other bouts", **ur(x[(x["bout_order"] > 0) & (x["is_title_bout"] == 0)])},
                 {"kind": "Split decisions", **ur(x[x["method"] == "DEC_S"])},
                 {"kind": "Unanimous decisions", **ur(x[x["method"] == "DEC_U"])}]
        elo = {"overall": ur(x), "by_division": by_d, "by_era": by_e, "calibration": cal, "methods": meth,
               "by_kind": kinds}
    # home fighters in decisions
    known = a["nationality"].notna() & a["opp_nationality"].notna() & a["event_country"].notna()
    h = a[known & (a["nationality"] == a["event_country"]) & (a["opp_nationality"] != a["event_country"])]
    home = []
    for lab, mask in (("Finishes (KO/TKO, submission)", h["is_finish"] == 1), ("Unanimous decisions",
                                                                               h["method"] == "DEC_U"),
                      ("Split decisions", h["method"] == "DEC_S"), ("Majority decisions", h["method"] == "DEC_M")):
        home.append({"result": lab, **_wl_stats(h[mask.to_numpy()])})
    # referees
    refs = []
    for ref, g in b[b["referee"].notna()].groupby("referee"):
        if len(g) < REFEREE_MIN_BOUTS:
            continue
        agg = I._agg_bouts(g, None).to_dict("records")[0]
        ko = g[(g["is_ko"] == 1) & g["time_sec"].notna()]
        refs.append({"referee": ref, "bouts": int(len(g)), "first": str(g["date"].min()), "last": str(g["date"].max()),
                     "finish_rate": agg["finish_rate"], "ko_tko_rate": agg["ko_tko_rate"], "sub_rate": agg["sub_rate"],
                     "first_round_finish_rate": agg["first_round_finish_rate"],
                     "avg_fight_minutes": agg["avg_fight_minutes"], "dq": int(agg["dq"]),
                     "no_contests": int(agg["no_contests"]), "title_bouts": int(agg["title_bouts"]),
                     "avg_ko_round_seconds": _round(ko["time_sec"].mean(), 0) if len(ko) else None})
    refs.sort(key=lambda r: -r["bouts"])
    out = {**I._base(data, flt, defs), "decisions_by_division": by_div, "decisions_by_era": by_era,
           "decisions_by_year": by_year, "elo": elo, "home_decisions": home, "referees": refs,
           "not_available": NOT_AVAILABLE}
    return I._jsonable(out)


def withdrawals(**kw) -> dict:
    """When fighters pull out of booked bouts, and why (see ufcpredictor/withdrawals.py)."""
    from . import withdrawals as W

    return W.view(**kw)


VIEWS: dict[str, Callable[..., dict]] = {
    "fighter_stats": fighter_stats, "geography": geography, "striking": striking, "grappling": grappling,
    "rounds": rounds, "events": events, "physical": physical, "judging": judging, "withdrawals": withdrawals,
}

__all__ = ["fighter_stats", "geography", "striking", "grappling", "rounds", "events", "physical", "judging",
           "VIEWS", "clear_cache", "NOT_AVAILABLE", "CITY_ELEVATION_M"]

