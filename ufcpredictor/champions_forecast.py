"""Future-champion forecast: who will win a UFC title, and when (5-10 year horizon).

Method (learned from history, evaluated only on the future):

* **Panel** - every 1 January since 2002, a snapshot of every active UFC fighter who is not a current
  (undisputed or interim) champion, with point-in-time features: age, UFC record, Elo and Elo rank in the
  division, official rank, streaks, finishing / striking / grappling rates, years in the UFC, main events,
  previous title fights, former champion, division size, and *origin* (appeared on Dana White's Contender
  Series, won / reached a TUF tournament final) known at that date.
* **Model** - a discrete-time hazard model: one person-year row per (snapshot, fighter, year j = 1..10 after the
  snapshot) while the fighter has not yet won a title since the snapshot; the label is "first title in year j".
  Every fully elapsed year of every snapshot is used (a 2020 snapshot contributes years 1-6), so recent snapshots
  inform the long horizons too. One L2 logistic regression with log(j) interactions gives the yearly hazard h_j;
  P(title within k years) = 1 - prod_{j<=k} (1 - h_j), monotone in k by construction. The per-year
  probabilities are the increments, giving the "most likely year".
* **Evaluation** - rolling-origin: forecasts made at snapshot Y are scored with models trained only on outcomes
  already known at Y (person-years that ended by Y). The per-horizon calibration and the division caps are
  evaluated the same way (fitted only on earlier snapshots' outcomes). AUC, Brier score, base rate, a
  calibration table, and the hit rate of the ten highest-rated fighters per snapshot.

Long-horizon forecasts are inherently uncertain; the page shows the measured reliability next to them.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import db
from .config import get_settings
from .errors import InsufficientDataError, UFCPError
from .ingest import normalize as N
from .logging_setup import get_logger

log = get_logger("champions_forecast")
HORIZONS = (1, 2, 3, 5, 7, 10)
MAX_YEARS = max(HORIZONS)
FIRST_SNAPSHOT_YEAR = 2002
FEATURES = [
    "age", "n_fights", "win_rate", "win_streak", "loss_streak", "wins_last5", "elo_gap_top", "elo_rank_div",
    "opp_elo_last5", "rank_eff", "ranked", "tenure_years", "fights_2y", "days_since_last", "main_events", "title_fights",
    "former_champion", "finish_rate", "ko_rate", "sub_rate", "str_diff", "td_avg", "sig_acc", "sig_def", "td_def",
    "last_won", "undefeated", "division_size", "division_age", "is_womens", "origin_dwcs", "origin_tuf_winner",
    "origin_tuf",
    # CrownCast 2.5: in-house title-shot base rates of the fighter's rank bucket and division (see BASE_RATE_FEATURES)
    "br_shot6", "br_shot12", "br_win12",
    # CrownCast 3.0: FightMatrix rating and division rank (all of MMA) after the last card before the snapshot, and how
    # far the fighter is behind the division's best (hidden inputs: never shown)
    "fm_elo", "fm_lrank", "fm_gap_top",
]
# interactions with log(horizon) let one shared model bend with the horizon (young prospects rise over time; the
# base rates describe the next 6-12 months, so their weight can fade with the horizon)
HORIZON_INTERACT = ["age", "n_fights", "tenure_years", "elo_rank_div", "rank_eff", "elo_gap_top", "division_age",
                    "br_shot6", "br_shot12", "br_win12", "fm_gap_top"]


# ------------------------------------------------------------------------------------------ origins
def collect_origins(progress: Callable[[float, str], None] | None = None) -> dict[str, int]:
    """Record DWCS appearances (ESPN cards) and TUF tournament finals (UFCStats bouts) per fighter, with dates."""
    from .ingest.pipeline import load_index
    from .sources import espn

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    index = load_index()
    by_espn = {r["espn_id"]: r["fighter_id"] for r in db.query("SELECT fighter_id, espn_id FROM fighters WHERE espn_id IS NOT NULL")}
    rows: list[dict] = []
    years = list(range(2017, date.today().year + 1))
    for i, y in enumerate(years):
        progress(0.8 * i / len(years), f"Contender Series {y}")
        try:
            evs = [e for e in espn.list_events(y, include_excluded=True) if e.get("category") == "dwcs" and e.get("date")]
        except UFCPError as exc:
            log.warning("DWCS calendar %s failed: %s", y, exc)
            continue
        for e in evs:
            if e["date"] >= date.today().isoformat():
                continue
            try:
                card = espn.event_card(e["espn_id"], e["start_iso"], enrich=False)
            except UFCPError as exc:
                log.warning("DWCS card %s failed: %s", e["name"], exc)
                continue
            for b in card.get("bouts", []):
                if b.get("is_tba"):
                    continue
                for side in ("1", "2"):
                    nm = b[f"fighter{side}_name"]
                    ref = b.get(f"fighter{side}_ref") or {}
                    fid = by_espn.get(ref.get("espn_id"))
                    if not fid:     # exact / name-variant matches only: most DWCS fighters never reach the UFC
                        m = index.resolve(nm, on_date=e["date"])
                        fid = m.fighter_id if m.method in ("exact", "exact+context", "variant") else None
                    if fid:
                        won = b.get("winner_name") == nm
                        rows.append({"fighter_id": fid, "origin": "dwcs_winner" if won else "dwcs",
                                     "detail": e["name"], "date": e["date"]})
    progress(0.85, "TUF tournament finals")
    for b in db.query("""SELECT b.fighter1_id, b.fighter2_id, b.winner_id, b.weight_class_raw, e.date, e.name
                         FROM bouts b JOIN events e ON e.event_id=b.event_id
                         WHERE b.weight_class_raw LIKE '%Ultimate Fighter%Tournament%'"""):
        for fid in (b["fighter1_id"], b["fighter2_id"]):
            if fid:
                rows.append({"fighter_id": fid, "origin": "tuf_winner" if fid == b["winner_id"] else "tuf_finalist",
                             "detail": b["weight_class_raw"], "date": b["date"]})
    with db.session() as conn:
        conn.execute("DELETE FROM fighter_origins")
        db.upsert_many(conn, "fighter_origins", rows, ["fighter_id", "origin", "date"])
    n = db.query("SELECT origin, COUNT(DISTINCT fighter_id) n FROM fighter_origins GROUP BY origin")
    progress(1.0, f"Origins: {n}")
    return {r["origin"]: r["n"] for r in n}


def _origins() -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for r in db.query("SELECT fighter_id, origin, date FROM fighter_origins"):
        out.setdefault(r["fighter_id"], []).append((r["origin"], r["date"]))
    return out


# ------------------------------------------------------------------------------------------ panel
def _snapshot(ctx, snap: str, origins: dict, fm=None) -> pd.DataFrame:
    """Point-in-time features of every active non-champion fighter at ``snap`` (index = fighter_id)."""
    from .features.builder import EventSpec

    spec = EventSpec(None, "snapshot", snap, "numbered", None)
    ff = ctx.fighter_frame(spec, snap, bookings={})        # bookings={} -> no look-ahead booking proxy
    ff = ff[ff["days_since_last"] <= 730].copy()
    ff["undefeated"] = (ff["n_fights"] > 0) & (ff["win_rate"].fillna(0) >= 1.0)
    ff["undefeated"] = ff["undefeated"].astype(float)
    ff["division_size"] = ff.groupby("division")["n_fights"].transform("size").astype(float)
    # Elo relative to the division's best (raw Elo drifts upward over the decades)
    ff["elo_gap_top"] = ff.groupby("division")["elo"].transform("max") - ff["elo"]
    if fm is None:
        from .sources.fightmatrix import RatingHistory

        fm = RatingHistory()
    v = np.array([fm.at(f, snap) for f in ff.index], dtype=float).reshape(len(ff), 2)
    ff["fm_elo"], ff["fm_lrank"] = v[:, 0], v[:, 1]
    ff["fm_gap_top"] = ff.groupby("division")["fm_elo"].transform("max") - ff["fm_elo"]
    # years since the division's first UFC title fight (new divisions crown first champions from a small pool)
    first_title = {}
    for e in ctx.champs.events:
        if e.date < snap:
            first_title.setdefault(e.division, e.date)
    ff["division_age"] = [((pd.Timestamp(snap) - pd.Timestamp(first_title[d])).days / 365.25) if d in first_title else 0.0
                          for d in ff["division"]]
    for col, kinds in (("origin_dwcs", ("dwcs", "dwcs_winner")), ("origin_tuf_winner", ("tuf_winner",)),
                       ("origin_tuf", ("tuf_winner", "tuf_finalist"))):
        ff[col] = [1.0 if any(o in kinds and d < snap for o, d in origins.get(f, [])) else 0.0 for f in ff.index]
    ff["snapshot"] = snap
    return ff


def _title_wins(ctx) -> dict[str, list[str]]:
    """fighter -> sorted dates of UFC title-bout wins (undisputed or interim)."""
    out: dict[str, list[str]] = {}
    for e in ctx.champs.events:
        if e.fighter_id and e.kind in ("undisputed", "interim"):
            out.setdefault(e.fighter_id, []).append(e.date)
    return {k: sorted(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------ title picture
# Rank buckets of the title-shot base rates (rank_eff: official rank when a rankings snapshot exists, else the
# divisional Elo rank; 16+ = unranked).
RANK_BUCKETS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 15), (16, 99))
RATE_FIRST_CUTOFF = "1998-01-01"
RATE_HALF_LIFE_YEARS = 6.0     # older title-shot history counts less (matchmaking eras change)
RATE_PRIOR_ROWS = 36.0         # shrinkage of a (division, rank bucket) rate toward the all-division rate (monthly rows)


def _rank_bucket(rank) -> int:
    r = 99 if rank is None or (isinstance(rank, float) and math.isnan(rank)) else max(int(rank), 1)
    return next(i for i, (lo, hi) in enumerate(RANK_BUCKETS) if lo <= r <= hi)


def _title_bout_dates(ctx) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """fighter -> sorted dates of UFC title bouts fought (any result) and won."""
    tb = ctx.champs.title_bouts
    fought: dict[str, list[str]] = {}
    for col in ("fighter1_id", "fighter2_id"):
        for f, d in zip(tb[col], tb["date"]):
            if isinstance(f, str):
                fought.setdefault(f, []).append(d)
    won: dict[str, list[str]] = {}
    for f, d, res in zip(tb["winner_id"], tb["date"], tb["result"]):
        if isinstance(f, str) and res == "win":
            won.setdefault(f, []).append(d)
    return {k: sorted(v) for k, v in fought.items()}, {k: sorted(v) for k, v in won.items()}


def _within(dates: list[str], start: str, end: str) -> bool:
    i = np.searchsorted(dates, start, side="left")
    return bool(i < len(dates) and dates[i] < end)


def title_shot_rows(ctx, until: str | None = None) -> pd.DataFrame:
    """Rows for the in-house title-shot base rates: on the 1st of every month since RATE_FIRST_CUTOFF, every active
    fighter who was not champion, with division, rank bucket (rank_eff of that day) and whether a UFC title bout
    followed within 6 / 12 months and a title win within 12 months. ``known`` is the date the 12-month outcome
    became known - a rate used at date S only uses rows with known <= S."""
    from .features.builder import EventSpec

    until = until or date.today().isoformat()
    fought, won = _title_bout_dates(ctx)
    out = []
    for c in pd.date_range(RATE_FIRST_CUTOFF, until, freq="MS"):
        cut = c.strftime("%Y-%m-%d")
        ff = ctx.fighter_frame(EventSpec(None, "rates", cut, "numbered", None), cut, bookings={})
        ff = ff[(ff["days_since_last"] <= 730) & (ff["is_champion"] == 0) & (ff["is_interim"] == 0)
                & ff["division"].isin(N.DIVISIONS)]
        if ff.empty:
            continue
        e6 = (c + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
        e12 = (c + pd.DateOffset(months=12)).strftime("%Y-%m-%d")
        for fid, div, rk in zip(ff.index, ff["division"], ff["rank_eff"]):
            fd, wd = fought.get(fid, []), won.get(fid, [])
            out.append((cut, e12, div, _rank_bucket(rk), int(_within(fd, cut, e6)), int(_within(fd, cut, e12)),
                        int(_within(wd, cut, e12))))
    return pd.DataFrame(out, columns=["cutoff", "known", "division", "bucket", "shot6", "shot12", "win12"])


def title_shot_rates(rows: pd.DataFrame, at: str) -> dict[tuple[str | None, int], tuple[float, float, float]]:
    """{(division, bucket): (P(shot in 6 m), P(shot in 12 m), P(title win in 12 m))} from rows whose 12-month
    outcome was known before ``at``; recency-weighted (half-life RATE_HALF_LIFE_YEARS) and shrunk toward the
    all-division rate of the bucket (key (None, bucket)), which itself is shrunk toward the overall rate."""
    r = rows[rows["known"] <= at]
    if r.empty:
        return {}
    age = (pd.Timestamp(at) - pd.to_datetime(r["cutoff"])).dt.days.to_numpy() / 365.25
    w = 0.5 ** (age / RATE_HALF_LIFE_YEARS)
    cols = ("shot6", "shot12", "win12")
    W = r.assign(w=w, **{f"w_{c}": w * r[c].to_numpy() for c in cols})
    tot = W[[f"w_{c}" for c in cols]].sum().to_numpy() / W["w"].sum()
    out: dict[tuple[str | None, int], tuple[float, float, float]] = {}
    pooled = W.groupby("bucket")[["w"] + [f"w_{c}" for c in cols]].sum()
    for b, g in pooled.iterrows():
        out[(None, int(b))] = tuple((g[f"w_{c}"] + RATE_PRIOR_ROWS * tot[i]) / (g["w"] + RATE_PRIOR_ROWS)
                                    for i, c in enumerate(cols))
    for (d, b), g in W.groupby(["division", "bucket"])[["w"] + [f"w_{c}" for c in cols]].sum().iterrows():
        base = out[(None, int(b))]
        out[(d, int(b))] = tuple((g[f"w_{c}"] + RATE_PRIOR_ROWS * base[i]) / (g["w"] + RATE_PRIOR_ROWS)
                                 for i, c in enumerate(cols))
    return out


def title_shot_reason(rates: dict, division, rank) -> dict[str, Any] | None:
    """Readable "why" for a ranked fighter: how often fighters of that rank in that division got a UFC title shot
    within 6 / 12 months and won a title within 12 months (the #27 base rates; None for unranked fighters)."""
    if not isinstance(division, str) or rank is None or pd.isna(rank) or not 1 <= rank <= 15:
        return None
    b = _rank_bucket(rank)
    v = rates.get((division, b)) or rates.get((None, b))
    if not v:
        return None
    lo, hi = RANK_BUCKETS[b]
    return {"ranks": f"#{lo}" if lo == hi else f"#{lo}-{hi}", "p_shot_6m": round(float(v[0]), 4),
            "p_shot_12m": round(float(v[1]), 4), "p_win_12m": round(float(v[2]), 4)}


def _logit(p) -> float:
    p = min(max(float(p), 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


# Feature groups of the title picture (research items #27-#31, docs/METHODOLOGY.md section 10). Only the base
# rates are model inputs (they lowered the out-of-sample log loss); the champion-state, queue and weight-move
# features are still computed so evaluate() can re-measure them, but they did not help and are not in FEATURES.
BASE_RATE_FEATURES = ["br_shot6", "br_shot12", "br_win12"]
CHAMPION_STATE_FEATURES = ["div_vacant", "div_interim", "champ_age", "champ_days_inactive", "champ_days_since_title",
                           "champ_reign_defenses", "champ_elo_edge", "champ_away", "champ_unavailable",
                           "belt_open", "belt_open_x_top5"]
BELT_OPEN_INACTIVE_DAYS = 365   # a champion without a UFC bout for this long counts as "belt open"
QUEUE_FEATURES = ["div_former_champs", "booked_vs_champ", "champ_booked_other", "lost_to_champ", "beat_champ"]
MOVE_FEATURES = ["n_divisions", "moved_division", "former_champ_other_div"]
# CrownCast 3.0 candidates (fighter-frame columns, see features/builder.py PROMO_FIGHTER_FEATURES): a billed
# title-eliminator win in the fighter's last bout, promotional push (fight-night bonuses), dated social-media
# follower counts and UFC contract status.
ELIMINATOR_FEATURES = ["won_eliminator"]
PROMO_FEATURES = ["bonus_career", "bonus_2y", "bonus_per_fight"]
FOLLOWER_FEATURES = ["followers_log"]
CONTRACT_FEATURES = ["contract_last_fight", "contract_resigned", "contract_free_agent"]


def _title_picture(ctx, snap: str, ff: pd.DataFrame, rates: dict | None) -> pd.DataFrame:
    """Adds the title-picture features to a snapshot frame (all from data published before ``snap``):
    title-shot base rates of the fighter's division and rank bucket (#27), the state of the division's belt and
    champion (#28), the contender queue (#29) and weight-class moves (#31)."""
    ff = ff.copy()
    # #27 base rates
    rates = rates or {}
    for i, c in enumerate(BASE_RATE_FEATURES):
        vals = []
        for d, rk in zip(ff["division"], ff["rank_eff"]):
            b = _rank_bucket(rk)
            v = rates.get((d, b)) or rates.get((None, b))
            vals.append(_logit(v[i]) if v else math.nan)
        ff[c] = vals
    # #28 champion state per division
    rs = ctx.ranks.at(snap)
    st = ctx.champs.state_at(snap, rs)
    champs = {d: s["undisputed"] for d, s in st.items() if s["undisputed"]}
    holders = [x for s in st.values() for x in s.values() if x]
    hs = ctx.history.state_at(snap, list(set(champs.values())))
    last_title = ctx.champs.last_title_fight_date(snap)
    belts: dict[str, int] = {}
    for x in holders:
        belts[x] = belts.get(x, 0) + 1
    tday = pd.Timestamp(snap)
    dstate: dict[str, dict] = {}
    for d in N.DIVISIONS:
        c = champs.get(d)
        row = {"div_vacant": 0.0 if c else 1.0, "div_interim": 1.0 if st[d]["interim"] else 0.0,
               "champ_age": math.nan, "champ_days_inactive": math.nan, "champ_reign_defenses": math.nan,
               "champ_elo": math.nan, "champ_away": math.nan, "champ_unavailable": math.nan,
               "champ_days_since_title": (tday - pd.Timestamp(last_title[d])).days if d in last_title else math.nan}
        if c and c in hs.index:
            h = hs.loc[c]
            row.update({"champ_age": (tday - pd.Timestamp(ctx.dob[c])).days / 365.25 if c in ctx.dob else math.nan,
                        "champ_days_inactive": float((tday - h["date_ts"]).days),
                        "champ_reign_defenses": float(ctx.champs.reign_defenses(snap, c, d)),
                        "champ_elo": float(h["post_elo"]),
                        # champion fighting elsewhere: holds a second belt or last fought in another division
                        "champ_away": 1.0 if belts.get(c, 0) > 1 or (isinstance(h["weight_class"], str)
                                                                       and h["weight_class"] in N.DIVISIONS
                                                                       and h["weight_class"] != d) else 0.0,
                        "champ_unavailable": (1.0 if ctx.ranks.unavailable_note(rs.note.get(c)) else 0.0)
                        if rs is not None else math.nan})
        dstate[d] = row
    for c in ("div_vacant", "div_interim", "champ_age", "champ_days_inactive", "champ_days_since_title",
              "champ_reign_defenses", "champ_away", "champ_unavailable"):
        ff[c] = [dstate[d][c] if d in dstate else math.nan for d in ff["division"]]
    ff["champ_elo_edge"] = [dstate[d]["champ_elo"] - e if d in dstate else math.nan
                            for d, e in zip(ff["division"], ff["elo"])]
    # composite: the belt is (or may soon be) up for grabs - vacant, interim belt, champion inactive for a year or
    # fighting in another division; and the same for the division's top 5 (who would fight for it)
    open_ = ((ff["div_vacant"] > 0) | (ff["div_interim"] > 0) | (ff["champ_days_inactive"] > BELT_OPEN_INACTIVE_DAYS)
             | (ff["champ_away"] > 0)).astype(float)
    ff["belt_open"] = open_
    ff["belt_open_x_top5"] = open_ * (ff["rank_eff"] <= 5).astype(float)
    # #29 queue: active former champions in the division, title fights listed in the rankings' next-fight column,
    # previous results against the current champion
    nc = ff[(ff["is_champion"] == 0) & (ff["is_interim"] == 0)]
    n_former = nc[nc["former_champion"] > 0].groupby("division").size().to_dict()
    ff["div_former_champs"] = [float(n_former.get(d, 0)) - (1.0 if fc > 0 else 0.0)
                               for d, fc in zip(ff["division"], ff["former_champion"])]
    opp = rs.next_fight_opponent if rs is not None else {}
    holder_opp: dict[str, set] = {}
    for d, s in st.items():
        for x in s.values():
            if x:
                o = opp.get(x) or next((f for f, oo in opp.items() if oo == x), None)
                if o:
                    holder_opp.setdefault(d, set()).add(o)
    nan = math.nan if rs is None else 0.0
    ff["booked_vs_champ"] = [1.0 if fid in holder_opp.get(d, ()) else nan for fid, d in zip(ff.index, ff["division"])]
    ff["champ_booked_other"] = [1.0 if holder_opp.get(d) and fid not in holder_opp[d] else nan
                                for fid, d in zip(ff.index, ff["division"])]
    fb = ctx.history.fb
    past = fb[(fb["date"] < snap) & fb["res"].isin(["W", "L"])]
    vs = {(f, o): r for f, o, r in zip(past["fighter_id"], past["opp_id"], past["res"])}   # latest result per pair
    ff["lost_to_champ"] = [1.0 if vs.get((fid, champs.get(d))) == "L" else 0.0 for fid, d in zip(ff.index, ff["division"])]
    ff["beat_champ"] = [1.0 if vs.get((fid, champs.get(d))) == "W" else 0.0 for fid, d in zip(ff.index, ff["division"])]
    # #31 weight-class moves
    pf = fb[(fb["date"] < snap) & fb["weight_class"].isin(N.DIVISIONS) & fb["fighter_id"].isin(ff.index)]
    ndiv = pf.groupby("fighter_id")["weight_class"].nunique()
    last2 = pf.groupby("fighter_id")["weight_class"].agg(lambda s: s.iloc[-1] != s.iloc[-2] if len(s) > 1 else False)
    tw = pf[(pf["res"] == "W") & (pf["is_title_bout"] == 1)].groupby("fighter_id")["weight_class"].agg(set)
    ff["n_divisions"] = ndiv.reindex(ff.index).fillna(1).astype(float).to_numpy()
    ff["moved_division"] = last2.reindex(ff.index).fillna(False).astype(float).to_numpy()
    ff["former_champ_other_div"] = [1.0 if fid in tw.index and any(w != d for w in tw[fid]) else 0.0
                                    for fid, d in zip(ff.index, ff["division"])]
    return ff


def build_panel(ctx=None, progress=None, rate_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    from .features.builder import FeatureContext

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    ctx = ctx or FeatureContext()
    from .sources.fightmatrix import RatingHistory

    origins, fm = _origins(), RatingHistory()
    wins = _title_wins(ctx)
    if rate_rows is None:
        progress(0.0, "Title-shot base rates")
        rate_rows = title_shot_rows(ctx)
    parts = []
    years = list(range(FIRST_SNAPSHOT_YEAR, date.today().year + 1))
    for i, y in enumerate(years):
        progress(0.8 * i / len(years), f"Champion-forecast snapshot {y}")
        snap = f"{y}-01-01"
        ff = _title_picture(ctx, snap, _snapshot(ctx, snap, origins, fm), title_shot_rates(rate_rows, snap))
        ff = ff[(ff["is_champion"] == 0) & (ff["is_interim"] == 0)]
        first = []
        for fid in ff.index:
            nxt = next((d for d in wins.get(fid, []) if d >= snap), None)
            first.append(nxt)
        ff["next_title_date"] = first
        parts.append(ff)
    panel = pd.concat(parts)
    panel["fighter_id"] = panel.index
    return panel.reset_index(drop=True)


def _labels(panel: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(y, observed) - y: title within k years; observed: the k-year window has fully elapsed."""
    snap = pd.to_datetime(panel["snapshot"])
    end = snap + pd.DateOffset(years=k)
    nxt = pd.to_datetime(panel["next_title_date"])
    y = (nxt.notna() & (nxt < end)).to_numpy().astype(int)
    observed = (end <= pd.Timestamp(date.today())).to_numpy() | (y == 1)
    return y, observed


def _model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))


def _design(X: pd.DataFrame, k: int) -> pd.DataFrame:
    D = X[FEATURES].astype(float).copy()
    lk = math.log(k)
    D["log_horizon"] = lk
    for c in HORIZON_INTERACT:
        D[f"{c}_x_logk"] = D[c] * lk
    return D


def _stack(panel: pd.DataFrame, rows_for_k) -> tuple[pd.DataFrame, np.ndarray]:
    """Previous model's training rows: stacked (snapshot, fighter, horizon) rows labelled "title within k years".
    Kept only so evaluate(method="stacked") can compare it with the hazard model on the same test rows."""
    Xs, ys = [], []
    for k in HORIZONS:
        y, obs = _labels(panel, k)
        m = rows_for_k(k) & obs
        if m.sum():
            Xs.append(_design(panel[m], k))
            ys.append(y[m])
    if not Xs:
        return pd.DataFrame(columns=list(_design(panel.head(1), 1).columns)), np.zeros(0, dtype=int)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def _hazard_design(X: pd.DataFrame, j: int) -> pd.DataFrame:
    """Design of the hazard for year j after the snapshot: the shared features, log(j) and its interactions, j."""
    D = _design(X, j)
    D["horizon_year"] = float(j)
    return D


def _person_years(panel: pd.DataFrame, known_by) -> tuple[pd.DataFrame, np.ndarray]:
    """Person-year rows of the hazard model: one row per (snapshot, fighter, year j = 1..MAX_YEARS after the
    snapshot) for every year that had fully elapsed by ``known_by`` and in which the fighter had not yet won a title
    since the snapshot; y = 1 if the first title since the snapshot came in year j."""
    snap = pd.to_datetime(panel["snapshot"])
    nxt = pd.to_datetime(panel["next_title_date"])
    known = pd.Timestamp(known_by)
    Xs, ys = [], []
    for j in range(1, MAX_YEARS + 1):
        start, end = snap + pd.DateOffset(years=j - 1), snap + pd.DateOffset(years=j)
        m = ((nxt.isna() | (nxt >= start)) & (end <= known)).to_numpy()
        if m.any():
            Xs.append(_hazard_design(panel[m], j))
            ys.append((nxt[m] < end[m]).to_numpy().astype(int))
    if not Xs:
        return pd.DataFrame(columns=list(_hazard_design(panel.head(1), 1).columns)), np.zeros(0, dtype=int)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def hazard_cumulative(hazards: np.ndarray) -> np.ndarray:
    """(n, J) yearly hazards h_j -> (n, J) P(first title within j years) = 1 - prod_{i<=j} (1 - h_i)."""
    return 1.0 - np.cumprod(1.0 - np.clip(np.asarray(hazards, dtype=float), 0.0, 1.0), axis=1)


class _Forecaster:
    """A fitted model giving P(title within k years) for every k in HORIZONS.

    ``method="hazard"`` is the published discrete-time hazard model; ``method="stacked"`` is the previous model
    (one regression on stacked "title within k years" labels), kept for the old-vs-new comparison in evaluate()."""

    def __init__(self, method: str = "hazard"):
        if method not in ("hazard", "stacked"):
            raise ValueError(f"unknown champion-forecast method {method!r}")
        self.method = method
        self.model = None

    def fit(self, panel: pd.DataFrame, known_by) -> "_Forecaster":
        """Fit on outcomes known at ``known_by`` (too little data -> ``model`` stays None)."""
        if self.method == "hazard":
            X, y = _person_years(panel, known_by)
        else:
            snap = pd.to_datetime(panel["snapshot"])
            known = pd.Timestamp(known_by)
            X, y = _stack(panel, lambda k: (snap + pd.DateOffset(years=k) <= known).to_numpy())
        self.n_rows, self.n_events = int(len(y)), int(y.sum())
        # latest year after a snapshot seen in training (early in the history only short follow-ups exist)
        self.max_year = int(X["horizon_year"].max()) if self.method == "hazard" and len(y) else MAX_YEARS
        if len(y) >= 1000 and y.sum() >= 30:
            self.model = _model().fit(X, y)
        return self

    def hazards(self, X: pd.DataFrame) -> np.ndarray:
        """(n, MAX_YEARS) yearly hazards. Years beyond the longest follow-up seen in training reuse that year's
        hazard instead of extrapolating the horizon terms (which made early-history forecasts explode)."""
        return np.column_stack([self.model.predict_proba(_hazard_design(X, min(j, self.max_year)))[:, 1]
                                for j in range(1, MAX_YEARS + 1)])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """(n, len(HORIZONS)) cumulative probabilities."""
        if self.method == "hazard":
            return hazard_cumulative(self.hazards(X))[:, [k - 1 for k in HORIZONS]]
        return np.column_stack([self.model.predict_proba(_design(X, k))[:, 1] for k in HORIZONS])


# ------------------------------------------------------------------------------------------ evaluation
# Post-processing stages scored by evaluate(): the model's raw output, + per-horizon Platt calibration, + division
# caps, + both, + a tail rule (Wilson cap or isotonic). All are fitted only on outcomes known at each forecast date.
# Measured (docs/METHODOLOGY.md section 10): the caps lower the Brier score at every horizon, the nested Platt
# step makes the hazard model worse, and the tail rule below costs nothing - so the forecast publishes caps + tail.
STAGES = ("raw", "calibrated", "capped", "calibrated_capped", "capped_tail", "capped_isotonic")
PUBLISHED_STAGE = "capped_tail"
# Tail rule: the forecasts above TAIL_THRESHOLD were overconfident (e.g. 10-year forecasts made from 2010 on averaged
# 55% and came true 21%). Each horizon's probabilities are capped at the upper 90% Wilson bound of the realised rate
# among past forecasts above the threshold (division-capped, outcome known), the caps made non-decreasing in the
# horizon (a horizon without enough past forecasts borrows the largest cap of a shorter one).
TAIL_THRESHOLD = 0.35
TAIL_MIN_N = 10
TAIL_Z = 1.6449        # two-sided 90% interval


def _wilson_upper(x: float, n: float, z: float = TAIL_Z) -> float:
    if n <= 0:
        return 1.0
    ph = x / n
    centre = ph + z * z / (2 * n)
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return float(min(1.0, (centre + half) / (1 + z * z / n)))


def _fit_tail_caps(past: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[int, float]:
    """{horizon: cap} from past (forecast, outcome) pairs per horizon; non-decreasing in the horizon."""
    caps: dict[int, float] = {}
    best = None
    for k in HORIZONS:
        if k in past:
            p, y = past[k]
            top = p > TAIL_THRESHOLD
            if top.sum() >= TAIL_MIN_N:
                u = _wilson_upper(float(y[top].sum()), float(top.sum()))
                best = u if best is None else max(best, u)
        if best is not None:
            caps[k] = best
    return caps


def _soft_cap(p: np.ndarray, cap: float) -> np.ndarray:
    """Values up to 60% of the cap are kept; above that they approach the cap smoothly instead of all sitting
    exactly on it, so the ranking stays visible (monotone, never above the cap)."""
    knee = 0.6 * cap
    span = cap - knee
    p = np.asarray(p, dtype=float)
    return np.where(p <= knee, p, knee + span * (1 - np.exp(-(p - knee) / max(span, 1e-9))))


def _apply_tail(P: np.ndarray, caps: dict[int, float], exempt: np.ndarray | None = None) -> np.ndarray:
    """Cap each horizon's column, then make every row monotone (no horizon above a later one). ``exempt`` rows
    (booked title fights, whose chance comes from the fight-pick model) are left unchanged."""
    out = np.array(P, dtype=float, copy=True)
    for j, k in enumerate(HORIZONS):
        if k in caps:
            out[:, j] = _soft_cap(out[:, j], caps[k])
    out = np.minimum.accumulate(out[:, ::-1], axis=1)[:, ::-1]
    if exempt is not None and exempt.any():
        out[exempt] = P[exempt]
    return out


def _isotonic_tail(past_p: np.ndarray, past_y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Alternative tail rule (measured, not published): isotonic fit of past outcomes, used only to lower
    forecasts above TAIL_THRESHOLD."""
    from sklearn.isotonic import IsotonicRegression

    if (past_p > TAIL_THRESHOLD).sum() < TAIL_MIN_N:
        return p
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(past_p, past_y)
    return np.where(p > TAIL_THRESHOLD, np.minimum(p, iso.predict(p)), p)


def _score(p: np.ndarray, y: np.ndarray, hits: list[float]) -> dict[str, Any]:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "mean_predicted": float(p.mean()), "top10_hit_rate": float(np.mean(hits)), "calibration": _bins(p, y)}


def evaluate(panel: pd.DataFrame, return_arrays: bool = False, method: str = "hazard"):
    """Rolling origin: forecasts from snapshot Y use a model trained only on outcomes known at Y; the calibration and
    the division caps applied to them are fitted only on earlier snapshots' outcomes known at Y. Each horizon's entry
    carries the published stage's scores at the top level and every stage under ``stages``."""
    snap_year = pd.to_datetime(panel["snapshot"]).dt.year.to_numpy()
    divs = panel["division"].to_numpy(dtype=object)
    this_year = date.today().year
    labels = {k: _labels(panel, k) for k in HORIZONS}
    # per forecast year Y: every stage's (n_Y, len(HORIZONS)) matrix, outcomes, and which rows are scored per horizon
    S: dict[int, dict[str, np.ndarray]] = {}
    ymat: dict[int, np.ndarray] = {}
    scored: dict[int, dict[int, np.ndarray]] = {}

    def past(stage: str, Y: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Forecasts of earlier years whose k-year outcome was known at Y, per horizon."""
        out_: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for j, k in enumerate(HORIZONS):
            ps = [(S[Yp][stage][o, j], ymat[Yp][o, j]) for Yp in S if Yp + k <= Y for kk, o in scored[Yp].items() if kk == k]
            if ps:
                out_[k] = (np.concatenate([a for a, _ in ps]), np.concatenate([b for _, b in ps]))
        return out_

    for Y in sorted(set(snap_year.tolist())):
        f = _Forecaster(method).fit(panel, f"{Y}-01-01")
        if f.model is None:
            continue
        sel = snap_year == Y
        tests = {}
        for k in HORIZONS:
            o = labels[k][1][sel]
            if o.sum() >= 50 and Y + k <= this_year:
                tests[k] = o
        if not tests:
            continue
        raw = f.predict(panel[sel])
        dv = divs[sel]
        cal = _fit_calibrators(past("raw", Y))
        calibrated = np.column_stack([_apply_cal(cal, k, raw[:, j]) for j, k in enumerate(HORIZONS)])
        caps_all = _expected_new_champions(panel, known_by=f"{Y}-01-01")

        def div_capped(P):
            C_ = np.column_stack([_cap_divisions(P[:, j], dv, {d: v for (d, kk), v in caps_all.items() if kk == k})
                                  for j, k in enumerate(HORIZONS)])
            return np.maximum.accumulate(C_, axis=1)           # monotone in the horizon, as published

        capped = div_capped(raw)
        pc = past("capped", Y)
        iso = np.column_stack([_isotonic_tail(*pc[k], capped[:, j]) if k in pc else capped[:, j]
                               for j, k in enumerate(HORIZONS)])
        S[Y] = {"raw": raw, "calibrated": calibrated, "capped": capped, "calibrated_capped": div_capped(calibrated),
                "capped_tail": _apply_tail(capped, _fit_tail_caps(pc)),
                "capped_isotonic": np.minimum.accumulate(iso[:, ::-1], axis=1)[:, ::-1]}
        ymat[Y] = np.column_stack([labels[k][0][sel] for k in HORIZONS])
        scored[Y] = tests
    out, arrays = [], {}
    for j, k in enumerate(HORIZONS):
        years = [Y for Y in S if k in scored[Y]]
        if not years:
            continue
        yy = np.concatenate([ymat[Y][scored[Y][k], j] for Y in years])
        stages = {}
        for s in STAGES:
            ps = [S[Y][s][scored[Y][k], j] for Y in years]
            hits = [ymat[Y][scored[Y][k], j][np.argsort(-p, kind="stable")[:10]].mean() for Y, p in zip(years, ps)]
            stages[s] = _score(np.concatenate(ps), yy, hits)
        out.append({"horizon_years": k, "n_forecasts": int(len(yy)), "n_snapshots": len(years),
                    "base_rate": float(yy.mean()), **stages[PUBLISHED_STAGE], "stage": PUBLISHED_STAGE,
                    "stages": stages})
        arrays[k] = {s: (np.concatenate([S[Y][s][scored[Y][k], j] for Y in years]), yy) for s in STAGES}
        arrays[k]["year"] = np.concatenate([np.full(int(scored[Y][k].sum()), Y) for Y in years])
    if return_arrays:
        return out, arrays
    return out


def _fit_calibrators(arrays) -> dict[int, LogisticRegression]:
    """Per-horizon Platt scaling fitted on the model's own historical out-of-sample forecasts."""
    cal = {}
    for k, (p, y) in arrays.items():
        if y.sum() >= 10 and len(y) > 200:
            z = np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).reshape(-1, 1)
            cal[k] = LogisticRegression(C=10.0, max_iter=2000).fit(z, y)
    return cal


def _apply_cal(cal, k, p):
    if k not in cal:
        return p
    z = np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).reshape(-1, 1)
    return cal[k].predict_proba(z)[:, 1]


def _expected_new_champions(panel: pd.DataFrame, known_by=None) -> dict[tuple[str, int], float]:
    """Historical average number of (non-champion) fighters per division who won a title within k years, over the
    snapshots whose k-year window had fully elapsed by ``known_by`` (default: today)."""
    known = pd.Timestamp(known_by or date.today())
    snap = pd.to_datetime(panel["snapshot"])
    out = {}
    for k in HORIZONS:
        y, _ = _labels(panel, k)
        done = (snap + pd.DateOffset(years=k) <= known).to_numpy()
        if not done.any():
            continue
        d = panel.loc[done, ["division", "snapshot"]].assign(y=y[done])
        per = d.groupby(["division", "snapshot"])["y"].sum().groupby("division").mean()
        for div, v in per.items():
            out[(div, k)] = float(v)
    return out


def _cap_divisions(pk: np.ndarray, divs: np.ndarray, cap_k: dict, fixed: np.ndarray | None = None) -> np.ndarray:
    """Scale each division down so its total stays within its cap (only one belt per division). ``fixed`` fighters
    (booked title fights) keep their probability; the rest of the division shrinks."""
    pk = np.array(pk, dtype=float, copy=True)
    fixed = np.zeros(len(pk), dtype=bool) if fixed is None else fixed
    for d in pd.unique(divs):
        m = divs == d
        cap = cap_k.get(d)
        if cap is not None and pk[m].sum() > cap > 0:
            rest = m & ~fixed
            room = max(cap - pk[m & fixed].sum(), 0.0)
            s = pk[rest].sum()
            if s > room:
                pk[rest] = pk[rest] * (room / s) if s > 0 else 0.0
    return pk


def _bins(p, y):
    edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0001]
    out = []
    idx = np.digitize(p, edges) - 1
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum():
            out.append({"p_mean": float(p[m].mean()), "freq": float(y[m].mean()), "count": int(m.sum())})
    return out


# ------------------------------------------------------------------------------------------ booked title fights
# Weight of the fight-pick model in the challenger's win chance (the rest: Elo recalibrated on past title fights).
# Measured on past title fights against the champion, each year scored with fits on earlier years only - see
# docs/METHODOLOGY.md section 10.
TITLE_PICK_WEIGHT = 0.5


def _title_fight_history(ctx, since: str = "2005-01-01") -> pd.DataFrame:
    """Every decided UFC title fight against the then-champion (challenger's view): date, bout_id, challenger,
    champion, division, p_elo (the challenger's Elo expectation) and won."""
    fb = ctx.history.fb
    t = fb[(fb["is_title_bout"] == 1) & fb["res"].isin(["W", "L"]) & (fb["date"] >= since)]
    rows = []
    for r in t.itertuples(index=False):
        st = ctx.champs.state_at(r.date, ctx.ranks.at(r.date)).get(r.weight_class, {})
        champ = st.get("undisputed") or st.get("interim")
        if champ is not None and champ == r.opp_id and not pd.isna(r.pre_elo) and not pd.isna(r.opp_pre_elo):
            rows.append({"date": r.date, "bout_id": r.bout_id, "challenger": r.fighter_id, "champion": r.opp_id,
                         "division": r.weight_class, "p_elo": 1 / (1 + 10 ** ((r.opp_pre_elo - r.pre_elo) / 400)),
                         "won": 1 if r.res == "W" else 0})
    return pd.DataFrame(rows, columns=["date", "bout_id", "challenger", "champion", "division", "p_elo", "won"])


def title_win_calibration(ctx, before: str | None = None, fights: pd.DataFrame | None = None) -> tuple[float, float]:
    """(a, b) of logit(P(challenger wins)) = a + b * logit(Elo expectation), fitted on every title fight since 2005
    (before ``before`` if given; challenger = the side that was not the champion before the fight). Elo alone
    overrates challengers: they won 31% of 277 title fights while Elo gave them 43.5% on average. Falls back to raw
    Elo (0, 1) without data."""
    t = _title_fight_history(ctx) if fights is None else fights
    if before is not None:
        t = t[t["date"] < before]
    if len(t) < 50 or t["won"].nunique() < 2:
        return 0.0, 1.0
    p = t["p_elo"].to_numpy(dtype=float)
    m = LogisticRegression(C=1e6).fit(np.log(p / (1 - p)).reshape(-1, 1), t["won"].to_numpy())
    return float(m.intercept_[0]), float(m.coef_[0][0])


def _pick_model_win_probs(event_ids) -> dict[tuple[str, str], float]:
    """{(fighter, opponent): P(fighter wins)} from the fight-pick model for every announced bout of the given events
    (fight_picks.predict_card; with betting odds where a line exists, the version this blend was measured with, whichever
    version the Fight picks page publishes by default). Empty when the model is not trained;
    an event that fails is skipped, so callers fall back to Elo for its bouts."""
    try:
        from . import fight_picks as F

        if F.load() is None:
            return {}
    except Exception as exc:          # the fight-pick model is optional here
        log.warning("fight-pick model unavailable for title fights: %s", exc)
        return {}
    out: dict[tuple[str, str], float] = {}
    for eid in dict.fromkeys(e for e in event_ids if e):
        try:
            ev = db.query("SELECT * FROM events WHERE event_id=?", (eid,))
            res = F.predict_card(dict(ev[0])) if ev else {}
            for b in res.get("bouts", []) if res.get("available") else []:
                f1, f2 = b["fighter1"]["fighter_id"], b["fighter2"]["fighter_id"]
                p = float((b.get("with_odds") or b)["p_fighter1_wins"])
                if f1 and f2 and 0.0 <= p <= 1.0:
                    out[(f1, f2)], out[(f2, f1)] = p, 1.0 - p
        except Exception as exc:
            log.warning("fight-pick probabilities for %s failed: %s", eid, exc)
    return out


def booked_title_fights(ctx, cur: pd.DataFrame, champs_now: pd.DataFrame, cand: pd.DataFrame, today: str) -> dict[str, dict]:
    """Challengers with a scheduled UFC title fight: {fighter_id: {event, date, opponent, opponent_id, vacant, p_win,
    p_win_source, years_until}}. A scheduled bout is a title fight when one side is the current (or interim) champion
    of the division; for a vacant belt, when it is a numbered event's main event between two fighters ranked in that
    division's top 5. The win chance blends the fight-pick model (weight TITLE_PICK_WEIGHT) with Elo recalibrated on
    past title fights; without a fight-pick probability it is the recalibrated Elo alone."""
    rows = db.query(
        """SELECT s.fighter1_id f1, s.fighter2_id f2, s.weight_class wc, s.is_main_event main, e.name event, e.date,
                  e.event_type, e.event_id FROM scheduled_bouts s JOIN events e USING(event_id)
           WHERE e.status='scheduled' AND e.date >= ? AND s.fighter1_id IS NOT NULL AND s.fighter2_id IS NOT NULL
           ORDER BY e.date""", (today,))
    if not rows:
        return {}
    a, b = title_win_calibration(ctx)
    champ_div = {fid: champs_now.loc[fid, "division"] for fid in champs_now.index}
    divs_with_champ = set(champ_div.values())
    names = ctx.names
    found: dict[str, tuple[dict, str, bool]] = {}      # challenger -> (bout, opponent, vacant); earliest bout first

    for r in rows:
        f1, f2 = r["f1"], r["f2"]
        if f1 not in cur.index or f2 not in cur.index:
            continue
        for chal, opp in ((f1, f2), (f2, f1)):
            if chal not in cand.index or chal in found:
                continue
            if opp in champ_div and champ_div[opp] == cand.loc[chal, "division"]:
                found[chal] = (r, opp, False)
            elif (r["main"] and r["event_type"] == "numbered" and cand.loc[chal, "division"] not in divs_with_champ
                  and opp in cand.index and cand.loc[opp, "division"] == cand.loc[chal, "division"]
                  and not pd.isna(cand.loc[chal, "rank_official"]) and not pd.isna(cand.loc[opp, "rank_official"])
                  and cand.loc[chal, "rank_official"] <= 5 and cand.loc[opp, "rank_official"] <= 5):
                found[chal] = (r, opp, True)
    if not found:
        return {}
    picks = _pick_model_win_probs([r.get("event_id") for r, _, _ in found.values()])
    out: dict[str, dict] = {}
    for chal, (r, opp, vacant) in found.items():
        e1, e2 = float(cur.loc[chal, "elo"]), float(cur.loc[opp, "elo"])
        p = 1 / (1 + 10 ** ((e2 - e1) / 400))
        # vs the champion: Elo recalibrated toward the historical challenger rate; vacant belt: plain Elo expectation
        p_elo = float(p) if vacant else float(1 / (1 + np.exp(-(a + b * np.log(p / (1 - p))))))
        p_pick = picks.get((chal, opp))
        pw = p_elo if p_pick is None else TITLE_PICK_WEIGHT * p_pick + (1 - TITLE_PICK_WEIGHT) * p_elo
        years = (date.fromisoformat(r["date"]) - date.fromisoformat(today)).days / 365.25
        out[chal] = {"event": r["event"], "date": r["date"], "opponent": names.get(opp, opp), "opponent_id": opp,
                     "vacant": vacant, "p_win": round(pw, 4),
                     "p_win_source": "elo" if p_pick is None else "fight_picks+elo", "years_until": max(years, 0.0)}
    return out


# ------------------------------------------------------------------------------------------ forecast
def forecast(progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    from .features.builder import FeatureContext

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    ctx = FeatureContext()
    progress(0.0, "Title-shot base rates")
    rate_rows = title_shot_rows(ctx)
    panel = build_panel(ctx, lambda p, m: progress(0.05 + 0.55 * p, m), rate_rows=rate_rows)
    if len(panel) < 2000:
        raise InsufficientDataError("Not enough history for the champion forecast.")
    progress(0.62, "Evaluating historical forecasts")
    evaluation, oos = evaluate(panel, return_arrays=True)
    # tail rule fitted on every past out-of-sample (division-capped) forecast whose outcome is known
    tail_caps = _fit_tail_caps({k: v["capped"] for k, v in oos.items()})
    expected = _expected_new_champions(panel)
    progress(0.8, "Fitting the final hazard model")
    today = (date.today() + timedelta(days=1)).isoformat()
    model = _Forecaster("hazard").fit(panel, today)
    if model.model is None:
        raise InsufficientDataError("Not enough title outcomes for the champion forecast.")
    rates_now = title_shot_rates(rate_rows, today)
    cur = _title_picture(ctx, today, _snapshot(ctx, today, _origins()), rates_now)
    # retired / released fighters (not on the current UFC roster) cannot win a UFC title: they are removed before
    # the division caps, so the rest of their division absorbs the probability they would have taken
    from .sources import roster

    gone = {fid: st for fid, st in roster.unavailable().items() if st and st["code"] != "suspended"}
    champs_now = cur[((cur["is_champion"] > 0) | (cur["is_interim"] > 0)) & ~cur.index.isin(list(gone))]
    cand_all = cur[(cur["is_champion"] == 0) & (cur["is_interim"] == 0)].copy()
    excluded_rows = cand_all[cand_all.index.isin(list(gone))]
    cand = cand_all[~cand_all.index.isin(list(gone))]
    excluded = []
    if len(excluded_rows):
        p_raw = _apply_tail(model.predict(excluded_rows), tail_caps)[:, -1]
        for fid, p in sorted(zip(excluded_rows.index, p_raw), key=lambda t: -t[1])[:25]:
            st = gone[fid]
            excluded.append({"fighter_id": fid, "name": ctx.names.get(fid, fid),
                             "division": excluded_rows.loc[fid, "division"] if isinstance(excluded_rows.loc[fid, "division"], str) else None,
                             "status": st["code"], "status_label": st["label"], "status_date": st.get("date"),
                             "p10_if_active": float(p)})
    cum = np.zeros((len(cand), len(HORIZONS)))
    divs = cand["division"].to_numpy(dtype=object)
    # booked title fights: the challenger's chance of winning that fight (fight-pick model blended with Elo
    # recalibrated on past title fights; the recalibrated Elo alone when the fight-pick model has no probability)
    booked = booked_title_fights(ctx, cur, champs_now, cand, today)
    pos = {fid: i for i, fid in enumerate(cand.index)}
    raw = model.predict(cand) if len(cand) else np.zeros((0, len(HORIZONS)))
    for j, k in enumerate(HORIZONS):
        pk = raw[:, j].copy()
        fixed = np.zeros(len(cand), dtype=bool)
        for fid, b in booked.items():
            i = pos[fid]
            if b["years_until"] <= k:   # wins the booked fight, or (if not) the model's usual chance afterwards
                pk[i] = b["p_win"] + (1 - b["p_win"]) * (float(_soft_cap(np.array([pk[i]]), tail_caps[k])[0])
                                                          if k in tail_caps else pk[i])
                fixed[i] = True
        # a division can only crown so many new champions: cap each division's total at its historical average
        # (fighters with a booked title fight keep their probability; the rest of the division shrinks)
        cum[:, j] = _cap_divisions(pk, divs, {d: v for (d, kk), v in expected.items() if kk == k}, fixed)
    cum = np.maximum.accumulate(np.nan_to_num(cum, nan=0.0), axis=1)   # monotone in the horizon
    # tail rule: no forecast above what past high forecasts achieved (upper 90% Wilson bound); rows stay monotone.
    # Booked title fights keep the fight's win chance (their model part was capped above).
    booked_rows = np.isin(np.arange(len(cand)), [pos[f] for f in booked])
    cum = _apply_tail(cum, tail_caps, exempt=booked_rows)
    assert (np.diff(cum, axis=1) >= -1e-12).all(), "cumulative probabilities must be monotone in the horizon"
    # yearly probabilities: interpolate the cumulative curve to every year 1..10, then take increments
    yrs = np.arange(1, 11)
    cum_y = np.vstack([np.interp(yrs, HORIZONS, row) for row in cum])
    inc = np.diff(np.hstack([np.zeros((len(cand), 1)), cum_y]), axis=1)
    this_year = date.today().year
    origins = _origins()
    fighters = []
    names = ctx.names
    for i, fid in enumerate(cand.index):
        r = cand.loc[fid]
        orig = sorted({o for o, d in origins.get(fid, []) if d < today})
        n = int(r["n_fights"])
        group = "prospect" if (n <= 5 and r["tenure_years"] <= 3) else ("ranked" if r["rank_eff"] <= 15 else "other")
        best = int(np.argmax(inc[i]))
        likely = this_year + 1 + best if cum_y[i, -1] >= 0.02 else None
        if fid in booked:
            # the booked fight sits in the first yearly bucket; compare it with every other route to a title
            other = inc[i].copy()
            other[0] = max(other[0] - booked[fid]["p_win"], 0.0)
            if booked[fid]["p_win"] >= other.max():
                likely = int(booked[fid]["date"][:4])
        fighters.append({
            "fighter_id": fid, "name": names.get(fid, fid), "division": r["division"] if isinstance(r["division"], str) else None,
            "nationality": ctx.nat.get(fid), "age": None if pd.isna(r["age"]) else round(float(r["age"]), 1),
            "ufc_record": f"{int(round(r['win_rate'] * (n - 0))) if not pd.isna(r['win_rate']) else 0}-?",
            "ufc_fights": n, "rank": None if pd.isna(r["rank_official"]) else int(r["rank_official"]),
            "elo": round(float(r["elo"]), 1), "win_streak": int(r["win_streak"]), "group": group,
            "origin": orig, "former_champion": bool(r["former_champion"]),
            "p_within": {str(k): float(cum[i, j]) for j, k in enumerate(HORIZONS)},
            "p_by_year": {str(this_year + 1 + t): float(inc[i, t]) for t in range(10)},
            "most_likely_year": likely,
            "title_fight": ({k: v for k, v in booked[fid].items() if k != "years_until"} if fid in booked else None),
            "title_shot_rate": title_shot_reason(rates_now, r["division"], r["rank_official"]),
        })
    # record = W-L from state (precise)
    st = ctx.history.state_at(today, [f["fighter_id"] for f in fighters])
    for f in fighters:
        if f["fighter_id"] in st.index:
            s = st.loc[f["fighter_id"]]
            f["ufc_record"] = f"{int(s['wins'])}-{int(s['losses'])}" + (f"-{int(s['draws'])}" if s["draws"] else "")
    # fighters held at the same tail cap keep the model's own order
    raw_rank = {fid: (float(raw[i, -1]), float(raw[i, HORIZONS.index(5)])) for i, fid in enumerate(cand.index)}
    fighters.sort(key=lambda f: (-f["p_within"]["10"], -f["p_within"]["5"], *(-v for v in raw_rank[f["fighter_id"]])))
    by_div: dict[str, list] = {}
    for f in fighters:
        if f["division"]:
            by_div.setdefault(f["division"], []).append(f)
    division_races = [{"division": d, "current_champion": next((names.get(c) for c in champs_now.index
                                                                if champs_now.loc[c, "division"] == d), None),
                       "contenders": [{k: f[k] for k in ("fighter_id", "name", "p_within", "most_likely_year", "group", "title_fight")}
                                      for f in lst[:6]]}
                      for d, lst in sorted(by_div.items(), key=lambda kv: N.DIVISIONS.index(kv[0]) if kv[0] in N.DIVISIONS else 99)]
    result = {
        "generated_at": db.utcnow_iso(), "as_of": today, "horizons": list(HORIZONS), "years": [this_year + 1 + t for t in range(10)],
        "fighters": fighters[:400], "prospects": [f for f in fighters if f["group"] == "prospect"][:60],
        "ranked": [f for f in fighters if f["group"] == "ranked"][:80], "division_races": division_races,
        "current_champions": [{"fighter_id": c, "name": names.get(c), "division": champs_now.loc[c, "division"]}
                              for c in champs_now.index],
        "evaluation": evaluation,
        "excluded": excluded,
        "roster_as_of": db.get_meta("roster_as_of"),
        "adjustments": ("Each division's total is capped at the historical average number of new title winners per "
                        "division over that horizon (only one belt per division). Fighters who are no longer on the "
                        "UFC roster (retired or released, per Wikipedia's 'List of current UFC fighters') are left "
                        "out before the caps are applied. A booked title fight adds the chance of winning it (the "
                        "fight-pick model, with who the betting favourite is when there is a line, blended with Elo "
                        "recalibrated on past title fights). Past forecasts above "
                        f"{TAIL_THRESHOLD:.0%} were overconfident, so no forecast exceeds the upper 90% bound of how "
                        "often such forecasts came true (" + ", ".join(f"{k} y: {v:.0%}" for k, v in tail_caps.items())
                        + "), except the chance of winning a booked title fight. A per-horizon Platt recalibration "
                        "was tested out of sample and made the forecasts worse, so it is not applied."),
        "method": ("A discrete-time hazard model: a logistic regression of 'first UFC title (undisputed or interim) "
                   "in year j after the snapshot, given none before' (j = 1-10, with horizon interactions), trained "
                   "on every fully elapsed year of yearly snapshots of every active UFC fighter since "
                   f"{FIRST_SNAPSHOT_YEAR} who was not champion at the time. P(title within k years) = "
                   "1 - product of (1 - yearly hazard). Features are point-in-time (record, Elo, rank, age, "
                   "activity, finishing/striking/grappling, headlining and title history, division size, Contender "
                   "Series / TUF origin, a rating that also counts fights outside the UFC, "
                   "how often fighters of the same rank and division got a title shot and won a "
                   "title within a year - computed in-house from earlier rankings and title fights, recent years "
                   "weighted more). Evaluation: forecasts made in past years scored only with models, caps and "
                   "calibration fitted on outcomes known at that time."),
        "caveat": ("Long-range forecasts are uncertain: injuries, weight changes, retirements and matchmaking are not "
                   "predictable from public data. Use the ranking and the measured reliability, not single numbers."),
    }
    path = get_settings().artifacts_dir / "champion_forecast.json"
    from .backtest import sanitize

    path.write_text(json.dumps(sanitize(result), default=str), encoding="utf-8")
    progress(1.0, f"Champion forecast: {len(fighters)} fighters")
    return result


def load_forecast() -> dict[str, Any] | None:
    path = get_settings().artifacts_dir / "champion_forecast.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
