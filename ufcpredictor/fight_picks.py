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

BASE_SIDE = ["elo", "n_fights", "win_rate", "win_streak", "loss_streak", "ko_rate", "sub_rate", "dec_rate",
             "finished_rate", "slpm", "sapm", "sig_acc", "sig_def", "td15", "td_acc", "td_def", "sub15", "kd_rate",
             "age", "reach", "height", "southpaw", "layoff", "tenure", "title_fights", "main_events", "wins_last5",
             "opp_elo_last5", "elo_peak"]
EXTRA_SIDE = ["home", "region_home", "rank", "is_champ", "avg_fight_min", "distance_rate", "late_output_ratio",
              "slpm_last3", "sapm_last3", "fights_2y", "h2h_wins", "weight_move",
              "adj_strike_off", "adj_strike_def", "adj_td_off", "adj_td_def", "glicko", "glicko_rd",
              "pre_ufc_fights", "pre_ufc_win_rate", "pre_ufc_finish_rate", "pre_ufc_ko_rate", "pre_ufc_sub_rate",
              "pre_ufc_streak", "pro_fights"]
SIDE_COLS = BASE_SIDE + EXTRA_SIDE
EXTRA_CONTEXT = ["apex", "altitude_m", "glicko_win_prob"]

# feature groups that can be switched off (tested one by one in the backtest)
GROUPS: dict[str, list[str]] = {
    "home": ["home", "region_home"], "fight_time": ["avg_fight_min", "distance_rate"], "cardio": ["late_output_ratio"],
    "rank": ["rank", "is_champ"], "rematch": ["h2h_wins"], "weight_move": ["weight_move"],
    "form": ["slpm_last3", "sapm_last3", "fights_2y"], "venue": ["apex", "altitude_m"],
    "adjusted": ["adj_strike_off", "adj_strike_def", "adj_td_off", "adj_td_def"],
    "glicko": ["glicko", "glicko_rd", "glicko_win_prob"],
    "pre_ufc": ["pre_ufc_fights", "pre_ufc_win_rate", "pre_ufc_finish_rate", "pre_ufc_ko_rate", "pre_ufc_sub_rate",
                "pre_ufc_streak", "pro_fights"],
}
# groups left out of the production model. Backtest 2015-2026 (5,819 bouts), leave-one-group-out: every group helped
# except venue (UFC Apex / altitude), which made the picks slightly worse. With the rest: winner 62.4% (was 62.0%),
# exact winner+method 32.9%, method 52.8%, round 47.2%, outcome log loss 1.6155 (was 1.6195).
EXCLUDED_GROUPS: tuple[str, ...] = ("venue", "adjusted", "glicko")
PRE_UFC_MAX_UFC_FIGHTS = 4      # pre-UFC record used for a fighter's first 3 UFC fights


def feature_signature() -> str:
    return "v2:" + ",".join(sorted(set(GROUPS) - set(EXCLUDED_GROUPS)))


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


def _context(weight_class: str | None, rounds: float, title: float, womens: float, city: str | None = None,
             event_type: str | None = None, when: str | None = None, country: str | None = None) -> dict[str, float]:
    from .insights_deep import CITY_ELEVATION_M

    wc = (weight_class or "").replace("Women's ", "")
    apex = float((city or "").strip().lower() == "las vegas" and event_type == "fight_night" and (when or "") >= "2020-06-01")
    return {"weight_lbs": float(DIV_WEIGHT.get(wc, math.nan)), "five_rounds": float(rounds == 5),
            "title": float(title), "womens": float(womens), "apex": apex,
            "altitude_m": float(CITY_ELEVATION_M.get((city, country), 0.0)) if city else math.nan}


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
    ga, gb = A["glicko"].to_numpy(dtype=float), B["glicko"].to_numpy(dtype=float)
    rda, rdb = A["glicko_rd"].to_numpy(dtype=float), B["glicko_rd"].to_numpy(dtype=float)
    gq = 1 / np.sqrt(1 + 3 * Ratings.Q ** 2 * (rda ** 2 + rdb ** 2) / math.pi ** 2)
    out["glicko_win_prob"] = 1 / (1 + 10 ** (-gq * (ga - gb) / 400))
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
    extras = Extras(ctx)
    ratings = Ratings(ctx)
    city = {r["event_id"]: r["city"] for r in db.query("SELECT event_id, city FROM events")}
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
            rc = pd.DataFrame(_rating_cols(ratings, ids_, d, bids))
            for c in rc.columns:
                frame[c] = rc[c].to_numpy()
        rounds = g["scheduled_rounds"].fillna(3).to_numpy()
        ctxr = [_context(w, r, t, wm, city.get(e), et, d, country) for w, r, t, wm, e, et in zip(
            g["weight_class"], rounds, g["is_title_bout"].fillna(0), g["is_womens"].fillna(0), g["event_id"], g["event_type"])]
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
    cols = set(X.columns)
    for c in SIDE_COLS:
        if f"a_{c}" in cols and f"b_{c}" in cols:
            S[f"a_{c}"], S[f"b_{c}"] = X[f"b_{c}"].to_numpy(), X[f"a_{c}"].to_numpy()
        if f"d_{c}" in cols:
            S[f"d_{c}"] = -X[f"d_{c}"].to_numpy()
    if "a_ko_vs_b_chin" in cols:
        S["a_ko_vs_b_chin"], S["b_ko_vs_a_chin"] = X["b_ko_vs_a_chin"].to_numpy(), X["a_ko_vs_b_chin"].to_numpy()
    if "elo_win_prob" in cols:
        S["elo_win_prob"] = 1 - X["elo_win_prob"].to_numpy()
    if "glicko_win_prob" in cols:
        S["glicko_win_prob"] = 1 - X["glicko_win_prob"].to_numpy()
    return S.copy()     # de-fragment after the column swaps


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

    def __init__(self, excluded_groups=None):
        self.excluded_groups = tuple(EXCLUDED_GROUPS if excluded_groups is None else excluded_groups)

    def fit(self, D: pd.DataFrame) -> "FightPickModel":
        drop = group_columns(self.excluded_groups)
        cols = [c for c in _feature_cols(D) if c not in drop]
        self.cols = cols
        X = pd.concat([D[cols], _swap(D)[cols]], ignore_index=True)
        y = np.concatenate([D["y"].to_numpy(), np.array(SWAP)[D["y"].to_numpy()]])
        self.outcome = _lgbm(6).fit(X, y)
        fin = D[(D["y"] % 3 != 2) & D["round"].between(1, 5)]
        Xr = pd.concat([fin[cols], _swap(fin)[cols]], ignore_index=True).copy()
        Xr["method_sub"] = np.concatenate([(fin["y"] % 3 == 1).astype(float).to_numpy()] * 2)
        yr = np.concatenate([fin["round"].astype(int).to_numpy() - 1] * 2)
        self.round = _lgbm(5).fit(Xr, yr)
        self.n_train = int(len(D))
        return self

    def outcome_proba(self, X: pd.DataFrame) -> np.ndarray:
        """(n, 6) averaged over both corner orientations."""
        p1 = _full_proba(self.outcome, X[self.cols], 6)
        p2 = _full_proba(self.outcome, _swap(X)[self.cols], 6)[:, SWAP]
        return (p1 + p2) / 2

    def round_proba(self, X: pd.DataFrame, method_sub: float, rounds: np.ndarray) -> np.ndarray:
        """(n, 5) P(round | finish by the method), zero beyond the scheduled rounds, renormalised."""
        Xr = X[self.cols].assign(method_sub=method_sub)
        p = (_full_proba(self.round, Xr, 5) + _full_proba(self.round, _swap(X)[self.cols].assign(method_sub=method_sub), 5)) / 2
        mask = np.arange(1, 6)[None, :] <= np.asarray(rounds)[:, None]
        p = p * mask
        return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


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
    ("distance", "Goes the distance", ("dec_rate", "distance_rate", "avg_fight_min"), ("avg_fight_min", "dec1", " min average fight")),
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
]
_BASE_TO_FACTOR = {b: f[0] for f in FACTORS for b in f[2]}


def _base(col: str) -> str | None:
    if col in ("a_ko_vs_b_chin", "b_ko_vs_a_chin"):
        return "ko_vs_chin"
    if col in ("elo_win_prob", "glicko_win_prob"):
        return col
    if col[:2] in ("a_", "b_", "d_"):
        return col[2:]
    return None          # bout context (weight class, rounds, title...): the same for both fighters


def _contributions(model, X: pd.DataFrame) -> np.ndarray:
    """(n, n_features) contribution of each column to the log-odds that corner A wins (vs B), from LightGBM's
    per-class SHAP values, linearised through the softmax: d log(P_A/P_B) = sum_c (p_c/P_side) * phi_c."""
    est = model.outcome
    raw = est.predict(X[model.cols], pred_contrib=True)
    k = len(est.classes_)
    n, nf = len(X), len(model.cols)
    arr = np.stack(raw, axis=1) if isinstance(raw, list) else np.asarray(raw).reshape(n, k, nf + 1)
    proba = est.predict_proba(X[model.cols])
    out = np.zeros((n, nf))
    cls = list(est.classes_)
    pa = sum(proba[:, cls.index(c)] for c in (0, 1, 2) if c in cls)
    pb = sum(proba[:, cls.index(c)] for c in (3, 4, 5) if c in cls)
    for j, c in enumerate(cls):
        w = proba[:, j] / np.clip(pa if c < 3 else pb, 1e-9, None) * (1 if c < 3 else -1)
        out += w[:, None] * arr[:, j, :nf]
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
    return f"{v}"


def explain_picks(model, X: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame, names_a: list[str], names_b: list[str],
                  pick_a: list[bool], top_for: int = 5, top_against: int = 3) -> list[dict[str, Any]]:
    """Why the model picked each winner: factors pushing towards the pick and those pulling the other way."""
    c1 = _contributions(model, X)
    c2 = _contributions(model, _swap(X))          # mirrored corners: contributions towards B -> negate
    contrib = (c1 - c2) / 2
    fac_of_col = [_BASE_TO_FACTOR.get(_base(c) or "", None) for c in model.cols]
    meta = {f[0]: f for f in FACTORS}
    out = []
    for i in range(len(X)):
        agg: dict[str, float] = {}
        for j, fk in enumerate(fac_of_col):
            if fk:
                agg[fk] = agg.get(fk, 0.0) + float(contrib[i, j])
        sign = 1.0 if pick_a[i] else -1.0
        winner, loser = (names_a[i], names_b[i]) if pick_a[i] else (names_b[i], names_a[i])
        items = []
        for fk, v in agg.items():
            imp = sign * v
            if abs(imp) < 0.01:
                continue
            _, label, _, (disp, kind, unit) = meta[fk]
            if disp == "streak":
                def stk(F):
                    w, l_ = F["win_streak"][i], F["loss_streak"][i]
                    return "—" if math.isnan(w) else (f"won {w:.0f} in a row" if w > 0 else f"lost {l_:.0f} in a row" if l_ > 0 else "no streak")
                va, vb = stk(A), stk(B)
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
        def low(label: str) -> str:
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
def backtest(D: pd.DataFrame, progress: Callable[[float, str], None] | None = None,
             excluded_groups=None) -> dict[str, Any]:
    """Rolling origin: each year from FIRST_TEST_YEAR predicted by a model trained on all earlier bouts."""
    progress = progress or (lambda p, m: None)
    years = sorted({int(d[:4]) for d in D["date"] if int(d[:4]) >= FIRST_TEST_YEAR})
    recs = []
    for i, y in enumerate(years):
        tr = D[D["date"] < f"{y}-01-01"]
        te = D[D["date"].str.startswith(str(y))]
        if len(tr) < 1000 or te.empty:
            continue
        m = FightPickModel(excluded_groups).fit(tr)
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
                         "round_hit": rnd_hit, "five": r["five_rounds"],
                         "debut": bool(r["a_n_fights"] == 0 or r["b_n_fights"] == 0)})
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
        # fights where at least one fighter makes the UFC debut (no UFC statistics for them yet)
        "debut_bouts": int(R["debut"].sum()),
        "debut_winner_accuracy": float(R.loc[R["debut"], "win_hit"].mean()) if R["debut"].any() else None,
        "debut_winner_log_loss": float(-np.log(np.clip(np.where(R.loc[R["debut"], "a_won"], R.loc[R["debut"], "pa"],
                                                              1 - R.loc[R["debut"], "pa"]), 1e-9, 1)).mean())
        if R["debut"].any() else None,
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
    old = load()
    if not with_backtest and (old is None or old.get("feature_signature") != feature_signature()):
        with_backtest = True      # the features changed: the stored accuracy no longer describes this model
    evaluation = backtest(D, lambda p, m: progress(0.1 + 0.7 * p, m)) if with_backtest else (old or {}).get("evaluation")
    progress(0.85, "Fitting the final fight-pick model")
    model = FightPickModel().fit(D)
    bundle = {"model": model, "evaluation": evaluation, "trained_at": db.utcnow_iso(), "n_bouts": int(len(D)),
              "data_until": str(D["date"].max()), "feature_signature": feature_signature()}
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
    extras = _live_extras(ctx)
    wcs = [r["weight_class"] for r in card]
    A = _side(st, ids_a, when, phys, dob, extras, ids_b, event.get("country"), wcs)
    B = _side(st, ids_b, when, phys, dob, extras, ids_a, event.get("country"), wcs)
    ratings = _live_ratings(ctx)
    for frame, ids_ in ((A, ids_a), (B, ids_b)):
        rc = pd.DataFrame(_rating_cols(ratings, ids_, when))
        for c in rc.columns:
            frame[c] = rc[c].to_numpy()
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
        ctx_rows.append(_context(r["weight_class"], rd, title, float("Women" in (r["weight_class"] or "")),
                                 event.get("city"), event.get("event_type"), when, event.get("country")))
    X = pair_matrix(A, B, ctx_rows)
    P = model.outcome_proba(X)
    R_ko = model.round_proba(X, 0.0, np.array(rounds))
    R_sub = model.round_proba(X, 1.0, np.array(rounds))
    nm_a = [ctx.names.get(r["fighter1_id"], r["fighter1_name"]) if r["fighter1_id"] else r["fighter1_name"] for r in card]
    nm_b = [ctx.names.get(r["fighter2_id"], r["fighter2_name"]) if r["fighter2_id"] else r["fighter2_name"] for r in card]
    try:
        why = explain_picks(model, X, A, B, nm_a, nm_b, [float(P[i][:3].sum()) >= 0.5 for i in range(len(card))])
    except Exception as exc:      # explanations are a bonus: never lose the picks over them
        log.warning("fight-pick explanations failed: %s", exc)
        why = [None] * len(card)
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
        def pre_txt(fid):
            pr = extras.pre.get(fid) if fid else None
            if not pr or not pr["n_fights"]:
                return None
            txt = f"{pr['wins']}-{pr['losses']}" + (f"-{pr['draws']}" if pr["draws"] else "")
            return {"record": txt, "finishes": int(pr["ko_wins"] + pr["sub_wins"])}
        name_a = ctx.names.get(r["fighter1_id"], r["fighter1_name"]) if r["fighter1_id"] else r["fighter1_name"]
        name_b = ctx.names.get(r["fighter2_id"], r["fighter2_name"]) if r["fighter2_id"] else r["fighter2_name"]
        bouts.append({
            "bout_order": r["bout_order"], "is_main_event": bool(r["is_main_event"]), "weight_class": r["weight_class"],
            "scheduled_rounds": int(rounds[i]), "title_fight": bool(ctx_rows[i]["title"]),
            "fighter1": {"fighter_id": r["fighter1_id"], "name": name_a, "elo": None if math.isnan(A["elo"][i]) else round(float(A["elo"][i]), 1),
                         "ufc_fights": int(A["n_fights"][i]) if not math.isnan(A["n_fights"][i]) else 0,
                         "pre_ufc": pre_txt(r["fighter1_id"])},
            "fighter2": {"fighter_id": r["fighter2_id"], "name": name_b, "elo": None if math.isnan(B["elo"][i]) else round(float(B["elo"][i]), 1),
                         "ufc_fights": int(B["n_fights"][i]) if not math.isnan(B["n_fights"][i]) else 0,
                         "pre_ufc": pre_txt(r["fighter2_id"])},
            "p_fighter1_wins": pa,
            "why": why[i],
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
                       "grappling rates, recent form, late-round output, average fight time, official rank, age, reach, "
                       "height, stance, layoff, home country / region, weight-class moves, previous wins over the "
                       "opponent) and the bout context (3 or 5 rounds, title fight, division). The pick is the more likely winner; method and round are the most likely "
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
