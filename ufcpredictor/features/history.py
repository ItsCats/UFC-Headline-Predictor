"""Point-in-time fighter history.

``FighterHistory`` turns the bouts table into a long fighter-bout table with running
(cumulative) statistics *after* each bout. ``state_at(cutoff)`` returns, for every
requested fighter, the state after their last bout **strictly before** ``cutoff``
(``pd.merge_asof(..., allow_exact_matches=False)``) - the core leakage guarantee:
nothing that happened on or after the prediction date can influence a feature.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import db
from ..ingest.normalize import DIVISIONS
from .elo import EloParams, compute_elo

COUNT_COLS = [
    "n_fights", "wins", "losses", "draws", "ncs", "ko_wins", "sub_wins", "dec_wins", "finished_losses",
    "title_fights", "title_wins", "main_events", "co_mains", "numbered_mains", "five_round_fights",
    "time_sec", "sig_l", "sig_a", "sig_abs", "opp_sig_a", "td_l", "td_a", "opp_td_l", "opp_td_a", "kd", "sub_att",
    "stat_time_sec", "fn_mains",
]


def load_bouts() -> pd.DataFrame:
    """Completed bouts joined with their event (date, type, country, name)."""
    df = db.read_df(
        """SELECT b.bout_id, b.event_id, b.bout_order, b.fighter1_id, b.fighter2_id, b.fighter1_name, b.fighter2_name,
                  b.winner_id, b.result, b.method, b.round, b.total_time_sec, b.scheduled_rounds, b.weight_class,
                  b.is_title_bout, b.is_interim_title, b.is_womens,
                  e.date, e.name AS event_name, e.event_type, e.country AS event_country
           FROM bouts b JOIN events e ON e.event_id = b.event_id
           WHERE e.status = 'completed'
           ORDER BY e.date, b.event_id, b.bout_order DESC""")
    for c in ("is_title_bout", "is_interim_title", "is_womens", "bout_order"):
        df[c] = df[c].fillna(0).astype(int)
    return df


def load_stats() -> pd.DataFrame:
    return db.read_df("SELECT * FROM bout_stats")


@dataclass
class HistoryData:
    bouts: pd.DataFrame       # one row per bout
    fb: pd.DataFrame          # one row per (bout, fighter), chronological per fighter, with running stats
    elo_rows: pd.DataFrame


class FighterHistory:
    def __init__(self, bouts: pd.DataFrame | None = None, stats: pd.DataFrame | None = None,
                 elo_params: EloParams = EloParams()):
        bouts = load_bouts() if bouts is None else bouts.copy()
        stats = load_stats() if stats is None else stats
        self.bouts = bouts
        self.elo_params = elo_params
        self.elo_rows = compute_elo(bouts, elo_params)
        self.fb = self._build_fb(bouts, stats, self.elo_rows)
        self.names = self._names(bouts)
        # vectorised as-of lookup: fb is sorted by (fighter, date); key = code * 2^20 + day number
        codes, uniq = pd.factorize(self.fb["fighter_id"], sort=False)
        self._code = {f: i for i, f in enumerate(uniq)}
        self._days = (self.fb["date_ts"].to_numpy().astype("datetime64[D]").astype(np.int64))
        self._codes = codes.astype(np.int64)
        self._keys = self._codes * (1 << 20) + (self._days + 100_000)
        assert np.all(np.diff(self._keys) >= 0), "fighter-bout table must be sorted by fighter then date"
        self._fid = self.fb["fighter_id"].to_numpy(dtype=object)

    # ------------------------------------------------------------------ build
    @staticmethod
    def _names(bouts: pd.DataFrame) -> dict[str, str]:
        n1 = bouts[["fighter1_id", "fighter1_name"]].dropna().drop_duplicates("fighter1_id")
        n2 = bouts[["fighter2_id", "fighter2_name"]].dropna().drop_duplicates("fighter2_id")
        out = dict(zip(n2["fighter2_id"], n2["fighter2_name"]))
        out.update(dict(zip(n1["fighter1_id"], n1["fighter1_name"])))
        return out

    @staticmethod
    def _build_fb(bouts: pd.DataFrame, stats: pd.DataFrame, elo_rows: pd.DataFrame) -> pd.DataFrame:
        base_cols = ["bout_id", "event_id", "event_name", "date", "event_type", "event_country", "bout_order",
                     "is_title_bout", "is_interim_title", "weight_class", "scheduled_rounds", "result", "method",
                     "round", "total_time_sec", "winner_id"]
        a = bouts[base_cols + ["fighter1_id", "fighter2_id", "fighter2_name"]].rename(
            columns={"fighter1_id": "fighter_id", "fighter2_id": "opp_id", "fighter2_name": "opp_name"})
        b = bouts[base_cols + ["fighter2_id", "fighter1_id", "fighter1_name"]].rename(
            columns={"fighter2_id": "fighter_id", "fighter1_id": "opp_id", "fighter1_name": "opp_name"})
        fb = pd.concat([a, b], ignore_index=True)
        fb = fb[fb["fighter_id"].notna()].copy()
        res = np.where(fb["result"] == "win", np.where(fb["winner_id"] == fb["fighter_id"], "W", "L"),
                       np.where(fb["result"] == "draw", "D", "NC"))
        fb["res"] = res
        # stats (own and opponent)
        st = stats[["bout_id", "fighter_id", "kd", "sig_landed", "sig_attempted", "td_landed", "td_attempted", "sub_att"]]
        fb = fb.merge(st.rename(columns={"sig_landed": "s_sig_l", "sig_attempted": "s_sig_a", "td_landed": "s_td_l",
                                         "td_attempted": "s_td_a", "kd": "s_kd", "sub_att": "s_sub"}),
                      on=["bout_id", "fighter_id"], how="left")
        opp = st.rename(columns={"fighter_id": "opp_id", "sig_landed": "o_sig_l", "sig_attempted": "o_sig_a",
                                 "td_landed": "o_td_l", "td_attempted": "o_td_a", "kd": "o_kd", "sub_att": "o_sub"})
        fb = fb.merge(opp[["bout_id", "opp_id", "o_sig_l", "o_sig_a", "o_td_l", "o_td_a"]], on=["bout_id", "opp_id"], how="left")
        # elo
        er = elo_rows[["bout_id", "fighter_id", "pre_elo", "post_elo"]]
        fb = fb.merge(er, on=["bout_id", "fighter_id"], how="left")
        fb = fb.merge(er.rename(columns={"fighter_id": "opp_id", "pre_elo": "opp_pre_elo", "post_elo": "_x"})
                      [["bout_id", "opp_id", "opp_pre_elo"]], on=["bout_id", "opp_id"], how="left")
        fb["pre_elo"] = fb["pre_elo"].fillna(1500.0)
        fb["post_elo"] = fb["post_elo"].fillna(fb["pre_elo"])

        is_w, is_l = fb["res"].eq("W"), fb["res"].eq("L")
        fin = fb["method"].isin(["KO/TKO", "SUB"])
        has_stats = fb["s_sig_l"].notna() & fb["o_sig_l"].notna() & fb["total_time_sec"].notna()
        fb["i_n_fights"] = 1
        fb["i_wins"] = is_w.astype(int)
        fb["i_losses"] = is_l.astype(int)
        fb["i_draws"] = fb["res"].eq("D").astype(int)
        fb["i_ncs"] = fb["res"].eq("NC").astype(int)
        fb["i_ko_wins"] = (is_w & fb["method"].eq("KO/TKO")).astype(int)
        fb["i_sub_wins"] = (is_w & fb["method"].eq("SUB")).astype(int)
        fb["i_dec_wins"] = (is_w & fb["method"].astype(str).str.startswith("DEC")).astype(int)
        fb["i_finished_losses"] = (is_l & fin).astype(int)
        fb["i_title_fights"] = fb["is_title_bout"].astype(int)
        fb["i_title_wins"] = (is_w & fb["is_title_bout"].astype(bool)).astype(int)
        fb["is_main"] = fb["bout_order"].eq(0).astype(int)
        fb["i_main_events"] = fb["is_main"]
        fb["i_co_mains"] = fb["bout_order"].eq(1).astype(int)
        fb["i_numbered_mains"] = (fb["is_main"].astype(bool) & fb["event_type"].eq("numbered")).astype(int)
        fb["i_fn_mains"] = (fb["is_main"].astype(bool) & fb["event_type"].eq("fight_night")).astype(int)
        fb["i_five_round_fights"] = fb["scheduled_rounds"].eq(5).astype(int)
        fb["i_time_sec"] = fb["total_time_sec"].fillna(0)
        fb["i_stat_time_sec"] = np.where(has_stats, fb["total_time_sec"].fillna(0), 0)
        for src, dst in (("s_sig_l", "sig_l"), ("s_sig_a", "sig_a"), ("o_sig_l", "sig_abs"), ("o_sig_a", "opp_sig_a"),
                         ("s_td_l", "td_l"), ("s_td_a", "td_a"), ("o_td_l", "opp_td_l"), ("o_td_a", "opp_td_a"),
                         ("s_kd", "kd"), ("s_sub", "sub_att")):
            fb[f"i_{dst}"] = np.where(has_stats, fb[src].fillna(0), 0)

        fb = fb.sort_values(["fighter_id", "date", "bout_order"], ascending=[True, True, False], kind="mergesort")
        fb = fb.reset_index(drop=True)
        g = fb.groupby("fighter_id", sort=False)
        for c in COUNT_COLS:
            fb[c] = g[f"i_{c}"].cumsum()
        fb = fb.drop(columns=[f"i_{c}" for c in COUNT_COLS])
        # streaks and rolling form (loop over a compact array; ~18k rows)
        fids = fb["fighter_id"].to_numpy()
        resv = fb["res"].to_numpy()
        ws = np.zeros(len(fb), dtype=np.int32)
        ls = np.zeros(len(fb), dtype=np.int32)
        cur_f, w, l_ = None, 0, 0
        for i in range(len(fb)):
            if fids[i] != cur_f:
                cur_f, w, l_ = fids[i], 0, 0
            r = resv[i]
            if r == "W":
                w, l_ = w + 1, 0
            elif r == "L":
                w, l_ = 0, l_ + 1
            elif r == "D":
                w, l_ = 0, 0
            ws[i], ls[i] = w, l_
        fb["win_streak"] = ws
        fb["loss_streak"] = ls
        fb["elo_peak"] = g["post_elo"].cummax()
        fb["first_date"] = g["date"].transform("first")
        win_i = fb["res"].eq("W").astype(float)
        fb["wins_last5"] = win_i.groupby(fb["fighter_id"], sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)
        fb["opp_elo_last5"] = fb["opp_pre_elo"].groupby(fb["fighter_id"], sort=False).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
        # rolling last-3 striking rates (per minute)
        st_mask = fb["s_sig_l"].notna() & fb["o_sig_l"].notna()
        st_t = np.where(st_mask, fb["total_time_sec"].fillna(0), 0.0)
        r3 = lambda s: s.groupby(fb["fighter_id"], sort=False).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True)
        t3 = r3(pd.Series(st_t, index=fb.index)) / 60.0
        fb["slpm_last3"] = (r3(fb["s_sig_l"].fillna(0)) / t3).where(t3 > 0)
        fb["sapm_last3"] = (r3(fb["o_sig_l"].fillna(0)) / t3).where(t3 > 0)
        # last known canonical division (catch/open weight bouts keep the previous division)
        div = fb["weight_class"].where(fb["weight_class"].isin(DIVISIONS))
        fb["division"] = div.groupby(fb["fighter_id"], sort=False).ffill()
        fb["date_ts"] = pd.to_datetime(fb["date"])
        return fb

    # ------------------------------------------------------------------ queries
    def state_at(self, cutoff: str, fighter_ids=None) -> pd.DataFrame:
        """State of each fighter after their last bout strictly before ``cutoff`` (index = fighter_id).

        Fighters without any bout before the cutoff are omitted.
        """
        tday = int(np.datetime64(pd.Timestamp(cutoff).date(), "D").astype(np.int64))
        if fighter_ids is None:
            codes = np.unique(self._codes[self._days < tday])
        else:
            codes = np.array([self._code[f] for f in fighter_ids if f in self._code], dtype=np.int64)
        if len(codes) == 0:
            return self.fb.iloc[0:0].set_index("fighter_id")
        q = codes * (1 << 20) + (tday + 100_000)
        pos = np.searchsorted(self._keys, q, side="left") - 1      # last row with key < (code, cutoff day)
        ok = (pos >= 0) & (self._codes[np.clip(pos, 0, None)] == codes)
        rows = self.fb.iloc[pos[ok]]
        return rows.set_index("fighter_id")

    def window_counts(self, cutoff: str, days: int, cols: list[str], fighter_ids=None) -> pd.DataFrame:
        """Counts of ``cols`` events within (cutoff - days, cutoff) via differences of running totals."""
        now = self.state_at(cutoff, fighter_ids)
        past_cut = (pd.Timestamp(cutoff) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        before = self.state_at(past_cut, now.index)
        out = now[cols].sub(before[cols].reindex(now.index).fillna(0), fill_value=0)
        return out

    def active_fighters(self, cutoff: str, days: int) -> list[str]:
        tday = int(np.datetime64(pd.Timestamp(cutoff).date(), "D").astype(np.int64))
        m = (self._days < tday) & (self._days >= tday - days)
        return pd.unique(self._fid[m]).tolist()

    def fights_between(self, start: str, end: str) -> pd.DataFrame:
        """Fighter-bout rows with start <= date <= end (used for the booking proxy)."""
        m = (self.fb["date"] >= start) & (self.fb["date"] <= end)
        return self.fb.loc[m, ["fighter_id", "event_id", "date", "opp_id", "event_name"]]

    def meetings(self) -> pd.DataFrame:
        """All pairwise meetings (fighter_id, opp_id, date, res, method, is_title_bout) for rematch features."""
        return self.fb[["fighter_id", "opp_id", "date", "res", "method", "is_title_bout", "result"]].dropna(subset=["opp_id"])
