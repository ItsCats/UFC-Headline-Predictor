"""Feature construction for one prediction problem (an event seen from a cutoff date).

``FeatureContext`` loads every point-in-time data structure once. For a given event and
cutoff it builds:

1. the **fighter frame** - one row per fighter in the candidate pool (fighters with a UFC
   bout in the ``active_days`` before the cutoff, plus current champions / ranked fighters);
2. the **pair frame** - one row per candidate matchup, with symmetric aggregates of both
   fighters' features plus matchup-specific features (title fight, unification, contender
   queue position, rematch, host country, booking conflicts, division, event type).

Only data dated strictly before the cutoff is used (see ``history.state_at``).
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import db
from ..config import ModelConfig, get_settings
from ..ingest.normalize import DIVISION_INDEX, DIVISIONS, WOMEN_DIVISIONS, country_region
from .context import ChampionTimeline, Popularity, RankingsHistory, nationalities
from .wiki_signals import HOST_LANGS, GeoTies, IntlPopularity, notable_at
from .elo import win_probability
from .history import FighterHistory

UNRANKED = 20.0          # effective rank used for unranked fighters (ranks run 0 = champion .. 15)
BOOKING_WINDOW_AFTER = 28  # days after the target event within which another booking blocks a fighter
BOOKING_KNOWN_DAYS = 56    # backtest proxy only counts bouts this many days after the cutoff (cards announced by then)

FIGHTER_FEATURES = [
    "is_champion", "is_interim", "former_champion", "reign_defenses", "title_defenses_career",
    "n_fights", "win_rate", "win_streak", "loss_streak", "last_won", "last_finish_win", "wins_last5",
    "days_since_last", "fights_2y", "age", "tenure_years",
    "elo", "elo_peak", "elo_rank_div", "opp_elo_last5",
    "main_events", "numbered_mains", "fn_mains", "co_mains", "mains_3y", "title_fights", "title_wins",
    "five_round_fights", "last_was_main", "last_was_title",
    "ko_rate", "sub_rate", "finish_rate", "finished_losses",
    "slpm", "sapm", "str_diff", "sig_acc", "sig_def", "td_avg", "td_acc", "td_def", "kd_per_fight",
    "slpm_last3", "sapm_last3",
    "rank_official", "ranked", "rank_change", "p4p_rank", "rank_eff", "rank_next_fight_listed", "rank_unavailable_note",
    "pv_3m", "pv_12m_max", "pv_trend",
    "host_match", "region_match", "cis_at_gulf_event", "booked", "booked_gap_days", "is_womens",
    "last_win_vs_ranked", "last_win_vs_top5", "last_main_win", "art_mentioned", "art_on_card",
    "roster_off", "recent_setback", "nf_listed_this", "nf_listed_other",
]

# Fighter-frame columns added for CardCast 6.0 candidates (multi-language pageviews, Wikidata regional ties, title-
# eliminator wins). They are matchup inputs only - not given to the stage-A retrieval model - so an ablation of their
# matchup columns compares models on identical candidate sets.
WIKI_FIGHTER_FEATURES = ["pv_all_3m", "pv_intl_3m", "pv_local_3m", "wd_host_tie", "affinity_tie", "won_eliminator"]
WIKI_PAIR_GROUPS = {
    "intl_popularity": ["pv_all_3m_max", "pv_all_3m_min", "pv_intl_3m_max", "pv_intl_3m_min", "pv_local_3m_max",
                        "pv_local_3m_min"],
    "regional_ties": ["wd_host_tie_count", "affinity_tie_count", "affinity_x_nonus"],
    "cancelled_pairing": ["pair_cancelled", "pair_cancelled_main", "pair_cancel_days"],
    "title_eliminator": ["won_eliminator_count", "eliminator_x_title"],
}
# Fighter-frame columns of the batch-3 data (features/promo_signals.py, sources/contract_status.py): promotional push
# (fight-night bonuses incl. the 2026 $25k finish bonus), dated social-media follower counts (Wikidata P8687) and
# UFC contract status. Matchup inputs only (never stage A), like WIKI_FIGHTER_FEATURES.
PROMO_FIGHTER_FEATURES = ["bonus_career", "bonus_2y", "bonus_per_fight", "bonus_last", "followers_log",
                          "contract_last_fight", "contract_resigned", "contract_free_agent"]
PROMO_PAIR_GROUPS = {
    "promo_push": ["bonus_career_max", "bonus_career_sum", "bonus_2y_max", "bonus_2y_sum", "bonus_per_fight_max",
                   "bonus_last_count", "bonus2y_x_numbered"],
    "social_followers": ["followers_log_max", "followers_log_min", "followers_x_numbered"],
    "venue_capacity": ["venue_cap_x_rankbest", "venue_cap_x_mains", "venue_cap_x_title", "venue_cap_x_pv"],
    "contract_status": ["contract_last_fight_count", "contract_resigned_count", "contract_free_agent_count"],
}
VENUE_CAP_CENTER = 4.2      # log10 seats of a typical arena card (~16,000); unknown capacity -> 0 after centring

PAIR_SYMMETRIC = [
    "elo", "rank_eff", "main_events", "numbered_mains", "fn_mains", "title_fights", "title_wins", "win_streak",
    "days_since_last", "age", "pv_3m", "pv_12m_max", "five_round_fights", "fights_2y", "str_diff", "wins_last5",
    "opp_elo_last5", "n_fights", "finish_rate", "rank_change", "mains_3y", "win_rate", "co_mains", "tenure_years",
]


@dataclass
class EventSpec:
    event_id: str | None
    name: str
    date: str               # YYYY-MM-DD
    event_type: str         # numbered | fight_night | tuf_finale | special
    country: str | None
    city: str | None = None


class RosterHistory:
    """Point-in-time UFC roster ('List of current UFC fighters' revisions, see sources/roster.py).

    ``at(cutoff)`` -> (listed fighter ids, {fighter_id: setback date}, has_status) of the latest usable snapshot
    taken on or before the cutoff whose revision was published before it; None when there is none within
    ``MAX_AGE_DAYS`` (features are then missing, never guessed)."""
    MAX_AGE_DAYS = 45

    def __init__(self) -> None:
        try:
            snaps = db.query("SELECT snapshot_date, rev_timestamp, has_status FROM roster_snapshots WHERE ok=1 "
                             "ORDER BY snapshot_date")
            rows = db.query("SELECT snapshot_date, fighter_id, setback_date FROM roster_history")
        except Exception:      # tables missing in an old database
            snaps, rows = [], []
        by: dict[str, tuple[set, dict]] = {}
        for r in rows:
            listed, sb = by.setdefault(r["snapshot_date"], (set(), {}))
            listed.add(r["fighter_id"])
            if r["setback_date"]:
                sb[r["fighter_id"]] = r["setback_date"]
        self.snaps = [(s["snapshot_date"], s["rev_timestamp"] or "", bool(s["has_status"])) for s in snaps
                      if s["snapshot_date"] in by]
        self.dates = [s[0] for s in self.snaps]
        self.by = by

    def at(self, cutoff: str):
        i = bisect.bisect_right(self.dates, cutoff) - 1
        while i >= 0:
            d, ts, has_status = self.snaps[i]
            if ts and ts[:10] >= cutoff:        # revision not public yet at the cutoff
                i -= 1
                continue
            if (pd.Timestamp(cutoff) - pd.Timestamp(d)).days > self.MAX_AGE_DAYS:
                return None
            listed, sb = self.by[d]
            return listed, sb, has_status
        return None


class FeatureContext:
    def __init__(self, cfg: ModelConfig | None = None):
        self.cfg = cfg or get_settings().model
        self.history = FighterHistory()
        self.champs = ChampionTimeline(self.history.bouts)
        self.ranks = RankingsHistory()
        self.pop = Popularity()
        self.ipop = IntlPopularity()       # all-language pageviews (sources/wikidata.py)
        self.geo = GeoTies()               # Wikidata birthplace / residence / citizenship countries
        from ..booking_notes import BookingNotes

        self.notes = BookingNotes()        # cancelled pairings, title-eliminator billing (eve-of-event articles)
        from ..sources.contract_status import ContractStatus
        from .promo_signals import Followers, PromoHistory, VenueCapacity

        self.promo = PromoHistory()        # fight-night bonuses earned before the cutoff
        self.followers = Followers()       # dated social-media follower counts (Wikidata P8687)
        self.venues = VenueCapacity()      # seats of the event's venue
        self.contracts = ContractStatus()  # UFC contract status sentences, dated by their first revision
        self.nat = nationalities()
        fr = db.query("SELECT fighter_id, name, dob FROM fighters")
        self.dob = {r["fighter_id"]: r["dob"] for r in fr if r["dob"]}
        self.names = {r["fighter_id"]: r["name"] for r in fr}
        self.names.update({k: v for k, v in self.history.names.items() if k not in self.names})
        # meetings index: frozenset(a,b) -> list of (date, result, method, title)
        self.meetings: dict[frozenset, list[tuple]] = defaultdict(list)
        b = self.history.bouts.dropna(subset=["fighter1_id", "fighter2_id"])
        for r in b.itertuples(index=False):
            self.meetings[frozenset((r.fighter1_id, r.fighter2_id))].append(
                (r.date, r.result, r.method, int(r.is_title_bout)))
        self.event_fighters: dict[str, set] = defaultdict(set)
        for r in b.itertuples(index=False):
            self.event_fighters[r.event_id].update((r.fighter1_id, r.fighter2_id))
        main = b[b["bout_order"] == 0]
        self.main_pair = {r.event_id: (r.fighter1_id, r.fighter2_id) for r in main.itertuples(index=False)}
        from ..sources.wiki_event_history import load_states

        self.articles = self._point_in_time_articles(load_states())   # (event_id, horizon) -> article state
        self.roster = RosterHistory()
        # division rotation: dates of main events / title fights per division (sorted) for as-of counts
        mb = self.history.bouts[self.history.bouts["bout_order"] == 0]
        self.div_main_dates = {d: sorted(g["date"].tolist()) for d, g in mb.groupby("weight_class")}
        tb = self.history.bouts[self.history.bouts["is_title_bout"] == 1]
        self.div_title_dates = {d: sorted(g["date"].tolist()) for d, g in tb.groupby("weight_class")}

    @staticmethod
    def _point_in_time_articles(states: dict) -> dict:
        """Drop stored article states that are not point-in-time for the cutoff the dataset will use them with.

        A state is keyed by (event_id, horizon) only, while its revision was chosen for the cutoff
        ``events.date - horizon`` *at collection time*. If the event's date was corrected afterwards (postponed /
        moved card, local vs. UTC date), the stored revision can postdate the group's cutoff (event date - horizon
        now). Such states are withheld (no article signal, no undercard exclusion) until they are re-collected.
        Horizon 0 (live, current article) is not checked."""
        if not states:
            return states
        rows = db.query("SELECT s.event_id, s.horizon, s.cutoff, s.rev_timestamp, e.date AS event_date "
                        "FROM event_article_state s LEFT JOIN events e ON e.event_id = s.event_id")
        out = dict(states)
        for r in rows:
            key = (r["event_id"], int(r["horizon"]))
            if key[1] <= 0 or key not in out or not r["event_date"]:
                continue
            cut = (pd.Timestamp(r["event_date"]) - pd.Timedelta(days=key[1])).strftime("%Y-%m-%d")
            # ISO timestamps compare correctly against a YYYY-MM-DD cutoff ("2024-02-08T..." >= "2024-02-08")
            if (r["cutoff"] or "9999") > cut or (r["rev_timestamp"] and r["rev_timestamp"] >= cut):
                out.pop(key)
        return out

    # ================================================================ fighter frame
    def pool(self, cutoff: str) -> list[str]:
        active = set(self.history.active_fighters(cutoff, self.cfg.active_days))
        snap = self.ranks.at(cutoff)
        if snap is not None:
            active |= set(snap.rank.keys())
        st = self.champs.state_at(cutoff, snap)
        active |= {v for d in st.values() for v in d.values() if v}
        return sorted(active)

    def fighter_frame(self, event: EventSpec, cutoff: str, *, bookings: dict[str, dict] | None = None,
                      exclude: set[str] | None = None, pool: list[str] | None = None,
                      article: dict | None = None) -> pd.DataFrame:
        """One row per pool fighter with point-in-time features (index = fighter_id).

        ``bookings``: fighter_id -> {"date": event date, "event": name}; when None (backtest),
        the booking proxy (next real bout on another card within the window) is used.
        """
        pool = pool if pool is not None else self.pool(cutoff)
        # fighters placed in another bout of this card by the article at the cutoff are NOT excluded: articles list
        # reported bouts, and late changes promote them (UFC 200: Tate-Nunes became the main event after
        # Cormier-Jones fell through). ``art_on_card`` lets the model learn how rarely that happens. Officially
        # announced cards (live predictor) are still excluded through ``exclude``.
        if exclude:
            pool = [f for f in pool if f not in exclude]
        h = self.history
        st = h.state_at(cutoff, pool)
        pool = [f for f in pool if f in st.index]
        st = st.loc[pool]
        snap = self.ranks.at(cutoff)
        prev = self.ranks.at_days_before(cutoff, 60)
        champ_state = self.champs.state_at(cutoff, snap)
        defenses = self.champs.defenses_before(cutoff)
        tdate = pd.Timestamp(cutoff)
        f = pd.DataFrame(index=pd.Index(pool, name="fighter_id"))
        f["name"] = [self.names.get(x, x) for x in pool]
        # division: champion's title division > ranked division > last bout division
        div = st["division"].copy()
        champ_div = {}
        interim_div = {}
        for d, s_ in champ_state.items():
            if s_["undisputed"]:
                champ_div.setdefault(s_["undisputed"], d)
            if s_["interim"]:
                interim_div.setdefault(s_["interim"], d)
        rank_map = snap.rank if snap else {}
        for fid in pool:
            if fid in champ_div:
                div[fid] = champ_div[fid]
            elif fid in interim_div:
                div[fid] = interim_div[fid]
            elif fid in rank_map:
                div[fid] = rank_map[fid][0]
        f["division"] = div
        f["is_champion"] = [1.0 if x in champ_div else 0.0 for x in pool]
        f["is_interim"] = [1.0 if x in interim_div else 0.0 for x in pool]
        f["champ_division"] = [champ_div.get(x) or interim_div.get(x) for x in pool]
        f["former_champion"] = ((st["title_wins"] > 0) & (f["is_champion"] == 0) & (f["is_interim"] == 0)).astype(float)
        f["reign_defenses"] = [float(self.champs.reign_defenses(cutoff, x, champ_div[x])) if x in champ_div else 0.0
                               for x in pool]
        f["title_defenses_career"] = [float(defenses.get(x, 0)) for x in pool]
        n = st["n_fights"].astype(float)
        decisive = (st["wins"] + st["losses"]).astype(float)
        f["n_fights"] = n
        f["win_rate"] = (st["wins"] / decisive.where(decisive > 0)).astype(float)
        f["win_streak"] = st["win_streak"].astype(float)
        f["loss_streak"] = st["loss_streak"].astype(float)
        f["last_won"] = st["res"].eq("W").astype(float)
        f["last_finish_win"] = (st["res"].eq("W") & st["method"].isin(["KO/TKO", "SUB"])).astype(float)
        f["wins_last5"] = st["wins_last5"].astype(float)
        f["last_date"] = st["date"]
        f["days_since_last"] = (tdate - st["date_ts"]).dt.days.astype(float)
        win2 = h.window_counts(cutoff, 730, ["n_fights"], pool)
        f["fights_2y"] = win2["n_fights"].reindex(pool).astype(float)
        win3 = h.window_counts(cutoff, 1095, ["main_events"], pool)
        f["mains_3y"] = win3["main_events"].reindex(pool).astype(float)
        f["age"] = [((tdate - pd.Timestamp(self.dob[x])).days / 365.25) if x in self.dob else math.nan for x in pool]
        f["tenure_years"] = ((tdate - pd.to_datetime(st["first_date"])).dt.days / 365.25).astype(float)
        f["elo"] = st["post_elo"].astype(float)
        f["elo_peak"] = st["elo_peak"].astype(float)
        f["opp_elo_last5"] = st["opp_elo_last5"].astype(float)
        for c in ("main_events", "numbered_mains", "fn_mains", "co_mains", "title_fights", "title_wins", "five_round_fights",
                  "finished_losses"):
            f[c] = st[c].astype(float)
        f["last_was_main"] = st["is_main"].astype(float)
        f["last_was_title"] = st["is_title_bout"].astype(float)
        # "earned a title shot": quality of the last win, judged with the rankings published before that fight
        lw, lw5 = [], []
        for fid, r in zip(pool, st.itertuples(index=False)):
            won = r.res == "W"
            opp = r.opp_id if isinstance(r.opp_id, str) else None
            snap_then = self.ranks.at(r.date) if won and opp else None
            if snap_then is None:
                lw.append(math.nan if won and opp else 0.0)
                lw5.append(math.nan if won and opp else 0.0)
                continue
            champ_then = opp in snap_then.champion.values() or opp in snap_then.interim.values()
            orank = 0 if champ_then else (snap_then.rank.get(opp, (None, None))[1])
            lw.append(1.0 if orank is not None else 0.0)
            lw5.append(1.0 if orank is not None and orank <= 5 else 0.0)
        f["last_win_vs_ranked"] = lw
        f["last_win_vs_top5"] = lw5
        f["last_main_win"] = (st["res"].eq("W") & st["is_main"].astype(bool)).astype(float).to_numpy()
        wins = st["wins"].astype(float)
        f["ko_rate"] = st["ko_wins"] / n
        f["sub_rate"] = st["sub_wins"] / n
        f["finish_rate"] = ((st["ko_wins"] + st["sub_wins"]) / wins.where(wins > 0)).astype(float)
        mins = (st["stat_time_sec"] / 60.0).astype(float)
        mins = mins.where(mins > 0)
        f["slpm"] = st["sig_l"] / mins
        f["sapm"] = st["sig_abs"] / mins
        f["str_diff"] = f["slpm"] - f["sapm"]
        f["sig_acc"] = (st["sig_l"] / st["sig_a"].where(st["sig_a"] > 0)).astype(float)
        f["sig_def"] = (1 - st["sig_abs"] / st["opp_sig_a"].where(st["opp_sig_a"] > 0)).astype(float)
        f["td_avg"] = st["td_l"] / mins * 15
        f["td_acc"] = (st["td_l"] / st["td_a"].where(st["td_a"] > 0)).astype(float)
        f["td_def"] = (1 - st["opp_td_l"] / st["opp_td_a"].where(st["opp_td_a"] > 0)).astype(float)
        f["kd_per_fight"] = st["kd"] / n
        f["slpm_last3"] = st["slpm_last3"].astype(float)
        f["sapm_last3"] = st["sapm_last3"].astype(float)
        # Elo rank within division among recently active fighters
        recent = f["days_since_last"] <= 730
        f["elo_rank_div"] = np.nan
        for d, g in f[recent].groupby("division"):
            f.loc[g.index, "elo_rank_div"] = g["elo"].rank(ascending=False, method="min")
        # official rankings (NaN when no snapshot exists for this date)
        if snap is not None:
            f["rank_official"] = [0.0 if (x in champ_div or x in interim_div) else
                                  float(rank_map[x][1]) if x in rank_map else math.nan for x in pool]
            f["ranked"] = f["rank_official"].notna().astype(float)
            pr = prev.rank if prev else {}
            f["rank_change"] = [(float(pr[x][1]) if x in pr else 16.0) - (float(rank_map[x][1]) if x in rank_map else 16.0)
                                if prev is not None else math.nan for x in pool]
            f["p4p_rank"] = [float(snap.p4p[x]) if x in snap.p4p else math.nan for x in pool]
            f["rank_next_fight_listed"] = [1.0 if x in snap.next_fight else 0.0 for x in pool]
            f["rank_unavailable_note"] = [1.0 if self.ranks.unavailable_note(snap.note.get(x)) else 0.0 for x in pool]
            f["rank_eff"] = f["rank_official"].fillna(UNRANKED)
            f["rank_source"] = f"{snap.source} {snap.published_date}"
        else:
            for c in ("rank_official", "ranked", "rank_change", "p4p_rank", "rank_next_fight_listed", "rank_unavailable_note"):
                f[c] = math.nan
            f["rank_eff"] = np.where(f["is_champion"] + f["is_interim"] > 0, 0.0,
                                     np.minimum(f["elo_rank_div"].fillna(UNRANKED), UNRANKED))
            f["rank_source"] = "derived (Elo)"
        # rankings 'next fight' column, resolved point-in-time: listed for THIS event / another event / unresolved
        nf = next_fight_status(snap, event, cutoff, self.ranks.events)
        if snap is not None:
            f["nf_status"] = [nf.get(x, (None, None))[0] for x in pool]
            f["nf_opponent"] = [nf.get(x, (None, None))[1] for x in pool]
            f["nf_listed_this"] = (f["nf_status"] == "this").astype(float)
            f["nf_listed_other"] = (f["nf_status"] == "other").astype(float)
        else:
            f["nf_status"] = None
            f["nf_opponent"] = None
            f["nf_listed_this"] = math.nan
            f["nf_listed_other"] = math.nan
        # popularity
        pv = [self.pop.features(x, cutoff, last_bout_date=d) for x, d in zip(pool, st["date"])]
        f["pv_3m"] = [p[0] for p in pv]
        f["pv_12m_max"] = [p[1] for p in pv]
        f["pv_trend"] = [p[2] for p in pv]
        # all-language popularity, Wikidata regional ties, eliminator wins (not stage-A inputs: see WIKI_FIGHTER_FEATURES)
        langs = HOST_LANGS.get(event.country or "", ())
        ip = [self.ipop.features(x, cutoff, last_bout_date=d, host_langs=langs) for x, d in zip(pool, st["date"])]
        f["pv_all_3m"] = [p[0] for p in ip]
        f["pv_intl_3m"] = [p[1] for p in ip]
        f["pv_local_3m"] = [p[2] for p in ip]
        ranked_now = set(snap.rank) if snap is not None else set()
        notable = [notable_at(n_, x in ranked_now or x in champ_div or x in interim_div) for x, n_ in zip(pool, n)]
        ties = [self.geo.ties(x, event.country, self.nat.get(x), a) for x, a in zip(pool, notable)]
        f["wd_host_tie"] = [t[0] for t in ties]
        f["affinity_tie"] = [t[1] for t in ties]
        f["won_eliminator"] = [self.notes.won_eliminator(x, b, cutoff) for x, b in zip(pool, st["bout_id"])]
        # batch-3 data (PROMO_FIGHTER_FEATURES): bonuses, follower counts, contract status - all dated before the cutoff
        pr = [self.promo.features(x, cutoff, k, b) for x, k, b in zip(pool, n, st["bout_id"])]
        for i, c in enumerate(("bonus_career", "bonus_2y", "bonus_per_fight", "bonus_last")):
            f[c] = [p[i] for p in pr]
        f["followers_log"] = [self.followers.log_followers(x, cutoff, a) for x, a in zip(pool, notable)]
        cs = [self.contracts.at(x, cutoff, d) for x, d in zip(pool, st["date"])]
        for i, c in enumerate(("contract_last_fight", "contract_resigned", "contract_free_agent")):
            f[c] = [p[i] for p in cs]
        # host country. An UNKNOWN nationality counts as "not from the host country" (0), never NaN: which fighters
        # have a stored nationality depends on later data (ESPN athlete flags of later cards, later rankings, Sherdog
        # lookups of currently active fighters), so a missing-value signal would leak future careers into the
        # backtest (historically, fighters with a known nationality headline 2-3x as often as those without).
        if event.country:
            f["host_match"] = [1.0 if self.nat.get(x) == event.country else 0.0 for x in pool]
        else:
            f["host_match"] = math.nan
        f["nationality"] = [self.nat.get(x) for x in pool]
        ev_region = country_region(event.country)
        regions = [country_region(self.nat.get(x)) for x in pool]
        if ev_region:
            f["region_match"] = [1.0 if r and r == ev_region else 0.0 for r in regions]
        else:
            f["region_match"] = math.nan
        # Gulf events (Abu Dhabi, Riyadh, Doha) have consistently featured fighters from Russia / the Caucasus / Central Asia
        f["cis_at_gulf_event"] = [1.0 if r == "CIS & Caucasus" else 0.0 for r in regions] \
            if ev_region == "Middle East & North Africa" else 0.0
        # bookings
        if bookings is None:
            bookings = self.booking_proxy(event, cutoff)
        ev_date = pd.Timestamp(event.date)
        f["booked"] = [1.0 if x in bookings else 0.0 for x in pool]
        f["booked_gap_days"] = [abs((pd.Timestamp(bookings[x]["date"]) - ev_date).days) if x in bookings and bookings[x].get("date")
                                else math.nan for x in pool]
        f["is_womens"] = f["division"].isin(WOMEN_DIVISIONS).astype(float)
        # rumour/report signal: linked in the event's Wikipedia article at the cutoff (numbered events only)
        if article is None or article.get("mentioned") is None:
            f["art_mentioned"] = math.nan
        else:
            men = article.get("mentioned") or set()
            f["art_mentioned"] = [1.0 if x in men else 0.0 for x in pool]
        # roster at the cutoff: no longer listed (retired / released) and recent injury / withdrawal notes
        ro = self.roster.at(cutoff)
        if ro is None:
            f["roster_off"] = math.nan
            f["recent_setback"] = math.nan
        else:
            listed, setbacks, has_status = ro
            f["roster_off"] = [0.0 if x in listed else 1.0 for x in pool]
            if has_status:
                lo = (pd.Timestamp(cutoff) - pd.Timedelta(days=SETBACK_DAYS)).strftime("%Y-%m-%d")
                f["recent_setback"] = [1.0 if lo <= setbacks.get(x, "") < cutoff else 0.0 for x in pool]
            else:
                f["recent_setback"] = math.nan
        if not article or not article.get("article", True):
            f["art_on_card"] = math.nan
        else:
            on_card = article.get("card") or set()
            f["art_on_card"] = [1.0 if x in on_card else 0.0 for x in pool]
        return f

    def booking_proxy(self, event: EventSpec, cutoff: str) -> dict[str, dict]:
        """Backtest stand-in for 'announced bookings': the fighter's real bout on ANOTHER card dated between the
        cutoff and the target event + BOOKING_WINDOW_AFTER days. The target event's own card is never used."""
        # Only bouts that would realistically already be announced at the cutoff: cards within the next
        # BOOKING_KNOWN_DAYS days (UFC cards are typically built 6-10 weeks out).
        end = min(pd.Timestamp(event.date) + pd.Timedelta(days=BOOKING_WINDOW_AFTER),
                  pd.Timestamp(cutoff) + pd.Timedelta(days=BOOKING_KNOWN_DAYS)).strftime("%Y-%m-%d")
        rows = self.history.fights_between(cutoff, end)
        if event.event_id:
            rows = rows[rows["event_id"] != event.event_id]
        out: dict[str, dict] = {}
        ev_date = pd.Timestamp(event.date)
        for r in rows.itertuples(index=False):
            cur = out.get(r.fighter_id)
            if cur is None or abs((pd.Timestamp(r.date) - ev_date).days) < abs((pd.Timestamp(cur["date"]) - ev_date).days):
                out[r.fighter_id] = {"date": r.date, "event": r.event_name, "opponent_id": r.opp_id, "source": "realized bout (backtest proxy)"}
        return out

    # ================================================================ pair frame
    def pair_frame(self, ff: pd.DataFrame, pairs: np.ndarray, event: EventSpec, cutoff: str,
                   horizon_days: float, retrieval_scores: np.ndarray | None = None) -> pd.DataFrame:
        """Matchup features for index pairs (rows of ``ff``).

        ``retrieval_scores``: stage-A scores of the ``ff`` rows; converted to scale-free ranks
        (overall and within division) so that years scored by different stage-A models are comparable.
        """
        a, b = pairs[:, 0], pairs[:, 1]
        A = ff.iloc[a].reset_index()
        B = ff.iloc[b].reset_index()
        P: dict[str, np.ndarray] = {}   # built column-wise, converted to a DataFrame once at the end
        P["fighter1_id"] = A["fighter_id"].to_numpy()
        P["fighter2_id"] = B["fighter_id"].to_numpy()
        for c in PAIR_SYMMETRIC:
            x, y = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
            P[f"{c}_max"] = np.fmax(x, y)
            P[f"{c}_min"] = np.fmin(x, y)
        if retrieval_scores is not None:
            sc = pd.Series(np.asarray(retrieval_scores, dtype=float), index=np.arange(len(ff)))
            r_all = sc.rank(ascending=False, method="min").to_numpy()
            r_div = sc.groupby(ff["division"].to_numpy()).rank(ascending=False, method="min").to_numpy()
            ra, rb = r_all[a], r_all[b]
            da, db_ = r_div[a], r_div[b]
        else:
            ra = rb = da = db_ = np.full(len(pairs), np.nan)
        P["retrieval_rank_best"] = np.fmin(ra, rb)
        P["retrieval_rank_worst"] = np.fmax(ra, rb)
        P["retrieval_divrank_best"] = np.fmin(da, db_)
        P["retrieval_divrank_worst"] = np.fmax(da, db_)
        lay_a = A["days_since_last"].to_numpy(dtype=float) + float(horizon_days)
        lay_b = B["days_since_last"].to_numpy(dtype=float) + float(horizon_days)
        P["layoff_at_event_max"] = np.fmax(lay_a, lay_b)
        P["layoff_at_event_min"] = np.fmin(lay_a, lay_b)
        # typical turnaround windows (non-linear: booked again 4-10 months after the last fight; very long
        # layoffs usually mean injury/inactivity, very short ones are rare quick turnarounds)
        both = np.vstack([lay_a, lay_b])
        P["n_layoff_ideal"] = ((both >= 120) & (both <= 320)).sum(axis=0).astype(float)
        P["n_layoff_short"] = (both < 90).sum(axis=0).astype(float)
        P["n_layoff_long"] = (both > 450).sum(axis=0).astype(float)
        P["n_layoff_very_long"] = (both > 730).sum(axis=0).astype(float)
        P["rank_gap"] = np.abs(A["rank_eff"].to_numpy(dtype=float) - B["rank_eff"].to_numpy(dtype=float))
        P["elo_rank_gap"] = np.abs(A["elo_rank_div"].to_numpy(dtype=float) - B["elo_rank_div"].to_numpy(dtype=float))
        ea, eb = A["elo"].to_numpy(dtype=float), B["elo"].to_numpy(dtype=float)
        P["elo_sum"] = ea + eb
        P["elo_absdiff"] = np.abs(ea - eb)
        P["win_prob_fav"] = np.maximum(win_probability(ea, eb), win_probability(eb, ea))
        P["rank_eff_best"] = P["rank_eff_min"]
        P["rank_eff_worst"] = P["rank_eff_max"]
        ro_a, ro_b = A["rank_official"].to_numpy(dtype=float), B["rank_official"].to_numpy(dtype=float)
        P["rank_official_best"] = np.fmin(ro_a, ro_b)
        P["rank_official_worst"] = np.fmax(ro_a, ro_b)
        P["both_ranked"] = np.where(np.isnan(A["ranked"].to_numpy(dtype=float)), np.nan,
                                    (A["ranked"].to_numpy(dtype=float) * B["ranked"].to_numpy(dtype=float)))
        div_a, div_b = A["division"].to_numpy(dtype=object), B["division"].to_numpy(dtype=object)
        ca, cb = A["is_champion"].to_numpy(), B["is_champion"].to_numpy()
        ia, ib = A["is_interim"].to_numpy(), B["is_interim"].to_numpy()
        cda, cdb = A["champ_division"].to_numpy(dtype=object), B["champ_division"].to_numpy(dtype=object)
        pair_div = np.where((ca + ia) > 0, cda, np.where((cb + ib) > 0, cdb, div_a))
        P["division"] = pair_div
        P["same_division"] = (div_a == div_b).astype(float)
        idx_a = np.array([DIVISION_INDEX.get(d, np.nan) if isinstance(d, str) else np.nan for d in div_a], dtype=float)
        idx_b = np.array([DIVISION_INDEX.get(d, np.nan) if isinstance(d, str) else np.nan for d in div_b], dtype=float)
        P["division_gap"] = np.abs(idx_a - idx_b)
        title_a = ((ca + ia) > 0) & ((div_b == cda) | ((cb + ib) > 0))
        title_b = ((cb + ib) > 0) & ((div_a == cdb) | ((ca + ia) > 0))
        P["is_title_fight"] = (title_a | title_b).astype(float)
        P["is_unification"] = (((ca > 0) & (ib > 0) & (cda == B["champ_division"].to_numpy(dtype=object))) |
                               ((cb > 0) & (ia > 0) & (cdb == A["champ_division"].to_numpy(dtype=object)))).astype(float)
        P["champions_in_pair"] = (ca + cb).astype(float)
        P["interims_in_pair"] = (ia + ib).astype(float)
        P["champ_superfight"] = (((ca + ia) > 0) & ((cb + ib) > 0) & (cda != cdb)).astype(float)
        P["former_champions_in_pair"] = (A["former_champion"].to_numpy() + B["former_champion"].to_numpy()).astype(float)
        P["defenses_max"] = np.fmax(A["reign_defenses"].to_numpy(dtype=float), B["reign_defenses"].to_numpy(dtype=float))
        # contender queue: position among available (not booked) non-champions of the pair division by rank_eff, elo
        queue = self._queues(ff)
        qa = np.array([queue.get((d, fid), np.nan) for d, fid in zip(pair_div, A["fighter_id"])], dtype=float)
        qb = np.array([queue.get((d, fid), np.nan) for d, fid in zip(pair_div, B["fighter_id"])], dtype=float)
        P["queue_best"] = np.fmin(qa, qb)
        P["queue_worst"] = np.fmax(qa, qb)
        P["challenger_queue_pos"] = np.where(P["is_title_fight"] > 0, np.where((ca + ia) > 0, qb, qa), np.nan)
        hm_a, hm_b = A["host_match"].to_numpy(dtype=float), B["host_match"].to_numpy(dtype=float)
        both_nan = np.isnan(hm_a) & np.isnan(hm_b)
        P["host_match_count"] = np.where(both_nan, np.nan, np.nansum(np.vstack([hm_a, hm_b]), axis=0))
        rm_a, rm_b = A["region_match"].to_numpy(dtype=float), B["region_match"].to_numpy(dtype=float)
        P["region_match_count"] = np.where(np.isnan(rm_a) & np.isnan(rm_b), np.nan, np.nansum(np.vstack([rm_a, rm_b]), axis=0))
        P["cis_at_gulf_count"] = np.nansum(np.vstack([A["cis_at_gulf_event"].to_numpy(dtype=float),
                                                      B["cis_at_gulf_event"].to_numpy(dtype=float)]), axis=0)
        bk_a, bk_b = A["booked"].to_numpy(dtype=float), B["booked"].to_numpy(dtype=float)
        P["booked_any"] = np.fmax(bk_a, bk_b)
        P["booked_both"] = bk_a * bk_b
        P["booked_gap_min"] = np.fmin(A["booked_gap_days"].to_numpy(dtype=float), B["booked_gap_days"].to_numpy(dtype=float))
        P["both_won_last"] = A["last_won"].to_numpy(dtype=float) * B["last_won"].to_numpy(dtype=float)
        for c in ("last_win_vs_ranked", "last_win_vs_top5", "last_main_win", "art_mentioned", "art_on_card",
                  "roster_off", "recent_setback"):
            xa, xb = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
            P[f"{c}_count"] = np.where(np.isnan(xa) & np.isnan(xb), np.nan, np.nansum(np.vstack([xa, xb]), axis=0))
        P["challenger_earned"] = np.where(P["is_title_fight"] > 0,
                                          np.fmax(np.where((ca + ia) > 0, np.nan, A["last_win_vs_top5"].to_numpy(dtype=float)),
                                                  np.where((cb + ib) > 0, np.nan, B["last_win_vs_top5"].to_numpy(dtype=float))),
                                          np.nan)
        P["art_mention_x_numbered"] = np.nan_to_num(P["art_mentioned_count"], nan=0.0) * float(event.event_type == "numbered")
        P["any_last_main"] = np.fmax(A["last_was_main"].to_numpy(dtype=float), B["last_was_main"].to_numpy(dtype=float))
        P["any_unavailable_note"] = np.fmax(A["rank_unavailable_note"].to_numpy(dtype=float), B["rank_unavailable_note"].to_numpy(dtype=float))
        P["any_next_fight_listed"] = np.fmax(A["rank_next_fight_listed"].to_numpy(dtype=float), B["rank_next_fight_listed"].to_numpy(dtype=float))
        P["any_womens"] = np.fmax(A["is_womens"].to_numpy(dtype=float), B["is_womens"].to_numpy(dtype=float))
        P.update(next_fight_pair_features(ff, A, B))
        # all-language popularity, regional ties, title-eliminator winners (WIKI_PAIR_FEATURES)
        for c in ("pv_all_3m", "pv_intl_3m", "pv_local_3m"):
            x, y = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
            P[f"{c}_max"] = np.fmax(x, y)
            P[f"{c}_min"] = np.fmin(x, y)
        for c in ("wd_host_tie", "affinity_tie", "won_eliminator"):
            xa, xb = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
            P[f"{c}_count"] = np.where(np.isnan(xa) & np.isnan(xb), np.nan, np.nansum(np.vstack([xa, xb]), axis=0))
        P["eliminator_x_title"] = np.nan_to_num(P["won_eliminator_count"], nan=0.0) * P["is_title_fight"]
        P["affinity_x_nonus"] = np.nan_to_num(P["affinity_tie_count"], nan=0.0) * float(
            bool(event.country) and event.country != "United States")
        # batch-3 data (PROMO_PAIR_GROUPS)
        for c in ("bonus_career", "bonus_2y"):
            x, y = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
            P[f"{c}_max"] = np.fmax(x, y)
            P[f"{c}_sum"] = x + y
        P["bonus_per_fight_max"] = np.fmax(A["bonus_per_fight"].to_numpy(dtype=float), B["bonus_per_fight"].to_numpy(dtype=float))
        for c in ("bonus_last", "contract_last_fight", "contract_resigned", "contract_free_agent"):
            xa, xb = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
            P[f"{c}_count"] = np.where(np.isnan(xa) & np.isnan(xb), np.nan, np.nansum(np.vstack([xa, xb]), axis=0))
        P["bonus2y_x_numbered"] = np.nan_to_num(P["bonus_2y_max"], nan=0.0) * float(event.event_type == "numbered")
        x, y = A["followers_log"].to_numpy(dtype=float), B["followers_log"].to_numpy(dtype=float)
        P["followers_log_max"] = np.fmax(x, y)
        P["followers_log_min"] = np.fmin(x, y)
        P["followers_x_numbered"] = np.nan_to_num(P["followers_log_max"], nan=0.0) * float(event.event_type == "numbered")
        cap = self.venues.capacity(event.event_id)
        capc = 0.0 if math.isnan(cap) or cap <= 0 else math.log10(cap) - VENUE_CAP_CENTER
        P["venue_cap_x_rankbest"] = np.nan_to_num(P["rank_eff_best"], nan=UNRANKED) * capc
        P["venue_cap_x_mains"] = np.nan_to_num(P["numbered_mains_max"], nan=0.0) * capc
        P["venue_cap_x_title"] = P["is_title_fight"] * capc
        P["venue_cap_x_pv"] = np.nan_to_num(P["pv_3m_max"], nan=0.0) * capc
        # rematch features (+ pairings booked before that fell through: booking_notes)
        n_meet, days_meet, inconcl, meet_title = [], [], [], []
        canc, canc_main, canc_days = [], [], []
        known_notes = self.notes.known(cutoff)
        tcut = pd.Timestamp(cutoff)
        for fa, fb_ in zip(P["fighter1_id"], P["fighter2_id"]):
            ms = [m for m in self.meetings.get(frozenset((fa, fb_)), []) if m[0] < cutoff]
            if known_notes:
                cd, cm = self.notes.cancelled(fa, fb_, cutoff, since=max(ms)[0] if ms else None)
                canc.append(0.0 if math.isnan(cd) else 1.0)
                canc_main.append(cm)
                canc_days.append(cd)
            else:
                canc.append(np.nan)
                canc_main.append(np.nan)
                canc_days.append(np.nan)
            n_meet.append(float(len(ms)))
            if ms:
                last = max(ms)
                days_meet.append(float((tcut - pd.Timestamp(last[0])).days))
                inconcl.append(1.0 if last[1] in ("nc", "draw") or last[2] in ("DEC_S", "DEC_M", "OVERTURNED", "CNC", "DQ") else 0.0)
                meet_title.append(float(last[3]))
            else:
                days_meet.append(np.nan)
                inconcl.append(0.0)
                meet_title.append(0.0)
        P["pair_cancelled"] = np.array(canc, dtype=float)
        P["pair_cancelled_main"] = np.array(canc_main, dtype=float)
        P["pair_cancel_days"] = np.array(canc_days, dtype=float)
        P["prior_meetings"] = np.array(n_meet, dtype=float)
        P["days_since_meeting"] = np.array(days_meet, dtype=float)
        P["last_meeting_inconclusive"] = np.array(inconcl, dtype=float)
        P["last_meeting_title"] = np.array(meet_title, dtype=float)
        # division rotation (strictly before the cutoff)
        import bisect as _b
        tcut = pd.Timestamp(cutoff)
        c180 = (tcut - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
        div_cache: dict = {}
        for d in set(x for x in pair_div if isinstance(x, str)):
            md = self.div_main_dates.get(d, [])
            td = self.div_title_dates.get(d, [])
            i_cut = _b.bisect_left(md, cutoff)
            j_cut = _b.bisect_left(td, cutoff)
            div_cache[d] = (
                float(i_cut - _b.bisect_left(md, c180)),
                float((tcut - pd.Timestamp(md[i_cut - 1])).days) if i_cut else np.nan,
                float((tcut - pd.Timestamp(td[j_cut - 1])).days) if j_cut else np.nan,
            )
        nanrow = (np.nan, np.nan, np.nan)
        P["div_mains_180d"] = np.array([div_cache.get(d, nanrow)[0] for d in pair_div], dtype=float)
        P["div_days_since_main"] = np.array([div_cache.get(d, nanrow)[1] for d in pair_div], dtype=float)
        P["div_days_since_title"] = np.array([div_cache.get(d, nanrow)[2] for d in pair_div], dtype=float)
        # event context and division indicators
        et = event.event_type
        ones = np.ones(len(pairs))
        P["is_numbered"] = ones * float(et == "numbered")
        P["is_fight_night"] = ones * float(et == "fight_night")
        P["is_tuf_finale"] = ones * float(et == "tuf_finale")
        P["is_special"] = ones * float(et == "special")
        P["event_country_known"] = ones * float(bool(event.country))
        P["days_ahead"] = ones * float(horizon_days)
        for d in DIVISIONS:
            P[f"div_{d}"] = (pair_div == d).astype(float)
        # explicit interactions (lets linear models express event-type-specific booking logic)
        P["title_x_numbered"] = P["is_title_fight"] * P["is_numbered"]
        P["title_x_fn"] = P["is_title_fight"] * P["is_fight_night"]
        hm = np.nan_to_num(P["host_match_count"], nan=0.0)
        P["host_x_fn"] = hm * (1 - P["is_numbered"])
        P["host_x_numbered"] = hm * P["is_numbered"]
        P["rankbest_x_numbered"] = P["rank_eff_best"] * P["is_numbered"]
        P["pvmax_x_numbered"] = np.nan_to_num(P["pv_3m_max"], nan=0.0) * P["is_numbered"]
        P["mains_x_numbered"] = P["numbered_mains_max"] * P["is_numbered"]
        # UFC Apex (Las Vegas Fight Nights): smaller shows, lower-profile headliners
        apex = ones * float(is_apex_event(event))
        P["apex_event"] = apex
        P["apex_x_rankbest"] = np.nan_to_num(P["rank_eff_best"], nan=20.0) * apex
        P["apex_x_mains"] = np.nan_to_num(P["main_events_max"], nan=0.0) * apex
        P["apex_x_title"] = P["is_title_fight"] * apex
        return pd.DataFrame(P)

    @staticmethod
    def _queues(ff: pd.DataFrame) -> dict[tuple[str, str], float]:
        q: dict[tuple[str, str], float] = {}
        avail = ff[(ff["is_champion"] == 0) & (ff["is_interim"] == 0) & (ff["booked"] == 0)]
        for d, g in avail.groupby("division"):
            order = g.sort_values(["rank_eff", "elo"], ascending=[True, False]).index
            for i, fid in enumerate(order):
                q[(d, fid)] = float(i + 1)
        return q


NEXT_FIGHT_PAIR_FEATURES = ["nf_this_mutual", "nf_this_count", "nf_other_count", "nf_mutual_other", "nf_mutual_unresolved",
                            "nf_this_rule_top"]


def next_fight_status(snap, event: EventSpec, cutoff: str, resolver) -> dict[str, tuple[str | None, str | None]]:
    """fighter -> (status, listed opponent id) from the rankings 'next fight' column of the snapshot in force.

    status: 'this' (listed for the target event), 'other' (for a different, still upcoming event - likely
    unavailable), 'unresolved' (an event the text cannot be tied to without guessing), None (outdated listing of an
    event before the cutoff). Numbered codes are compared by number, so they never need guessing; a non-numbered
    code is always a different card than a numbered target (and vice versa)."""
    from .next_fight import code_key

    out: dict[str, tuple[str | None, str | None]] = {}
    if snap is None or not snap.next_fight:
        return out
    target_num = N_event_number(event.name) if event.event_type == "numbered" else None
    target_key = code_key(event.name)
    for fid, text in snap.next_fight.items():
        ev_id = snap.next_fight_event.get(fid)
        num = N_event_number(text)
        ev_date = resolver.date_of(ev_id) if (resolver is not None and ev_id) else None
        if ev_id is not None and event.event_id is not None and ev_id == event.event_id:
            status = "this"
        elif ev_date is not None and ev_date < cutoff:
            status = None                          # stale: that card already took place before the cutoff
        elif num is not None:
            status = "this" if target_num is not None and num == target_num else "other"
        elif ev_id is not None:
            status = "other"
        elif target_key and any(ch.isdigit() for ch in target_key) and code_key(text) == target_key:
            status = "this"                        # e.g. a hypothetical / not-yet-linked card named like the code
        elif event.event_type == "numbered":
            status = "other"                       # a Fight Night / named card is never the numbered target
        else:
            status = "unresolved"
        out[fid] = (status, snap.next_fight_opponent.get(fid))
    return out


def N_event_number(text: str | None) -> int | None:
    from ..ingest.normalize import event_number, strip_headliners

    return event_number(strip_headliners(text or ""))


def next_fight_pair_features(ff: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pair features from the rankings 'next fight' columns (see ``next_fight_status``)."""
    n = len(A)
    if "nf_listed_this" not in ff.columns or ff["nf_listed_this"].isna().all():     # no rankings snapshot
        return {c: np.full(n, np.nan) for c in NEXT_FIGHT_PAIR_FEATURES}
    sa, sb = A["nf_status"].to_numpy(dtype=object), B["nf_status"].to_numpy(dtype=object)
    oa, ob = A["nf_opponent"].to_numpy(dtype=object), B["nf_opponent"].to_numpy(dtype=object)
    ida, idb = A["fighter_id"].to_numpy(dtype=object), B["fighter_id"].to_numpy(dtype=object)
    a_lists_b = np.array([x is not None and x == y for x, y in zip(oa, idb)])
    b_lists_a = np.array([x is not None and x == y for x, y in zip(ob, ida)])

    def mutual(status: str) -> np.ndarray:
        return ((a_lists_b & (sa == status)) | (b_lists_a & (sb == status))).astype(float)

    out = {
        "nf_this_mutual": mutual("this"),
        "nf_this_count": ((sa == "this").astype(float) + (sb == "this").astype(float)),
        "nf_other_count": ((sa == "other").astype(float) + (sb == "other").astype(float)),
        "nf_mutual_other": mutual("other"),
        "nf_mutual_unresolved": mutual("unresolved"),
    }
    top = best_listed_pair(ff)
    out["nf_this_rule_top"] = np.array([float(top is not None and frozenset((x, y)) == top) for x, y in zip(ida, idb)])
    return out


def best_listed_pair(ff: pd.DataFrame) -> frozenset | None:
    """The best-ranked pairing listed for the target event (rank 0 = champion, unranked = UNRANKED): the review's
    'trivial rule' (the best-ranked bout listed for an event is usually its main event)."""
    if "nf_status" not in ff.columns:
        return None
    rank = ff["rank_eff"].to_dict() if "rank_eff" in ff.columns else {}
    best, key = None, None
    for fid, st, opp in zip(ff.index, ff["nf_status"], ff["nf_opponent"]):
        if st != "this" or not isinstance(opp, str):
            continue
        ra, rb = rank.get(fid, UNRANKED), rank.get(opp, UNRANKED)
        ra = UNRANKED if ra is None or (isinstance(ra, float) and math.isnan(ra)) else ra
        rb = UNRANKED if rb is None or (isinstance(rb, float) and math.isnan(rb)) else rb
        k = (min(ra, rb), max(ra, rb), min(fid, opp), max(fid, opp))
        if key is None or k < key:
            best, key = frozenset((fid, opp)), k
    return best


def listed_pairs(ff: pd.DataFrame) -> list[tuple[int, int]]:
    """Row-index pairs of ``ff`` listed against each other for the target event (or for a card that cannot be
    resolved and could be it) - always added to the candidate set."""
    if "nf_status" not in ff.columns:
        return []
    pos = {fid: i for i, fid in enumerate(ff.index)}
    out = set()
    for fid, st, opp in zip(ff.index, ff["nf_status"], ff["nf_opponent"]):
        if st in ("this", "unresolved") and isinstance(opp, str) and opp in pos and opp != fid:
            i, j = pos[fid], pos[opp]
            out.add((min(i, j), max(i, j)))
    return sorted(out)


PAIR_META_COLS = ["fighter1_id", "fighter2_id", "division"]
SETBACK_DAYS = 120   # an injury / withdrawal note this recent counts as a setback


def is_apex_event(event: EventSpec) -> bool:
    """Fight Night in Las Vegas - since mid-2020 these are held at the UFC Apex (venue is not recorded for past
    events, the city is)."""
    return event.event_type == "fight_night" and (event.city or "").strip().lower() == "las vegas"


def article_for_features(article: dict | None) -> tuple[dict | None, bool]:
    """(article state usable as features, announced?). When the article already states the main event, the
    'mentioned' signal would reveal the answer, so it is withheld (NaN); the undercard exclusion stays."""
    if not article:
        return None, False
    if article.get("main"):
        return {**article, "mentioned": None}, True
    return article, False


def pair_feature_columns(P: pd.DataFrame) -> list[str]:
    return [c for c in P.columns if c not in PAIR_META_COLS]


STAGE_A_EVENT_COLS = ["is_numbered", "is_fight_night", "days_ahead"]


def stage_a_matrix(ff: pd.DataFrame, event: EventSpec, horizon_days: float) -> pd.DataFrame:
    """Fighter-level design matrix for the retrieval model."""
    X = ff[FIGHTER_FEATURES].astype(float).copy()
    X["is_numbered"] = float(event.event_type == "numbered")
    X["is_fight_night"] = float(event.event_type == "fight_night")
    X["days_ahead"] = float(horizon_days)
    X["champ_x_numbered"] = (X["is_champion"] + X["is_interim"]) * X["is_numbered"]
    X["host_x_fn"] = X["host_match"].fillna(0) * (1 - X["is_numbered"])
    X["mains_x_numbered"] = X["numbered_mains"] * X["is_numbered"]
    return X
