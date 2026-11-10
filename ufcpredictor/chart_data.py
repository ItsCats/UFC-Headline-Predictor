"""Datasets for the Insights "Make Your Own Chart" builder.

Three tidy tables, one row per **fighter**, per **fight** and per **event**, with plain-English field labels and
descriptions, written as compact column arrays so the browser can chart any field against any other:

* fighters - career rates (strikes, takedowns, accuracy, defence...), record, finishes, Elo, physical attributes,
  ranking / roster status. Rates use the fights with UFCStats statistics, like the fighter pages.
* fights   - every UFC bout: division, year, method, round, duration, strike / takedown totals, Elo gap, upset,
  age / reach / height gaps, venue facts.
* events   - every event: finish rate, average fight length, method shares, title fights, venue facts.

Everything is descriptive history (no model predictions), computed from the same tables as the Insights tabs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from . import db

DATASETS = ("fighters", "fights", "events", "countries", "divisions", "years", "rounds", "venues", "referees",
            "withdrawals")


def _f(key, label, kind="number", fmt="dec2", group="", desc="", unit=None, order=None) -> dict[str, Any]:
    out = {"key": key, "label": label, "type": kind, "fmt": fmt, "group": group, "description": desc}
    if unit:
        out["unit"] = unit
    if order:
        out["order"] = order      # natural order of a category (time windows, card slots...)
    return out


# --------------------------------------------------------------------------- field catalogues
FIGHTER_FIELDS = [
    _f("division", "Division", "category", group="Profile", desc="Weight class of the fighter's latest UFC bout."),
    _f("nationality", "Country", "category", group="Profile", desc="Nationality (Wikipedia / UFC sources)."),
    _f("region", "Region", "category", group="Profile", desc="World region of the fighter's country."),
    _f("stance", "Stance", "category", group="Profile", desc="Orthodox, southpaw or switch (UFCStats)."),
    _f("status", "Roster status", "category", group="Profile",
       desc="Active (on the current UFC roster), not on the roster (retired / released), or inactive."),
    _f("age", "Age (now)", fmt="dec1", group="Physical", unit="years", desc="Current age from date of birth."),
    _f("age_debut", "Age at UFC debut", fmt="dec1", group="Physical", unit="years"),
    _f("height", "Height", fmt="dec1", group="Physical", unit="in"),
    _f("reach", "Reach", fmt="dec1", group="Physical", unit="in"),
    _f("ape_index", "Reach minus height", fmt="dec1", group="Physical", unit="in",
       desc="Positive = longer arms than height (the 'ape index')."),
    _f("fights", "UFC fights", fmt="int", group="Record"),
    _f("wins", "UFC wins", fmt="int", group="Record"),
    _f("losses", "UFC losses", fmt="int", group="Record"),
    _f("win_rate", "Win rate", fmt="pct", group="Record", desc="Wins / (wins + losses + draws)."),
    _f("finish_rate", "Finish rate (of wins)", fmt="pct", group="Record", desc="Share of wins by KO/TKO or submission."),
    _f("ko_wins", "KO/TKO wins", fmt="int", group="Record"),
    _f("sub_wins", "Submission wins", fmt="int", group="Record"),
    _f("dec_wins", "Decision wins", fmt="int", group="Record"),
    _f("ko_rate", "KO/TKO wins per fight", fmt="pct", group="Record"),
    _f("sub_rate", "Submission wins per fight", fmt="pct", group="Record"),
    _f("been_finished_rate", "Losses by stoppage per fight", fmt="pct", group="Record",
       desc="Share of fights the fighter lost by KO/TKO or submission (durability)."),
    _f("title_fights", "Title fights", fmt="int", group="Record"),
    _f("main_events", "Main events", fmt="int", group="Record"),
    _f("win_streak", "Current win streak", fmt="int", group="Record"),
    _f("debut_year", "Year of UFC debut", fmt="year", group="Career"),
    _f("last_year", "Year of last UFC fight", fmt="year", group="Career"),
    _f("years_active", "Years in the UFC", fmt="dec1", group="Career", desc="Debut to latest UFC fight."),
    _f("days_since_last", "Days since last fight", fmt="int", group="Career"),
    _f("avg_fight_min", "Average fight length", fmt="dec1", group="Career", unit="min"),
    _f("elo", "Elo rating (now)", fmt="int", group="Rating", desc="Rating after the latest UFC bout."),
    _f("elo_peak", "Peak Elo rating", fmt="int", group="Rating"),
    _f("rank", "Official rank", fmt="int", group="Rating", desc="Current UFC division rank (champion = 0)."),
    _f("slpm", "Significant strikes landed per minute", group="Striking", desc="SLpM."),
    _f("sapm", "Significant strikes absorbed per minute", group="Striking", desc="SApM."),
    _f("strike_diff", "Strike differential per minute", group="Striking", desc="SLpM minus SApM."),
    _f("sig_acc", "Striking accuracy", fmt="pct", group="Striking", desc="Significant strikes landed / attempted."),
    _f("sig_def", "Striking defence", fmt="pct", group="Striking", desc="Share of opponents' significant strikes avoided."),
    _f("kd_per_15", "Knockdowns per 15 min", group="Striking"),
    _f("head_share", "Head strikes share", fmt="pct", group="Striking"),
    _f("body_share", "Body strikes share", fmt="pct", group="Striking"),
    _f("leg_share", "Leg strikes share", fmt="pct", group="Striking"),
    _f("td_per_15", "Takedowns landed per 15 min", group="Grappling"),
    _f("td_acc", "Takedown accuracy", fmt="pct", group="Grappling"),
    _f("td_def", "Takedown defence", fmt="pct", group="Grappling"),
    _f("sub_att_per_15", "Submission attempts per 15 min", group="Grappling"),
    _f("ctrl_share", "Control time share", fmt="pct", group="Grappling",
       desc="Share of fight time spent in control (on top / against the fence)."),
]

FIGHT_FIELDS = [
    _f("year", "Year", fmt="year", group="When & where"),
    _f("division", "Division", "category", group="When & where"),
    _f("event_type", "Event type", "category", group="When & where", desc="Numbered (pay-per-view) or Fight Night."),
    _f("city", "Host city", "category", group="When & where", desc="The UFC Apex is listed separately from Las Vegas arenas."),
    _f("country", "Country", "category", group="When & where"),
    _f("region", "Region", "category", group="When & where"),
    _f("apex", "At the UFC Apex", "category", group="When & where", desc="Small-cage Las Vegas studio events."),
    _f("elevation", "Venue altitude", fmt="int", group="When & where", unit="m", desc="Known for main host cities only."),
    _f("card_slot", "Card position", "category", group="Fight", desc="Main event, co-main or other.",
       order=["Main event", "Co-main event", "Other"]),
    _f("title_fight", "Title fight", "category", group="Fight"),
    _f("scheduled_rounds", "Scheduled rounds", fmt="int", group="Fight"),
    _f("method", "How it ended", "category", group="Result", desc="KO/TKO, submission, decision, other."),
    _f("end_round", "Round it ended", fmt="int", group="Result"),
    _f("duration_min", "Fight length", fmt="dec1", group="Result", unit="min"),
    _f("finish", "Ended inside the distance", fmt="pct", group="Result", desc="1 = finished, 0 = went the distance."),
    _f("split_decision", "Split or majority decision", fmt="pct", group="Result", desc="1 = split/majority, 0 = otherwise."),
    _f("upset", "Upset (lower Elo won)", fmt="pct", group="Result", desc="1 = the lower-rated fighter won."),
    _f("sig_total", "Significant strikes landed (both)", fmt="int", group="Action"),
    _f("sig_per_min", "Significant strikes per minute (both)", group="Action"),
    _f("td_total", "Takedowns landed (both)", fmt="int", group="Action"),
    _f("kd_total", "Knockdowns (both)", fmt="int", group="Action"),
    _f("sub_att_total", "Submission attempts (both)", fmt="int", group="Action"),
    _f("elo_gap", "Elo gap", fmt="int", group="Matchup", desc="Absolute rating difference before the fight."),
    _f("elo_avg", "Average Elo of the two fighters", fmt="int", group="Matchup"),
    _f("winner_elo_edge", "Winner's Elo edge", fmt="int", group="Matchup",
       desc="Winner's pre-fight Elo minus the loser's (negative = upset)."),
    _f("age_gap", "Age gap", fmt="dec1", group="Matchup", unit="years"),
    _f("winner_age_edge", "Winner's age edge", fmt="dec1", group="Matchup", unit="years",
       desc="Winner's age minus the loser's (negative = the younger fighter won)."),
    _f("reach_gap", "Reach gap", fmt="dec1", group="Matchup", unit="in"),
    _f("winner_reach_edge", "Winner's reach edge", fmt="dec1", group="Matchup", unit="in"),
    _f("height_gap", "Height gap", fmt="dec1", group="Matchup", unit="in"),
    _f("experience_total", "UFC fights before (both)", fmt="int", group="Matchup"),
    _f("avg_age", "Average age of the two fighters", fmt="dec1", group="Matchup", unit="years"),
]

EVENT_FIELDS = [
    _f("year", "Year", fmt="year", group="Event"),
    _f("event_type", "Event type", "category", group="Event"),
    _f("country", "Country", "category", group="Event"),
    _f("region", "Region", "category", group="Event"),
    _f("apex", "At the UFC Apex", "category", group="Event"),
    _f("elevation", "Venue altitude", fmt="int", group="Event", unit="m"),
    _f("bouts", "Fights on the card", fmt="int", group="Card"),
    _f("ko_count", "Knockouts", fmt="int", group="Totals"),
    _f("sub_count", "Submissions", fmt="int", group="Totals"),
    _f("dec_count", "Decisions", fmt="int", group="Totals"),
    _f("finishes", "Finishes", fmt="int", group="Totals"),
    _f("title_fights", "Title fights", fmt="int", group="Card"),
    _f("finish_rate", "Finish rate", fmt="pct", group="Results"),
    _f("ko_share", "KO/TKO share", fmt="pct", group="Results"),
    _f("sub_share", "Submission share", fmt="pct", group="Results"),
    _f("dec_share", "Decision share", fmt="pct", group="Results"),
    _f("avg_fight_min", "Average fight length", fmt="dec1", group="Results", unit="min"),
    _f("upset_rate", "Upset rate", fmt="pct", group="Results", desc="Share of fights won by the lower-rated fighter."),
    _f("sig_per_min", "Significant strikes per minute", group="Action", desc="Both fighters, all fights with statistics."),
    _f("main_event_elo", "Main event average Elo", fmt="int", group="Card"),
    _f("avg_elo", "Average fighter Elo on the card", fmt="int", group="Card"),
]

COUNTRY_FIELDS = [
    _f("region", "Region", "category", group="Country"),
    _f("fighters", "UFC fighters", fmt="int", group="Fighters"),
    _f("active_fighters", "Active fighters (on the roster)", fmt="int", group="Fighters"),
    _f("fighters_per_10m", "Fighters per 10 million people", fmt="dec2", group="Fighters",
       desc="UFC fighters per 10 million inhabitants (World Bank population)."),
    _f("population_m", "Population", fmt="dec1", group="Country", unit="million", desc="World Bank, latest year."),
    _f("fights", "UFC fights", fmt="int", group="Results"),
    _f("wins", "UFC wins", fmt="int", group="Results"),
    _f("win_rate", "Win rate", fmt="pct", group="Results"),
    _f("finish_rate", "Finish rate (of wins)", fmt="pct", group="Results"),
    _f("ko", "KO/TKO wins", fmt="int", group="Totals"),
    _f("sub", "Submission wins", fmt="int", group="Totals"),
    _f("ko_share", "KO/TKO share of wins", fmt="pct", group="Results"),
    _f("sub_share", "Submission share of wins", fmt="pct", group="Results"),
    _f("title_fights", "Title fights", fmt="int", group="Results"),
    _f("title_wins", "Title fight wins", fmt="int", group="Results"),
    _f("avg_elo", "Average Elo (now)", fmt="int", group="Quality"),
    _f("best_elo", "Highest Elo", fmt="int", group="Quality"),
    _f("avg_slpm", "Average strikes landed per minute", group="Style"),
    _f("avg_td_per_15", "Average takedowns per 15 min", group="Style"),
    _f("avg_height", "Average height", fmt="dec1", group="Physical", unit="in"),
    _f("avg_age_debut", "Average age at UFC debut", fmt="dec1", group="Physical", unit="years"),
]

DIVISION_FIELDS = [
    _f("ko_count", "Knockouts (KO/TKO finishes)", fmt="int", group="Totals"),
    _f("sub_count", "Submissions", fmt="int", group="Totals"),
    _f("dec_count", "Decisions", fmt="int", group="Totals"),
    _f("finishes", "Finishes (KO/TKO + submission)", fmt="int", group="Totals"),
    _f("r1_finishes", "First-round finishes", fmt="int", group="Totals"),
    _f("upsets", "Upsets", fmt="int", group="Totals", desc="Fights won by the lower-rated fighter."),
    _f("kd_count", "Knockdowns", fmt="int", group="Totals"),
    _f("womens", "Men's / women's", "category", group="Division"),
    _f("weight_limit", "Weight limit", fmt="int", group="Division", unit="lb"),
    _f("fights", "Fights", fmt="int", group="Division"),
    _f("fighters", "Fighters", fmt="int", group="Division"),
    _f("finish_rate", "Finish rate", fmt="pct", group="Results"),
    _f("ko_share", "KO/TKO share", fmt="pct", group="Results"),
    _f("sub_share", "Submission share", fmt="pct", group="Results"),
    _f("dec_share", "Decision share", fmt="pct", group="Results"),
    _f("r1_finish_rate", "First-round finish rate", fmt="pct", group="Results"),
    _f("split_share", "Split/majority share of decisions", fmt="pct", group="Results"),
    _f("upset_rate", "Upset rate", fmt="pct", group="Results"),
    _f("avg_fight_min", "Average fight length", fmt="dec1", group="Action", unit="min"),
    _f("sig_per_min", "Significant strikes per minute (both)", group="Action"),
    _f("td_per_15", "Takedowns per 15 min (both)", group="Action"),
    _f("kd_per_fight", "Knockdowns per fight", group="Action"),
    _f("avg_age", "Average age at fight time", fmt="dec1", group="Physical", unit="years"),
    _f("avg_height", "Average height", fmt="dec1", group="Physical", unit="in"),
    _f("avg_reach", "Average reach", fmt="dec1", group="Physical", unit="in"),
    _f("title_fights", "Title fights", fmt="int", group="Division"),
]

YEAR_FIELDS = [
    _f("ko_count", "Knockouts (KO/TKO finishes)", fmt="int", group="Totals"),
    _f("sub_count", "Submissions", fmt="int", group="Totals"),
    _f("dec_count", "Decisions", fmt="int", group="Totals"),
    _f("finishes", "Finishes (KO/TKO + submission)", fmt="int", group="Totals"),
    _f("r1_finishes", "First-round finishes", fmt="int", group="Totals"),
    _f("upsets", "Upsets", fmt="int", group="Totals", desc="Fights won by the lower-rated fighter."),
    _f("kd_count", "Knockdowns", fmt="int", group="Totals"),
    _f("year", "Year", fmt="year", group="Year"),
    _f("events", "Events", fmt="int", group="Volume"),
    _f("fights", "Fights", fmt="int", group="Volume"),
    _f("debuts", "UFC debuts", fmt="int", group="Volume"),
    _f("countries", "Countries represented", fmt="int", group="Volume", desc="Fighter nationalities that year."),
    _f("finish_rate", "Finish rate", fmt="pct", group="Results"),
    _f("ko_share", "KO/TKO share", fmt="pct", group="Results"),
    _f("sub_share", "Submission share", fmt="pct", group="Results"),
    _f("dec_share", "Decision share", fmt="pct", group="Results"),
    _f("split_share", "Split/majority share of decisions", fmt="pct", group="Results"),
    _f("upset_rate", "Upset rate", fmt="pct", group="Results"),
    _f("avg_fight_min", "Average fight length", fmt="dec1", group="Action", unit="min"),
    _f("sig_per_min", "Significant strikes per minute (both)", group="Action"),
    _f("td_per_15", "Takedowns per 15 min (both)", group="Action"),
    _f("avg_age", "Average age at fight time", fmt="dec1", group="Physical", unit="years"),
    _f("avg_age_debut", "Average age of debutants", fmt="dec1", group="Physical", unit="years"),
    _f("apex_share", "Fights at the Apex", fmt="pct", group="Venue"),
    _f("international_share", "Fights outside the USA", fmt="pct", group="Venue"),
]

ROUND_FIELDS = [
    _f("round", "Round number", fmt="int", group="Round"),
    _f("scheduled_rounds", "Scheduled rounds", fmt="int", group="Round"),
    _f("year", "Year", fmt="year", group="Round"),
    _f("division", "Division", "category", group="Round"),
    _f("title_fight", "Title fight", "category", group="Round"),
    _f("ended_here", "Fight ended in this round", fmt="pct", group="Finish", desc="1 = the fight was finished in this round."),
    _f("ended_by", "How the fight ended", "category", group="Finish"),
    _f("minutes", "Round length", fmt="dec1", group="Round", unit="min"),
    _f("sig_per_min", "Significant strikes per minute (both)", group="Action"),
    _f("sig_total", "Significant strikes landed (both)", fmt="int", group="Action"),
    _f("td_total", "Takedowns (both)", fmt="int", group="Action"),
    _f("kd_total", "Knockdowns (both)", fmt="int", group="Action"),
    _f("ctrl_share", "Control time share", fmt="pct", group="Action", desc="Share of the round with one fighter in control."),
    _f("head_share", "Head strikes share", fmt="pct", group="Action"),
    _f("leg_share", "Leg strikes share", fmt="pct", group="Action"),
    _f("output_gap", "Strike gap (busier fighter minus other)", fmt="int", group="Action"),
]

VENUE_FIELDS = [
    _f("ko_count", "Knockouts (KO/TKO finishes)", fmt="int", group="Totals"),
    _f("sub_count", "Submissions", fmt="int", group="Totals"),
    _f("dec_count", "Decisions", fmt="int", group="Totals"),
    _f("finishes", "Finishes (KO/TKO + submission)", fmt="int", group="Totals"),
    _f("r1_finishes", "First-round finishes", fmt="int", group="Totals"),
    _f("upsets", "Upsets", fmt="int", group="Totals", desc="Fights won by the lower-rated fighter."),
    _f("kd_count", "Knockdowns", fmt="int", group="Totals"),
    _f("country", "Country", "category", group="Place"),
    _f("region", "Region", "category", group="Place"),
    _f("apex", "UFC Apex", "category", group="Place"),
    _f("elevation", "Altitude", fmt="int", group="Place", unit="m"),
    _f("events", "Events", fmt="int", group="Volume"),
    _f("fights", "Fights", fmt="int", group="Volume"),
    _f("first_year", "First event year", fmt="year", group="Volume"),
    _f("last_year", "Latest event year", fmt="year", group="Volume"),
    _f("finish_rate", "Finish rate", fmt="pct", group="Results"),
    _f("ko_share", "KO/TKO share", fmt="pct", group="Results"),
    _f("sub_share", "Submission share", fmt="pct", group="Results"),
    _f("upset_rate", "Upset rate", fmt="pct", group="Results"),
    _f("avg_fight_min", "Average fight length", fmt="dec1", group="Action", unit="min"),
    _f("sig_per_min", "Significant strikes per minute (both)", group="Action"),
    _f("title_fights", "Title fights", fmt="int", group="Volume"),
]

REFEREE_FIELDS = [
    _f("ko_count", "Knockouts (KO/TKO finishes)", fmt="int", group="Totals"),
    _f("sub_count", "Submissions", fmt="int", group="Totals"),
    _f("dec_count", "Decisions", fmt="int", group="Totals"),
    _f("finishes", "Finishes (KO/TKO + submission)", fmt="int", group="Totals"),
    _f("r1_finishes", "First-round finishes", fmt="int", group="Totals"),
    _f("upsets", "Upsets", fmt="int", group="Totals", desc="Fights won by the lower-rated fighter."),
    _f("kd_count", "Knockdowns", fmt="int", group="Totals"),
    _f("fights", "Fights refereed", fmt="int", group="Referee"),
    _f("first_year", "First UFC fight", fmt="year", group="Referee"),
    _f("last_year", "Latest UFC fight", fmt="year", group="Referee"),
    _f("finish_rate", "Finish rate", fmt="pct", group="Stoppages"),
    _f("ko_share", "KO/TKO share", fmt="pct", group="Stoppages"),
    _f("sub_share", "Submission share", fmt="pct", group="Stoppages"),
    _f("avg_finish_min", "Average time of a finish", fmt="dec1", group="Stoppages", unit="min"),
    _f("r1_finish_rate", "First-round finish rate", fmt="pct", group="Stoppages"),
    _f("avg_fight_min", "Average fight length", fmt="dec1", group="Stoppages", unit="min"),
    _f("title_fights", "Title fights", fmt="int", group="Referee"),
]

WITHDRAWAL_FIELDS = [
    _f("days_before", "Days before the event", fmt="int", group="Timing"),
    _f("week_bucket", "Time window", "category", group="Timing",
       order=["Fight day", "1-2 days", "3-7 days", "8-14 days", "15-30 days", "31-60 days", "61+ days"]),
    _f("year", "Year", fmt="year", group="Timing"),
    _f("reason", "Reason", "category", group="Why"),
    _f("event_type", "Event type", "category", group="Event"),
]

DESCRIPTIONS = {
    "fighters": ("Fighters", "One point per UFC fighter: career stats, record, Elo, physical attributes"),
    "fights": ("Fights", "One point per UFC fight: method, round, length, action, Elo gap, upsets, matchups"),
    "events": ("Events", "One point per UFC event: finish rate, methods, upsets, card quality"),
    "countries": ("Countries", "One point per fighter nationality: fighters, wins, finishes, champions, per capita"),
    "divisions": ("Divisions", "One point per weight class: finishes, methods, action, size, age"),
    "years": ("Years (trends)", "One point per year: how the sport has changed"),
    "rounds": ("Rounds", "One point per round fought: action and finishes round by round"),
    "venues": ("Cities & venues", "One point per host city: events, finishes, action, altitude"),
    "referees": ("Referees", "One point per referee: fights, stoppages, how quickly fights end"),
    "withdrawals": ("Withdrawals", "One point per reported withdrawal or bout change: timing and reason"),
}


# --------------------------------------------------------------------------- helpers
def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b > 0)


def _method(m: Any) -> str:
    if m == "KO/TKO":
        return "KO/TKO"
    if m == "SUB":
        return "Submission"
    if isinstance(m, str) and m.startswith("DEC"):
        return "Decision"
    return "Other"


def _columns(df: pd.DataFrame, fields: list[dict], extra: list[str]) -> dict[str, list]:
    out: dict[str, list] = {}
    for c in extra:
        out[c] = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else v for v in df[c].tolist()]
    for f in fields:
        s = df[f["key"]]
        if f["type"] == "category":
            out[f["key"]] = [None if (v is None or (isinstance(v, float) and math.isnan(v)) or v == "") else str(v)
                             for v in s.tolist()]
        else:
            nd = {"int": 0, "year": 0, "dec1": 2, "dec2": 3, "pct": 4}.get(f["fmt"], 3)
            arr = pd.to_numeric(s, errors="coerce").astype(float).to_numpy()
            out[f["key"]] = [None if not np.isfinite(v) else (int(round(v)) if nd == 0 else round(float(v), nd))
                             for v in arr]
    return out


NAME_FIELD = {"countries": "Country", "divisions": "Division", "venues": "City / venue", "referees": "Referee",
              "events": "Event"}


def _payload(name: str, df: pd.DataFrame, fields: list[dict], label_key: str, extra: list[str],
             notes: list[str]) -> dict[str, Any]:
    if name in NAME_FIELD and label_key in df.columns:     # grouped datasets: the row's name is a category too
        fields = [_f(label_key, NAME_FIELD[name], "category", group="Name")] + fields
        extra = [c for c in extra if c != label_key]
    keep = [f for f in fields if f["key"] in df.columns and df[f["key"]].notna().any()]
    if label_key not in {f["key"] for f in keep}:
        extra = list(dict.fromkeys([*extra, label_key]))
        if label_key not in df.columns:
            df = df.assign(**{label_key: None})
    title, sub = DESCRIPTIONS[name]
    return {"dataset": name, "label": title, "description": sub, "n": int(len(df)), "label_key": label_key,
            "fields": keep, "columns": _columns(df, keep, extra), "notes": notes,
            "generated_at": db.utcnow_iso()}


# --------------------------------------------------------------------------- builders
def _fighters(apps: pd.DataFrame, summaries: list[dict] | None) -> pd.DataFrame:
    a = apps.sort_values("seq")
    st = a[a["has_stats"] & (a["t_ok"] == 1)]
    g = st.groupby("fighter_id", sort=False)
    s = g.agg(minutes=("t_min", "sum"), sig_l=("sig_landed", "sum"), sig_a=("sig_attempted", "sum"),
              o_sig_l=("o_sig_landed", "sum"), o_sig_a=("o_sig_attempted", "sum"), kd=("kd", "sum"),
              head=("head_landed", "sum"), body=("body_landed", "sum"), leg=("leg_landed", "sum"),
              td_l=("td_landed", "sum"), td_a=("td_attempted", "sum"), o_td_l=("o_td_landed", "sum"),
              o_td_a=("o_td_attempted", "sum"), sub_a=("sub_att", "sum"), ctrl=("ctrl_sec", "sum"))
    ga = a.groupby("fighter_id", sort=False)
    r = ga.agg(name=("bout_name", "last"), division=("weight_class", "last"), nationality=("nationality", "last"),
               region=("region", "last"), stance=("stance", "last"), height=("height", "last"), reach=("reach", "last"),
               fights=("bout_id", "size"), wins=("w", "sum"), losses=("l", "sum"), draws=("d", "sum"),
               ko_wins=("ko_w", "sum"), sub_wins=("sub_w", "sum"), dec_wins=("dec_w", "sum"),
               age_debut=("age", "first"), first=("date", "first"), last=("date", "last"),
               elo_peak=("post_elo", "max"), t_sum=("t_min", "sum"), t_n=("t_ok", "sum"))
    lost_fin = a[(a["l"] == 1) & (a["is_finish"] == 1)].groupby("fighter_id").size()
    r = r.join(s, how="left")
    m = r["minutes"].where(r["minutes"] > 0)
    tgt = r["head"] + r["body"] + r["leg"]
    first, last = pd.to_datetime(r["first"]), pd.to_datetime(r["last"])
    out = pd.DataFrame({
        "fighter_id": r.index, "name": r["name"], "division": r["division"], "nationality": r["nationality"],
        "region": r["region"], "stance": r["stance"], "age_debut": r["age_debut"], "height": r["height"],
        "reach": r["reach"], "ape_index": r["reach"] - r["height"], "fights": r["fights"], "wins": r["wins"],
        "losses": r["losses"],
        "win_rate": _ratio(r["wins"], r["wins"] + r["losses"] + r["draws"]),
        "finish_rate": _ratio(r["ko_wins"] + r["sub_wins"], r["wins"]),
        "ko_wins": r["ko_wins"], "sub_wins": r["sub_wins"], "dec_wins": r["dec_wins"],
        "ko_rate": _ratio(r["ko_wins"], r["fights"]), "sub_rate": _ratio(r["sub_wins"], r["fights"]),
        "been_finished_rate": _ratio(lost_fin.reindex(r.index).fillna(0), r["fights"]),
        "debut_year": first.dt.year, "last_year": last.dt.year,
        "years_active": (last - first).dt.days / 365.25,
        "avg_fight_min": _ratio(r["t_sum"], r["t_n"]), "elo_peak": r["elo_peak"],
        "slpm": r["sig_l"] / m, "sapm": r["o_sig_l"] / m, "strike_diff": (r["sig_l"] - r["o_sig_l"]) / m,
        "sig_acc": _ratio(r["sig_l"], r["sig_a"]), "sig_def": 1 - _ratio(r["o_sig_l"], r["o_sig_a"]),
        "kd_per_15": r["kd"] / m * 15,
        "head_share": _ratio(r["head"], tgt), "body_share": _ratio(r["body"], tgt), "leg_share": _ratio(r["leg"], tgt),
        "td_per_15": r["td_l"] / m * 15, "td_acc": _ratio(r["td_l"], r["td_a"]),
        "td_def": 1 - _ratio(r["o_td_l"], r["o_td_a"]), "sub_att_per_15": r["sub_a"] / m * 15,
        "ctrl_share": (r["ctrl"] / 60) / m,
    }).reset_index(drop=True)
    by_id = {x["fighter_id"]: x for x in (summaries or [])}

    def pick(key, fn=lambda v: v):
        return [fn(by_id[f][key]) if f in by_id and by_id[f].get(key) is not None else None for f in out["fighter_id"]]

    def status(x):
        code = (x or {}).get("code") if isinstance(x, dict) else None
        return {"active": "Active", "on_roster": "Active", "not_on_roster": "Not on roster (retired / released)",
                "inactive": "Inactive (3+ years)"}.get(code, "Active" if code and "active" in code else
                                                       ("Not on roster (retired / released)" if code else None))
    # age now: age at the last UFC fight plus the time since (date of birth known for most fighters)
    last_age = ga["age"].last().reindex(out["fighter_id"]).to_numpy(dtype=float)
    since_days = (pd.Timestamp.today().normalize() - pd.to_datetime(r["last"])).dt.days.to_numpy(dtype=float)
    out["age"] = last_age + since_days / 365.25
    out["elo"] = pick("elo")
    out["rank"] = [0 if by_id.get(f, {}).get("is_champion") else by_id.get(f, {}).get("rank") for f in out["fighter_id"]]
    out["title_fights"] = pick("title_fights")
    out["main_events"] = pick("main_events")
    out["win_streak"] = pick("win_streak")
    out["days_since_last"] = pick("days_since_last_fight")
    out["status"] = pick("roster_status", status)
    for c in ("elo", "rank", "title_fights", "main_events", "win_streak", "days_since_last"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _fights(apps: pd.DataFrame, bouts: pd.DataFrame) -> pd.DataFrame:
    a = apps[apps["side"] == 1] if "side" in apps else apps.drop_duplicates("bout_id")
    a = a.drop_duplicates("bout_id").set_index("bout_id")
    b = bouts.drop_duplicates("bout_id").set_index("bout_id")
    o = a.reindex(b.index)
    sig_both = o["sig_landed"] + o["o_sig_landed"]
    mins = b["t_min"].where(b["t_ok"] == 1)
    meth = b["method"].map(_method)
    ea, eb = o["pre_elo"], o["o_pre_elo"]
    win1 = b["winner_id"] == o["fighter_id"]
    win2 = b["winner_id"] == o["opp_id"]
    decided = win1 | win2
    w_edge = np.where(win1, ea - eb, np.where(win2, eb - ea, np.nan))
    age_edge = np.where(win1, o["age"] - o["o_age"], np.where(win2, o["o_age"] - o["age"], np.nan))
    reach_edge = np.where(win1, o["reach"] - o["o_reach"], np.where(win2, o["o_reach"] - o["reach"], np.nan))
    slot = np.where(b["is_main_event"] == 1, "Main event", np.where(b["bout_order"] == 2, "Co-main event", "Other"))
    from .ingest.normalize import country_region
    out = pd.DataFrame({
        "bout_id": b.index, "label": b["fighter1_name"].fillna("?") + " vs " + b["fighter2_name"].fillna("?")
        + " (" + b["event_name"].fillna("") + ")",
        "year": b["year"], "division": b["weight_class"],
        "event_type": b["event_type"].map({"numbered": "Numbered (PPV)", "fight_night": "Fight Night", "tuf_finale": "TUF Finale"}).fillna(b["event_type"]),
        "country": b["event_country"], "region": [country_region(x) if isinstance(x, str) else None for x in b["event_country"]],
        "apex": np.where(b["is_apex"], "Apex", "Arena"), "elevation": b["elevation_m"],
        "city": np.where(b["is_apex"], "UFC Apex, Las Vegas", b["city"].fillna("").astype(str)),
        "card_slot": slot, "title_fight": np.where(b["is_title_bout"] == 1, "Title fight", "Non-title"),
        "scheduled_rounds": b["scheduled_rounds"], "method": meth,
        "end_round": b["round"], "duration_min": mins, "finish": b["is_finish"].astype(float),
        "split_decision": np.where(b["is_dec"] == 1, b["method"].isin(["DEC_S", "DEC_M"]).astype(float), np.nan),
        "upset": np.where(decided & ea.notna() & eb.notna() & (ea != eb), (np.asarray(w_edge) < 0).astype(float), np.nan),
        "sig_total": sig_both, "sig_per_min": sig_both / mins.where(mins > 0),
        "td_total": o["td_landed"] + o["o_td_landed"], "kd_total": o["kd"] + o["o_kd"],
        "sub_att_total": o["sub_att"] + o["o_sub_att"],
        "elo_gap": (ea - eb).abs(), "elo_avg": (ea + eb) / 2, "winner_elo_edge": w_edge,
        "age_gap": (o["age"] - o["o_age"]).abs(), "winner_age_edge": age_edge,
        "reach_gap": (o["reach"] - o["o_reach"]).abs(), "winner_reach_edge": reach_edge,
        "height_gap": (o["height"] - o["o_height"]).abs(),
        "experience_total": o["prior_fights"] + o["o_prior_fights"], "avg_age": (o["age"] + o["o_age"]) / 2,
        "event_id": b["event_id"], "event_name": b["event_name"],
    }).reset_index(drop=True)
    return out


def _events(fights: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    f = fights.assign(ko=(fights["method"] == "KO/TKO").astype(float), sub=(fights["method"] == "Submission").astype(float),
                      dec=(fights["method"] == "Decision").astype(float), title=(fights["title_fight"] == "Title fight").astype(float),
                      main_elo=np.where(fights["card_slot"] == "Main event", fights["elo_avg"], np.nan))
    g = f.groupby("event_id", sort=False)
    e = g.agg(label=("event_name", "first"), year=("year", "first"), event_type=("event_type", "first"),
              ko_count=("ko", "sum"), sub_count=("sub", "sum"), dec_count=("dec", "sum"), finishes=("finish", "sum"),
              country=("country", "first"), region=("region", "first"), apex=("apex", "first"),
              elevation=("elevation", "first"), bouts=("bout_id", "size"), title_fights=("title", "sum"),
              finish_rate=("finish", "mean"), ko_share=("ko", "mean"), sub_share=("sub", "mean"), dec_share=("dec", "mean"),
              avg_fight_min=("duration_min", "mean"), upset_rate=("upset", "mean"), sig=("sig_total", "sum"),
              sig_min=("duration_min", lambda s: s[f.loc[s.index, "sig_total"].notna()].sum()),
              main_event_elo=("main_elo", "max"), avg_elo=("elo_avg", "mean"))
    e["sig_per_min"] = e["sig"] / e["sig_min"].where(e["sig_min"] > 0)
    return e.reset_index()


# --------------------------------------------------------------------------- aggregated datasets
DIV_LIMIT = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
             "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205, "Heavyweight": 265}


def _mean(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.mean()) if len(s) else None


def _fight_flags(f: pd.DataFrame) -> pd.DataFrame:
    return f.assign(ko=(f["method"] == "KO/TKO").astype(float), sub=(f["method"] == "Submission").astype(float),
                    dec=(f["method"] == "Decision").astype(float),
                    title=(f["title_fight"] == "Title fight").astype(float),
                    r1=((f["finish"] == 1) & (f["end_round"] == 1)).astype(float))


def _group_fights(f: pd.DataFrame, by: str) -> pd.DataFrame:
    f = _fight_flags(f)
    ok = f["sig_per_min"].notna()
    g = f.groupby(by, sort=False)
    out = g.agg(fights=("bout_id", "size"), ko_count=("ko", "sum"), sub_count=("sub", "sum"), dec_count=("dec", "sum"),
                finishes=("finish", "sum"), r1_finishes=("r1", "sum"), upsets=("upset", "sum"),
                kd_count=("kd_total", "sum"), finish_rate=("finish", "mean"), ko_share=("ko", "mean"),
                sub_share=("sub", "mean"), dec_share=("dec", "mean"), r1_finish_rate=("r1", "mean"),
                split_share=("split_decision", "mean"), upset_rate=("upset", "mean"),
                avg_fight_min=("duration_min", "mean"), title_fights=("title", "sum"),
                kd_per_fight=("kd_total", "mean"))
    sig = f[ok].groupby(by)[["sig_total", "td_total", "duration_min"]].sum()
    out["sig_per_min"] = sig["sig_total"] / sig["duration_min"].where(sig["duration_min"] > 0)
    out["td_per_15"] = sig["td_total"] / sig["duration_min"].where(sig["duration_min"] > 0) * 15
    return out


def _countries(fighters: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    from . import insights_deep as D

    f = fighters.dropna(subset=["nationality"])
    a = apps.dropna(subset=["nationality"])
    t = a[a["is_title_bout"] == 1].groupby("nationality").agg(title_fights=("bout_id", "size"), title_wins=("w", "sum"))
    w = f.assign(active=(f["status"] == "Active").astype(float))
    g = w.groupby("nationality")
    out = g.agg(region=("region", "first"), fighters=("fighter_id", "size"), active_fighters=("active", "sum"),
                fights=("fights", "sum"), wins=("wins", "sum"), losses=("losses", "sum"), ko=("ko_wins", "sum"),
                sub=("sub_wins", "sum"), avg_elo=("elo", "mean"), best_elo=("elo", "max"),
                avg_height=("height", "mean"), avg_age_debut=("age_debut", "mean"))
    q = f[f["fights"] >= 3].groupby("nationality").agg(avg_slpm=("slpm", "mean"), avg_td_per_15=("td_per_15", "mean"))
    out = out.join(q).join(t)
    out["title_fights"] = out["title_fights"].fillna(0)
    out["title_wins"] = out["title_wins"].fillna(0)
    out["win_rate"] = _ratio(out["wins"], out["wins"] + out["losses"])
    out["finish_rate"] = _ratio(out["ko"] + out["sub"], out["wins"])
    out["ko_share"] = _ratio(out["ko"], out["wins"])
    out["sub_share"] = _ratio(out["sub"], out["wins"])
    try:
        pop, _ = D._population()
    except Exception:
        pop = None
    pm = pd.Series({k: v.get("population") for k, v in (pop or {}).items()}, dtype=float)
    out["population_m"] = pm.reindex(out.index) / 1e6
    out["fighters_per_10m"] = out["fighters"] / (out["population_m"] / 10)
    return out.reset_index().rename(columns={"nationality": "label"})


def _divisions(fights: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    f = fights.dropna(subset=["division"])
    f = f[~f["division"].isin(["Open Weight", "Catch Weight", "Catchweight", "Super Heavyweight"])]
    out = _group_fights(f, "division")
    a = apps[apps["weight_class"].isin(out.index)]
    phys = a.groupby("weight_class").agg(fighters=("fighter_id", "nunique"), avg_age=("age", "mean"),
                                         avg_height=("height", "mean"), avg_reach=("reach", "mean"))
    out = out.join(phys)
    out["womens"] = ["Women's" if str(d).startswith("Women") else "Men's" for d in out.index]
    out["weight_limit"] = [DIV_LIMIT.get(str(d).replace("Women's ", "")) for d in out.index]
    out = out[out["fights"] >= 20]
    return out.reset_index().rename(columns={"division": "label"})


def _years(fights: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    out = _group_fights(fights, "year")
    out["events"] = fights.groupby("year")["event_id"].nunique()
    first = apps.sort_values("seq").drop_duplicates("fighter_id")
    out["debuts"] = first.groupby("year").size().reindex(out.index).fillna(0)
    out["avg_age_debut"] = first.groupby("year")["age"].mean()
    out["avg_age"] = apps.groupby("year")["age"].mean()
    out["countries"] = apps.groupby("year")["nationality"].nunique()
    f = fights.assign(apex_f=(fights["apex"] == "Apex").astype(float),
                      intl=(fights["country"].fillna("United States") != "United States").astype(float))
    out["apex_share"] = f.groupby("year")["apex_f"].mean()
    out["international_share"] = f.groupby("year")["intl"].mean()
    out = out.reset_index()
    out["label"] = out["year"].astype(int).astype(str)
    return out


def _rounds(rounds: pd.DataFrame) -> pd.DataFrame:
    if rounds.empty or "is_finish" not in rounds.columns:     # no round-by-round statistics ingested
        return pd.DataFrame(columns=["label"])
    r = rounds.drop_duplicates(["bout_id", "round"]).copy()
    mins = pd.to_numeric(r["dur_min"], errors="coerce")
    sig = r["sig_landed"] + r["o_sig_landed"]
    tgt = r["head_landed"] + r["body_landed"] + r["leg_landed"] + r["o_head_landed"] + r["o_body_landed"] + r["o_leg_landed"]
    ended = (r["is_finish"] == 1) & (r["end_round"] == r["round"])
    out = pd.DataFrame({
        "label": "R" + r["round"].astype(int).astype(str) + " " + r["date"].astype(str) + " " + r["weight_class"].fillna(""),
        "round": r["round"], "scheduled_rounds": r["scheduled_rounds"], "year": r["year"], "division": r["weight_class"],
        "title_fight": np.where(r["is_title_bout"] == 1, "Title fight", "Non-title"),
        "ended_here": ended.astype(float),
        "ended_by": np.where(ended, r["method"].map(_method), "Went on / decision"),
        "minutes": mins, "sig_per_min": sig / mins.where(mins > 0), "sig_total": sig,
        "td_total": r["td_landed"] + r["o_td_landed"], "kd_total": r["kd"] + r["o_kd"],
        "ctrl_share": ((r["ctrl_sec"].fillna(0) + r["o_ctrl_sec"].fillna(0)) / 60) / mins.where(mins > 0),
        "head_share": (r["head_landed"] + r["o_head_landed"]) / tgt.where(tgt > 0),
        "leg_share": (r["leg_landed"] + r["o_leg_landed"]) / tgt.where(tgt > 0),
        "output_gap": (r["sig_landed"] - r["o_sig_landed"]).abs(),
    })
    out["ctrl_share"] = out["ctrl_share"].clip(upper=1)
    return out.reset_index(drop=True)


def _venues(fights: pd.DataFrame, bouts: pd.DataFrame) -> pd.DataFrame:
    city = bouts.drop_duplicates("bout_id").set_index("bout_id")["city"]
    f = fights.assign(city=city.reindex(fights["bout_id"]).to_numpy())
    f = f.dropna(subset=["city"])
    f["place"] = np.where(f["apex"] == "Apex", "UFC Apex, Las Vegas",
                          f["city"].astype(str) + ", " + f["country"].fillna("?").astype(str))
    out = _group_fights(f, "place")
    g = f.groupby("place")
    out = out.join(g.agg(country=("country", "first"), region=("region", "first"), elevation=("elevation", "first"),
                         events=("event_id", "nunique"), first_year=("year", "min"), last_year=("year", "max"),
                         apex_n=("apex", lambda s: (s == "Apex").mean())))
    out["apex"] = np.where(out["apex_n"] > 0.5, "Apex", "Arena")
    return out.reset_index().rename(columns={"place": "label"})


def _referees(fights: pd.DataFrame, bouts: pd.DataFrame) -> pd.DataFrame:
    ref = bouts.drop_duplicates("bout_id").set_index("bout_id")["referee"]
    f = fights.assign(referee=ref.reindex(fights["bout_id"]).to_numpy()).dropna(subset=["referee"])
    out = _group_fights(f, "referee")
    g = f.groupby("referee")
    out["first_year"] = g["year"].min()
    out["last_year"] = g["year"].max()
    out["avg_finish_min"] = f[f["finish"] == 1].groupby("referee")["duration_min"].mean()
    out = out[out["fights"] >= 10]
    return out.reset_index().rename(columns={"referee": "label"})


def _withdrawals() -> pd.DataFrame:
    try:
        w = db.read_df("SELECT w.days_before, w.reason, w.event_type, w.event_date, w.opponent, f.name "
                       "FROM withdrawals w LEFT JOIN fighters f ON f.fighter_id = w.fighter_id")
    except Exception:
        return pd.DataFrame(columns=["label"])
    if w.empty:
        return pd.DataFrame(columns=["label"])
    d = pd.to_numeric(w["days_before"], errors="coerce")
    bucket = pd.cut(d, [-1, 0, 2, 7, 14, 30, 60, 10_000],
                    labels=["Fight day", "1-2 days", "3-7 days", "8-14 days", "15-30 days", "31-60 days", "61+ days"])
    return pd.DataFrame({
        "label": w["name"].fillna("?") + " (vs " + w["opponent"].fillna("?") + ", " + w["event_date"].astype(str) + ")",
        "days_before": d, "week_bucket": bucket.astype(str).replace("nan", None),
        "year": pd.to_datetime(w["event_date"], errors="coerce").dt.year, "reason": w["reason"],
        "event_type": w["event_type"].map({"numbered": "Numbered (PPV)", "fight_night": "Fight Night"}).fillna(w["event_type"]),
    })


def build(name: str) -> dict[str, Any]:
    """Payload of one dataset (``fighters`` / ``fights`` / ``events``)."""
    from . import insights_deep as D

    if name not in DATASETS:
        raise ValueError(f"unknown chart dataset {name!r}; choose one of {', '.join(DATASETS)}")
    data, deep = D._get()
    if deep is None or deep.apps.empty:
        return {"dataset": name, "label": DESCRIPTIONS[name][0], "description": DESCRIPTIONS[name][1], "n": 0,
                "label_key": "label", "fields": [], "columns": {}, "notes": ["No fight data has been ingested yet."]}
    if name == "withdrawals":
        return _payload(name, _withdrawals(), WITHDRAWAL_FIELDS, "label", ["label"],
                        ["Withdrawals and bout changes reported on Wikipedia's UFC roster page since 2019."])
    if name == "rounds":
        return _payload(name, _rounds(deep.rounds), ROUND_FIELDS, "label", ["label"],
                        ["Standard-format bouts with round-by-round UFCStats statistics; one point per round fought."])
    if name in ("fighters", "countries"):
        df = _fighters(deep.apps, _summaries())
        if name == "fighters":
            return _payload(name, df, FIGHTER_FIELDS, "name", ["fighter_id", "name"],
                            ["Striking and grappling rates cover the UFC fights with UFCStats statistics (most fights "
                             "since 2001); fighters with very few fights have noisy rates - use the minimum-fights filter."])
        return _payload(name, _countries(df, deep.apps), COUNTRY_FIELDS, "label", ["label"],
                        ["Countries are fighter nationalities. Per-capita figures use World Bank population (CC BY 4.0)."])
    fights = _fights(deep.apps, deep.bouts)
    if name == "fights":
        return _payload(name, fights, FIGHT_FIELDS, "label", ["label"],
                        ["Elo gaps and upsets use the ratings before each fight. Strike totals need UFCStats statistics."])
    if name == "events":
        return _payload(name, _events(fights, deep.apps), EVENT_FIELDS, "label", ["label"],
                        ["Averages over each event's UFC fights."])
    if name == "divisions":
        return _payload(name, _divisions(fights, deep.apps), DIVISION_FIELDS, "label", ["label"],
                        ["Divisions with at least 20 fights; catchweight and open-weight bouts left out."])
    if name == "years":
        return _payload(name, _years(fights, deep.apps), YEAR_FIELDS, "label", ["label"], [])
    if name == "venues":
        return _payload(name, _venues(fights, deep.bouts), VENUE_FIELDS, "label", ["label"],
                        ["Altitude is known for the main host cities only."])
    return _payload(name, _referees(fights, deep.bouts), REFEREE_FIELDS, "label", ["label"],
                    ["Referees with at least 10 UFC fights (UFCStats)."])


_SUMMARIES: list[dict] | None = None


def _summaries() -> list[dict]:
    """Fighter summaries (current Elo, rank, roster status...), computed once per process."""
    global _SUMMARIES
    if _SUMMARIES is None:
        from . import services

        try:
            _SUMMARIES = services.all_fighters()
        except Exception:      # live context unavailable (no model yet): the career numbers still work
            _SUMMARIES = []
    return _SUMMARIES
