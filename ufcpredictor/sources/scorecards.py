"""Judges' round-by-round scorecards of UFC decisions, from the open dataset nlbair/ufc-data (CC BY 4.0).

Noah Bair, "UFC Data: scorecards, round statistics, and betting odds, 2013 to 2026" (version 0.1.1,
doi:10.5281/zenodo.23458636, https://github.com/nlbair/ufc-data), file ``data/ufc_judge_rounds.csv``: one row
per judge per round of the decisions with round-by-round scorecards (2013-02 on; the round scores come from MMA
Decisions, the fights from UFCStats). Its ``fight_id`` is the UFCStats fight id, i.e. our ``bout_id``.

Internal use only: the fight-pick model reads, for each fighter, how the judges scored his or her *earlier*
decisions (``CardStats``). The scorecards themselves are never shown on the site or exported.

Storage: ``judge_rounds`` (one row per bout, judge, round and fighter: the fighter's round score minus the
opponent's before point deductions, so a 10-9 round won is +1). The file is re-read at most once a week
(conditional request: an unchanged file costs a 304).
"""
from __future__ import annotations

import bisect
import csv
import io
import math
from typing import Any, Callable

import numpy as np

from .. import db
from ..errors import UFCPError
from ..http import HttpClient
from ..ingest.normalize import normalize_name
from ..logging_setup import get_logger

log = get_logger("sources.scorecards")

SOURCE = "scorecards"
URL = "https://raw.githubusercontent.com/nlbair/ufc-data/main/data/ufc_judge_rounds.csv"
TTL = 7 * 24 * 3600.0
CREDIT = ("Judges' round scores: Noah Bair, UFC Data: scorecards, round statistics, and betting odds, 2013 to 2026 "
          "(nlbair/ufc-data, CC BY 4.0)")

ProgressFn = Callable[[float, str], None]


def parse_rows(text: str) -> list[dict[str, Any]]:
    """(fight_id, judge_pos, round, primary_name, opponent_name, margin_raw) per judge-round of the CSV."""
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        try:
            out.append({"bout_id": r["fight_id"], "judge": int(float(r["judge_pos"])), "round": int(float(r["round"])),
                        "primary": r["primary_name"], "opponent": r["opponent_name"],
                        "primary_is_f1": str(r.get("primary_is_f1", "")).lower() == "true",
                        "margin": float(r["margin_raw"])})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def link(rows: list[dict[str, Any]]) -> list[tuple]:
    """judge_rounds rows (bout_id, judge, round, fighter_id, opponent_id, margin) for both fighters of each judged
    round, mapping the dataset's names to our bout's fighters (name, else its fighter-1 flag)."""
    bouts = {b["bout_id"]: b for b in db.query("SELECT bout_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name "
                                               "FROM bouts WHERE method LIKE 'DEC%'")}
    out = []
    for r in rows:
        b = bouts.get(r["bout_id"])
        if not b or not b["fighter1_id"] or not b["fighter2_id"]:
            continue
        p = normalize_name(r["primary"])
        if p and p == normalize_name(b["fighter1_name"]):
            first = True
        elif p and p == normalize_name(b["fighter2_name"]):
            first = False
        else:
            first = r["primary_is_f1"]
        f, o = (b["fighter1_id"], b["fighter2_id"]) if first else (b["fighter2_id"], b["fighter1_id"])
        out.append((r["bout_id"], r["judge"], r["round"], f, o, r["margin"]))
        out.append((r["bout_id"], r["judge"], r["round"], o, f, -r["margin"]))
    return out


def update(progress: ProgressFn | None = None, http: HttpClient | None = None) -> dict[str, Any]:
    """Pipeline step: re-read the scorecard file (weekly) and rebuild ``judge_rounds``."""
    http = http or HttpClient(SOURCE, min_interval=1.0)
    try:
        res = http.get(URL, cache_ttl=TTL)
    except UFCPError as exc:
        log.warning("scorecards unavailable: %s", exc)
        return {"error": str(exc)}
    rows = link(parse_rows(res.text))
    with db.session() as conn:
        conn.execute("DELETE FROM judge_rounds")
        conn.executemany("INSERT OR REPLACE INTO judge_rounds(bout_id, judge, round, fighter_id, opponent_id, margin) "
                         "VALUES (?,?,?,?,?,?)", rows)
    return {"judge_rounds": len(rows) // 2, "bouts": len({r[0] for r in rows}), "from_cache": res.from_cache}


# =============================================================================== features (point-in-time)
CARD_SIDE = ["jr_share", "jr_margin", "jr_close", "jr_n"]
SHRINK_ROUNDS = 6.0     # judge-rounds of prior (a 50% share) added to each fighter's record


class CardStats:
    """Per fighter, from the judges' cards of the fighter's decisions dated *before* ``when``:

    * ``jr_share``: share of judge-rounds won (an even round counts half), shrunk toward 0.5 by SHRINK_ROUNDS;
    * ``jr_margin``: mean round margin (own score minus the opponent's, before deductions; 10-8 = 2);
    * ``jr_close``: share of those decisions that were close - split / majority, or a card within one point;
    * ``jr_n``: number of judged decisions.
    NaN (``jr_n`` 0) without a scored decision."""

    def __init__(self, ctx=None):
        try:
            rows = db.query("SELECT j.bout_id, j.fighter_id, j.judge, j.margin, e.date FROM judge_rounds j "
                            "JOIN bouts b USING(bout_id) JOIN events e ON e.event_id = b.event_id")
        except Exception:
            rows = []
        per: dict[tuple[str, str], dict] = {}
        for r in rows:
            k = (r["fighter_id"], r["bout_id"])
            d = per.setdefault(k, {"date": r["date"], "won": 0.0, "n": 0.0, "m": 0.0, "cards": {}})
            m = float(r["margin"])
            d["won"] += 1.0 if m > 0 else (0.5 if m == 0 else 0.0)
            d["n"] += 1.0
            d["m"] += m
            d["cards"][r["judge"]] = d["cards"].get(r["judge"], 0.0) + m
        by_f: dict[str, list] = {}
        for (f, _), d in per.items():
            cards = list(d["cards"].values())
            close = float(len({np.sign(c) for c in cards}) > 1 or any(abs(c) <= 1 for c in cards))
            by_f.setdefault(f, []).append((d["date"], d["won"], d["n"], d["m"], close))
        self.data: dict[str, tuple[list[str], np.ndarray]] = {}
        for f, lst in by_f.items():
            lst.sort(key=lambda t: t[0])
            cum = np.cumsum(np.array([[t[1], t[2], t[3], t[4], 1.0] for t in lst]), axis=0)
            self.data[f] = ([t[0] for t in lst], cum)

    def at(self, f: str | None, when: str) -> list[float]:
        d = self.data.get(f) if f else None
        if d is None:
            return [math.nan, math.nan, math.nan, 0.0]
        i = bisect.bisect_left(d[0], when)
        if i <= 0:
            return [math.nan, math.nan, math.nan, 0.0]
        won, n, m, close, k = d[1][i - 1]
        return [(won + SHRINK_ROUNDS / 2) / (n + SHRINK_ROUNDS), m / n, close / k, float(k)]
