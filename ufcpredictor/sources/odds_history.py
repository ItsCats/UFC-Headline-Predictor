"""Closing betting lines of UFC bouts since 2013, from the open dataset nlbair/ufc-data (CC BY 4.0).

Noah Bair, "UFC Data: scorecards, round statistics, and betting odds, 2013 to 2026"
(https://github.com/nlbair/ufc-data), file ``data/ufc_all_fights_wide.csv``: one row per bout with BestFightOdds'
closing lines for 99% of the bouts from February 2013. Its ``fight_id`` / ``f1_id`` / ``f2_id`` are the UFCStats ids,
i.e. our ``bout_id`` / ``fighter_id``.

Why: ESPN, the live source (``espn_odds.py``), has archived lines only from 2019 and none for December 2025 to August
2026. The full history trains the version with betting odds and the odds-memory rating (``odds_memory.py``).

Internal use only: the site does not promote gambling. Only the no-vig probability of the closing line is stored
(``closing_lines``) - no prices, no sportsbooks - and nothing here is exported or shown. The file is re-read at most
once a week (conditional request); when it cannot be read the stored history stays.
"""
from __future__ import annotations

import csv
import io
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..http import HttpClient
from ..logging_setup import get_logger

log = get_logger("sources.odds_history")

SOURCE = "odds_history"
URL = "https://raw.githubusercontent.com/nlbair/ufc-data/main/data/ufc_all_fights_wide.csv"
TTL = 7 * 24 * 3600.0
CREDIT = ("Closing lines: Noah Bair, UFC Data: scorecards, round statistics, and betting odds, 2013 to 2026 "
          "(nlbair/ufc-data, CC BY 4.0), collected from BestFightOdds")

ProgressFn = Callable[[float, str], None]


def parse_rows(text: str) -> list[dict[str, Any]]:
    """``{"bout_id", "f1", "f2", "p_f1"}`` per bout of the CSV with a closing line (p_f1 = no-vig P(f1 wins))."""
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        try:
            p = float(r["f1_close_prob_novig"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0.0 < p < 1.0 and r.get("fight_id") and r.get("f1_id") and r.get("f2_id"):
            out.append({"bout_id": r["fight_id"], "f1": r["f1_id"], "f2": r["f2_id"], "p_f1": p})
    return out


def store(rows: list[dict[str, Any]]) -> int:
    """Keep the lines of our bouts (whichever way round the dataset lists the fighters); returns how many."""
    bouts = {b["bout_id"]: b for b in db.query("SELECT bout_id, fighter1_id, fighter2_id FROM bouts")}
    now, out = db.utcnow_iso(), []
    for r in rows:
        b = bouts.get(r["bout_id"])
        if not b or not b["fighter1_id"] or not b["fighter2_id"]:
            continue
        if (r["f1"], r["f2"]) == (b["fighter1_id"], b["fighter2_id"]):
            p = r["p_f1"]
        elif (r["f2"], r["f1"]) == (b["fighter1_id"], b["fighter2_id"]):
            p = 1.0 - r["p_f1"]
        else:
            continue
        out.append({"bout_id": b["bout_id"], "fighter1_id": b["fighter1_id"], "p_fighter1": round(p, 6),
                    "source": "nlbair/ufc-data", "retrieved_at": now})
    if out:
        with db.session() as conn:
            db.upsert_many(conn, "closing_lines", out, ["bout_id"])
    return len(out)


def update(progress: ProgressFn | None = None, http: HttpClient | None = None) -> dict[str, Any]:
    """Pipeline step: re-read the file (at most weekly) and add its closing lines."""
    http = http or HttpClient(SOURCE, min_interval=1.0)
    try:
        res = http.get(URL, cache_ttl=TTL)
    except UFCPError as exc:
        log.warning("closing-odds history unavailable: %s", exc)
        return {"error": str(exc)}
    return {"closing_lines": store(parse_rows(res.text)), "from_cache": res.from_cache}


def lines_by_bout() -> dict[str, tuple[str | None, float]]:
    """``{bout_id: (favourite_id or None for a pick'em, p_favourite)}``, like ``espn_odds.lines_by_bout``."""
    out: dict[str, tuple[str | None, float]] = {}
    for r in db.query("SELECT c.bout_id, c.fighter1_id, c.p_fighter1, b.fighter1_id AS f1, b.fighter2_id AS f2 "
                      "FROM closing_lines c JOIN bouts b USING(bout_id)"):
        p = float(r["p_fighter1"])
        a, b = (r["f1"], r["f2"]) if r["fighter1_id"] == r["f1"] else (r["f2"], r["f1"])
        out[r["bout_id"]] = (None, 0.5) if p == 0.5 else ((a, p) if p > 0.5 else (b, 1.0 - p))
    return out


def all_lines() -> dict[str, tuple[str | None, float]]:
    """Pre-fight lines of completed bouts from both sources: this history, ESPN's line where it has none."""
    from . import espn_odds

    return {**espn_odds.lines_by_bout(), **lines_by_bout()}
