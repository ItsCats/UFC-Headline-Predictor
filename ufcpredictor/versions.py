"""Which KnockoutCast version the site publishes: **stats only** or **with betting odds**.

Both versions are predicted and logged for every fight. The published ("default") one is whichever has more winners
right in the live record, on the fights both versions predicted; it changes by itself:

* only finished cards count (every logged pick of the card has its result, or the card is at least two days old), so
  the default never flips in the middle of a card;
* a tie keeps the current default;
* before the first scored card, the backtest's choice is used (``fight_picks.train``: ``default_variant``).

The "track" step scores the finished fights, then calls ``update_default`` and only then logs the new picks, so the
pick log, the export and every page use the same version. Who the two versions picked is all that is read here: no
odds, prices or bookmakers.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from . import db
from .logging_setup import get_logger

log = get_logger("versions")

VERSIONS = ("stats", "market")
NAMES = {"stats": "stats only", "market": "with betting odds"}
META_KEY = "fight_pick_version"
SETTLED_DAYS = 2      # a card this old counts even if a bout that never happened is still waiting to be closed
RULE = ("The site shows the version with more winners right in its live record so far and switches by itself after a "
        "finished card. A tie keeps the current version.")


# --------------------------------------------------------------------------- both picks behind a logged pick
def _pick_id(pick: dict) -> str | None:
    """The picked fighter's id as the log stores it: a fighter without a UFCStats page has a "name:<slug>" id there."""
    if pick.get("winner_id") or not pick.get("winner"):
        return pick.get("winner_id")
    from .live_record import _name_key

    return _name_key(pick["winner"])


def both_picks(r: dict) -> dict[str, Any]:
    """Both versions' picks behind a ``pick_log`` row.

    ``{"published": "stats" | "market", "stats": pick, "market": pick | None, "line": True | False | None}`` with
    pick = ``{"winner_id", "winner", "p_win", "method"}``. "market" is None for picks logged before the odds version
    existed (Nov 17, 2026) - the stats-only model was the only one then. On a fight without a betting line both
    versions make the same pick (``line`` False)."""
    try:
        p = json.loads(r.get("payload") or "{}")
    except (TypeError, ValueError):
        p = {}

    def out(pk: dict | None) -> dict[str, Any]:
        if not pk:       # the logged columns are the published pick
            return {"winner_id": r["winner_id"], "winner": r.get("winner_name"), "p_win": r.get("p_win"), "method": r.get("method")}
        return {"winner_id": _pick_id(pk) or r["winner_id"], "winner": pk.get("winner"), "p_win": pk.get("p_win"),
                "method": pk.get("method")}

    variant = p.get("variant")
    if variant not in VERSIONS:
        return {"published": "stats", "stats": out(None), "market": None, "line": None}
    stats = out((p.get("stats_only") or {}).get("pick"))
    if variant == "market":
        return {"published": "market", "stats": stats, "market": out(None), "line": True}
    odds = (p.get("with_odds") or {}).get("pick")
    # no odds pick next to a stats-only one: the fight had no betting line, so both versions are the same
    return {"published": "stats", "stats": stats, "market": out(odds) if odds else dict(stats), "line": bool(odds)}


def hit(pick: dict | None, r: dict) -> tuple[bool, bool] | None:
    """(winner right, winner and method right) of one version's pick against a scored row; None when not scored."""
    if pick is None or r.get("status") != "scored":
        return None
    w = pick["winner_id"] is not None and pick["winner_id"] == r["actual_winner_id"]
    return bool(w), bool(w and pick["method"] == r["actual_method"])


# --------------------------------------------------------------------------- the live head-to-head
def live_scores(today: date | None = None) -> dict[str, Any]:
    """Winners and methods right per version on the scored fights both versions predicted (finished cards only)."""
    today = today or date.today()
    empty = {"n": 0, "events": 0, "since": None, "until": None,
             **{v: {"winner_hits": 0, "method_hits": 0} for v in VERSIONS}}
    try:
        rows = db.query("SELECT * FROM pick_log WHERE kind='last' AND event_date <= ? ORDER BY event_date", (today.isoformat(),))
    except Exception:      # no pick log yet
        return empty
    by_event: dict[str, list[dict]] = {}
    for r in rows:
        by_event.setdefault(r["event_id"], []).append(r)
    settled = (today - timedelta(days=SETTLED_DAYS)).isoformat()
    out, dates = empty, []
    for rs in by_event.values():
        if rs[0]["event_date"] > settled and any(r["status"] is None for r in rs):
            continue       # the card is still on, or its results are still coming in
        used = False
        for r in rs:
            if r["status"] != "scored":
                continue
            bp = both_picks(r)
            if bp["market"] is None:
                continue
            used = True
            out["n"] += 1
            for v in VERSIONS:
                w, m = hit(bp[v], r)
                out[v]["winner_hits"] += w
                out[v]["method_hits"] += m
        if used:
            out["events"] += 1
            dates.append(rs[0]["event_date"])
    if dates:
        out["since"], out["until"] = min(dates), max(dates)
    return out


def choose(scores: dict[str, Any], current: str | None, fallback: str = "stats") -> str:
    """The version with more winners right; a tie (or nothing scored yet) keeps the current one, else the fallback."""
    s, m = scores["stats"]["winner_hits"], scores["market"]["winner_hits"]
    if scores["n"] and s != m:
        return "stats" if s > m else "market"
    return current if current in VERSIONS else fallback


def _stored() -> dict[str, Any]:
    try:
        return json.loads(db.get_meta(META_KEY) or "{}")
    except Exception:
        return {}


def _backtest_choice() -> str:
    """The version the backtest prefers (used until the live record can decide)."""
    try:
        from .fight_picks import load

        v = (load() or {}).get("default_variant")
    except Exception:
        v = None
    return v if v in VERSIONS else "stats"


def update_default(today: date | None = None) -> dict[str, Any]:
    """Re-decide the default from the live record and store it (called after scoring, before logging new picks)."""
    today = today or date.today()
    old = _stored()
    scores = live_scores(today)
    new = choose(scores, old.get("default"), _backtest_choice())
    switched = bool(old.get("default")) and new != old["default"]
    state = {"default": new, "since": today.isoformat() if switched or not old.get("since") else old["since"],
             "scores": scores, "previous": old.get("default") if switched else old.get("previous")}
    if switched:
        log.info("fight-pick default switched: %s -> %s (%s)", old["default"], new, scores)
    db.set_meta(META_KEY, json.dumps(state))
    return {**state, "switched": switched}


def default_version() -> str:
    """The version to publish now: the stored decision, else decided on the spot (nothing is written)."""
    v = _stored().get("default")
    return v if v in VERSIONS else choose(live_scores(), None, _backtest_choice())


def public_state() -> dict[str, Any]:
    """What the pages show: the default, since when, the live head-to-head and the rule."""
    st = _stored()
    return {"default": default_version(), "since": st.get("since"), "live": st.get("scores") or live_scores(), "rule": RULE}
