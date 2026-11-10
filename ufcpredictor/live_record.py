"""Live track record: fight picks scored after every event, and the headliner calls made before announcements.

* ``log_fight_picks`` - every day, the fight pick (winner / method / round) of every announced bout of every
  upcoming event is stored twice: the *first* pick ever made for that bout (kept forever) and the *last* pick made
  before fight night (overwritten daily). Bouts are keyed by the two fighters, so a replaced opponent is a new bout.
* ``score_fight_picks`` - once an event has taken place, each logged bout is matched to the real result (same two
  fighters, event date +-2 days) and scored: winner, method (KO/TKO / submission / decision) and round. Bouts that
  never happened (cancelled, opponent replaced) are marked ``no_contest_or_cancelled`` and left out of the totals.
* ``live_record`` - the payload of the Model Performance "Called it" section: every event whose real main event
  the headliner model ranked #1 (or top 3) *before* it was announced, how many days early, and what the fight pick
  said about that main event - a "perfect call" when the headliner, the winner and the method were all right.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from . import db
from .logging_setup import get_logger

log = get_logger("live_record")


def _pair_key(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


# --------------------------------------------------------------------------- logging
def log_fight_picks() -> dict[str, int]:
    """Store today's fight picks for every upcoming announced bout (first + latest)."""
    from .fight_picks import upcoming_picks

    db.init_db()
    now = db.utcnow_iso()
    first_rows, last_rows = [], []
    for card in upcoming_picks():
        ev = card["event"]
        days = (date.fromisoformat(ev["date"]) - date.today()).days
        for b in card["bouts"]:
            f1, f2 = b["fighter1"]["fighter_id"], b["fighter2"]["fighter_id"]
            if not f1 or not f2:
                continue
            pk = b["pick"]
            row = {"event_id": ev["event_id"], "pair": _pair_key(f1, f2), "event_name": ev["name"], "event_date": ev["date"],
                   "fighter1_id": f1, "fighter2_id": f2, "fighter1_name": b["fighter1"]["name"],
                   "fighter2_name": b["fighter2"]["name"], "is_main_event": int(b["is_main_event"]), "made_at": now,
                   "days_ahead": days, "winner_id": pk["winner_id"], "winner_name": pk["winner"], "p_win": pk["p_win"],
                   "method": pk["method"], "p_method": pk["p_method"],
                   "round": (pk["round"] or {}).get("round"), "payload": json.dumps(b)}
            first_rows.append({**row, "kind": "first"})
            last_rows.append({**row, "kind": "last"})
    with db.session() as conn:
        for r in first_rows:     # the first pick is never overwritten
            conn.execute("""INSERT OR IGNORE INTO pick_log(event_id, pair, kind, event_name, event_date, fighter1_id,
                            fighter2_id, fighter1_name, fighter2_name, is_main_event, made_at, days_ahead, winner_id,
                            winner_name, p_win, method, p_method, round, payload)
                            VALUES (:event_id, :pair, :kind, :event_name, :event_date, :fighter1_id, :fighter2_id,
                            :fighter1_name, :fighter2_name, :is_main_event, :made_at, :days_ahead, :winner_id,
                            :winner_name, :p_win, :method, :p_method, :round, :payload)""", r)
        db.upsert_many(conn, "pick_log", last_rows, ["event_id", "pair", "kind"],
                       update_cols=["event_name", "event_date", "fighter1_name", "fighter2_name", "is_main_event",
                                    "made_at", "days_ahead", "winner_id", "winner_name", "p_win", "method", "p_method",
                                    "round", "payload"])
    return {"bouts_logged": len(last_rows)}


# --------------------------------------------------------------------------- scoring
_METHOD = {"KO/TKO": "KO/TKO", "SUB": "Submission", "DEC_U": "Decision", "DEC_S": "Decision", "DEC_M": "Decision"}


def score_fight_picks() -> dict[str, int]:
    """Score logged picks whose event has taken place."""
    today = date.today().isoformat()
    rows = db.query("SELECT rowid, * FROM pick_log WHERE scored_at IS NULL AND event_date < ?", (today,))
    scored = cancelled = 0
    updates = []
    for r in rows:
        lo = (date.fromisoformat(r["event_date"]) - timedelta(days=2)).isoformat()
        hi = (date.fromisoformat(r["event_date"]) + timedelta(days=2)).isoformat()
        b = db.query("""SELECT b.* FROM bouts b JOIN events e USING(event_id)
                        WHERE e.date BETWEEN ? AND ? AND ((b.fighter1_id=? AND b.fighter2_id=?) OR (b.fighter1_id=? AND b.fighter2_id=?))""",
                     (lo, hi, r["fighter1_id"], r["fighter2_id"], r["fighter2_id"], r["fighter1_id"]))
        if not b:
            if r["event_date"] < (date.today() - timedelta(days=4)).isoformat():   # results are in by now: it did not happen
                updates.append({"id": r["rowid"], "status": "no_contest_or_cancelled", "aw": None, "am": None, "ar": None,
                                "wh": None, "mh": None, "rh": None})
                cancelled += 1
            continue
        b = b[0]
        method = _METHOD.get(b["method"])
        if b["result"] != "win" or method is None:
            updates.append({"id": r["rowid"], "status": "no_contest_or_cancelled", "aw": b["winner_id"], "am": b["method"],
                            "ar": b["round"], "wh": None, "mh": None, "rh": None})
            cancelled += 1
            continue
        wh = int(b["winner_id"] == r["winner_id"])
        mh = int(wh and method == r["method"])
        rh = int(mh and method != "Decision" and r["round"] is not None and int(b["round"]) == int(r["round"]))
        updates.append({"id": r["rowid"], "status": "scored", "aw": b["winner_id"], "am": method, "ar": b["round"],
                        "wh": wh, "mh": mh, "rh": rh})
        scored += 1
    with db.session() as conn:
        conn.executemany("""UPDATE pick_log SET status=:status, actual_winner_id=:aw, actual_method=:am, actual_round=:ar,
                            winner_hit=:wh, method_hit=:mh, round_hit=:rh, scored_at=datetime('now') WHERE rowid=:id""",
                         updates)
    return {"scored": scored, "cancelled": cancelled}


# --------------------------------------------------------------------------- report
def _pick_summary(rows: list[dict]) -> dict[str, Any]:
    s = [r for r in rows if r["status"] == "scored"]
    n = len(s)
    fin = [r for r in s if r["actual_method"] in ("KO/TKO", "Submission") and r["method"] == r["actual_method"] and r["winner_hit"]]
    return {"n": n, "winner_hits": sum(r["winner_hit"] for r in s), "method_hits": sum(r["method_hit"] for r in s),
            "round_hits": sum(r["round_hit"] for r in s),
            "winner_rate": (sum(r["winner_hit"] for r in s) / n) if n else None,
            "method_rate": (sum(r["method_hit"] for r in s) / n) if n else None,
            "round_rate_when_method_right": (sum(r["round_hit"] for r in fin) / len(fin)) if fin else None}


def _bout_out(r: dict | None) -> dict | None:
    if r is None:
        return None
    return {"made_at": r["made_at"], "days_ahead": r["days_ahead"], "winner": r["winner_name"], "p_win": r["p_win"],
            "method": r["method"], "p_method": r["p_method"], "round": r["round"], "status": r["status"],
            "actual_winner_id": r["actual_winner_id"], "actual_method": r["actual_method"], "actual_round": r["actual_round"],
            "winner_hit": r["winner_hit"], "method_hit": r["method_hit"], "round_hit": r["round_hit"],
            "fighter1": r["fighter1_name"], "fighter2": r["fighter2_name"]}


def called_it(max_rank: int = 3) -> list[dict[str, Any]]:
    """Events whose real main event a pre-announcement headliner prediction ranked within ``max_rank``."""
    from .tracking import _outcome_for

    rows = db.query("""SELECT * FROM predictions WHERE main_event_announced=0 AND scored_at IS NOT NULL
                       AND outcome_rank IS NOT NULL ORDER BY created_at""")
    by_event: dict[str, list[dict]] = {}
    for r in rows:
        by_event.setdefault(r["event_id"] or r["event_name"], []).append(r)
    out = []
    for key, preds in by_event.items():
        last = preds[-1]                                 # the last prediction made before the announcement
        best = min(p["outcome_rank"] for p in preds)
        if best > max_rank:
            continue
        first_hit = next((p for p in preds if p["outcome_rank"] == best), last)
        outcome = _outcome_for(last["event_id"], last["event_name"], last["event_date"])
        pair = _pair_key(*sorted(outcome["ids"])) if outcome and len(outcome["ids"]) == 2 else None
        picks = db.query("SELECT rowid, * FROM pick_log WHERE pair=? AND event_date BETWEEN date(?, '-2 day') AND date(?, '+2 day')",
                         (pair, last["event_date"], last["event_date"])) if pair else []
        first_pick = next((p for p in picks if p["kind"] == "first"), None)
        last_pick = next((p for p in picks if p["kind"] == "last"), None)
        days_early = (date.fromisoformat(last["event_date"]) - date.fromisoformat(first_hit["created_at"][:10])).days
        perfect = bool(best == 1 and last_pick and last_pick["winner_hit"] and last_pick["method_hit"])
        out.append({"event_name": last["event_name"], "event_date": last["event_date"], "main_event": last["outcome_pair"],
                    "best_rank": best, "rank_at_last_prediction": last["outcome_rank"],
                    "probability": first_hit["outcome_prob"], "called_on": first_hit["created_at"][:10],
                    "days_before_event": days_early, "first_pick": _bout_out(first_pick), "last_pick": _bout_out(last_pick),
                    "perfect_call": perfect,
                    "perfect_with_round": bool(perfect and last_pick["round_hit"])})
    out.sort(key=lambda r: r["event_date"], reverse=True)
    return out


def live_record() -> dict[str, Any]:
    try:
        rows = db.query("SELECT rowid, * FROM pick_log WHERE kind='last'")
    except Exception:
        rows = []
    events: dict[str, dict] = {}
    for r in rows:
        if r["status"] != "scored":
            continue
        e = events.setdefault(r["event_id"], {"event_name": r["event_name"], "event_date": r["event_date"], "bouts": []})
        e["bouts"].append(_bout_out(r))
    recent = sorted(events.values(), key=lambda e: e["event_date"], reverse=True)[:12]
    for e in recent:
        e["summary"] = {"n": len(e["bouts"]), "winner_hits": sum(b["winner_hit"] or 0 for b in e["bouts"]),
                        "method_hits": sum(b["method_hit"] or 0 for b in e["bouts"])}
    calls = called_it()
    main_rows = [r for r in rows if r["is_main_event"]]
    pending = len({r["event_id"] for r in rows if r["status"] is None})
    return {
        "generated_at": db.utcnow_iso(),
        "fight_picks": {"all": _pick_summary(rows), "main_events": _pick_summary(main_rows), "pending_events": pending,
                        "recent_events": recent},
        "called_it": calls,
        "perfect_calls": sum(c["perfect_call"] for c in calls),
        "definitions": {
            "Called it": "The real main event was ranked #1 (or top 3) by a headliner prediction made BEFORE the main "
                         "event was announced. 'Days early' counts from that prediction to fight night.",
            "Perfect call": "Headliner ranked #1 before the announcement, and the fight pick (made before fight night) "
                            "got the winner AND the method (KO/TKO, submission or decision) right.",
            "Fight picks": "Scored with the last pick made before the event. Cancelled or changed bouts are left out.",
        },
        "disclaimer": "Live results of statistical predictions; past hits do not make future picks reliable.",
    }


def run() -> dict[str, Any]:
    out = {"scored": score_fight_picks()}
    try:
        out["logged"] = log_fight_picks()
    except Exception as exc:   # no fight-pick model yet
        log.warning("fight-pick logging skipped: %s", exc)
        out["logged"] = {"error": str(exc)}
    return out
