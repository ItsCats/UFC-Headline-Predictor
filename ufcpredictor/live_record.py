"""Live track record: fight picks scored after every event, and the headliner calls made before announcements.

* ``log_fight_picks`` - every day, the fight pick (winner / method / round) of every announced bout of every
  upcoming event is stored twice: the *first* pick ever made for that bout (kept forever) and the *last* pick made
  before fight night (overwritten daily). Bouts are keyed by the two fighters, so a replaced opponent is a new bout.
* ``score_fight_picks`` - once an event has taken place, each logged bout is matched to the real result (same two
  fighters, event date +-2 days) and scored: winner, method (KO/TKO / submission / decision) and round. Bouts that
  never happened (cancelled, opponent replaced) are marked ``no_contest_or_cancelled`` and left out of the totals.
* ``live_record`` - the payload of the Model Performance "Called it" section: every event whose real main event
  the headliner model ranked #1 (or top 3) *before* it was announced, how many days early, and what the fight pick
  said about that main event - a "perfect call" when the headliner, the winner and the method were all right -
  the MatchCast next-opponent calls (``nextfight_calls``, scored by ``matchcast.score_calls``) and the BonusCast
  bonus picks (``bonus_log``, scored by ``bonuscast.score_predictions``).
* ``run`` - the daily "track" step: scores and logs the fight picks, the MatchCast next-opponent predictions and the
  BonusCast bonus picks.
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


def _name_key(name: str | None) -> str | None:
    """Stand-in id for a fighter UFCStats has no page for yet (typically a late-notice debut): "name:<slug>"."""
    from .seo import slugify

    return f"name:{slugify(name)}" if name else None


def _fid(f: dict) -> str | None:
    return f.get("fighter_id") or _name_key(f.get("name"))


def _same(fid: str | None, name: str | None, row_id: str | None, row_name: str | None) -> bool:
    """Does a logged fighter (id - real or "name:<slug>" - and name) match this fighter of a result? By id when the
    result has one, else by name (ESPN fighters not yet linked to ours)."""
    if not fid:
        return False
    if fid.startswith("name:"):
        return _name_key(row_name) == fid
    if row_id:
        return fid == row_id
    return bool(name) and _name_key(row_name) == _name_key(name)


def _match(r: dict, f1_id, f1_name, f2_id, f2_name, winner_id, winner_name) -> tuple[bool, str | None]:
    """(is this result the logged bout r?, the winner as r's own id or None). Ids first, names for "name:" ids."""
    a, b = r["fighter1_id"], r["fighter2_id"]
    sides = None
    na, nb = r.get("fighter1_name"), r.get("fighter2_name")
    if _same(a, na, f1_id, f1_name) and _same(b, nb, f2_id, f2_name):
        sides = {1: a, 2: b}
    elif _same(a, na, f2_id, f2_name) and _same(b, nb, f1_id, f1_name):
        sides = {1: b, 2: a}
    if not sides:
        return False, None
    if winner_id and winner_id == f1_id or (not winner_id and winner_name and winner_name == f1_name):
        return True, sides[1]
    if winner_id and winner_id == f2_id or (not winner_id and winner_name and winner_name == f2_name):
        return True, sides[2]
    return True, None


# --------------------------------------------------------------------------- logging
def _card_started(ev: dict) -> bool:
    """True once the event's first bout has begun.

    ESPN's start time decides alone when it is known: the event's date is local, so a Sunday card in Australia starts
    while its date is still tomorrow in UTC, and a late US card when it is already yesterday. Without a start time the
    date decides, from noon UTC on fight day."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    try:
        from .sources import espn_odds

        st = (espn_odds.event_start_times(ev["event_id"]) or {}).get("first_bout_utc")
        if st:
            return now >= datetime.fromisoformat(st.replace("Z", "+00:00"))
    except Exception:
        pass
    today = date.today().isoformat()
    if not ev.get("date") or ev["date"] > today:
        return False
    return ev["date"] < today or now.hour >= 12


def lock(kind: str, cards: list[dict]) -> None:
    """Keep the payload of every card that has not started; its last copy is what the site shows from then on."""
    rows = [{"event_id": c["event"]["event_id"], "kind": kind, "event_date": c["event"]["date"], "payload": json.dumps(c, default=str),
             "made_at": db.utcnow_iso()} for c in cards if not _card_started(c["event"])]
    with db.session() as conn:
        db.upsert_many(conn, "locked_cards", rows, ["event_id", "kind"], update_cols=["event_date", "payload", "made_at"])
        conn.execute("DELETE FROM locked_cards WHERE event_date < ?", ((date.today() - timedelta(days=30)).isoformat(),))


def shown(kind: str, cards: list[dict]) -> list[dict]:
    """The cards as the site shows them: a card that has started keeps its last payload from before the first bout, like
    the record does, so a refresh during the card cannot change a pick."""
    out = []
    for c in cards:
        rows = (db.query("SELECT payload FROM locked_cards WHERE event_id=? AND kind=?", (c["event"]["event_id"], kind))
                if _card_started(c["event"]) else [])
        out.append(json.loads(rows[0]["payload"]) if rows else c)
    return out


def log_fight_picks() -> dict[str, int]:
    """Store today's fight picks for every upcoming announced bout (first + latest)."""
    from .fight_picks import upcoming_picks

    db.init_db()
    now = db.utcnow_iso()
    first_rows, last_rows = [], []
    cards = upcoming_picks()
    lock("picks", cards)
    for card in cards:
        ev = card["event"]
        if _card_started(ev):   # picks are frozen once the card begins (fight-night rebuilds must not change them)
            continue
        days = (date.fromisoformat(ev["date"]) - date.today()).days
        for b in card["bouts"]:
            f1, f2 = _fid(b["fighter1"]), _fid(b["fighter2"])   # a fighter UFCStats has no page for yet: "name:<slug>"
            if not f1 or not f2:
                continue
            pk = b["pick"]       # the published version's pick; the payload (bout JSON) holds both versions (versions.py)
            win_id = pk["winner_id"] or (f1 if pk["winner"] == b["fighter1"]["name"] else
                                         f2 if pk["winner"] == b["fighter2"]["name"] else None)
            row = {"event_id": ev["event_id"], "pair": _pair_key(f1, f2), "event_name": ev["name"], "event_date": ev["date"],
                   "fighter1_id": f1, "fighter2_id": f2, "fighter1_name": b["fighter1"]["name"],
                   "fighter2_name": b["fighter2"]["name"], "is_main_event": int(b["is_main_event"]), "made_at": now,
                   "days_ahead": days, "winner_id": win_id, "winner_name": pk["winner"], "p_win": pk["p_win"],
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
        # the ids go with the names: a source can list the two fighters the other way round from one day to the next
        db.upsert_many(conn, "pick_log", last_rows, ["event_id", "pair", "kind"],
                       update_cols=["event_name", "event_date", "fighter1_id", "fighter2_id", "fighter1_name", "fighter2_name", "is_main_event",
                                    "made_at", "days_ahead", "winner_id", "winner_name", "p_win", "method", "p_method",
                                    "round", "payload"])
    return {"bouts_logged": len(last_rows)}


# --------------------------------------------------------------------------- scoring
_METHOD = {"KO/TKO": "KO/TKO", "SUB": "Submission", "DEC_U": "Decision", "DEC_S": "Decision", "DEC_M": "Decision"}


def _espn_results(event_id: str, event_date: str) -> list[dict]:
    """Results of a just-finished card from ESPN (UFCStats can take a day): one dict per finished bout (our fighter
    ids where ESPN's are linked, and the names), matched to the logged bouts by ``_match``.

    Used only while UFCStats has no result yet; ESPN posts official results as each fight ends, so fight-night
    rebuilds can score picks (and grade the "you vs the model" game) during the card."""
    from .sources import espn

    espn_id = event_id.split(":", 1)[1] if event_id.startswith("espn:") else None
    if not espn_id:
        r = db.query("SELECT espn_id FROM events WHERE event_id=?", (event_id,))
        espn_id = r[0]["espn_id"] if r and r[0]["espn_id"] else None
    if not espn_id:
        return []
    try:
        card = espn.event_card(espn_id, event_date)
    except Exception as exc:
        log.info("ESPN results for %s unavailable: %s", event_id, exc)
        return []
    by_espn = {r["espn_id"]: r["fighter_id"] for r in db.query("SELECT fighter_id, espn_id FROM fighters WHERE espn_id IS NOT NULL")}
    out = []
    for b in card.get("bouts") or []:
        if b.get("status") != "post" or b.get("cancelled") or b.get("is_tba"):
            continue
        f1 = by_espn.get((b.get("fighter1_ref") or {}).get("espn_id"))
        f2 = by_espn.get((b.get("fighter2_ref") or {}).get("espn_id"))
        out.append({"fighter1_id": f1, "fighter2_id": f2, "fighter1_name": b["fighter1_name"],
                    "fighter2_name": b["fighter2_name"], "winner_name": b.get("winner_name"), "result": b.get("result"),
                    "method": b.get("method"), "round": b.get("round")})
    return out


def score_fight_picks() -> dict[str, int]:
    """Score logged picks whose event has taken place (UFCStats results; ESPN for the first days after a card)."""
    # fight night: a card that started yesterday (UTC) or today can already have results, and so can one dated tomorrow
    # (a Sunday card in Australia starts on Saturday UTC); a card that has not started has none and stays pending
    latest = (date.today() + timedelta(days=1)).isoformat()
    # also re-check bouts an earlier run closed as "cancelled" although they had a winner but no method yet (ESPN posts
    # the winner of a fight before its method)
    rows = db.query("""SELECT rowid, * FROM pick_log WHERE event_date <= ? AND (scored_at IS NULL OR
                       (status='no_contest_or_cancelled' AND actual_winner_id IS NOT NULL AND actual_method IS NULL))""",
                    (latest,))
    espn_cache: dict[str, list[dict]] = {}
    scored = cancelled = 0
    updates, reopen = [], []
    for r in rows:
        lo = (date.fromisoformat(r["event_date"]) - timedelta(days=2)).isoformat()
        hi = (date.fromisoformat(r["event_date"]) + timedelta(days=2)).isoformat()
        real = [x for x in (r["fighter1_id"], r["fighter2_id"]) if x and not x.startswith("name:")]
        q = ",".join("?" * len(real))
        cands = db.query(f"""SELECT b.* FROM bouts b JOIN events e USING(event_id) WHERE e.date BETWEEN ? AND ?
                             AND (b.fighter1_id IN ({q}) OR b.fighter2_id IN ({q}))""", (lo, hi, *real, *real)) if real else []
        b = None
        for c in cands:
            ok, w = _match(r, c["fighter1_id"], c["fighter1_name"], c["fighter2_id"], c["fighter2_name"], c["winner_id"], None)
            if ok:
                b = {"winner_id": w, "result": c["result"], "method": c["method"], "round": c["round"]}
                break
        if b is None and r["event_date"] >= (date.today() - timedelta(days=3)).isoformat():
            if r["event_id"] not in espn_cache:
                espn_cache[r["event_id"]] = _espn_results(r["event_id"], r["event_date"])
            for c in espn_cache[r["event_id"]]:
                ok, w = _match(r, c["fighter1_id"], c["fighter1_name"], c["fighter2_id"], c["fighter2_name"], None,
                               c["winner_name"])
                if ok and c["result"] in ("win", "draw", "nc"):
                    b = {"winner_id": w, "result": c["result"], "method": c["method"], "round": c["round"]}
                    break
        recent = r["event_date"] >= (date.today() - timedelta(days=4)).isoformat()
        if b is None:
            if not recent:   # results are in by now: it did not happen
                updates.append({"id": r["rowid"], "status": "no_contest_or_cancelled", "aw": None, "am": None, "ar": None,
                                "wh": None, "mh": None, "rh": None})
                cancelled += 1
            continue
        method = _METHOD.get(b["method"])
        if b["result"] == "win" and method is None and recent:
            if r["status"]:   # wrongly closed by an earlier run: back to pending
                reopen.append(r["rowid"])
            continue   # winner posted, method not yet: score it on a later run
        if b["result"] != "win" or method is None:
            updates.append({"id": r["rowid"], "status": "no_contest_or_cancelled", "aw": b["winner_id"], "am": b["method"],
                            "ar": b["round"], "wh": None, "mh": None, "rh": None})
            cancelled += 1
            continue
        wh = int(b["winner_id"] == r["winner_id"])
        mh = int(wh and method == r["method"])
        rh = int(mh and method != "Decision" and r["round"] is not None and b["round"] is not None and int(b["round"]) == int(r["round"]))
        updates.append({"id": r["rowid"], "status": "scored", "aw": b["winner_id"], "am": method, "ar": b["round"],
                        "wh": wh, "mh": mh, "rh": rh})
        scored += 1
    with db.session() as conn:
        conn.executemany("""UPDATE pick_log SET status=:status, actual_winner_id=:aw, actual_method=:am, actual_round=:ar,
                            winner_hit=:wh, method_hit=:mh, round_hit=:rh, scored_at=datetime('now') WHERE rowid=:id""",
                         updates)
        conn.executemany("""UPDATE pick_log SET status=NULL, actual_winner_id=NULL, actual_method=NULL, actual_round=NULL,
                            scored_at=NULL WHERE rowid=?""", [(x,) for x in reopen])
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
    try:   # MatchCast: next opponents named (#1) at least 60 days before the bout was announced
        from .matchcast import calls as nextfight_calls

        nf_calls = nextfight_calls()
    except Exception as exc:
        log.info("MatchCast calls unavailable: %s", exc)
        nf_calls = []
    try:   # BonusCast: the #1 Fight of the Night pick and the top-2 Performance of the Night picks of scored cards
        from .bonuscast import live_summary as bonus_summary

        bonus = bonus_summary()
    except Exception as exc:
        log.info("BonusCast record unavailable: %s", exc)
        bonus = None
    main_rows = [r for r in rows if r["is_main_event"]]
    pending = len({r["event_id"] for r in rows if r["status"] is None})
    return {
        "generated_at": db.utcnow_iso(),
        "fight_picks": {"all": _pick_summary(rows), "main_events": _pick_summary(main_rows), "pending_events": pending,
                        "recent_events": recent},
        "called_it": calls,
        "perfect_calls": sum(c["perfect_call"] for c in calls),
        "nextfight_calls": nf_calls,
        "nextfight_calls_count": len(nf_calls),
        "bonus": bonus,
        "definitions": {
            "Called it": "The real main event was ranked #1 (or top 3) by a headliner prediction made BEFORE the main "
                         "event was announced. 'Days early' counts from that prediction to fight night.",
            "Perfect call": "Headliner ranked #1 before the announcement, and the fight pick (made before fight night) "
                            "got the winner AND the method (KO/TKO, submission or decision) right.",
            "Fight picks": "Scored with the last pick made before the event. Cancelled or changed bouts are left out.",
            "Bonus picks": "BonusCast's last prediction before fight night: whether its #1 Fight of the Night pick won "
                           "Fight of the Night, and how many of its top two Performance of the Night picks produced one.",
            "Next opponent called": "MatchCast's #1 predicted next opponent for a fighter, logged at least 60 days "
                                    "before the bout first appeared on an announced card. 'Days early' counts from "
                                    "the first such prediction to that announcement.",
        },
        "disclaimer": "Live results of statistical predictions; past hits do not make future picks reliable.",
    }


def run() -> dict[str, Any]:
    out = {"scored": score_fight_picks()}
    try:   # which version is published (stats only / with betting odds): decided on the results just scored
        from .versions import update_default

        out["version"] = update_default()
    except Exception as exc:
        log.warning("fight-pick version check skipped: %s", exc)
        out["version"] = {"error": str(exc)}
    try:
        out["logged"] = log_fight_picks()
    except Exception as exc:   # no fight-pick model yet
        log.warning("fight-pick logging skipped: %s", exc)
        out["logged"] = {"error": str(exc)}
    try:   # MatchCast: score announcements against the next-opponent log, then log today's predictions
        from .matchcast import track as track_nextfight

        out["nextfight"] = track_nextfight()
    except Exception as exc:
        log.warning("MatchCast logging skipped: %s", exc)
        out["nextfight"] = {"error": str(exc)}
    try:   # internal benchmark log (market_benchmark.py): CrownCast's 1-year numbers for logged questions
        from .market_benchmark import snapshot_crowncast

        out["hidden_benchmark"] = snapshot_crowncast()
    except Exception as exc:
        log.warning("hidden benchmark snapshot skipped: %s", exc)
    try:   # BonusCast: score finished cards against the bonus log, then log today's bonus picks
        from .bonuscast import track as track_bonus

        out["bonus"] = track_bonus()
    except Exception as exc:
        log.warning("BonusCast logging skipped: %s", exc)
        out["bonus"] = {"error": str(exc)}
    return out
