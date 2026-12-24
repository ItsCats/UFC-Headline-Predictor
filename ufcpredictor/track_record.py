"""Track-record analytics for the website: how trustworthy the fight picks are, shown the way the best model sites do.

Two kinds of evidence, always labelled separately:

* **Tested** - the fight-pick backtest: every UFC bout since 2015 predicted by a model trained only on earlier years
  (``backtest_bouts`` in the model file: per-bout probabilities p0..p5, corner A = the bout's fighter 1).
* **Live** - the pick log: the last pick made before fight night for every bout the site published, scored afterwards.

From them: confidence tiers (Strong / Lean / Toss-up) with their hit rates, calibration and Brier score, baselines on
the same fights (Elo only, the betting favourite when ``espn_odds`` has it), each fighter's model record, the biggest
upsets by the model's own probability, the most / least predictable fighters, generated post-event facts and the pick
change log. Nothing here mentions odds numbers or sportsbooks: only who the favourite was, for honest comparison.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from . import db
from .logging_setup import get_logger

log = get_logger("track_record")

# confidence tiers on the pick's win probability; published with their hit rates
TIERS = [("Strong", 0.70), ("Lean", 0.60), ("Toss-up", 0.0)]
TIER_RANGES = [("Strong", 0.70, 1.0), ("Lean", 0.60, 0.70), ("Toss-up", 0.50, 0.60)]
MIN_FIGHTS_PREDICTABLE = 6


def tier(p_win: float | None) -> str | None:
    if p_win is None or (isinstance(p_win, float) and math.isnan(p_win)):
        return None
    p = max(p_win, 1 - p_win)
    return next(name for name, lo in TIERS if p >= lo)


def _rate(hits: int, n: int) -> float | None:
    return hits / n if n else None


# --------------------------------------------------------------------------- data
def _backtest_rows() -> list[dict]:
    """Tested bouts joined to the bouts table: fighter ids / names, winner, date, event, p(fighter 1 wins)."""
    from . import fight_picks as F

    bundle = F.load()
    bb = (bundle or {}).get("backtest_bouts")
    if bb is None or len(bb) == 0:
        return []
    meta = {r["bout_id"]: r for r in db.query(
        """SELECT b.bout_id, b.fighter1_id, b.fighter2_id, b.fighter1_name, b.fighter2_name, b.winner_id, b.method,
                  b.round, b.time_sec, b.weight_class, b.is_main_event, b.is_title_bout, e.event_id, e.name AS event_name, e.date
           FROM bouts b JOIN events e ON e.event_id = b.event_id""")}
    rows = []
    for r in bb.to_dict("records"):
        m = meta.get(r["bout_id"])
        if not m or not m["winner_id"]:
            continue
        pa = float(r["p0"] + r["p1"] + r["p2"])
        a_won = m["winner_id"] == m["fighter1_id"]
        rows.append({**m, "pa": pa, "a_won": a_won, "hit": (pa >= 0.5) == a_won,
                     "p_winner": pa if a_won else 1 - pa, "year": int(r["year"])})
    return rows


def _live_rows() -> list[dict]:
    try:
        return db.query("""SELECT * FROM pick_log WHERE kind='last' AND status='scored' ORDER BY event_date""")
    except Exception:   # no pick log yet
        return []


def _favourites() -> dict[str, tuple[str, float]]:
    """bout_id -> (favourite fighter id, implied probability), when the ESPN odds source has it."""
    try:
        from .sources import espn_odds

        return espn_odds.favourites_by_bout()
    except Exception as exc:
        log.info("favourites unavailable: %s", exc)
        return {}


# --------------------------------------------------------------------------- trust panel
def _summary(rows: list[dict], p_key: str, hit_key: str) -> dict[str, Any]:
    n = len(rows)
    hits = sum(1 for r in rows if r[hit_key])
    tiers = []
    for name, lo, hi in TIER_RANGES:
        sub = [r for r in rows if tier(r[p_key]) == name]
        h = sum(1 for r in sub if r[hit_key])
        tiers.append({"tier": name, "from": lo, "to": hi, "n": len(sub), "hits": h, "rate": _rate(h, len(sub))})
    return {"n": n, "hits": hits, "rate": _rate(hits, n), "tiers": tiers}


def trust_panel() -> dict[str, Any]:
    """Everything the 'Can you trust the fight picks?' panel shows."""
    from . import fight_picks as F

    bundle = F.load() or {}
    ev = bundle.get("evaluation") or {}
    bt = _backtest_rows()
    for r in bt:
        r["p_pick"] = max(r["pa"], 1 - r["pa"])
    tested = _summary(bt, "p_pick", "hit")
    if bt:
        tested["brier"] = sum((r["pa"] - (1.0 if r["a_won"] else 0.0)) ** 2 for r in bt) / len(bt)
        tested["years"] = [min(r["year"] for r in bt), max(r["year"] for r in bt)]
    tested["calibration"] = ev.get("confidence_buckets") or []
    baselines = []
    if ev.get("elo_winner_accuracy") is not None and ev.get("n_bouts"):
        baselines.append({"key": "elo", "label": "Pick the higher Elo rating", "n": ev["n_bouts"],
                          "rate": ev["elo_winner_accuracy"], "model_rate": ev.get("winner_accuracy")})
    fav = _favourites()
    both = [r for r in bt if r["bout_id"] in fav]
    if both:
        fh = sum(1 for r in both if fav[r["bout_id"]][0] == r["winner_id"])
        mh = sum(1 for r in both if r["hit"])
        agree = [r for r in both if (fav[r["bout_id"]][0] == r["fighter1_id"]) == (r["pa"] >= 0.5)]
        dis = [r for r in both if r not in agree]
        baselines.append({"key": "favourite", "label": "Pick the betting favourite", "n": len(both),
                          "rate": fh / len(both), "model_rate": mh / len(both),
                          "disagreements": len(dis), "model_right_when_disagree": sum(1 for r in dis if r["hit"])})
    live = _live_rows()
    for r in live:
        r["p_pick"] = r["p_win"]
        r["hit"] = bool(r["winner_hit"])
    live_s = _summary(live, "p_pick", "hit")
    if live:
        live_s["events"] = len({r["event_id"] for r in live})
        live_s["since"] = live[0]["event_date"]
    from . import versions as V

    return {"tiers_definition": [{"tier": n, "from": lo, "to": hi} for n, lo, hi in TIER_RANGES], "version": V.public_state(),
            "tested": tested, "baselines": baselines, "live": live_s,
            "model": {"trained_at": bundle.get("trained_at"), "n_bouts": bundle.get("n_bouts"),
                      "version": bundle.get("feature_signature")},
            "note": ("Tested = every UFC fight since 2015 predicted by a model trained only on earlier years. Live = the "
                     "last pick published before fight night, scored afterwards. Betting favourites usually win about "
                     "two thirds of UFC fights; a statistical model that never sees the odds of the fight it picks is "
                     "expected to trail them slightly - the point of showing it is honesty, not to suggest betting.")}


# --------------------------------------------------------------------------- per fighter, upsets, predictability
def fighter_records() -> dict[str, dict[str, Any]]:
    """fighter_id -> {tested: {n, hits}, live: {n, hits}} - "the model is 7-3 on fights involving X"."""
    out: dict[str, dict[str, Any]] = defaultdict(lambda: {"tested": {"n": 0, "hits": 0}, "live": {"n": 0, "hits": 0}})
    for r in _backtest_rows():
        for f in (r["fighter1_id"], r["fighter2_id"]):
            if f:
                out[f]["tested"]["n"] += 1
                out[f]["tested"]["hits"] += int(r["hit"])
    for r in _live_rows():
        for f in (r["fighter1_id"], r["fighter2_id"]):
            if f:
                out[f]["live"]["n"] += 1
                out[f]["live"]["hits"] += int(bool(r["winner_hit"]))
    return dict(out)


def _bout_item(r: dict) -> dict:
    winner_is_a = r["a_won"]
    return {"bout_id": r["bout_id"], "date": r["date"], "event": r["event_name"], "event_id": r["event_id"],
            "winner": r["fighter1_name"] if winner_is_a else r["fighter2_name"],
            "winner_id": r["fighter1_id"] if winner_is_a else r["fighter2_id"],
            "loser": r["fighter2_name"] if winner_is_a else r["fighter1_name"],
            "loser_id": r["fighter2_id"] if winner_is_a else r["fighter1_id"],
            "p_winner": r["p_winner"], "method": r["method"], "round": r["round"], "weight_class": r["weight_class"],
            "main_event": bool(r["is_main_event"]), "title": bool(r["is_title_bout"])}


def upsets(limit: int = 60) -> list[dict]:
    """Biggest upsets by the model's tested pre-fight probability for the eventual winner (lowest first)."""
    rows = sorted(_backtest_rows(), key=lambda r: r["p_winner"])
    return [_bout_item(r) for r in rows[:limit]]


def predictability(limit: int = 25) -> dict[str, list[dict]]:
    """Fighters the model reads best / worst (tested fights; at least MIN_FIGHTS_PREDICTABLE each)."""
    acc: dict[str, dict[str, Any]] = {}
    for r in _backtest_rows():
        for side, f in (("1", r["fighter1_id"]), ("2", r["fighter2_id"])):
            if not f:
                continue
            a = acc.setdefault(f, {"fighter_id": f, "name": r[f"fighter{side}_name"], "n": 0, "hits": 0, "ll": 0.0})
            a["n"] += 1
            a["hits"] += int(r["hit"])
            a["ll"] += -math.log(max(r["p_winner"], 1e-6))
    rows = [{**a, "rate": a["hits"] / a["n"], "log_loss": a["ll"] / a["n"]} for a in acc.values()
            if a["n"] >= MIN_FIGHTS_PREDICTABLE]
    for r in rows:
        r.pop("ll", None)
    most = sorted(rows, key=lambda r: (-r["rate"], r["log_loss"]))[:limit]
    least = sorted(rows, key=lambda r: (r["rate"], -r["log_loss"]))[:limit]
    return {"most": most, "least": least, "min_fights": MIN_FIGHTS_PREDICTABLE}


# --------------------------------------------------------------------------- per event: facts, changes, lock
def _completed_event_for(name: str, when: str) -> dict | None:
    lo = (date.fromisoformat(when) - timedelta(days=2)).isoformat()
    hi = (date.fromisoformat(when) + timedelta(days=2)).isoformat()
    evs = db.query("SELECT event_id, name, date FROM events WHERE status='completed' AND date BETWEEN ? AND ?", (lo, hi))
    if not evs:
        return None
    key = (name or "").split(":")[0].strip().lower()
    return next((e for e in evs if (e["name"] or "").lower().startswith(key)), evs[0])


def event_facts(event_name: str, event_date: str, live: list[dict]) -> list[str]:
    """Generated post-event facts ("by the numbers") for a completed event."""
    ev = _completed_event_for(event_name, event_date)
    facts: list[str] = []
    if not ev:
        return facts
    bouts = db.query("SELECT * FROM bouts WHERE event_id=? ORDER BY bout_order", (ev["event_id"],))
    dec = [b for b in bouts if b["winner_id"] and b["method"] in ("KO/TKO", "SUB")]
    if bouts:
        n_ko = sum(1 for b in bouts if b["method"] == "KO/TKO")
        n_sub = sum(1 for b in bouts if b["method"] == "SUB")
        n_dec = sum(1 for b in bouts if (b["method"] or "").startswith("DEC"))
        facts.append(f"{len(dec)} of {len(bouts)} fights ended inside the distance ({n_ko} KO/TKO, {n_sub} submissions); "
                     f"{n_dec} went to the judges.")
        avg = db.query("""SELECT AVG(CASE WHEN method IN ('KO/TKO','SUB') THEN 1.0 ELSE 0 END) r FROM bouts b
                          JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?""",
                       ((date.fromisoformat(ev["date"]) - timedelta(days=365)).isoformat(),))[0]["r"]
        if avg:
            facts.append(f"Finish rate {len(dec) / len(bouts):.0%} - the UFC average over the past year was {avg:.0%}.")
        fast = [b for b in dec if b["round"] and b["time_sec"]]
        if fast:
            b = min(fast, key=lambda b: ((b["round"] or 1) - 1) * 300 + (b["time_sec"] or 0))
            w = b["fighter1_name"] if b["winner_id"] == b["fighter1_id"] else b["fighter2_name"]
            how = "KO/TKO" if b["method"] == "KO/TKO" else "submission"
            facts.append(f"Fastest finish: {w} by {how} at {b['time_sec'] // 60}:{b['time_sec'] % 60:02d} of round {b['round']}.")
    scored = [r for r in live if r["status"] == "scored"]
    if scored:
        hits = sum(1 for r in scored if r["winner_hit"])
        facts.append(f"The model's final picks went {hits}-{len(scored) - hits} on winners"
                     f" and got the method right in {sum(1 for r in scored if r['winner_hit'] and r['method_hit'])} of them.")
        miss = [r for r in scored if not r["winner_hit"] and r["p_win"]]
        if miss:
            r = max(miss, key=lambda r: r["p_win"])
            names = {r["fighter1_id"]: r["fighter1_name"], r["fighter2_id"]: r["fighter2_name"]}
            facts.append(f"Biggest upset by the model's numbers: {names.get(r['actual_winner_id'], 'the underdog')} beat "
                         f"{r['winner_name']}, whom the model gave a {r['p_win']:.0%} chance.")
        best = [r for r in scored if r["winner_hit"] and r["method_hit"] and r["round_hit"]]
        if best:
            facts.append("Exact calls (winner, method and round): " + ", ".join(r["winner_name"] for r in best) + ".")
    return facts


def pick_changes(event_id: str) -> list[dict]:
    """Bouts whose pick changed between the first published pick and the last one (news in itself)."""
    try:
        rows = db.query("SELECT * FROM pick_log WHERE event_id=?", (event_id,))
    except Exception:
        return []
    first = {r["pair"]: r for r in rows if r["kind"] == "first"}
    out = []
    for r in rows:
        if r["kind"] != "last":
            continue
        f = first.get(r["pair"])
        if f and f["winner_id"] != r["winner_id"]:
            out.append({"fight": f"{r['fighter1_name']} vs. {r['fighter2_name']}", "first_pick": f["winner_name"],
                        "first_p": f["p_win"], "first_at": f["made_at"], "last_pick": r["winner_name"], "last_p": r["p_win"],
                        "last_at": r["made_at"]})
    return out


def picks_lock(event_id: str) -> dict | None:
    """When the final picks were made and a SHA-256 of them (the 'frozen picks' fingerprint)."""
    try:
        rows = db.query("""SELECT pair, winner_id, p_win, method, round, made_at FROM pick_log
                           WHERE event_id=? AND kind='last' ORDER BY pair""", (event_id,))
    except Exception:
        return None
    if not rows:
        return None
    canon = json.dumps([[r["pair"], r["winner_id"], round(r["p_win"] or 0, 4), r["method"], r["round"]] for r in rows],
                       separators=(",", ":"))
    return {"locked_at": max(r["made_at"] for r in rows), "sha256": hashlib.sha256(canon.encode()).hexdigest(),
            "n": len(rows)}


def _favourite(event_id: str, f1: str, f2: str, when: str | None) -> tuple[str, float] | None:
    """The betting favourite of a bout (ESPN line captured before the fight; for past cards also the archive)."""
    try:
        from .sources import espn_odds
    except Exception:
        return None
    try:
        fav = espn_odds.upcoming_favourite(event_id, f1, f2)
        if fav or not when:
            return fav
        lo = (date.fromisoformat(when) - timedelta(days=2)).isoformat()
        hi = (date.fromisoformat(when) + timedelta(days=2)).isoformat()
        r = db.query("""SELECT f.favourite_id, f.p_favourite FROM bout_favourites f JOIN bouts b ON b.bout_id = f.bout_id
                        JOIN events e ON e.event_id = b.event_id WHERE e.date BETWEEN ? AND ? AND f.favourite_id IS NOT NULL
                        AND ((b.fighter1_id=? AND b.fighter2_id=?) OR (b.fighter1_id=? AND b.fighter2_id=?)) LIMIT 1""",
                     (lo, hi, f1, f2, f2, f1))
        return (r[0]["favourite_id"], r[0]["p_favourite"]) if r else None
    except Exception:
        return None


def start_times(event_id: str) -> dict[str, str | None] | None:
    try:
        from .sources import espn_odds

        st = espn_odds.event_start_times(event_id)
        return st if st and st.get("first_bout_utc") else None
    except Exception:
        return None


def event_extras(event_id: str, name: str, when: str, past: bool, bouts: list[dict] | None = None) -> dict[str, Any]:
    """Per-event additions for the event page: pick changes, lock fingerprint, post-event facts, start times, and
    the model against the betting favourite (who the favourite is only - never odds or bookmakers)."""
    out: dict[str, Any] = {"pick_changes": pick_changes(event_id), "lock": picks_lock(event_id) if past else None}
    if past:
        try:
            live = db.query("SELECT * FROM pick_log WHERE event_id=? AND kind='last'", (event_id,))
        except Exception:
            live = []
        out["facts"] = event_facts(name, when, live)
        scored = [r for r in live if r["status"] == "scored"]
        both, dis = [], []
        for r in scored:
            fav = _favourite(event_id, r["fighter1_id"], r["fighter2_id"], when)
            if not fav:
                continue
            item = {"fight": f"{r['fighter1_name']} vs. {r['fighter2_name']}", "model_pick": r["winner_name"],
                    "model_right": bool(r["winner_hit"]), "favourite_right": fav[0] == r["actual_winner_id"],
                    "favourite_id": fav[0], "model_pick_id": r["winner_id"]}
            both.append(item)
            if fav[0] != r["winner_id"]:
                dis.append(item)
        if both:
            out["vs_favourites"] = {"n": len(both), "model": sum(x["model_right"] for x in both),
                                    "favourites": sum(x["favourite_right"] for x in both),
                                    "disagreements": dis, "model_right_when_disagree": sum(x["model_right"] for x in dis)}
    else:
        out["start"] = start_times(event_id)
        dis = []
        for b in bouts or []:
            f1, f2 = b["fighter1"].get("fighter_id"), b["fighter2"].get("fighter_id")
            fav = _favourite(event_id, f1, f2, None) if f1 and f2 else None
            if fav and b.get("pick") and fav[0] != b["pick"]["winner_id"]:
                dis.append({"fight": f"{b['fighter1']['name']} vs. {b['fighter2']['name']}", "model_pick": b["pick"]["winner"],
                            "p_win": b["pick"]["p_win"],
                            "favourite": b["fighter1"]["name"] if fav[0] == f1 else b["fighter2"]["name"]})
        out["disagreements"] = dis
        out["favourites_known"] = sum(1 for b in bouts or [] if b["fighter1"].get("fighter_id") and b["fighter2"].get("fighter_id")
                                      and _favourite(event_id, b["fighter1"]["fighter_id"], b["fighter2"]["fighter_id"], None))
    return out
