"""Live (prospective) accuracy tracking.

1. ``auto_predict_upcoming`` – after every data update, every upcoming event whose main event has NOT been
   announced yet gets a logged prediction (at most one per event per day).
2. ``score_announcements`` – when a main event becomes known (announced on ESPN/Wikipedia, or the event took
   place), every prediction logged *before* the announcement is scored: rank and probability the model gave the
   real pairing. If an announced bout later falls through, the event's actual main event replaces the outcome.
3. ``live_accuracy`` – a running accuracy estimate. Each event counts once (the last prediction made before its
   main event was announced). The estimate is Bayesian: a Beta prior centred on the backtest accuracy (worth
   ``PRIOR_EVENTS`` events) updated with live hits/misses, so it moves up or down with every announcement.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

from . import db
from .logging_setup import get_logger

log = get_logger("tracking")
PRIOR_EVENTS = 20          # weight of the backtest prior, in events
KS = (1, 3, 5)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def auto_predict_upcoming(max_events: int = 20) -> dict[str, Any]:
    """Log a fresh prediction for every upcoming event without an announced main event (once per day)."""
    from .errors import UFCPError
    from .predict import announced_main, predict_event, upcoming_events

    done, skipped, failed = [], [], []
    since = (_now() - timedelta(hours=20)).isoformat().replace("+00:00", "Z")
    for ev in upcoming_events()[:max_events]:
        if ev["announced_main_event"] is not None:
            skipped.append(ev["name"])
            continue
        recent = db.query("SELECT 1 FROM predictions WHERE event_id=? AND created_at>=? LIMIT 1", (ev["event_id"], since))
        if recent:
            skipped.append(ev["name"])
            continue
        try:
            predict_event(ev["event_id"], top_n=50, log_prediction=True)
            done.append(ev["name"])
        except UFCPError as exc:
            log.warning("auto-prediction for %s failed: %s", ev["name"], exc)
            failed.append({"event": ev["name"], "error": str(exc)})
    return {"predicted": done, "skipped": skipped, "failed": failed}


def _outcome_for(event_id: str | None, event_name: str, event_date: str) -> dict[str, Any] | None:
    """The real main event if known: actual (completed) > announced (scheduled card)."""
    from .predict import announced_main

    if event_id:
        ev = db.query("SELECT * FROM events WHERE event_id=?", (event_id,))
    else:
        ev = []
    if not ev:
        ev = db.query("SELECT * FROM events WHERE date BETWEEN date(?, '-1 day') AND date(?, '+1 day') "
                      "ORDER BY status='completed' DESC", (event_date, event_date))
    if not ev:
        return None
    e = ev[0]
    if e["status"] == "completed":
        m = db.query("SELECT fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM bouts WHERE event_id=? AND bout_order=0",
                     (e["event_id"],))
        if m and m[0]["fighter1_id"] and m[0]["fighter2_id"]:
            return {"ids": {m[0]["fighter1_id"], m[0]["fighter2_id"]}, "label": f"{m[0]['fighter1_name']} vs {m[0]['fighter2_name']}",
                    "kind": "actual", "known_at": e["date"]}
    # completed events have a new event_id (UFCStats); also look for the scheduled twin's announcement
    ann = announced_main(e)
    if ann and ann.get("fighter1_id") and ann.get("fighter2_id"):
        first = db.query("SELECT MIN(first_seen_at) t FROM scheduled_bouts WHERE event_id=? AND is_main_event=1", (e["event_id"],))
        return {"ids": {ann["fighter1_id"], ann["fighter2_id"]}, "label": f"{ann['fighter1']} vs {ann['fighter2']}",
                "kind": "announced", "known_at": (first[0]["t"] if first and first[0]["t"] else db.utcnow_iso())}
    return None


def score_announcements() -> dict[str, int]:
    """Score (or re-score) logged predictions whose event now has a known main event."""
    rows = db.query("SELECT id, event_id, event_name, event_date, created_at, payload, main_event_announced, outcome_pair "
                    "FROM predictions WHERE main_event_announced=0")
    scored = changed = 0
    for r in rows:
        out = _outcome_for(r["event_id"], r["event_name"], r["event_date"])
        if out is None:
            continue
        if out["kind"] == "announced" and r["created_at"] >= out["known_at"]:
            continue     # predicted after the announcement: not a fair test, never scored
        payload = json.loads(r["payload"])
        rank = prob = None
        for mu in payload.get("matchups", []):
            if {mu["fighter1"]["fighter_id"], mu["fighter2"]["fighter_id"]} == out["ids"]:
                rank, prob = mu["rank"], mu["probability"]
                break
        fighter_hit = any(f["fighter"]["fighter_id"] in out["ids"] for f in payload.get("fighters", [])[:5])
        if r["outcome_pair"] and r["outcome_pair"] != out["label"]:
            changed += 1
        with db.session() as conn:
            conn.execute("UPDATE predictions SET outcome_pair=?, outcome_rank=?, outcome_prob=?, scored_at=? WHERE id=?",
                         (out["label"], rank, prob, db.utcnow_iso(), r["id"]))
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                         (f"pred_extra:{r['id']}", json.dumps({"fighter_top5_hit": fighter_hit, "outcome_kind": out["kind"]})))
        scored += 1
    return {"scored": scored, "outcome_changed": changed}


def _beta_interval(hits: float, n: float, prior_rate: float | None, level: float = 0.9) -> dict[str, float | None]:
    """Posterior mean + equal-tailed interval of a Beta(prior + hits, prior + misses)."""
    from scipy.stats import beta as B

    k = PRIOR_EVENTS if prior_rate is not None else 1.0
    p = prior_rate if prior_rate is not None else 0.5
    a, b = k * p + hits, k * (1 - p) + (n - hits)
    lo, hi = B.ppf([(1 - level) / 2, 1 - (1 - level) / 2], a, b)
    return {"estimate": a / (a + b), "low": float(lo), "high": float(hi)}


def _pre_announcement_rates(rep: dict | None, model: str | None) -> dict[str, float]:
    """Backtest top-k rates over the events whose main event was NOT yet public at the prediction cutoff - neither
    stated in the event article nor listed in the rankings' 'next fight' columns - at the primary horizon, all event
    types: the situation live predictions are scored in. Empty when the report has no announcement split (older
    reports); the overall backtest rates are used then."""
    rows = [r for r in (rep or {}).get("by_announcement", []) or []
            if r.get("model") == model and not r.get("announced") and r.get("n_events")]
    prim = (rep or {}).get("primary_horizon")
    pooled = [r for r in rows if r.get("event_type") == "all" and r.get("horizon_days") == prim]
    if pooled:
        rows = pooled[:1]
    else:       # older reports: per event type rows at the primary horizon, weighted by event count
        rows = [r for r in rows if r.get("event_type") != "all" and r.get("horizon_days", prim) == prim]
    n = sum(r["n_events"] for r in rows)
    if not rows or n < 50:
        return {}
    out = {}
    for k in KS:
        vals = [(r["n_events"], r.get(f"top{k}")) for r in rows if r.get(f"top{k}") is not None]
        if vals:
            out[f"top{k}"] = sum(w * v for w, v in vals) / sum(w for w, _ in vals)
    return out


def _overall_backtest(rep: dict | None, sel: str | None) -> dict[str, Any] | None:
    """Backtest hit rates at the primary horizon for all events, and for events whose pairing was already public
    (listed in the rankings or reported in the event article) - shown next to the stricter live estimate."""
    if not rep:
        return None
    h = rep.get("primary_horizon") or 60
    row = next((r for r in rep.get("comparison") or [] if r.get("model") == sel), None)
    pub = next((r for r in rep.get("by_announcement") or [] if r.get("event_type") == "all" and r.get("announced")
                and r.get("horizon_days") == h), None)
    num_sel = rep.get("numbered_model") or sel
    num = next((r for r in rep.get("by_event_type") or [] if r.get("event_type") == "numbered" and r.get("model") == num_sel), None)
    if not row:
        return None
    pick = lambda r: {k: r.get(k) for k in ("top1", "top3", "top5", "n_events")} if r else None   # noqa: E731
    return {"horizon_days": h, "all_events": pick(row), "numbered": pick(num), "already_public": pick(pub)}


def live_accuracy() -> dict[str, Any]:
    """Live track record + Bayesian accuracy estimate (backtest prior updated with live results)."""
    from .backtest import load_report

    rows = db.query(
        """SELECT p.* FROM predictions p
           JOIN (SELECT COALESCE(event_id, event_name) k, MAX(id) id FROM predictions
                 WHERE main_event_announced=0 AND scored_at IS NOT NULL GROUP BY k) last ON last.id = p.id
           ORDER BY p.event_date DESC""")
    events = []
    for r in rows:
        extra = json.loads(db.get_meta(f"pred_extra:{r['id']}") or "{}")
        events.append({"event_name": r["event_name"], "event_date": r["event_date"], "predicted_at": r["created_at"],
                       "days_ahead": r["days_ahead"], "top_pick": r["top_pair"], "top_pick_probability": r["top_prob"],
                       "actual": r["outcome_pair"], "actual_rank": r["outcome_rank"], "actual_probability": r["outcome_prob"],
                       "fighter_top5_hit": extra.get("fighter_top5_hit"), "outcome_kind": extra.get("outcome_kind")})
    n = len(events)
    rep = load_report()
    sel = (rep or {}).get("selected_model")
    bt = next((c for c in (rep or {}).get("comparison", []) if c["model"] == sel), {}) if rep else {}
    bt = {**bt, **_pre_announcement_rates(rep, sel)}
    metrics = {}
    for k in KS:
        hits = sum(1 for e in events if e["actual_rank"] is not None and e["actual_rank"] <= k)
        prior = bt.get(f"top{k}")
        metrics[f"top{k}"] = {"live_hits": hits, "live_rate": hits / n if n else None, "backtest_rate": prior,
                              **_beta_interval(hits, n, prior)}
    fh = sum(1 for e in events if e["fighter_top5_hit"])
    metrics["fighter_top5"] = {"live_hits": fh, "live_rate": fh / n if n else None, "backtest_rate": bt.get("fighter_top5"),
                               **_beta_interval(fh, n, bt.get("fighter_top5"))}
    lls = [-math.log(max(e["actual_probability"] or 1e-4, 1e-4)) for e in events]
    pending = db.query("SELECT COUNT(DISTINCT COALESCE(event_id, event_name)) n FROM predictions WHERE main_event_announced=0 "
                       "AND scored_at IS NULL AND event_date >= ?", (date.today().isoformat(),))[0]["n"]
    return {
        "n_scored_events": n, "pending_events": pending, "metrics": metrics,
        "live_log_loss": (sum(lls) / n) if n else None, "events": events[:100],
        "backtest_model": sel, "backtest_generated_at": (rep or {}).get("generated_at"),
        "backtest_overall": _overall_backtest(rep, sel),
        "method": (f"Each event counts once: the last prediction made before its main event was announced. "
                   f"Estimates are Bayesian: a prior centred on the out-of-sample backtest accuracy on events whose main event "
                   f"was not yet public at prediction time (worth {PRIOR_EVENTS} "
                   "events) is updated with every live hit or miss, so the estimate rises and falls as announcements arrive. "
                   "Intervals are 90% credible intervals."),
        "updated_at": db.utcnow_iso(),
    }


def run_tracking() -> dict[str, Any]:
    """Score announcements, then log predictions for still-unannounced events."""
    from .predict import score_logged_predictions

    out = {"scored": score_announcements()}
    try:
        out["auto_predictions"] = auto_predict_upcoming()
    except Exception as exc:      # e.g. no trained model yet
        log.warning("auto predictions skipped: %s", exc)
        out["auto_predictions"] = {"error": str(exc)}
    out["completed_scoring"] = score_logged_predictions()
    try:   # fight picks: score finished events, log today's picks for upcoming cards
        from .live_record import run as run_live_record

        out["fight_picks"] = run_live_record()
    except Exception as exc:
        log.warning("fight-pick tracking failed: %s", exc)
        out["fight_picks"] = {"error": str(exc)}
    return out
