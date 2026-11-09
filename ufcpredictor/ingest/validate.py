"""Dataset validation run after every update and before every training run.

The application must never train on an empty or corrupted dataset. ``assert_trainable``
raises :class:`InsufficientDataError` explaining exactly what is missing.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from .. import db
from ..config import get_settings
from ..errors import InsufficientDataError
from . import normalize as N

MIN_EVENTS = 300            # completed UFC events since train_start needed to train at all
MIN_BOUTS = 3000
MIN_RESOLVED_SHARE = 0.98   # share of bouts with both fighter ids


def validate_core() -> dict[str, Any]:
    """Compute dataset-quality checks; persist warnings as data issues. Returns a JSON-able report."""
    s = get_settings().model
    today = date.today().isoformat()
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, severity: str = "error") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "severity": "ok" if ok else severity})

    counts = db.table_counts()
    n_ev = db.query("SELECT COUNT(*) n FROM events WHERE status='completed' AND date>=?", (s.train_start,))[0]["n"]
    check("events", n_ev >= MIN_EVENTS, f"{n_ev} completed events since {s.train_start} (need ≥ {MIN_EVENTS})")
    check("bouts", counts["bouts"] >= MIN_BOUTS, f"{counts['bouts']} bouts (need ≥ {MIN_BOUTS})")
    r = db.query("SELECT COUNT(*) n, SUM(fighter1_id IS NOT NULL AND fighter2_id IS NOT NULL) ok FROM bouts")[0]
    share = (r["ok"] or 0) / r["n"] if r["n"] else 0.0
    check("fighter_resolution", share >= MIN_RESOLVED_SHARE, f"{share:.2%} of bouts have both fighters identified",
          "warning")
    no_main = db.query(
        """SELECT e.name FROM events e WHERE e.status='completed'
           AND NOT EXISTS (SELECT 1 FROM bouts b WHERE b.event_id=e.event_id AND b.bout_order=0)""")
    check("main_event_labels", len(no_main) <= 5,
          f"{len(no_main)} completed events without bouts/main event" + (f" (e.g. {no_main[0]['name']})" if no_main else ""),
          "warning")
    # event dates are local: a card in Australia/Asia is already "tomorrow" while it finishes on a US/UTC clock,
    # so one day of tolerance (otherwise training is blocked for a day after every such event)
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    future = db.query("SELECT COUNT(*) n FROM events WHERE status='completed' AND date>?", (tomorrow,))[0]["n"]
    check("dates", future == 0, f"{future} 'completed' events dated more than one day in the future")
    old = db.query("SELECT COUNT(*) n FROM events WHERE date<'1993-11-01'")[0]["n"]
    check("dates_min", old == 0, f"{old} events before UFC 1 (1993-11-12)")
    dup = db.query("SELECT COUNT(*) n FROM (SELECT event_id, bout_order FROM bouts GROUP BY 1,2 HAVING COUNT(*)>1)")[0]["n"]
    check("card_order", dup == 0, f"{dup} duplicate (event, bout_order) pairs")
    selfb = db.query("SELECT COUNT(*) n FROM bouts WHERE fighter1_id IS NOT NULL AND fighter1_id=fighter2_id")[0]["n"]
    check("self_bouts", selfb == 0, f"{selfb} bouts where a fighter faces themselves")
    # label sanity: headliner surnames in the event name vs first bout on the card
    rows = db.query(
        """SELECT e.name, b.fighter1_name, b.fighter2_name FROM events e JOIN bouts b ON b.event_id=e.event_id
           WHERE b.bout_order=0 AND e.status='completed'""")
    named = agree = 0
    for row in rows:
        hl = N.headliners_from_event_name(row["name"])
        if not hl:
            continue
        named += 1
        card = N.normalize_name(row["fighter1_name"] + " " + row["fighter2_name"])
        if any(N.last_name_key(h) and N.last_name_key(h) in card for h in hl):
            agree += 1
    rate = agree / named if named else 0.0
    check("main_event_label_consistency", rate >= 0.9,
          f"first bout matches the headliners named in the event title for {agree}/{named} events ({rate:.1%}); "
          "the rest are mostly late replacements or nickname titles", "warning")
    # nationality coverage among recently active fighters
    nat = db.query(
        """SELECT COUNT(*) n, SUM(nationality IS NOT NULL) k FROM fighters WHERE fighter_id IN (
             SELECT fighter1_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date>=date('now','-3 years')
             UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date>=date('now','-3 years'))""")[0]
    nshare = (nat["k"] or 0) / nat["n"] if nat["n"] else 0.0
    check("nationality_coverage", nshare >= 0.8, f"{nshare:.0%} of fighters active in the last 3 years have a nationality",
          "warning")
    snaps = db.query("SELECT COUNT(*) n, MAX(published_at) last FROM rankings_snapshots WHERE source='wikipedia'")[0]
    check("rankings_history", snaps["n"] >= 50,
          f"{snaps['n']} historical rankings snapshots (latest {snaps['last']}); rankings features fall back to "
          "Elo-derived ranks where missing", "warning")
    pv = db.query("SELECT COUNT(DISTINCT wiki_title) n FROM pageviews")[0]["n"]
    check("pageviews", pv >= 300, f"{pv} fighters with pageview history", "warning")

    errors = [c for c in checks if not c["ok"] and c["severity"] == "error"]
    warnings = [c for c in checks if not c["ok"] and c["severity"] == "warning"]
    db.clear_issues("validation")
    for c in errors + warnings:
        db.record_issue("validation", c["severity"], c["check"], c["detail"])
    return {"checked_at": db.utcnow_iso(), "ok": not errors, "errors": len(errors), "warnings": len(warnings),
            "checks": checks, "counts": counts}


def assert_trainable() -> dict[str, Any]:
    """Raise InsufficientDataError with an explanation if the data cannot support training."""
    report = validate_core()
    if not report["ok"]:
        failed = [f"- {c['check']}: {c['detail']}" for c in report["checks"] if not c["ok"] and c["severity"] == "error"]
        raise InsufficientDataError(
            "The historical dataset is not sufficient to train or evaluate the model:\n" + "\n".join(failed),
            details={"checks": report["checks"]},
        )
    return report
