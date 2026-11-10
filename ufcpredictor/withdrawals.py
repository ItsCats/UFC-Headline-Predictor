"""Late changes: when fighters pull out of booked UFC bouts, and why.

Source: the injury / withdrawal notes of Wikipedia's *List of current UFC fighters* ("result / next fight /
status" column), collected from its revision history (semi-monthly snapshots since 2017, see sources/roster.py):

    "(July 13, 2026) – Undisclosed injury – Out of UFC Fight Night 282 (Abu Dhabi) – Magomed Ankalaev"

Each note gives the date the withdrawal was reported, the reason, the event and the opponent. The event is matched
to the stored events (UFC number, Wikipedia redirect of numbered Fight Night titles such as "UFC Fight Night 283",
or a unique host city within 180 days), giving **days before the event** for every withdrawal. A bout is counted
once even when both fighters' notes mention it.

Coverage caveat (stated on the page): notes live on the roster page until the fighter's next result replaces them,
and snapshots are taken twice a month, so the sample is incomplete, but not biased toward early or late
withdrawals.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable

from . import db
from .errors import UFCPError
from .ingest import normalize as N
from .logging_setup import get_logger
from .sources import wiki_parsers as P

log = get_logger("withdrawals")

_WITHDRAWAL = re.compile(r"\bout of\b|pulled out|withdr|bout cancel|cancelled|canceled|scrapped|replaced", re.I)
_DATE = re.compile(r"\(([A-Z][a-z]+\.? \d{1,2},? \d{4})\)")
_SEP = re.compile(r"\s+[–—-]\s+")
_EVENT_WORD = re.compile(r"\bUFC\b|\bTUF\b|Ultimate Fighter|Noche", re.I)
_LEAD = re.compile(r"^(?:out of|pulled out of|withdrew from|bout cancelled(?: at)?|cancelled|@)\s*", re.I)
MAX_DAYS = 180

REASONS = [  # (category, pattern) - first match wins
    ("Weight / weight cut", re.compile(r"weigh|weight|cut", re.I)),
    ("Visa / travel", re.compile(r"visa|travel|passport|immigration|flight", re.I)),
    ("Suspension / doping", re.compile(r"usada|doping|suspen|flagged|anti-doping|test", re.I)),
    ("Illness / medical", re.compile(r"ill|sick|medical|infection|hospital|staph|covid|flu|virus|cleared", re.I)),
    ("Injury", re.compile(r"injur|torn|tear|broken|break|fractur|surgery|acl|mcl|knee|hand|shoulder|back|rib|"
                          r"concussion|elbow|ankle|foot|neck|hernia|eye|orbital|muscle|ligament|bicep|tricep", re.I)),
    ("Opponent change / other bout", re.compile(r"opponent|rebooked|moved to|new opponent|replacement|another bout", re.I)),
    ("Personal", re.compile(r"personal|family|birth|bereave|death", re.I)),
    ("Undisclosed", re.compile(r"undisclosed|unknown|unspecified|reasons", re.I)),
]


def parse_note(note: str) -> dict[str, Any] | None:
    """{note_date, event_ref, city, reason_text, opponent} of a withdrawal note, or None when it is not one."""
    if not note or not _WITHDRAWAL.search(note):
        return None
    m = _DATE.search(note)
    if not m:
        return None
    d = P.strict_date(m.group(1))
    if not d:
        return None
    parts = [p.strip() for p in _SEP.split(note[m.end():]) if p.strip()]
    ev_i = next((i for i, p in enumerate(parts) if _EVENT_WORD.search(p)), None)
    if ev_i is None:
        return None
    seg = _LEAD.sub("", parts[ev_i]).strip()
    cm = re.search(r"\(([^()]+)\)\s*$", seg)
    city = cm.group(1).strip() if cm else None
    event_ref = re.sub(r"\s*\([^()]*\)\s*$", "", seg).strip()
    event_ref = re.sub(r"^.*?(?=(?:Noche\s+)?UFC|TUF|The Ultimate Fighter)", "", event_ref)
    reason = " – ".join(parts[:ev_i]) or None
    opponent = parts[ev_i + 1] if ev_i + 1 < len(parts) else None
    if opponent and (_EVENT_WORD.search(opponent) or len(opponent) > 60 or "/" in opponent):
        opponent = opponent.split("/")[0].strip() or None
    return {"note_date": d, "event_ref": event_ref, "city": city, "reason_text": reason, "opponent": opponent}


def reason_category(text: str | None) -> str:
    for cat, pat in REASONS:
        if text and pat.search(text):
            return cat
    return "Undisclosed"


def build(client=None, progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Parse every stored roster note, match the events and rebuild the ``withdrawals`` table."""
    from .sources.wikipedia import WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    notes = db.query("""SELECT h.fighter_id, h.status_note, MIN(h.snapshot_date) first_seen FROM roster_history h
                        WHERE h.status_note IS NOT NULL GROUP BY h.fighter_id, h.status_note""")
    parsed = []
    for r in notes:
        p = parse_note(r["status_note"])
        if p:
            parsed.append({**p, "fighter_id": r["fighter_id"], "note": r["status_note"]})
    events = db.query("SELECT event_id, name, date, city, event_type, event_number FROM events "
                      "WHERE status IN ('completed', 'scheduled') ORDER BY date")
    by_number = {e["event_number"]: e for e in events if e["event_number"] and e["event_type"] == "numbered"}
    # numbered Fight Night / "UFC on ESPN 12" titles -> Wikipedia article titles (redirects), cached
    refs = sorted({p["event_ref"] for p in parsed if not re.fullmatch(r"UFC \d+", p["event_ref"] or "")})
    titles: dict[str, str | None] = {}
    if refs:
        try:
            client = client or WikipediaClient()
            res = client.resolve_titles(refs)
            titles = {k: (v or {}).get("title") for k, v in res.items()}
        except UFCPError as exc:
            log.warning("withdrawals: event title lookup failed (%s); matching by number / city only", exc)
    progress(0.5, f"Matching {len(parsed)} withdrawal notes to events")
    from rapidfuzz import fuzz

    rows: dict[tuple, dict] = {}
    unmatched = 0
    names = {r["fighter_id"]: r["name"] for r in db.query("SELECT fighter_id, name FROM fighters")}
    for p in parsed:
        lo = (date.fromisoformat(p["note_date"]) - timedelta(days=2)).isoformat()
        hi = (date.fromisoformat(p["note_date"]) + timedelta(days=MAX_DAYS)).isoformat()
        cands = [e for e in events if lo <= e["date"] <= hi]
        ev = None
        num = re.fullmatch(r"UFC (\d+)", p["event_ref"] or "")
        if num:
            e = by_number.get(int(num.group(1)))
            ev = e if e and lo <= e["date"] <= hi else None
        if ev is None and titles.get(p["event_ref"]):
            key = N.normalize_name(titles[p["event_ref"]])
            scored = sorted(((fuzz.token_set_ratio(key, N.normalize_name(e["name"])), e["date"], e) for e in cands),
                            key=lambda t: (-t[0], t[1]))
            if scored and scored[0][0] >= 90 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
                ev = scored[0][2]
        if ev is None and p["city"]:
            same = [e for e in cands if e["city"] and N.normalize_name(e["city"]) == N.normalize_name(p["city"])]
            if len(same) == 1:
                ev = same[0]
        if ev is None:
            unmatched += 1
            continue
        days = (date.fromisoformat(ev["date"]) - date.fromisoformat(p["note_date"])).days
        if days < 0 or days > MAX_DAYS:
            unmatched += 1
            continue
        a = N.normalize_name(names.get(p["fighter_id"], p["fighter_id"]))
        b = N.normalize_name(p["opponent"] or "")
        key = (ev["event_id"], frozenset(x for x in (a, b) if x))
        prev = rows.get(key)
        row = {"event_id": ev["event_id"], "fighter_id": p["fighter_id"], "opponent": p["opponent"],
               "note_date": p["note_date"], "event_date": ev["date"], "days_before": days,
               "reason": reason_category(p["reason_text"]), "reason_text": (p["reason_text"] or "")[:160],
               "event_type": ev["event_type"], "note": p["note"][:300]}
        if prev is None or row["days_before"] > prev["days_before"]:   # earliest report of the same bout change
            rows[key] = row
    with db.session() as conn:
        conn.execute("DELETE FROM withdrawals")
        db.upsert_many(conn, "withdrawals", list(rows.values()), ["event_id", "fighter_id", "note_date"])
    out = {"notes": len(notes), "withdrawal_notes": len(parsed), "matched_bouts": len(rows), "unmatched": unmatched}
    progress(1.0, f"Withdrawals: {out}")
    return out


# --------------------------------------------------------------------------- insights view
BUCKETS = [(0, 0, "Fight day"), (1, 1, "1 day before"), (2, 3, "2-3 days"), (4, 5, "4-5 days"), (6, 7, "6-7 days"),
           (8, 14, "8-14 days"), (15, 21, "15-21 days"), (22, 30, "22-30 days"), (31, 45, "31-45 days"),
           (46, 60, "46-60 days"), (61, 90, "61-90 days"), (91, MAX_DAYS, f"91-{MAX_DAYS} days")]


def view(**_ignored) -> dict[str, Any]:
    """Insights payload: when withdrawals happen relative to the event, why, and how that changed."""
    try:
        rows = db.query("""SELECT w.*, e.name event_name, f.name fighter_name FROM withdrawals w
                           LEFT JOIN events e USING(event_id) LEFT JOIN fighters f USING(fighter_id)""")
    except Exception:
        rows = []
    n = len(rows)
    base = {
        "filters": {}, "note": None, "data_as_of": max((r["note_date"] for r in rows), default=None),
        "definitions": {
            "Withdrawal": "A booked UFC bout that changed because a fighter pulled out (injury, illness, weight, visa, "
                          "suspension, undisclosed...). Counted once per bout.",
            "Days before": "Event date minus the date the withdrawal was reported.",
            "Per-day rate": "Withdrawals in a time window divided by the number of days in it - comparable across "
                            "windows of different length.",
            "Source": "Dated injury / withdrawal notes of Wikipedia's 'List of current UFC fighters', from its "
                      "revision history (two snapshots a month since 2017).",
        },
        "warnings": ["Incomplete sample: a note is only seen while it is on the roster page (until the fighter's "
                     "next result), and only fighters still under contract are listed. The timing pattern is not "
                     "biased by this, but the counts are lower than the true number of withdrawals."],
    }
    if n == 0:
        base["note"] = ("No withdrawal data yet - it is built from the roster history during a data update "
                        "(Data Sources page or `python -m ufcpredictor update`).")
        return {**base, "n": 0, "kpis": {}, "by_day": [], "buckets": [], "reasons": [], "by_year": [],
                "by_event_type": [], "recent": []}
    days = [r["days_before"] for r in rows]
    srt = sorted(days)
    kpis = {"n": n, "median_days": srt[n // 2], "within_2_days": sum(d <= 1 for d in days) / n,
            "within_7_days": sum(d <= 7 for d in days) / n, "within_14_days": sum(d <= 14 for d in days) / n,
            "first_date": min(r["note_date"] for r in rows)}
    by_day = [{"days_before": d, "withdrawals": sum(x == d for x in days)} for d in range(0, 31)]
    buckets = []
    for lo, hi, lab in BUCKETS:
        k = sum(lo <= x <= hi for x in days)
        buckets.append({"window": lab, "from_days": lo, "to_days": hi, "withdrawals": k, "share": k / n,
                        "per_day": k / (hi - lo + 1)})
    reasons = []
    for cat in sorted({r["reason"] for r in rows}):
        sub = [r["days_before"] for r in rows if r["reason"] == cat]
        s2 = sorted(sub)
        reasons.append({"reason": cat, "withdrawals": len(sub), "share": len(sub) / n, "median_days": s2[len(s2) // 2],
                        "within_7_days": sum(d <= 7 for d in sub) / len(sub)})
    reasons.sort(key=lambda r: -r["withdrawals"])
    by_year = []
    for y in sorted({r["event_date"][:4] for r in rows}):
        sub = [r["days_before"] for r in rows if r["event_date"][:4] == y]
        by_year.append({"year": int(y), "withdrawals": len(sub), "within_7_days": sum(d <= 7 for d in sub) / len(sub),
                        "median_days": sorted(sub)[len(sub) // 2]})
    by_type = []
    for et in sorted({r["event_type"] or "?" for r in rows}):
        sub = [r["days_before"] for r in rows if (r["event_type"] or "?") == et]
        by_type.append({"event_type": et, "withdrawals": len(sub), "within_7_days": sum(d <= 7 for d in sub) / len(sub),
                        "median_days": sorted(sub)[len(sub) // 2]})
    recent = sorted(rows, key=lambda r: r["note_date"], reverse=True)[:40]
    recent = [{"note_date": r["note_date"], "fighter_id": r["fighter_id"], "fighter": r["fighter_name"],
               "opponent": r["opponent"], "event": r["event_name"], "event_date": r["event_date"],
               "days_before": r["days_before"], "reason": r["reason"], "reason_text": r["reason_text"]} for r in recent]
    return {**base, "n": n, "kpis": kpis, "by_day": by_day, "buckets": buckets, "reasons": reasons,
            "by_year": by_year, "by_event_type": by_type, "recent": recent}
