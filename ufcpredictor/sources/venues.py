"""Venue capacity of UFC events (research item #21) from Wikipedia.

* The venue of each event is the article linked in the ``venue`` field of the event article's infobox, read from
  the event articles ``fight_week`` already downloaded (``booking_notes.cached_article_texts``: no request).
* Its capacity is the ``capacity`` field of the venue article's infobox (20 venue articles per request, cached for
  30 days; about 15 requests for the ~250 venues the UFC has used). Capacity fields list several configurations
  ("Basketball: 19,600 / Concerts: 20,000 / Boxing: 18,500"); the combat-sports figure is used when there is one,
  else basketball (the usual arena layout for a UFC card), else the largest number below 120,000.

The venue of a completed event is the one it was held at (as for the event country, the venue may not have been
public at a long horizon) and the capacity is today's article's (renovations rarely change it). Broadcast slots
(CBS simulcast vs Paramount+ only, 2026) are NOT collected: they exist only from March 2026, so no backtest fold can
learn them, and the CBS decision was usually announced a few weeks before the card (UFC 326: 25 days).
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..logging_setup import get_logger
from . import wiki_parsers as W

log = get_logger("sources.venues")

_INFOBOX_FIELD = r"^\s*\|\s*{name}\s*=\s*(.*?)\s*(?=^\s*\||^\s*\}}\}})"
_NUM = re.compile(r"(\d{1,3}(?:,\d{3})+|\d{3,6})")
MAX_CAPACITY = 120_000
_PREFER = (re.compile(r"\b(boxing|mma|mixed martial|combat|wrestling|fight)", re.I),
           re.compile(r"\bbasketball", re.I))


def _field(wikitext: str, name: str) -> str | None:
    m = re.search(_INFOBOX_FIELD.format(name=name), wikitext or "", re.M | re.S | re.I)
    return m.group(1) if m else None


def venue_title(event_wikitext: str) -> str | None:
    """Article title linked in the event infobox's ``venue`` field (None when the field has no link)."""
    v = _field(W.strip_refs_and_comments(event_wikitext or ""), "venue")
    if not v:
        return None
    m = re.search(r"\[\[([^\]|#]+)", v)
    if not m:
        return None
    t = m.group(1).strip().replace("_", " ")
    return t[:1].upper() + t[1:] if t else None


def parse_capacity(venue_wikitext: str) -> tuple[int | None, str | None]:
    """(seats, raw text) of a venue article's infobox ``capacity`` field."""
    raw = _field(W.strip_refs_and_comments(venue_wikitext or ""), "capacity")
    if not raw:
        return None, None
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", raw)          # [[link|label]] -> label
    text = re.sub(r"<br\s*/?>|\{\{\s*(?:plainlist|ubl|unbulleted list|flatlist|hlist)\s*\||\*|\||\}\}", "\n", text, flags=re.I)
    lines = [x for x in re.split(r"\n|;", text) if x.strip()]

    def nums(s: str) -> list[int]:
        out = []
        for m in _NUM.finditer(s):
            n = int(m.group(1).replace(",", ""))
            if 100 <= n <= MAX_CAPACITY and not (1850 <= n <= 2030 and "," not in m.group(1)):   # not a year
                out.append(n)
        return out

    for rx in _PREFER:
        for x in lines:
            if rx.search(x) and nums(x):
                return max(nums(x)), raw[:200]
    allnums = [n for x in lines for n in nums(x)]
    return (max(allnums) if allnums else None), raw[:200]


def update(client=None, progress: Callable[[float, str], None] | None = None, max_minutes: float = 3.0,
           texts: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Map events to venue articles (cached event articles, no request) and read the capacity of new venues."""
    import time

    from ..booking_notes import cached_article_texts
    from ..fight_week import _fetch
    from .wikipedia import WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    t0 = time.monotonic()
    ev = db.query("SELECT event_id, title FROM fight_week_state WHERE title IS NOT NULL")
    try:      # numbered-event titles resolved by wiki_event_history (its table is created on first use)
        ev += db.query("SELECT event_id, title FROM event_wiki_titles WHERE title IS NOT NULL")
    except Exception:
        pass
    texts = texts if texts is not None else cached_article_texts({e["title"] for e in ev})
    rows = []
    for e in ev:
        r = texts.get(e["title"])
        v = venue_title(r["wikitext"]) if r else None
        if v:
            rows.append({"event_id": e["event_id"], "venue_title": v, "source_revid": r.get("revid")})
    with db.session() as conn:
        db.upsert_many(conn, "event_venues", rows, ["event_id"])
    have = {r["venue_title"] for r in db.query("SELECT venue_title FROM venue_capacity")}
    todo = sorted({r["venue_title"] for r in db.query("SELECT venue_title FROM event_venues")} - have)
    progress(0.2, f"Venues: {len(rows)} events mapped, {len(todo)} new venue articles")
    read = 0
    stopped = False
    if todo:
        client = client or WikipediaClient()
        for i in range(0, len(todo), 20):
            if (time.monotonic() - t0) / 60 > max_minutes:
                stopped = True
                break
            chunk = todo[i:i + 20]
            try:
                got = _fetch(client, chunk, 30 * 24 * 3600)
            except UFCPError as exc:
                log.warning("venue batch failed: %s", exc)
                continue
            out = []
            for t in chunk:
                r = got.get(t)
                cap, raw = parse_capacity(r["wikitext"]) if r else (None, None)
                out.append({"venue_title": t, "capacity": cap, "capacity_text": raw, "revid": (r or {}).get("revid"),
                            "checked_at": date.today().isoformat()})
            with db.session() as conn:
                db.upsert_many(conn, "venue_capacity", out, ["venue_title"])
            read += len(chunk)
            progress(0.2 + 0.8 * (i + len(chunk)) / len(todo), f"Venues: read {read}/{len(todo)} venue articles")
    cov = coverage()
    progress(1.0, f"Venues: {cov}")
    return {"mapped": len(rows), "read": read, "stopped_early": stopped, **cov}


def coverage() -> dict[str, int]:
    try:
        r = db.query("""SELECT (SELECT COUNT(*) FROM event_venues) events,
                               (SELECT COUNT(*) FROM event_venues v JOIN venue_capacity c ON c.venue_title = v.venue_title
                                 WHERE c.capacity IS NOT NULL) events_with_capacity,
                               (SELECT COUNT(*) FROM venue_capacity) venues,
                               (SELECT COUNT(*) FROM venue_capacity WHERE capacity IS NOT NULL) venues_with_capacity""")[0]
    except Exception:
        return {}
    return {k: int(r[k] or 0) for k in ("events", "events_with_capacity", "venues", "venues_with_capacity")}
