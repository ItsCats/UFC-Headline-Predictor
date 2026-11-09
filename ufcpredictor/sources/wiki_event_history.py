"""Point-in-time state of numbered-event Wikipedia articles ("UFC 300" ...) - the rumour/report signal.

Before a main event is officially confirmed, media reports ("X vs Y targeted for UFC 300", "X is expected to
defend against Y") are usually recorded in the event's Wikipedia article. Its *revision history* tells exactly
what was public on any past date, so the signal can be backtested without look-ahead:

* for every numbered event and every horizon h, take the latest revision published before (event date - h);
* parse it: the main event if the article already states one (official card or "expected to headline" prose),
  the other announced bouts (those fighters are booked on this card, so they will not headline), and every
  fighter linked in the article (reported / rumoured participants).

Rows are stored in ``event_article_state`` keyed by (event_id, horizon). Live predictions use horizon 0 = the
current article. Fight Nights are not covered (their article titles are only fixed once headliners are known).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..ingest import normalize as N
from ..logging_setup import get_logger
from . import wiki_parsers as P

log = get_logger("sources.wiki_event_history")

def ensure_table() -> None:
    """The ``event_article_state`` table is part of db.SCHEMA (created by db.init_db)."""
    db.init_db()


_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
_SKIP = re.compile(r"^(file|image|category|template|wikipedia|help):|^list of |ufc|ultimate fighting|"
                   r"championship|weight|\(mma\)|arena|center|centre|stadium|garden|las vegas|nevada|"
                   r"espn|fox|paramount|pay-per-view|title|bout|event|season|series|\d{4}", re.I)


def linked_names(wikitext: str) -> list[str]:
    """Display names of person-like wikilinks (venues, divisions, events, broadcasters filtered out)."""
    text = P.strip_refs_and_comments(wikitext or "")
    out = []
    for m in _LINK.finditer(text):
        target = m.group(1).strip()
        shown = (m.group(2) or target).strip()
        if _SKIP.search(target) or len(shown.split()) > 4 or not re.search(r"[A-Za-z]", shown):
            continue
        out.append(shown)
    return out


def parse_state(wikitext: str) -> dict[str, Any]:
    """{main: (name1, name2) | None, main_source, card: [names], mentioned: [names]}"""
    try:
        bouts = P.parse_event_card(wikitext)
    except Exception as exc:     # a broken historical revision must not stop the backfill
        log.debug("card parse failed: %s", exc)
        bouts = []
    main = next((b for b in bouts if b.get("is_main_event")), None)
    card = [n for b in bouts if not b.get("is_main_event") and not b.get("is_tba")
            for n in (b["fighter1_name"], b["fighter2_name"])]
    return {"main": (main["fighter1_name"], main["fighter2_name"]) if main else None,
            "main_source": (main.get("section") or "card") if main else None,
            "card": card, "mentioned": linked_names(wikitext)}


def _resolve(index, names, on_date):
    ids = []
    for n in names:
        r = index.resolve(n, on_date=on_date)
        if r.fighter_id and r.fighter_id not in ids:
            ids.append(r.fighter_id)
    return ids


def backfill(horizons: tuple[int, ...], client=None, progress: Callable[[float, str], None] | None = None,
             since: str = "2008-01-01", include_live: bool = True, max_events: int | None = None) -> dict[str, Any]:
    """Fetch the article state of every numbered event (completed since ``since`` + scheduled) for each horizon."""
    from ..ingest.pipeline import load_index
    from .wikipedia import WikipediaClient

    ensure_table()
    client = client or WikipediaClient()
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    index = load_index()
    events = db.query("SELECT event_id, name, date, event_number, status, wiki_title FROM events "
                      "WHERE event_number IS NOT NULL AND date >= ? AND status IN ('completed','scheduled') ORDER BY date",
                      (since,))
    done = {(r["event_id"], r["horizon"]) for r in db.query("SELECT event_id, horizon FROM event_article_state")}
    todo = []
    today = datetime.now(timezone.utc).date()
    for e in events:
        hs = [h for h in horizons if e["status"] == "completed"]
        if include_live and e["status"] == "scheduled":
            hs = [0]
        for h in hs:
            cutoff = (datetime.fromisoformat(e["date"]).date() - timedelta(days=h)) if h else today + timedelta(days=1)
            if (e["event_id"], h) in done and h != 0:
                continue
            todo.append((e, h, cutoff.isoformat()))
    if max_events:
        todo = todo[:max_events * len(horizons)]
    # 1) revision ids (one revision-index walk per title covers all horizons)
    by_title: dict[str, list] = {}
    for e, h, cutoff in todo:
        title = e["wiki_title"] or f"UFC {e['event_number']}"
        by_title.setdefault(title, []).append((e, h, cutoff))
    picks: list[tuple[dict, int, str, str, int | None, str | None]] = []
    failures = 0
    titles = list(by_title.items())
    for i, (title, items) in enumerate(titles):
        if i % 10 == 0:
            progress(0.6 * i / max(1, len(titles)), f"Event article history {i}/{len(titles)}: {title}")
        last_cut = max(c for _, _, c in items)
        first_cut = min(c for _, _, c in items)
        start = (datetime.fromisoformat(first_cut) - timedelta(days=400)).date().isoformat()
        try:
            revs = client.revision_index(title, start_iso=start, end_iso=last_cut, max_requests=6)
        except UFCPError as exc:
            failures += 1
            log.warning("revision index for %s failed: %s", title, exc)
            continue
        for e, h, cutoff in items:
            before = [r for r in revs if r[0] < cutoff]
            if before:
                picks.append((e, h, cutoff, title, before[-1][1], before[-1][0]))
            else:
                picks.append((e, h, cutoff, title, None, None))
    # 2) contents in batches
    ids = sorted({p[4] for p in picks if p[4]})
    contents: dict[int, dict] = {}
    for j in range(0, len(ids), 10):
        progress(0.6 + 0.35 * j / max(1, len(ids)), f"Article revisions {j}/{len(ids)}")
        try:
            contents.update(client.revisions_by_ids(ids[j:j + 10], batch=10))
        except UFCPError as exc:
            failures += 1
            log.warning("revision batch failed: %s", exc)
    # 3) parse + store
    rows = []
    for e, h, cutoff, title, revid, ts in picks:
        base = {"event_id": e["event_id"], "horizon": h, "cutoff": cutoff, "title": title, "revid": revid,
                "rev_timestamp": ts, "main_f1": None, "main_f2": None, "main_source": None, "card_ids": "[]",
                "mentioned_ids": "[]", "retrieved_at": db.utcnow_iso()}
        if revid is None:
            rows.append(base)
            continue
        rev = contents.get(int(revid))
        if rev is None:
            continue          # fetch failed: retry next time
        st = parse_state(rev.get("wikitext") or "")
        on = cutoff
        if st["main"]:
            m = _resolve(index, list(st["main"]), on)
            if len(m) == 2:
                base.update(main_f1=m[0], main_f2=m[1], main_source=st["main_source"])
        base["card_ids"] = json.dumps(_resolve(index, st["card"], on))
        base["mentioned_ids"] = json.dumps(_resolve(index, st["mentioned"], on))
        rows.append(base)
    with db.session() as conn:
        db.upsert_many(conn, "event_article_state", rows, ["event_id", "horizon"])
    n = db.query("SELECT COUNT(*) n, SUM(revid IS NOT NULL) art, SUM(main_f1 IS NOT NULL) main FROM event_article_state")[0]
    progress(1.0, f"Event article states: {n}")
    return {"stored": len(rows), "failures": failures, **n}


def load_states() -> dict[tuple[str, int], dict[str, Any]]:
    ensure_table()
    out = {}
    for r in db.query("SELECT * FROM event_article_state"):
        out[(r["event_id"], r["horizon"])] = {
            "article": r["revid"] is not None,
            "main": (r["main_f1"], r["main_f2"]) if r["main_f1"] and r["main_f2"] else None,
            "main_source": r["main_source"],
            "card": set(json.loads(r["card_ids"] or "[]")),
            "mentioned": set(json.loads(r["mentioned_ids"] or "[]")),
        }
    return out
