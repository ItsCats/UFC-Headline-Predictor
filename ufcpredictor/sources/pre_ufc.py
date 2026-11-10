"""Pre-UFC professional records (regional / other promotions) from Wikipedia "Mixed martial arts record" tables.

A UFC debutant has no UFC statistics, but usually a pro record elsewhere: 12-0 with 10 finishes says something a
blank line cannot. The record table of the fighter's Wikipedia article is read **as it stood the day before the
UFC debut** (revision history), and only fights dated before the debut are counted. Two kinds of look-ahead are
avoided that way:

* the record cannot contain later fights or later corrections, and
* "has an article" is itself point-in-time: fighters who only became notable later (an article written after the
  debut) have no pre-UFC record here, exactly as an observer at the time would have had none.

Fighters who have not debuted yet (upcoming cards) use the current article, which is what is known today.
Wikipedia text is CC BY-SA 4.0; only counts derived from it are stored.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..logging_setup import get_logger
from . import wiki_parsers as W

log = get_logger("sources.pre_ufc")

PARSER_VERSION = "2"
# {{MMA record start}} opens the table and emits the header row; the first data row may follow without "|-"
_HEADER = "{|\n!Res.\n!Record\n!Opponent\n!Method\n!Event\n!Date\n!Round\n!Time\n!Location\n!Notes\n|-\n"
_START_RE = re.compile(r"\{\{\s*MMA record start[^}]*\}\}", re.I)
_BOX_START_RE = re.compile(r"\{\{\s*start box\s*\}\}", re.I)          # older articles: a bare table
_END_RE = re.compile(r"\{\{\s*(?:end|end box|MMA record end)\s*\}\}", re.I)
_SECTION_RE = re.compile(r"mixed martial arts record|mma record", re.I)
_SKIP_RE = re.compile(r"amateur|exhibition|boxing|kickboxing|grappling|muay thai", re.I)
_NUM_DATE_RE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s*$")


def _date(cell) -> str | None:
    d = W.cell_date(cell.raw)
    if d:
        return d
    m = _NUM_DATE_RE.match(cell.text)           # old tables: 11/29/2008 (US order)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(1)), int(m.group(2))).isoformat()
        except ValueError:
            return None
    return None


def _columns(labels: list[str]) -> dict[str, int | None]:
    labels = [lbl.split("/")[-1].strip().strip("'").lower() for lbl in labels]
    return {name: next((i for i, lbl in enumerate(labels) if lbl.startswith(name)), None)
            for name in ("res", "method", "event", "date")}


def _result(text: str) -> str | None:
    t = text.strip().lower()
    for key, val in (("win", "W"), ("loss", "L"), ("draw", "D"), ("nc", "NC"), ("no contest", "NC")):
        if t.startswith(key):
            return val
    return None


def _method(text: str) -> str:
    t = text.lower()
    if t.startswith(("ko", "tko")) or "knockout" in t:
        return "KO"
    if t.startswith("sub") or "submission" in t:
        return "SUB"
    if t.startswith(("dec", "decision")) or "decision" in t:
        return "DEC"
    return "OTHER"


def parse_record(wikitext: str) -> list[dict[str, Any]]:
    """Every row of the professional record table: ``[{date, result, method, event}]`` (amateur tables skipped)."""
    text = W.strip_refs_and_comments(wikitext or "")
    out: list[dict[str, Any]] = []
    for sec in W.split_sections(text):
        path = " / ".join(sec.path)        # "Mixed martial arts record / Professional" is a sub-section
        if not _SECTION_RE.search(path) or _SKIP_RE.search(path):
            continue
        body = _END_RE.sub("|}", _BOX_START_RE.sub("{|", _START_RE.sub(_HEADER, sec.body)))
        for table in W.parse_tables(body):
            grid = W.table_grid(table)
            rows = grid.rows
            col = _columns(grid.labels)
            if col["res"] is None or col["date"] is None:
                # older articles write the header as an ordinary row of bold cells (Result | Date | ...)
                for k, row in enumerate(rows[:4]):
                    c2 = _columns([c.text if c else "" for c in row])
                    if c2["res"] is not None and c2["date"] is not None:
                        col, rows = c2, rows[k + 1:]
                        break
                else:
                    continue
            for row in rows:
                cells = {k: row[i] if i is not None and i < len(row) else None for k, i in col.items()}
                if cells["res"] is None or cells["date"] is None:
                    continue
                res = _result(cells["res"].text)
                d = _date(cells["date"])
                if res is None or d is None:
                    continue
                out.append({"date": d, "result": res,
                            "method": _method(cells["method"].text) if cells["method"] else "OTHER",
                            "event": cells["event"].text.strip() if cells["event"] else ""})
        if out:
            break      # the first professional record table is the one
    out.sort(key=lambda r: r["date"])
    return out


def summarise(rows: list[dict[str, Any]], before: str | None) -> dict[str, Any]:
    """Counts over the fights dated strictly before ``before`` (``None`` = all)."""
    rows = [r for r in rows if before is None or r["date"] < before]
    wins = [r for r in rows if r["result"] == "W"]
    losses = [r for r in rows if r["result"] == "L"]
    streak = 0
    for r in reversed(rows):
        if r["result"] != "W":
            break
        streak += 1
    return {"n_fights": len(rows), "wins": len(wins), "losses": len(losses),
            "draws": sum(r["result"] == "D" for r in rows), "nc": sum(r["result"] == "NC" for r in rows),
            "ko_wins": sum(r["method"] == "KO" for r in wins), "sub_wins": sum(r["method"] == "SUB" for r in wins),
            "dec_wins": sum(r["method"] == "DEC" for r in wins),
            "ko_losses": sum(r["method"] == "KO" for r in losses), "sub_losses": sum(r["method"] == "SUB" for r in losses),
            "streak": streak, "first_fight": rows[0]["date"] if rows else None}


_UFC_EVENT_RE = re.compile(r"(?<!Road to )\bUFC\b|Ultimate Fighting Championship")


def inconsistent(rows: list[dict[str, Any]], before: str | None) -> bool:
    """A "pre-UFC" record that already lists UFC events was copied from another article or mis-dated: reject it.
    (Road to UFC is a separate tournament, not a UFC event.)"""
    return any(_UFC_EVENT_RE.search(r["event"] or "") for r in rows if before is None or r["date"] < before)


# --------------------------------------------------------------------------- storage
def _debut_dates() -> dict[str, str]:
    q = """SELECT f, MIN(d) AS d FROM (SELECT b.fighter1_id AS f, e.date AS d FROM bouts b JOIN events e USING(event_id)
                                     UNION ALL SELECT b.fighter2_id, e.date FROM bouts b JOIN events e USING(event_id))
           WHERE f IS NOT NULL GROUP BY f"""
    return {r["f"]: r["d"] for r in db.query(q)}


def _upcoming_fighters() -> list[dict[str, Any]]:
    q = """SELECT DISTINCT s.fighter1_id AS id, s.fighter1_name AS name FROM scheduled_bouts s JOIN events e USING(event_id)
           WHERE e.date >= date('now') AND s.fighter1_id IS NOT NULL
           UNION SELECT DISTINCT s.fighter2_id, s.fighter2_name FROM scheduled_bouts s JOIN events e USING(event_id)
           WHERE e.date >= date('now') AND s.fighter2_id IS NOT NULL"""
    return db.query(q)


def _resolve_upcoming(client) -> int:
    """Article titles for upcoming-card fighters the pageviews step never looked up (debutants)."""
    todo = [r for r in _upcoming_fighters()
            if not db.query("SELECT 1 FROM wiki_titles WHERE fighter_id=?", (r["id"],))]
    found = 0
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        names = [r["name"] for r in chunk]
        res = client.resolve_titles(names)
        retry = [n for n in names if not (res.get(n) and res[n].get("is_mma"))]
        res2 = client.resolve_titles([f"{n} (fighter)" for n in retry]) if retry else {}
        with db.session() as conn:
            for r in chunk:
                hit, via = res.get(r["name"]), "name"
                if not (hit and hit.get("is_mma")):
                    hit, via = res2.get(f"{r['name']} (fighter)"), "name (fighter)"
                title = hit["title"] if hit and hit.get("is_mma") else None
                found += title is not None
                conn.execute("INSERT OR REPLACE INTO wiki_titles(fighter_id, wiki_title, resolved_via, checked_at) "
                             "VALUES (?,?,?,?)", (r["id"], title, via if title else "not found", db.utcnow_iso()))
    return found


def update(progress: Callable[[float, str], None] | None = None, max_minutes: float = 40.0,
           client=None) -> dict[str, Any]:
    """Fetch the pre-debut record of every fighter with an article (new fighters only; debuted ones never change)."""
    from .wikipedia import FOREVER, WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    client = client or WikipediaClient()
    try:
        resolved = _resolve_upcoming(client)
    except UFCPError as exc:
        log.warning("pre-UFC: title resolution for upcoming fighters failed: %s", exc)
        resolved = 0
    debut = _debut_dates()
    upcoming = {r["id"] for r in _upcoming_fighters()}
    have = {r["fighter_id"]: r for r in db.query("SELECT fighter_id, as_of, parser_version, retrieved_at FROM pre_ufc_records")}
    stale = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    todo = []
    for r in db.query("SELECT fighter_id, wiki_title FROM wiki_titles WHERE wiki_title IS NOT NULL"):
        f = r["fighter_id"]
        if f in debut:
            as_of = debut[f]
        elif f in upcoming:
            as_of = None                      # not debuted yet: today's article
        else:
            continue
        old = have.get(f)
        if old and old["parser_version"] == PARSER_VERSION and old["as_of"] == as_of and \
                (as_of is not None or (old["retrieved_at"] or "") >= stale):
            continue
        todo.append((f, r["wiki_title"], as_of))
    # upcoming-card fighters first (they matter for the live picks), then the newest debuts
    todo.sort(key=lambda t: t[2] or "9999", reverse=True)
    t0, done, found = time.monotonic(), 0, 0
    progress(0.0, f"Pre-UFC records: {len(todo)} fighters to read")

    def save(revs: list[tuple[str, str, str | None, int | None]]) -> None:
        nonlocal done, found
        content = client.revisions_by_ids([r for *_, r in revs if r]) if revs else {}
        rows = []
        for f, title, as_of, revid in revs:
            recs = parse_record(content[revid]["wikitext"]) if revid and revid in content else []
            s = summarise(recs, as_of)
            has = bool(revid) and bool(recs) and s["n_fights"] > 0 and not inconsistent(recs, as_of)
            found += has
            rows.append({"fighter_id": f, "wiki_title": title, "as_of": as_of, "revid": revid,
                         "has_record": int(has), **{k: (v if has else None) for k, v in s.items()},
                         "rows_json": json.dumps(recs) if has else None,
                         "parser_version": PARSER_VERSION, "retrieved_at": db.utcnow_iso()})
            done += 1
        with db.session() as conn:
            db.upsert_many(conn, "pre_ufc_records", rows, ["fighter_id"])

    # 1) the revision current the day before each debut (one light request each), 2) contents in batches,
    # saved every 50 fighters so an interrupted run keeps its work
    revs: list[tuple[str, str, str | None, int | None]] = []
    for i, (f, title, as_of) in enumerate(todo):
        if time.monotonic() - t0 > max_minutes * 60:
            log.warning("pre-UFC: time budget reached after %d/%d lookups; the rest continue next run", i, len(todo))
            break
        try:
            if as_of is None:
                rev = client.current_wikitext(title)
                revs.append((f, title, as_of, int(rev["revid"])))
            else:
                cutoff = f"{(date.fromisoformat(as_of) - timedelta(days=1)).isoformat()}T23:59:59Z"
                data = client._api({"prop": "revisions", "titles": title, "rvprop": "ids|timestamp", "rvlimit": "1",
                                    "rvdir": "older", "rvstart": cutoff}, cache_ttl=FOREVER)
                page = client._page_revision(data, title)
                revs.append((f, title, as_of, int(page["revid"]) if page and page.get("revid") else None))
        except UFCPError as exc:
            log.info("pre-UFC: %s skipped (%s)", title, exc)
        if len(revs) >= 50:
            save(revs)
            revs = []
            progress(0.95 * (i + 1) / max(1, len(todo)), f"Read {i + 1}/{len(todo)} fighters' pre-UFC records")
    save(revs)
    progress(1.0, f"Pre-UFC records: {found}/{done} articles had a record table")
    return {"looked_up": done, "with_record": found, "remaining": len(todo) - done, "titles_resolved": resolved}


def records() -> dict[str, dict[str, Any]]:
    """``{fighter_id: summary}`` for fighters whose pre-UFC record is known.

    ESPN fight logs (dated fights before the debut, far wider coverage) come first; the Wikipedia record table as of
    the debut fills in fighters ESPN does not list."""
    try:
        rows = db.query("SELECT * FROM pre_ufc_records WHERE has_record=1")
    except Exception:
        rows = []
    out = {r["fighter_id"]: {**r, "source": "wikipedia"} for r in rows}
    try:
        from .espn_careers import summaries

        out.update(summaries())
    except Exception as exc:     # the ESPN tables may not exist yet
        log.info("pre-UFC: ESPN fight logs unavailable: %s", exc)
    return out
