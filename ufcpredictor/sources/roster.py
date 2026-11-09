"""Who is still under UFC contract: Wikipedia's *List of current UFC fighters*.

The article is maintained from the UFC's own roster (fighters are listed under "Debuted fighters" per division,
and moved to "Recent releases and retirements" when they retire or are cut). It gives three things the model
cannot learn from fight records:

* **on the roster** - a fighter missing from it is retired or released (e.g. a former champion who retired),
  so they cannot headline an event or win a title;
* **recent departures** with the reason (``Retired`` / ``Released``) and date;
* **anti-doping suspensions** with the date the fighter is eligible to fight again.

Roster status is *current* information only (no history): it is used for live predictions and the Future
Champions forecast, never as a backtest feature. Each update keeps ``first_missing_at`` (the first update at
which a fighter was no longer listed) so departures older than the article's one-month window keep a date.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable

import mwparserfromhell

from .. import db
from ..errors import ParseError, UFCPError
from ..logging_setup import get_logger
from ..ingest import normalize as N
from . import wiki_parsers as P

log = get_logger("sources.roster")

TITLE = "List of current UFC fighters"
MIN_ROSTER = 400        # a parse with fewer fighters is treated as broken (the roster has ~600-700)
ACTIVE_SINCE_DAYS = 3 * 365   # only fighters with a UFC bout this recent get a roster status


# --------------------------------------------------------------------------- parsing
def _name_cell(raw: str) -> tuple[str | None, str | None]:
    """(display name, article title) of a roster name cell: ``{{sortname|First|Last|link}}``, ``[[A|B]]`` or text."""
    code = mwparserfromhell.parse(raw or "")
    for t in code.filter_templates(recursive=True):
        if str(t.name).strip().lower() != "sortname":
            continue
        pos = [str(p.value).strip() for p in t.params if not p.showkey]
        if len(pos) < 2:
            continue
        name = re.sub(r"\s+", " ", f"{pos[0]} {pos[1]}").strip()
        title = None
        if not t.has("nolink"):
            title = pos[2] if len(pos) >= 3 and pos[2] else name
            if t.has("dab"):
                title = f"{name} ({str(t.get('dab').value).strip()})"
        return name, title
    links = [l for l in P.iter_links(code) if l.title]
    if links:
        return P.render_text(links[0].text).strip() or links[0].title, links[0].title
    text = P.render_text(code).strip()
    return (text or None), None


def _col(labels: list[str], *keys: str) -> int | None:
    for i, lab in enumerate(labels):
        if any(k in lab for k in keys):
            return i
    return None


def _cell_raw(row, i):
    return row[i].raw if i is not None and i < len(row) and row[i] is not None else ""


_NOT_ROSTER = re.compile(r"signing|release|retire|\bcuts?\b|rank|countr|champion|suspen|notes|key|history|see also|"
                        r"reference|external|debuted fighters' countries", re.I)
_DEPARTURES = re.compile(r"release|retire|\bcuts?\b", re.I)


def _roster_division(sec) -> str | None:
    """Division of a roster section: '===Heavyweights (265 lb, 120 kg)===' (2018+, under 'Fighters' / 'Debuted
    fighters') or '==Heavyweights (265 lb, 120 kg): 36 fighters==' (top level, before 2018)."""
    if any(_NOT_ROSTER.search(t) for t in sec.path[:-1]) or _NOT_ROSTER.search(sec.title):
        return None
    head = re.split(r"[(:]", sec.title)[0]
    return N.canonical_division(head, womens_hint="women" in head.lower())


def parse_roster(wikitext: str) -> dict[str, list[dict[str, Any]]]:
    """{"fighters": [{name, title, division, status, nickname}], "departures": [{date, name, title, reason, division}],
    "suspensions": [{name, title, division, eligible}]}

    Handles the article's layouts since 2012 (divisions as top-level sections before 2018, under "Fighters" /
    "Debuted fighters" since). ``status`` (result / next fight / injury notes) exists from 2018."""
    text = P.strip_refs_and_comments(wikitext or "")
    fighters: list[dict[str, Any]] = []
    departures: list[dict[str, Any]] = []
    suspensions: list[dict[str, Any]] = []
    for sec in P.split_sections(text):
        path = " / ".join(sec.path).lower()
        division = _roster_division(sec)
        is_departures = bool(_DEPARTURES.search(sec.title)) and "signing" not in path
        is_suspended = "suspended" in path
        if division is None and not is_departures and not is_suspended:
            continue
        for table in P.parse_tables(sec.body):
            grid = P.table_grid(table)
            labels = [l.lower() for l in grid.labels]
            name_i = _col(labels, "name")
            if name_i is None:
                continue
            for row in grid.rows:
                name, title = _name_cell(_cell_raw(row, name_i))
                if not name or name.startswith("!"):
                    continue
                if division is not None:
                    status_i = _col(labels, "status", "next fight")
                    status = P.render_text(_cell_raw(row, status_i)).strip() if status_i is not None else None
                    nick = P.render_text(_cell_raw(row, _col(labels, "nickname"))).strip().strip("'\"")
                    fighters.append({"name": name, "title": title, "division": division, "status": status,
                                     "nickname": nick or None})
                elif is_departures:
                    reason = P.render_text(_cell_raw(row, _col(labels, "reason"))).strip()
                    departures.append({"name": name, "title": title, "reason": reason or None,
                                       "date": P.cell_date(_cell_raw(row, _col(labels, "date"))),
                                       "division": P.render_text(_cell_raw(row, _col(labels, "division"))).strip()})
                else:
                    suspensions.append({"name": name, "title": title,
                                        "division": P.render_text(_cell_raw(row, _col(labels, "division"))).strip(),
                                        "eligible": P.cell_date(_cell_raw(row, _col(labels, "eligible")))})
    return {"fighters": fighters, "departures": departures, "suspensions": suspensions}


_SETBACK = re.compile(r"injur|withdr|pulled out|\bout of\b|cancel|illness|sick|visa|medical|surgery", re.I)
_NOTE_DATE = re.compile(r"\(([A-Z][a-z]+\.? \d{1,2},? \d{4})\)")


def setback_date(status: str | None, revision_date: str) -> str | None:
    """Date of an injury / withdrawal / cancelled-bout note in a roster status cell, or None when the cell has
    none. Notes look like '(July 13, 2026) – Undisclosed injury – Out of UFC 282 – X' (2020+) or 'Injury (Leg)'
    (2018, undated: the revision date is used)."""
    if not status or not _SETBACK.search(status):
        return None
    m = _NOTE_DATE.search(status)
    d = P.strict_date(m.group(1)) if m else None
    return d if d and d <= revision_date else revision_date


# --------------------------------------------------------------------------- storage
def _resolver():
    from ..ingest.pipeline import load_index

    index = load_index()
    by_title: dict[str, str] = {}
    for r in db.query("SELECT fighter_id, wiki_title FROM wiki_titles WHERE wiki_title IS NOT NULL"):
        by_title.setdefault(N.normalize_name(r["wiki_title"]), r["fighter_id"])

    def resolve(entry: dict[str, Any], on: str) -> str | None:
        if entry.get("title"):
            fid = by_title.get(N.normalize_name(entry["title"]))
            if fid:
                return fid
        division = entry.get("division") or None
        m = index.resolve(entry["name"], on_date=on, division=division)
        if m.fighter_id is None and division:
            m = index.resolve(entry["name"], on_date=on)
        return m.fighter_id
    return resolve


def _variant_match(entry: dict, recent_rows: list[dict], by_surname: dict[str, list[dict]], taken: set[str]) -> str | None:
    """Recently active fighter of the same division whose name is a variant of the roster entry, or None.

    * nickname first names ("Thomas Gantt" / "Tommy Gantt"): the only unmatched fighter with that surname, same
      first initial;
    * extra / transliterated names ("Carlos Diego Ferreira" / "Diego Ferreira", "Darya Zheleznyakova" /
      "Daria Zhelezniakova"): fuzzy score >= 88 and at least 6 points clear of the runner-up."""
    from rapidfuzz import fuzz

    parts = N.normalize_name(entry["name"]).split()
    if len(parts) < 2:
        return None

    def same_div(r):
        return r["f"] not in taken and entry["division"] in (r["divs"] or "").split(",")

    nick = N.normalize_name(entry.get("nickname") or "")
    if nick and len(nick) >= 4:     # listed under the legal name, known by first name + nickname ("Eduardo Chapolin")
        hits = [r for r in recent_rows if r["name"] and r["f"] not in taken    # strong key: any division
                and N.normalize_name(r["name"]) == f"{parts[0]} {nick}"]
        if len(hits) == 1:
            return hits[0]["f"]
    cands = [r for r in by_surname.get(parts[-1], []) if same_div(r)]
    if len(cands) == 1 and cands[0]["name"] and N.normalize_name(cands[0]["name"]).split()[0][:1] == parts[0][:1]:
        return cands[0]["f"]
    key = " ".join(parts)
    scored = sorted(((max(fuzz.token_set_ratio(key, N.normalize_name(r["name"])),
                          fuzz.ratio(key, N.normalize_name(r["name"]))), r["f"])
                     for r in recent_rows if r["name"] and same_div(r)), reverse=True)
    if scored and scored[0][0] >= 88 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 6):
        return scored[0][1]
    return None


def _recent_rows(on_date: str) -> list[dict]:
    lo = date.fromordinal(date.fromisoformat(on_date).toordinal() - ACTIVE_SINCE_DAYS).isoformat()
    return db.query(
        """SELECT f, MAX(d) last, GROUP_CONCAT(DISTINCT wc) divs, MAX(name) name FROM (
             SELECT b.fighter1_id f, e.date d, b.weight_class wc FROM bouts b JOIN events e USING(event_id)
             UNION ALL SELECT b.fighter2_id, e.date, b.weight_class FROM bouts b JOIN events e USING(event_id)) x
           JOIN fighters ON fighters.fighter_id = x.f
           WHERE f IS NOT NULL AND d >= ? AND d <= ? GROUP BY f""", (lo, on_date))


def match_entries(entries: list[dict], on_date: str, resolve=None) -> tuple[dict[str, dict], list[str], set[str]]:
    """Roster entries -> ({fighter_id: entry}, unresolved names, fighters active in the 3 years before ``on_date``).

    Article title / exact name first, then first-name, transliteration and nickname variants among fighters
    active before ``on_date`` (so historical revisions are matched against the fighters of their time)."""
    resolve = resolve or _resolver()
    matched: dict[str, dict] = {}
    pending = []
    for f in entries:
        fid = resolve(f, on_date)
        if fid:
            matched.setdefault(fid, f)
        else:
            pending.append(f)
    rows = _recent_rows(on_date)
    taken = set(matched)
    by_surname: dict[str, list[dict]] = {}
    for r in rows:
        if r["f"] not in taken and r["name"]:
            by_surname.setdefault(N.normalize_name(r["name"]).split()[-1], []).append(r)
    unresolved = []
    for f in pending:
        fid = _variant_match(f, rows, by_surname, taken)
        if fid:
            matched[fid] = f
            taken.add(fid)
        else:
            unresolved.append(f["name"])
    return matched, unresolved, {r["f"] for r in rows}


MIN_HISTORY_ROSTER = 250   # the roster had ~350 fighters in 2012


def store_snapshot(snapshot_date: str, page: dict, parsed: dict, matched: dict[str, dict], unresolved: list[str],
                   min_roster: int = MIN_ROSTER) -> None:
    """One dated roster state (who was listed + their status notes) for point-in-time features."""
    rev_day = (page.get("timestamp") or snapshot_date)[:10]
    ok = int(len(parsed["fighters"]) >= min_roster)
    with db.session() as conn:
        conn.execute("DELETE FROM roster_history WHERE snapshot_date=?", (snapshot_date,))
        db.upsert_many(conn, "roster_snapshots", [{
            "snapshot_date": snapshot_date, "revid": page.get("revid"), "rev_timestamp": page.get("timestamp"),
            "n_listed": len(parsed["fighters"]), "n_matched": len(matched), "n_unresolved": len(unresolved),
            "has_status": int(any(f.get("status") is not None for f in parsed["fighters"])), "ok": ok,
            "retrieved_at": db.utcnow_iso()}], ["snapshot_date"])
        if ok:
            db.upsert_many(conn, "roster_history", [{
                "snapshot_date": snapshot_date, "fighter_id": fid,
                "setback_date": setback_date(e.get("status"), rev_day),
                "status_note": (e.get("status") or "")[:200] or None} for fid, e in matched.items()],
                ["snapshot_date", "fighter_id"])


def update(client=None, progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Fetch the current roster article and refresh ``roster_status``. A broken parse (too few fighters) changes
    nothing, so a vandalised or restructured article cannot mark the whole roster as retired."""
    from .wikipedia import WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    client = client or WikipediaClient()
    progress(0.1, f"Fetching '{TITLE}'")
    page = client.current_wikitext(TITLE)
    parsed = parse_roster(page["wikitext"])
    if len(parsed["fighters"]) < MIN_ROSTER:
        raise ParseError(f"'{TITLE}' parsed to only {len(parsed['fighters'])} fighters (expected {MIN_ROSTER}+); "
                         "roster status left unchanged", component="roster",
                         details={"revision": page.get("revid"), "fighters": len(parsed["fighters"])})
    progress(0.5, f"Resolving {len(parsed['fighters'])} roster fighters")
    today = date.today().isoformat()
    resolve = _resolver()
    on_roster, unresolved, recent = match_entries(parsed["fighters"], today, resolve)
    store_snapshot(today, page, parsed, on_roster, unresolved)
    departed = {fid: d for d in parsed["departures"] if (fid := resolve(d, d.get("date") or today))}
    suspended = {fid: s for s in parsed["suspensions"] if (fid := resolve(s, today))}
    prev = {r["fighter_id"]: r for r in db.query("SELECT * FROM roster_status")}
    rows = []
    for fid in recent | set(on_roster) | set(departed) | set(prev):
        p = prev.get(fid) or {}
        listed = fid in on_roster
        dep = departed.get(fid)
        sus = suspended.get(fid)
        rows.append({
            "fighter_id": fid,
            "on_roster": 1 if listed else 0,
            "roster_division": (on_roster[fid]["division"] if listed else p.get("roster_division")),
            "status_note": ((on_roster[fid]["status"] or "")[:300] if listed else p.get("status_note")),
            "departure_reason": (None if listed else (dep["reason"] if dep else p.get("departure_reason"))),
            "departure_date": (None if listed else ((dep or {}).get("date") or p.get("departure_date"))),
            "first_missing_at": (None if listed else (p.get("first_missing_at") or today)),
            "last_listed_at": today if listed else p.get("last_listed_at"),
            "suspended_until": (sus or {}).get("eligible"),
            "source_revision": str(page.get("revid") or ""),
            "updated_at": db.utcnow_iso(),
        })
    with db.session() as conn:
        db.upsert_many(conn, "roster_status", rows, ["fighter_id"])
    db.set_meta("roster_as_of", page.get("timestamp") or today)
    clear_cache()
    out = {"listed": len(parsed["fighters"]), "resolved": len(on_roster), "unresolved": len(unresolved),
           "departures": len(departed), "suspensions": len(suspended),
           "recently_active_not_listed": len(recent - set(on_roster))}
    if unresolved:
        log.info("roster: %d listed fighters not matched to a known fighter (debuts / name variants): %s",
                 len(unresolved), ", ".join(unresolved[:20]))
    progress(1.0, f"Roster: {out}")
    return out


def history_grid(start: str = "2012-01-01", until: str | None = None) -> list[str]:
    """Semi-monthly snapshot dates (1st and 15th)."""
    from ..ingest.pipeline import rankings_grid

    return rankings_grid(date.fromisoformat(start), date.fromisoformat(until) if until else None)


def backfill_history(client=None, progress: Callable[[float, str], None] | None = None,
                     start: str = "2012-01-01", batch: int = 4) -> dict[str, Any]:
    """Roster state on every grid date since ``start`` from the article's revision history (the revision live
    just before each date). Already stored dates are skipped; revisions are immutable and cached forever."""
    from .wikipedia import WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    client = client or WikipediaClient()
    done = {r["snapshot_date"] for r in db.query("SELECT snapshot_date FROM roster_snapshots")}
    grid = [d for d in history_grid(start) if d not in done and d < date.today().isoformat()]
    if not grid:
        return {"stored": 0, "pending": 0}
    progress(0.02, f"Roster revision index since {grid[0]}")
    index = client.revision_index(TITLE, start_iso=(date.fromisoformat(grid[0]) - timedelta(days=60)).isoformat(),
                                  max_requests=400)
    picks: dict[str, tuple[str, int]] = {}
    j = -1
    for d in grid:
        lim = f"{d}T00:00:00Z"
        while j + 1 < len(index) and index[j + 1][0] < lim:
            j += 1
        if j >= 0:
            picks[d] = index[j]
    resolve = _resolver()
    stored = failed = 0
    dates = sorted(picks)
    for i in range(0, len(dates), batch):
        chunk = dates[i:i + batch]
        revs = client.revisions_by_ids([picks[d][1] for d in chunk], batch=batch)
        for d in chunk:
            rev = revs.get(picks[d][1])
            if not rev:
                failed += 1
                continue
            parsed = parse_roster(rev["wikitext"])
            matched, unresolved, _ = match_entries(parsed["fighters"], d, resolve)
            store_snapshot(d, {"revid": rev.get("revid"), "timestamp": rev.get("timestamp")}, parsed, matched, unresolved,
                           min_roster=MIN_HISTORY_ROSTER)
            stored += 1
        progress(0.05 + 0.95 * min(1.0, (i + batch) / len(dates)), f"Roster history {min(i + batch, len(dates))}/{len(dates)}")
    return {"stored": stored, "failed": failed, "pending": len(grid) - stored}


# --------------------------------------------------------------------------- queries
_CACHE: dict[str, Any] = {"at": 0.0, "key": None, "rows": {}}


def statuses() -> dict[str, dict[str, Any]]:
    """fighter_id -> stored roster row (empty when the roster has never been fetched). Cached for 30 s per
    database (a static export summarises ~1,000 fighters)."""
    import time

    from ..config import get_settings

    key = str(get_settings().db_path)
    if _CACHE["key"] == key and time.time() - _CACHE["at"] < 30:
        return _CACHE["rows"]
    try:
        rows = {r["fighter_id"]: dict(r) for r in db.query("SELECT * FROM roster_status")}
    except Exception:   # table missing in an old database
        rows = {}
    _CACHE.update(at=time.time(), key=key, rows=rows)
    return rows


def clear_cache() -> None:
    _CACHE.update(at=0.0, key=None, rows={})


def describe(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """Display status for a fighter: {"code": active|retired|released|not_on_roster|suspended, "label", "date"}."""
    if not row:
        return None
    if row.get("on_roster"):
        until = row.get("suspended_until")
        if until and until > date.today().isoformat():
            return {"code": "suspended", "label": f"Suspended until {until}", "date": until}
        return {"code": "active", "label": "On the UFC roster", "date": row.get("last_listed_at")}
    reason = (row.get("departure_reason") or "").lower()
    when = row.get("departure_date") or row.get("first_missing_at")
    if "retir" in reason:
        return {"code": "retired", "label": "Retired", "date": when}
    if "releas" in reason or "cut" in reason or "not renewed" in reason:
        return {"code": "released", "label": "Released by the UFC", "date": when}
    return {"code": "not_on_roster", "label": "Not on the current UFC roster (retired or released)", "date": when}


def unavailable(on_date: str | None = None) -> dict[str, dict[str, Any]]:
    """Fighters who cannot fight on ``on_date`` (default today): off the roster, or suspended past that date.

    Returns {} when the roster has never been fetched, so nothing is excluded on missing data."""
    on_date = on_date or date.today().isoformat()
    out = {}
    for fid, row in statuses().items():
        if not row.get("on_roster"):
            out[fid] = describe(row)
        elif row.get("suspended_until") and row["suspended_until"] > on_date:
            out[fid] = describe(row)
    return out


__all__ = ["parse_roster", "update", "statuses", "describe", "unavailable", "TITLE", "UFCPError"]
