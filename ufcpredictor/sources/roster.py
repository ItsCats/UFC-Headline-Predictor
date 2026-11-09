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
from datetime import date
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


def parse_roster(wikitext: str) -> dict[str, list[dict[str, Any]]]:
    """{"fighters": [{name, title, division, status}], "departures": [{date, name, title, reason, division}],
    "suspensions": [{name, title, division, eligible}]}"""
    text = P.strip_refs_and_comments(wikitext or "")
    fighters: list[dict[str, Any]] = []
    departures: list[dict[str, Any]] = []
    suspensions: list[dict[str, Any]] = []
    for sec in P.split_sections(text):
        path = " / ".join(sec.path).lower()
        for table in P.parse_tables(sec.body):
            grid = P.table_grid(table)
            labels = [l.lower() for l in grid.labels]
            name_i = _col(labels, "name")
            if name_i is None:
                continue
            for row in grid.rows:
                name, title = _name_cell(_cell_raw(row, name_i))
                if not name:
                    continue
                if "debuted fighters" in path and "countries" not in path:
                    division = N.canonical_division(sec.title, womens_hint="women" in sec.title.lower()) or sec.title
                    status = P.render_text(_cell_raw(row, _col(labels, "status", "next fight"))).strip()
                    nick = P.render_text(_cell_raw(row, _col(labels, "nickname"))).strip().strip("'\"")
                    fighters.append({"name": name, "title": title, "division": division, "status": status,
                                     "nickname": nick or None})
                elif "releases and retirements" in path:
                    reason = P.render_text(_cell_raw(row, _col(labels, "reason"))).strip()
                    departures.append({"name": name, "title": title, "reason": reason,
                                       "date": P.cell_date(_cell_raw(row, _col(labels, "date"))),
                                       "division": P.render_text(_cell_raw(row, _col(labels, "division"))).strip()})
                elif "suspended" in path:
                    suspensions.append({"name": name, "title": title,
                                        "division": P.render_text(_cell_raw(row, _col(labels, "division"))).strip(),
                                        "eligible": P.cell_date(_cell_raw(row, _col(labels, "eligible")))})
    return {"fighters": fighters, "departures": departures, "suspensions": suspensions}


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
    on_roster: dict[str, dict] = {}
    unresolved_entries = []
    for f in parsed["fighters"]:
        fid = resolve(f, today)
        if fid:
            on_roster.setdefault(fid, f)
        else:
            unresolved_entries.append(f)
    cutoff = date.fromordinal(date.today().toordinal() - ACTIVE_SINCE_DAYS).isoformat()
    recent_rows = db.query(
        """SELECT f, MAX(d) last, GROUP_CONCAT(DISTINCT wc) divs, MAX(name) name FROM (
             SELECT b.fighter1_id f, e.date d, b.weight_class wc FROM bouts b JOIN events e USING(event_id)
             UNION ALL SELECT b.fighter2_id, e.date, b.weight_class FROM bouts b JOIN events e USING(event_id)) x
           JOIN fighters ON fighters.fighter_id = x.f
           WHERE f IS NOT NULL AND d >= ? GROUP BY f""", (cutoff,))
    recent = {r["f"] for r in recent_rows}
    # second pass for first-name variants ("Cameron Rowston" listed, "Cam Rowston" in the fight data): same
    # surname, a bout in that division, recently active, not matched otherwise - and exactly one such fighter
    taken = set(on_roster)
    by_surname: dict[str, list[dict]] = {}
    for r in recent_rows:
        if r["f"] not in taken and r["name"]:
            by_surname.setdefault(N.normalize_name(r["name"]).split()[-1], []).append(r)
    still = []
    for f in unresolved_entries:
        fid = _variant_match(f, recent_rows, by_surname, taken)
        if fid:
            on_roster[fid] = f
            taken.add(fid)
        else:
            still.append(f["name"])
    unresolved = still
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
            "status_note": (on_roster[fid]["status"][:300] if listed else p.get("status_note")),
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
