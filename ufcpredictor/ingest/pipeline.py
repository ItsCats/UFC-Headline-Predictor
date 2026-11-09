"""Data update pipeline: fetch every source, validate, store with provenance.

Each step is isolated: a failing source is recorded on the Data Sources page and the
pipeline continues with the next one (the app keeps working on the last good data).
Steps are incremental: unchanged files are not downloaded again (ETag), immutable
historical pages are cached forever, and only missing items are fetched.
"""
from __future__ import annotations

import json
import time
import traceback
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from .. import db
from ..config import get_settings
from ..errors import UFCPError
from ..logging_setup import get_logger
from ..sources import base as S
from . import normalize as N
from .resolve import FighterIndex

log = get_logger("ingest")

Progress = Callable[[float, str], None]

STEP_ORDER = ["ufcstats_mirror", "espn", "wikipedia_events", "wikipedia_rankings", "official_rankings",
              "wikipedia_pageviews", "sherdog", "ufcstats_direct", "finalize"]


def _noop(p: float, msg: str) -> None:
    log.info("[%3.0f%%] %s", p * 100, msg)


# ============================================================ UFCStats mirror
def _activity_from_bouts(bouts: list[dict], ev_date: dict[str, str]) -> dict[str, dict]:
    act: dict[str, dict] = {}
    for b in bouts:
        d = ev_date.get(b["event_id"])
        for fid in (b.get("fighter1_id"), b.get("fighter2_id")):
            if not fid:
                continue
            a = act.setdefault(fid, {"first": d, "last": d, "divisions": set()})
            if d and (a["first"] is None or d < a["first"]):
                a["first"] = d
            if d and (a["last"] is None or d > a["last"]):
                a["last"] = d
            if b.get("weight_class"):
                a["divisions"].add(b["weight_class"])
    return act


def step_ufcstats_mirror(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from ..sources import ufcstats_mirror as M

    S.ensure_registered(M.INFO)
    progress(0.0, "Downloading UFCStats tables (conditional requests)")
    files = M.download()
    stale = any(f.stale for f in files.values())
    unchanged = all(f.not_modified for f in files.values())
    have = db.query("SELECT COUNT(*) AS n FROM bouts WHERE source='ufcstats_mirror'")[0]["n"]
    if unchanged and have > 0 and not full:
        newest = db.query("SELECT MAX(date) AS d FROM events WHERE status='completed'")[0]["d"]
        S.record_status(M.INFO.name, S.OK, records=have, data_as_of=newest,
                        notes="Files unchanged since last update (HTTP 304); nothing re-downloaded.")
        return {"status": "unchanged", "bouts": have}

    progress(0.2, "Parsing events, fighters, bouts and round statistics")
    events = M.parse_events(files["events"].text)
    fighters = M.parse_fighters(files["fighter_details"].text, files["fighter_tott"].text)
    bouts, issues = M.parse_results(files["results"].text, events)
    stats = M.parse_stats(files["stats"].text)
    ev_date = {e["event_id"]: e["date"] for e in events}
    ev_name = {e["event_id"]: e["name"] for e in events}

    progress(0.45, "Resolving fighter identities (handling duplicate names)")
    index = FighterIndex(fighters)
    # pass 1: unique names
    ambiguous = []
    for b in bouts:
        for side in ("1", "2"):
            key = N.normalize_name(b[f"fighter{side}_name"])
            cands = index.by_key.get(key, [])
            b[f"fighter{side}_id"] = cands[0] if len(cands) == 1 else None
            if len(cands) != 1:
                ambiguous.append((b, side))
    # pass 2: disambiguate with activity windows from pass 1 + dob/weight
    index = FighterIndex(fighters, _activity_from_bouts(bouts, ev_date))
    unresolved = 0
    provisional: dict[str, dict] = {}
    for b, side in ambiguous:
        other = b["fighter2_id" if side == "1" else "fighter1_id"]
        m = index.resolve(b[f"fighter{side}_name"], on_date=ev_date[b["event_id"]], division=b["weight_class"])
        if m.fighter_id and m.fighter_id != other:
            b[f"fighter{side}_id"] = m.fighter_id
        elif m.method == "not_found":
            # Fighter has bouts but no UFCStats profile in the mirror yet (typically a recent debut).
            # Use a provisional id derived from the name; it is replaced automatically once the profile appears.
            nm = b[f"fighter{side}_name"]
            pid = "prov:" + N.normalize_name(nm).replace(" ", "-")
            b[f"fighter{side}_id"] = pid
            if pid not in provisional:
                provisional[pid] = {"fighter_id": pid, "name": nm, "name_norm": N.normalize_name(nm), "nickname": None,
                                    "dob": None, "height_in": None, "reach_in": None, "stance": None, "weight_lbs": None,
                                    "ufcstats_url": None}
        else:
            unresolved += 1
            issues.append({"code": "unresolved_bout_fighter", "severity": "warning",
                           "message": f"Could not identify '{b[f'fighter{side}_name']}' in {ev_name[b['event_id']]} "
                                      f"({m.method}); bout kept without that fighter id."})
    for b in bouts:
        w = b.pop("winner_name")
        b["winner_id"] = None
        if b["result"] == "win" and w is not None:
            b["winner_id"] = b["fighter1_id"] if w == b["fighter1_name"] else b["fighter2_id"]

    progress(0.6, "Aggregating per-bout statistics")
    bout_key = {}
    for b in bouts:
        bout_key[(N.normalize_name(b.pop("_ev_raw")), N.normalize_name(b.pop("_bout_txt")))] = b
    stat_rows = []
    missing_stats = 0
    for (evn, bout_txt, fname), vals in stats.items():
        b = bout_key.get((N.normalize_name(evn), N.normalize_name(bout_txt)))
        if b is None:
            missing_stats += 1
            continue
        if N.normalize_name(fname) == N.normalize_name(b["fighter1_name"]):
            fid = b["fighter1_id"]
        elif N.normalize_name(fname) == N.normalize_name(b["fighter2_name"]):
            fid = b["fighter2_id"]
        else:
            fid = None
        if not fid:
            continue
        stat_rows.append({"bout_id": b["bout_id"], "fighter_id": fid, **{k: vals.get(k) for k in (
            "kd", "sig_landed", "sig_attempted", "total_landed", "total_attempted", "td_landed", "td_attempted",
            "sub_att", "rev", "ctrl_sec", "head_landed", "body_landed", "leg_landed", "distance_landed",
            "clinch_landed", "ground_landed")}})
    if missing_stats:
        issues.append({"code": "stats_unmatched", "severity": "info",
                       "message": f"{missing_stats} fighter stat lines could not be matched to a bout (event naming differences)."})

    progress(0.75, "Writing to database")
    now = db.utcnow_iso()
    ev_rows = [{**e, "source": M.INFO.name, "retrieved_at": now} for e in events]
    fighters = fighters + list(provisional.values())
    if provisional:
        issues.append({"code": "provisional_fighters", "severity": "info",
                       "message": f"{len(provisional)} fighter(s) have bouts but no UFCStats profile yet (recent debuts); "
                                  "stored with provisional ids and no physical data: "
                                  + ", ".join(sorted(p['name'] for p in provisional.values()))})
    f_rows = [{**f, "source": M.INFO.name, "retrieved_at": now} for f in fighters]
    b_rows = [{**b, "source": M.INFO.name, "retrieved_at": now} for b in bouts]
    with db.session() as conn:
        db.upsert_many(conn, "events", ev_rows, ["event_id"])
        db.upsert_many(conn, "fighters", f_rows, ["fighter_id"],
                       update_cols=["name", "name_norm", "nickname", "dob", "height_in", "reach_in", "stance",
                                    "weight_lbs", "ufcstats_url", "source", "retrieved_at"])
        db.upsert_many(conn, "bouts", b_rows, ["bout_id"])
        db.upsert_many(conn, "bout_stats", stat_rows, ["bout_id", "fighter_id"])
        # provisional identities no longer referenced (their real profile has appeared) are removed
        conn.execute("""DELETE FROM fighters WHERE fighter_id LIKE 'prov:%' AND fighter_id NOT IN
                        (SELECT fighter1_id FROM bouts WHERE fighter1_id IS NOT NULL
                         UNION SELECT fighter2_id FROM bouts WHERE fighter2_id IS NOT NULL)""")
        # scheduled placeholders for events that have now been completed are superseded
        conn.execute("DELETE FROM data_issues WHERE component=?", (M.INFO.name,))
    for i in issues:
        db.record_issue(M.INFO.name, i.get("severity", "warning"), i["code"], i["message"])
    newest = max(e["date"] for e in events)
    status = S.STALE if stale else S.OK
    S.record_status(M.INFO.name, status, records=len(bouts), data_as_of=newest,
                    notes=f"{len(events)} events, {len(bouts)} bouts, {len(fighters)} fighters, "
                          f"{unresolved} unresolved fighter names" + ("; STALE cached copy used" if stale else ""))
    progress(1.0, f"UFCStats: {len(events)} events / {len(bouts)} bouts stored")
    return {"status": status, "events": len(events), "bouts": len(bouts), "fighters": len(fighters),
            "unresolved": unresolved}


# ============================================================ helpers
def load_index() -> FighterIndex:
    fighters = db.query("SELECT fighter_id, name, name_norm, dob, weight_lbs FROM fighters")
    act_rows = db.query(
        """SELECT f AS fighter_id, MIN(e.date) AS first, MAX(e.date) AS last, GROUP_CONCAT(DISTINCT b.weight_class) AS divs
           FROM (SELECT bout_id, event_id, weight_class, fighter1_id AS f FROM bouts
                 UNION ALL SELECT bout_id, event_id, weight_class, fighter2_id AS f FROM bouts) b
           JOIN events e ON e.event_id=b.event_id WHERE f IS NOT NULL GROUP BY f""")
    activity = {r["fighter_id"]: {"first": r["first"], "last": r["last"],
                                  "divisions": set((r["divs"] or "").split(",")) - {""}} for r in act_rows}
    aliases = [(r["alias_norm"], r["fighter_id"]) for r in db.query("SELECT alias_norm, fighter_id FROM fighter_aliases")]
    return FighterIndex(fighters, activity, aliases)


def _add_alias(conn, name: str, fighter_id: str, source: str) -> None:
    key = N.normalize_name(name)
    if key:
        conn.execute("INSERT OR IGNORE INTO fighter_aliases(alias_norm, fighter_id, source) VALUES (?,?,?)",
                     (key, fighter_id, source))


def _match_event(name: str, d: str | None, events_by_date: dict[str, list[dict]]) -> dict | None:
    """Match an external event to a DB event by date (±1 day) and brand/headliner similarity."""
    if not d:
        return None
    dd = date.fromisoformat(d)
    cands = []
    for off in (0, -1, 1):
        cands += events_by_date.get((dd + timedelta(days=off)).isoformat(), [])
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    key = N.normalize_name(name)
    from rapidfuzz import fuzz

    best = max(cands, key=lambda e: fuzz.token_set_ratio(key, N.normalize_name(e["name"])))
    return best


def _store_snapshot(snap: dict, index: FighterIndex) -> int | None:
    """Insert a rankings snapshot (idempotent on (source, revision_id)); returns snapshot_id."""
    entries = snap.get("entries") or []
    if not entries:
        return None
    with db.session() as conn:
        row = conn.execute("SELECT snapshot_id FROM rankings_snapshots WHERE source=? AND revision_id=?",
                           (snap["source"], str(snap["revision_id"]))).fetchone()
        if row:
            return row["snapshot_id"]
        systems = {e.get("system") or snap.get("system") for e in entries}
        cur = conn.execute(
            "INSERT INTO rankings_snapshots(source, published_at, revision_id, as_of_label, system, retrieved_at, n_entries) "
            "VALUES (?,?,?,?,?,?,?)",
            (snap["source"], snap["published_at"], str(snap["revision_id"]), snap.get("as_of_label"),
             ",".join(sorted(s for s in systems if s)) or None, db.utcnow_iso(), len(entries)))
        sid = cur.lastrowid
        on = snap["published_at"][:10]
        rows = []
        seen = set()
        for e in entries:
            div = e["division"]
            system = e.get("system") or snap.get("system") or "media"
            # store meta/media variants as distinct divisions only when both exist: prefix media when meta present
            div_key = div if system != "media" or "meta" not in systems else f"media:{div}"
            k = (div_key, e["rank"], e["fighter_name"])
            if k in seen:
                continue
            seen.add(k)
            m = index.resolve(e["fighter_name"], on_date=on, division=div if div in N.DIVISIONS else None)
            if m.fighter_id is None and e.get("wiki_title"):
                m = index.resolve(e["wiki_title"], on_date=on)
            rows.append({
                "snapshot_id": sid, "division": div_key, "rank": int(e["rank"]), "is_champion": int(bool(e.get("is_champion"))),
                "is_interim": int(bool(e.get("is_interim"))), "fighter_name": e["fighter_name"], "fighter_id": m.fighter_id,
                "wiki_title": e.get("wiki_title"), "nationality": e.get("nationality"), "record_text": e.get("record_text"),
                "next_fight_event": e.get("next_fight_event"), "next_fight_opponent": e.get("next_fight_opponent"),
                "note": e.get("note"),
            })
            if m.fighter_id:
                if e.get("nationality"):
                    conn.execute(
                        "INSERT INTO nationality_evidence(fighter_id, source, nationality, retrieved_at) VALUES (?,?,?,?) "
                        "ON CONFLICT(fighter_id, source) DO UPDATE SET nationality=excluded.nationality, retrieved_at=excluded.retrieved_at",
                        (m.fighter_id, snap["source"], e["nationality"], db.utcnow_iso()))
                if e.get("wiki_title") and snap["source"] == "wikipedia":
                    conn.execute(
                        "INSERT INTO wiki_titles(fighter_id, wiki_title, resolved_via, checked_at) VALUES (?,?,?,?) "
                        "ON CONFLICT(fighter_id) DO UPDATE SET wiki_title=excluded.wiki_title, resolved_via=excluded.resolved_via",
                        (m.fighter_id, e["wiki_title"], "rankings link", db.utcnow_iso()))
        db.upsert_many(conn, "ranking_entries", rows, ["snapshot_id", "division", "rank", "fighter_name"])
        unresolved = sum(1 for r in rows if r["fighter_id"] is None and not r["division"].endswith("P4P"))
    if unresolved:
        db.record_issue("rankings", "info", "unresolved_ranked_fighter",
                        f"{unresolved} ranked fighter name(s) in {snap['source']} snapshot {snap['published_at'][:10]} "
                        f"could not be linked to UFCStats (often new signings without a UFC fight yet).")
    return sid


# ============================================================ ESPN
def step_espn(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from ..sources import espn

    S.ensure_registered(espn.INFO)
    today = date.today()
    index = load_index()
    db_events = db.query("SELECT event_id, name, date, espn_id FROM events WHERE status='completed'")
    by_date: dict[str, list[dict]] = defaultdict(list)
    for e in db_events:
        by_date[e["date"]].append(e)
    years = list(range(1993, today.year + 2))
    cal: list[dict] = []
    failures = 0
    for i, y in enumerate(years):
        progress(0.25 * i / len(years), f"ESPN calendar {y}")
        try:
            cal += espn.list_events(y)
        except UFCPError as exc:
            failures += 1
            log.warning("ESPN calendar %s failed: %s", y, exc)
    if not cal:
        raise UFCPError("ESPN returned no calendar entries", component="espn")
    # link completed events + gather nationality evidence
    linked = 0
    label_checks = {"agree": 0, "disagree": 0}
    todo = []
    for ev in cal:
        if ev.get("date") and ev["date"] < today.isoformat():
            m = _match_event(ev["name"], ev["date"], by_date)
            if m:
                todo.append((ev, m))
    have_cards = {r["event_id"] for r in db.query(
        "SELECT DISTINCT e.event_id FROM events e JOIN meta m ON m.key = 'espn_card:' || e.event_id")}
    for i, (ev, m) in enumerate(todo):
        if i % 20 == 0:
            progress(0.25 + 0.55 * i / max(1, len(todo)), f"ESPN fight cards {i}/{len(todo)}")
        if m["event_id"] in have_cards and not full:
            continue
        try:
            card = espn.event_card(ev["espn_id"], ev["start_iso"])
        except UFCPError as exc:
            failures += 1
            log.warning("ESPN card %s failed: %s", ev.get("name"), exc)
            continue
        bouts = db.query("SELECT bout_id, bout_order, fighter1_id, fighter2_id FROM bouts WHERE event_id=?", (m["event_id"],))
        ids = {f for b in bouts for f in (b["fighter1_id"], b["fighter2_id"]) if f}
        main_db = next(({b["fighter1_id"], b["fighter2_id"]} for b in bouts if b["bout_order"] == 0), None)
        with db.session() as conn:
            conn.execute("UPDATE events SET espn_id=? WHERE event_id=?", (ev["espn_id"], m["event_id"]))
            for cb in card.get("bouts", []):
                if cb.get("is_tba"):
                    continue
                pair = set()
                for side in ("1", "2"):
                    nm = cb[f"fighter{side}_name"]
                    ref = cb.get(f"fighter{side}_ref") or {}
                    r = index.resolve(nm, on_date=m["date"], restrict_to=ids)
                    if not r.fighter_id:
                        continue
                    pair.add(r.fighter_id)
                    if ref.get("espn_id"):
                        conn.execute("UPDATE fighters SET espn_id=COALESCE(espn_id, ?) WHERE fighter_id=?",
                                     (ref["espn_id"], r.fighter_id))
                    if ref.get("nationality"):
                        conn.execute(
                            "INSERT INTO nationality_evidence(fighter_id, source, nationality, retrieved_at) VALUES (?,?,?,?) "
                            "ON CONFLICT(fighter_id, source) DO UPDATE SET nationality=excluded.nationality",
                            (r.fighter_id, "espn", ref["nationality"], db.utcnow_iso()))
                    _add_alias(conn, nm, r.fighter_id, "espn")
                if cb.get("is_main_event") and main_db and len(pair) == 2:
                    label_checks["agree" if pair == main_db else "disagree"] += 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("espn_card:" + m["event_id"], db.utcnow_iso()))
        linked += 1
    # upcoming events
    progress(0.85, "ESPN upcoming events")
    try:
        upcoming = espn.upcoming_events(today.isoformat())
        n_up = _store_scheduled(upcoming, "espn", index)
    except UFCPError as exc:
        failures += 1
        n_up = 0
        log.warning("ESPN upcoming events failed: %s", exc)
        db.record_issue("espn", "warning", "upcoming_failed", f"ESPN upcoming events could not be loaded: {exc}")
    prev = json.loads(db.get_meta("espn_label_checks") or '{"agree":0,"disagree":0}')
    totals = {k: prev.get(k, 0) + v for k, v in label_checks.items()}
    db.set_meta("espn_label_checks", totals)
    if totals["disagree"]:
        db.record_issue("espn", "info", "main_event_label_disagreement",
                        f"ESPN and UFCStats disagree on the main event for {totals['disagree']} of "
                        f"{sum(totals.values())} cross-checked events (UFCStats card order is used).")
    status = S.OK if failures == 0 else S.DEGRADED
    S.record_status(espn.INFO.name, status, records=len(cal), data_as_of=today.isoformat(),
                    notes=f"{len(cal)} calendar entries, {linked} cards linked this run, {n_up} upcoming events, "
                          f"{failures} failed requests; main-event cross-check agree={totals['agree']} disagree={totals['disagree']}")
    return {"calendar": len(cal), "linked": linked, "upcoming": n_up, "failures": failures}


def _store_scheduled(cards: list[dict], source: str, index: FighterIndex) -> int:
    """Store scheduled (future) events + announced bouts from ESPN/Wikipedia/UFCStats."""
    today = date.today().isoformat()
    existing = db.query("SELECT event_id, name, date, status, espn_id, wiki_title FROM events")
    by_date: dict[str, list[dict]] = defaultdict(list)
    for e in existing:
        by_date[e["date"]].append(e)
    n = 0
    now = db.utcnow_iso()
    with db.session() as conn:
        for c in cards:
            d = c.get("date")
            if not d or d < today:
                continue
            m = _match_event(c["name"], d, by_date)
            if m and m["status"] == "completed":
                continue
            if m:
                eid = m["event_id"]
            else:
                eid = (f"espn:{c['espn_id']}" if c.get("espn_id") else
                       f"wiki:{c.get('wiki_title') or c['name']}" if source == "wikipedia" else f"{source}:{c['name']}")
            loc = N.parse_location(c.get("location_raw")) if c.get("location_raw") else {}
            row = {
                "event_id": eid, "name": c["name"], "date": d,
                "location_raw": c.get("location_raw") or ", ".join(x for x in (c.get("city"), c.get("country")) if x) or None,
                "city": c.get("city") or loc.get("city"), "region": c.get("region") or loc.get("region"),
                "country": c.get("country") or loc.get("country"), "venue": c.get("venue"),
                "event_type": N.event_type(c["name"]), "event_number": N.event_number(c["name"]), "status": "scheduled",
                "espn_id": c.get("espn_id"), "wiki_title": c.get("wiki_title"), "source": source, "retrieved_at": now,
            }
            if m:
                # merge: keep existing non-null fields, fill gaps, prefer the more specific name (with headliners)
                cur = conn.execute("SELECT * FROM events WHERE event_id=?", (eid,)).fetchone()
                merged = dict(cur)
                for k, v in row.items():
                    if v is not None and (merged.get(k) in (None, "") or k in ("espn_id", "wiki_title") and not merged.get(k)):
                        merged[k] = v
                if ":" in c["name"] and ":" not in (merged.get("name") or ""):
                    merged["name"] = c["name"]
                    merged["event_type"] = N.event_type(c["name"])
                    merged["event_number"] = merged.get("event_number") or N.event_number(c["name"])
                merged["retrieved_at"] = now
                db.upsert_many(conn, "events", [merged], ["event_id"])
            else:
                db.upsert_many(conn, "events", [row], ["event_id"])
                by_date[d].append({**row})
            n += 1
            bouts = c.get("bouts") or []
            if bouts:
                conn.execute("DELETE FROM scheduled_bouts WHERE event_id=? AND source=?", (eid, source))
            for b in bouts:
                if b.get("is_tba"):
                    continue
                ids = []
                for side in ("1", "2"):
                    r = index.resolve(b[f"fighter{side}_name"], on_date=d, division=b.get("weight_class"))
                    ids.append(r.fighter_id)
                conn.execute(
                    "INSERT OR REPLACE INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, "
                    "fighter2_name, fighter1_id, fighter2_id, weight_class, first_seen_at, last_seen_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?, COALESCE((SELECT first_seen_at FROM scheduled_bouts WHERE event_id=? AND source=? "
                    "AND fighter1_name=? AND fighter2_name=?), ?), ?)",
                    (eid, source, int(b.get("bout_order") or 0), int(bool(b.get("is_main_event"))), b["fighter1_name"],
                     b["fighter2_name"], ids[0], ids[1], b.get("weight_class"), eid, source, b["fighter1_name"],
                     b["fighter2_name"], now, now))
        # drop scheduled events that are now in the past and were never completed (cancelled or renamed)
        conn.execute("UPDATE events SET status='cancelled' WHERE status='scheduled' AND date < ?", (today,))
    return n


# ============================================================ Wikipedia
def step_wikipedia_events(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from ..sources import wikipedia as W

    S.ensure_registered(W.INFO)
    client = W.WikipediaClient()
    index = load_index()
    progress(0.0, "Wikipedia: List of UFC events")
    scheduled = W.fetch_scheduled_events(client)
    cards = []
    failures = 0
    for i, ev in enumerate(scheduled):
        progress(0.2 + 0.7 * i / max(1, len(scheduled)), f"Wikipedia fight card: {ev['name']}")
        rec = dict(ev)
        rec["bouts"] = []
        if ev.get("wiki_title"):
            try:
                rec["bouts"] = W.fetch_event_card(ev["wiki_title"], client)
            except UFCPError as exc:
                failures += 1
                log.info("no card for %s: %s", ev["wiki_title"], exc)
        cards.append(rec)
    n = _store_scheduled(cards, "wikipedia", index)
    S.record_status(W.INFO.name, S.OK if failures == 0 else S.DEGRADED, records=n, data_as_of=date.today().isoformat(),
                    notes=f"{n} scheduled events from 'List of UFC events'; {failures} event pages without a parsable card")
    return {"scheduled": n, "card_failures": failures}


def rankings_grid(start: date = date(2017, 9, 1), until: date | None = None) -> list[str]:
    """Semi-monthly dates (1st and 15th) for historical rankings snapshots."""
    until = until or date.today()
    out = []
    d = start
    while d <= until:
        out.append(d.isoformat())
        out.append(d.replace(day=15).isoformat())
        d = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    return [x for x in out if x <= until.isoformat()]


def step_wikipedia_rankings(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from ..sources import wikipedia as W

    client = W.WikipediaClient()
    index = load_index()
    started = db.utcnow_iso()
    progress(0.0, "Wikipedia: current UFC rankings")
    cur = W.fetch_current_rankings(client)
    _store_snapshot(cur, index)
    done = set(json.loads(db.get_meta("wiki_rank_grid_done") or "[]"))
    grid = [d for d in rankings_grid() if d not in done or full]
    # the most recent grid points may still change (revisions keep coming) - always refresh the last 2
    grid = sorted(set(grid) | set(rankings_grid()[-2:]))
    stored = 0
    skipped = 0
    try:
        snaps = W.fetch_rankings_history(grid, client,
                                         progress=lambda i, n: progress(0.1 + 0.8 * i / max(1, n),
                                                                        f"Wikipedia rankings history: revision {i}/{n}"))
    except UFCPError as exc:
        log.warning("rankings history failed: %s", exc)
        snaps, skipped = [], len(grid)
    for s_ in snaps:
        if _store_snapshot(s_, index):
            stored += 1
    if snaps and skipped == 0 and not db.query(
            "SELECT 1 FROM data_issues WHERE code='rankings_history_aborted' AND created_at >= ?", (started,)):
        done.update(grid)          # only mark dates done when the whole backfill succeeded (cached revisions make retries cheap)
        db.set_meta("wiki_rank_grid_done", sorted(done))
    n_snap = db.query("SELECT COUNT(*) AS n FROM rankings_snapshots WHERE source='wikipedia'")[0]["n"]
    status = S.OK if skipped == 0 else S.DEGRADED
    S.record_status("wikipedia", status, records=n_snap, data_as_of=cur["published_at"][:10],
                    notes=f"Current rankings: {cur.get('as_of_label') or cur['published_at'][:10]}; "
                          f"{n_snap} historical snapshots stored; {skipped} grid dates failed this run")
    return {"snapshots": n_snap, "new": stored, "skipped": skipped}


def step_wikipedia_pageviews(progress: Progress = _noop, full: bool = False, max_titles: int | None = None,
                             max_minutes: float = 30.0) -> dict[str, Any]:
    """Resolve Wikipedia article titles for fighters active since 2014 and fetch monthly pageviews."""
    from ..sources import wikipedia as W

    client = W.WikipediaClient()
    S.ensure_registered(S.SourceInfo("wikimedia_pageviews", "Wikimedia REST API monthly article pageviews",
                                     "Popularity / drawing-power signal (views before each prediction date only)",
                                     "https://wikimedia.org/api/rest_v1/"))
    rows = db.query(
        """SELECT f.fighter_id, f.name FROM fighters f
           WHERE f.fighter_id IN (SELECT fighter1_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date>='2014-01-01'
                                  UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date>='2014-01-01')
             AND f.fighter_id NOT IN (SELECT fighter_id FROM wiki_titles)""")
    progress(0.0, f"Resolving Wikipedia articles for {len(rows)} fighters")
    resolved = 0
    for i in range(0, len(rows), 50):
        chunk = rows[i:i + 50]
        names = [r["name"] for r in chunk]
        try:
            res = client.resolve_titles(names)
            # second chance with the "(fighter)" disambiguator for names that were missing / not MMA
            retry = [n for n in names if not (res.get(n) and res[n].get("is_mma"))]
            res2 = client.resolve_titles([f"{n} (fighter)" for n in retry]) if retry else {}
        except UFCPError as exc:
            log.warning("title resolution failed: %s", exc)
            continue
        with db.session() as conn:
            for r in chunk:
                hit = res.get(r["name"])
                via = "name"
                if not (hit and hit.get("is_mma")):
                    hit = res2.get(f"{r['name']} (fighter)")
                    via = "name (fighter)"
                title = hit["title"] if hit and hit.get("is_mma") else None
                resolved += title is not None
                conn.execute("INSERT OR REPLACE INTO wiki_titles(fighter_id, wiki_title, resolved_via, checked_at) VALUES (?,?,?,?)",
                             (r["fighter_id"], title, via if title else "not found", db.utcnow_iso()))
        progress(0.3 * (i + 50) / max(1, len(rows)), f"Resolved {i + len(chunk)}/{len(rows)} article titles")
    # pageviews: fetch through the last complete month
    today = date.today()
    last_month = (today.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    titles = db.query(
        """SELECT DISTINCT w.wiki_title, p.fetched_through FROM wiki_titles w
           LEFT JOIN pageviews_fetch p ON p.wiki_title=w.wiki_title
           WHERE w.wiki_title IS NOT NULL AND (p.fetched_through IS NULL OR p.fetched_through < ?)""", (last_month,))
    if max_titles:
        titles = titles[:max_titles]
    fetched = errors = 0
    t_start = time.time()
    stopped_early = False
    import random as _random
    _random.Random(0).shuffle(titles)       # time-neutral order (never prioritise by later importance)
    for i, t in enumerate(titles):
        if (time.time() - t_start) / 60 > max_minutes:
            stopped_early = True
            log.warning("pageviews: time budget of %.0f min used; %d titles left for the next update",
                        max_minutes, len(titles) - i)
            break
        if i % 25 == 0:
            progress(0.3 + 0.7 * i / max(1, len(titles)), f"Pageviews {i}/{len(titles)}")
        start = "2015-07" if not t["fetched_through"] else t["fetched_through"]
        try:
            pv = client.pageviews_monthly(t["wiki_title"], start, last_month)
        except UFCPError as exc:
            errors += 1
            log.debug("pageviews %s failed: %s", t["wiki_title"], exc)
            with db.session() as conn:
                conn.execute("INSERT OR REPLACE INTO pageviews_fetch(wiki_title, fetched_through, fetched_at, status) VALUES (?,?,?,?)",
                             (t["wiki_title"], t["fetched_through"], db.utcnow_iso(), "error"))
            continue
        with db.session() as conn:
            if pv:
                db.upsert_many(conn, "pageviews", [{"wiki_title": t["wiki_title"], "month": x["month"], "views": int(x["views"])}
                                                   for x in pv], ["wiki_title", "month"])
            conn.execute("INSERT OR REPLACE INTO pageviews_fetch(wiki_title, fetched_through, fetched_at, status) VALUES (?,?,?,?)",
                         (t["wiki_title"], last_month, db.utcnow_iso(), "ok" if pv else "missing"))
        fetched += 1
    n_titles = db.query("SELECT COUNT(DISTINCT wiki_title) AS n FROM wiki_titles WHERE wiki_title IS NOT NULL")[0]["n"]
    done_n = db.query("SELECT COUNT(*) n FROM pageviews_fetch WHERE status IN ('ok','missing')")[0]["n"]
    coverage = done_n / n_titles if n_titles else 0.0
    status = S.OK if (errors <= max(5, 0.05 * max(1, len(titles))) and coverage >= 0.95) else S.DEGRADED
    note = (f"{n_titles} fighters linked to Wikipedia articles; pageview history downloaded for {coverage:.0%}; "
            f"{fetched} series updated this run, {errors} errors")
    if coverage < 0.95:
        note += (". Popularity features stay DISABLED until coverage reaches 95% (partial coverage would bias the "
                 "model); the download resumes on the next update" + (" (time budget reached)" if stopped_early else ""))
        db.record_issue("wikimedia_pageviews", "warning", "pageviews_incomplete", note)
    S.record_status("wikimedia_pageviews", status, records=n_titles, data_as_of=last_month, notes=note)
    return {"titles": n_titles, "fetched": fetched, "errors": errors, "coverage": coverage, "stopped_early": stopped_early}


# ============================================================ official rankings (UFC.com, Octagon fallback)
def step_official_rankings(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from ..sources import octagon, ufc_com

    index = load_index()
    out: dict[str, Any] = {}
    for mod in (ufc_com, octagon):
        S.ensure_registered(mod.INFO)
        try:
            progress(0.1, f"{mod.INFO.name}: rankings")
            snap = mod.fetch_rankings()
            sid = _store_snapshot(snap, index)
            note = None
            status = S.OK
            if mod is octagon:
                latest_wiki = _latest_snapshot_entries("wikipedia")
                agree = octagon.compare_with({"entries": latest_wiki}, snap) if latest_wiki else None
                status = S.STALE if (agree is None or agree < 0.75) else S.OK
                note = (f"No publication date in feed; champion agreement with latest Wikipedia snapshot: "
                        f"{'n/a' if agree is None else f'{agree:.0%}'}")
            S.record_status(mod.INFO.name, status, records=len(snap["entries"]), data_as_of=snap["published_at"][:10], notes=note)
            out[mod.INFO.name] = {"status": status, "snapshot_id": sid}
        except Exception as exc:
            S.record_status(mod.INFO.name, S.status_for_exception(exc), error=exc)
            out[mod.INFO.name] = {"status": "failed", "error": str(exc)}
    return out


def _latest_snapshot_entries(source: str) -> list[dict]:
    snap = db.query("SELECT snapshot_id FROM rankings_snapshots WHERE source=? ORDER BY published_at DESC LIMIT 1", (source,))
    if not snap:
        return []
    return db.query("SELECT division, rank, is_champion, is_interim, fighter_name FROM ranking_entries WHERE snapshot_id=? "
                    "AND division NOT LIKE 'media:%'", (snap[0]["snapshot_id"],))


# ============================================================ Sherdog (nationality fallback)
def step_sherdog(progress: Progress = _noop, full: bool = False, cap: int = 60) -> dict[str, Any]:
    from ..sources import sherdog

    S.ensure_registered(sherdog.INFO)
    cutoff = (date.today() - timedelta(days=3 * 365)).isoformat()
    rows = db.query(
        """SELECT f.fighter_id, f.name, f.dob FROM fighters f
           WHERE f.fighter_id NOT IN (SELECT fighter_id FROM nationality_evidence)
             AND f.fighter_id NOT IN (SELECT substr(key, 9) FROM meta WHERE key LIKE 'sherdog:%' AND value >= ?)
             AND f.fighter_id IN (SELECT fighter1_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?
                                  UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?)
           LIMIT ?""", ((date.today() - timedelta(days=90)).isoformat(), cutoff, cutoff, cap))
    found = 0
    for i, r in enumerate(rows):
        progress(i / max(1, len(rows)), f"Sherdog nationality lookup {i}/{len(rows)}: {r['name']}")
        try:
            res = sherdog.lookup_nationality(r["name"], dob=r["dob"])
        except UFCPError as exc:
            S.record_status(sherdog.INFO.name, S.status_for_exception(exc), error=exc)
            return {"looked_up": i, "found": found, "error": str(exc)}
        with db.session() as conn:
            if res and res.get("nationality"):
                conn.execute("INSERT OR REPLACE INTO nationality_evidence(fighter_id, source, nationality, retrieved_at) VALUES (?,?,?,?)",
                             (r["fighter_id"], "sherdog", res["nationality"], db.utcnow_iso()))
                if res.get("url"):
                    conn.execute("UPDATE fighters SET sherdog_url=? WHERE fighter_id=?", (res["url"], r["fighter_id"]))
                found += 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("sherdog:" + r["fighter_id"], db.utcnow_iso()))
    remaining = db.query(
        """SELECT COUNT(*) AS n FROM fighters f WHERE f.fighter_id NOT IN (SELECT fighter_id FROM nationality_evidence)""")[0]["n"]
    S.record_status(sherdog.INFO.name, S.OK, records=found,
                    notes=f"Nationality fallback: {found}/{len(rows)} found this run (capped at {cap}/run); "
                          f"{remaining} fighters still without nationality")
    return {"looked_up": len(rows), "found": found}


def step_ufcstats_direct(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from ..sources import ufcstats_direct as D

    S.ensure_registered(D.INFO)
    h = D.health_check()
    S.record_status(D.INFO.name, h.status, error=None if h.status == S.OK else h.message, notes=h.message)
    out = {"status": h.status, "message": h.message}
    if h.status == S.OK:
        try:
            evs = D.fetch_upcoming_events()
            out["upcoming"] = _store_scheduled(evs, "ufcstats", load_index())
        except UFCPError as exc:
            S.record_status(D.INFO.name, S.DEGRADED, error=exc)
    return out


# ============================================================ finalize
NATIONALITY_PRIORITY = ["ufc.com", "wikipedia", "espn", "sherdog", "octagon"]


def resolve_nationalities() -> dict[str, int]:
    ev = db.query("SELECT fighter_id, source, nationality FROM nationality_evidence")
    by_f: dict[str, dict[str, str]] = defaultdict(dict)
    for r in ev:
        canon = N.canonical_country(r["nationality"]) or r["nationality"]
        by_f[r["fighter_id"]][r["source"]] = canon
    conflicts = 0
    updates = []
    for fid, srcs in by_f.items():
        chosen = None
        for s_ in NATIONALITY_PRIORITY:
            if s_ in srcs:
                chosen = (srcs[s_], s_)
                break
        if chosen is None:
            k = next(iter(srcs))
            chosen = (srcs[k], k)
        if len(set(srcs.values())) > 1:
            conflicts += 1
        updates.append((chosen[0], chosen[1], fid))
    with db.session() as conn:
        conn.executemany("UPDATE fighters SET nationality=?, nationality_source=? WHERE fighter_id=?", updates)
    return {"fighters_with_nationality": len(updates), "conflicts": conflicts}


def step_finalize(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from .validate import validate_core

    progress(0.0, "Resolving nationalities")
    nat = resolve_nationalities()
    progress(0.5, "Validating dataset")
    report = validate_core()
    db.set_meta("last_validation", report)
    return {"nationality": nat, "validation": report}


STEPS: dict[str, Callable[..., dict]] = {
    "ufcstats_mirror": step_ufcstats_mirror,
    "espn": step_espn,
    "wikipedia_events": step_wikipedia_events,
    "wikipedia_rankings": step_wikipedia_rankings,
    "official_rankings": step_official_rankings,
    "wikipedia_pageviews": step_wikipedia_pageviews,
    "sherdog": step_sherdog,
    "ufcstats_direct": step_ufcstats_direct,
    "finalize": step_finalize,
}
STEP_SOURCE = {"ufcstats_mirror": "ufcstats_mirror", "espn": "espn", "wikipedia_events": "wikipedia",
               "wikipedia_rankings": "wikipedia", "official_rankings": None, "wikipedia_pageviews": "wikimedia_pageviews",
               "sherdog": "sherdog", "ufcstats_direct": "ufcstats_direct", "finalize": None}


def update_all(progress: Progress | None = None, full: bool = False, steps: list[str] | None = None) -> dict[str, Any]:
    """Run the update steps in order. A failing step never stops the others."""
    progress = progress or _noop
    db.init_db()
    steps = steps or STEP_ORDER
    summary: dict[str, Any] = {"started_at": db.utcnow_iso(), "steps": {}}
    for i, name in enumerate(steps):
        fn = STEPS[name]
        lo, hi = i / len(steps), (i + 1) / len(steps)

        def sub(p: float, msg: str, _lo=lo, _hi=hi, _name=name) -> None:
            progress(_lo + (_hi - _lo) * max(0.0, min(1.0, p)), f"[{_name}] {msg}")

        t0 = time.time()
        try:
            res = fn(sub, full=full)
            summary["steps"][name] = {"ok": True, "seconds": round(time.time() - t0, 1), **(res or {})}
        except Exception as exc:  # isolate the failure, keep going
            log.error("update step %s failed: %s", name, exc, exc_info=True)
            src = STEP_SOURCE.get(name)
            if src:
                S.record_status(src, S.status_for_exception(exc), error=exc)
            db.record_issue(name, "error", "step_failed", f"Update step '{name}' failed: {type(exc).__name__}: {exc}",
                            {"traceback": traceback.format_exc()})
            summary["steps"][name] = {"ok": False, "seconds": round(time.time() - t0, 1),
                                      "error": f"{type(exc).__name__}: {exc}"}
    summary["finished_at"] = db.utcnow_iso()
    db.set_meta("last_update", summary)
    progress(1.0, "Update finished")
    return summary
