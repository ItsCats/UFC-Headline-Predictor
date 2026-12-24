"""Data update pipeline: fetch every source, validate, store with provenance.

Each step is isolated: a failing source is recorded on the Data Sources page and the
pipeline continues with the next one (the app keeps working on the last good data).
Steps are incremental: unchanged files are not downloaded again (ETag), immutable
historical pages are cached forever, and only missing items are fetched.
"""
from __future__ import annotations

import hashlib
import json
import re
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

STAT_FIELDS = ("kd", "sig_landed", "sig_attempted", "total_landed", "total_attempted", "td_landed", "td_attempted",
               "sub_att", "rev", "ctrl_sec", "head_landed", "body_landed", "leg_landed", "distance_landed",
               "clinch_landed", "ground_landed")
# Left out of the daily run because no model uses their data (collecting it would only cost CI time); run them by
# hand with --steps <name>: "wikipedia_pageviews_intl" (all-language pageviews; the site owner chose not to test them)
# and "venues" / "contract_status" (batch-3 signals, measured 2026-11-19 and not adopted; docs/METHODOLOGY.md section 4)
# and "wiki_base" / "nac" (KnockoutCast travel / camp and Nevada weigh-ins, measured 2026-11-19 and not adopted; section 11).
STEP_ORDER = ["ufcstats_mirror", "espn", "wikipedia_events", "roster", "wikipedia_rankings", "official_rankings",
              "wikipedia_pageviews", "wikidata", "pre_ufc_records", "espn_careers", "sherdog",
              "ufcstats_direct", "espn_odds", "odds_history", "fightmatrix", "news", "youtube_views", "hidden_benchmark", "finalize"]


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
    # "unchanged" = exactly the file contents that were last ingested successfully. HTTP 304 alone is not enough:
    # if a previous run downloaded new files and then failed while parsing/storing them, the next run gets 304
    # for the new files and would otherwise never ingest them.
    fingerprint = hashlib.sha1(b"".join(hashlib.sha1(files[k].content).digest() for k in sorted(files))).hexdigest()
    unchanged = db.get_meta(MIRROR_FINGERPRINT_KEY) == fingerprint
    have = db.query("SELECT COUNT(*) AS n FROM bouts WHERE source='ufcstats_mirror'")[0]["n"]
    # the per-round table was added later: fill it once from the unchanged files
    rounds_missing = bool(db.query("SELECT (SELECT COUNT(*) FROM bout_stats) > 0 "
                                   "AND (SELECT COUNT(*) FROM bout_round_stats) = 0 AS m")[0]["m"])
    if unchanged and have > 0 and not rounds_missing and not full:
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
    # pass 2: disambiguate with activity windows + dob/weight. Repeated until nothing changes: a same-name fighter
    # whose bouts were *all* ambiguous in pass 1 only gets an activity window once some of them are resolved by
    # division/weight, which then disambiguates the rest (e.g. 'Jean Silva' in a lightweight bout).
    real_ids = {f["fighter_id"] for f in fighters}
    aliases = _db_aliases(real_ids)
    pending = list(ambiguous)
    not_found: list[tuple[dict, str]] = []
    failed: list[tuple[dict, str, str]] = []
    for _round in range(10):
        index = FighterIndex(fighters, _activity_from_bouts(bouts, ev_date), aliases)
        failed = []
        changed = False
        for b, side in pending:
            other = b["fighter2_id" if side == "1" else "fighter1_id"]
            m = index.resolve(b[f"fighter{side}_name"], on_date=ev_date[b["event_id"]], division=b["weight_class"])
            if m.fighter_id and m.fighter_id != other:
                b[f"fighter{side}_id"] = m.fighter_id
                changed = True
            elif m.method == "not_found":
                not_found.append((b, side))
            else:
                failed.append((b, side, m.method))
        pending = [(b, side) for b, side, _ in failed]
        if not changed or not pending:
            break
    # Names without any matching profile: first try a UFCStats profile that has no bouts at all and whose name is a
    # close variant ('Zach Reese' -> profile 'Zachary Reese', 'Ilimbek Akylbek' -> 'Ilimbek Akylbek Uulu');
    # otherwise the fighter has bouts but no profile in the mirror yet (typically a recent debut) and gets a
    # provisional id derived from the name, replaced automatically once the profile appears.
    provisional: dict[str, dict] = {}
    rescued: dict[str, str | None] = {}
    used = {fid for b in bouts for fid in (b.get("fighter1_id"), b.get("fighter2_id")) if fid}
    unused = {f["fighter_id"]: f for f in fighters if f["fighter_id"] not in used}
    for b, side in not_found:
        nm = b[f"fighter{side}_name"]
        key = N.normalize_name(nm)
        if key not in rescued:
            rescued[key] = _rescue_profile(key, ev_date[b["event_id"]], b["weight_class"], unused)
            if rescued[key]:
                unused.pop(rescued[key], None)
                issues.append({"code": "name_variant_linked", "severity": "info",
                               "message": f"'{nm}' (bout name) linked to UFCStats profile "
                                          f"'{index.names.get(rescued[key])}' ({rescued[key]}): the only bout-less "
                                          "profile with a matching name variant."})
        other = b["fighter2_id" if side == "1" else "fighter1_id"]
        if rescued[key] and rescued[key] != other:
            b[f"fighter{side}_id"] = rescued[key]
            continue
        pid = "prov:" + key.replace(" ", "-")
        b[f"fighter{side}_id"] = pid
        if pid not in provisional:
            provisional[pid] = {"fighter_id": pid, "name": nm, "name_norm": key, "nickname": None,
                                "dob": None, "height_in": None, "reach_in": None, "stance": None, "weight_lbs": None,
                                "ufcstats_url": None}
    unresolved = len(failed)
    for b, side, method in failed:
        issues.append({"code": "unresolved_bout_fighter", "severity": "warning",
                       "message": f"Could not identify '{b[f'fighter{side}_name']}' in {ev_name[b['event_id']]} "
                                  f"({method}); bout kept without that fighter id."})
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
    round_rows: list[dict] = []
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
        stat_rows.append({"bout_id": b["bout_id"], "fighter_id": fid, **{k: vals.get(k) for k in STAT_FIELDS}})
        for rnd, rv in (vals.get("rounds") or {}).items():
            round_rows.append({"bout_id": b["bout_id"], "fighter_id": fid, "round": int(rnd),
                               **{k: rv.get(k) for k in STAT_FIELDS}})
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
    # previous id of every bout side, to carry provisional identities over to the real profile once it appears
    old_sides = {(r["bout_id"], s): r[f"fighter{s}_id"] for r in db.query(
        "SELECT bout_id, fighter1_id, fighter2_id FROM bouts WHERE fighter1_id LIKE 'prov:%' OR fighter2_id LIKE 'prov:%'")
        for s in ("1", "2")}
    renames: dict[str, set[str]] = defaultdict(set)
    for b in bouts:
        for s in ("1", "2"):
            old = old_sides.get((b["bout_id"], s))
            new = b.get(f"fighter{s}_id")
            if old and old.startswith("prov:") and new and new != old:
                renames[old].add(new)
    with db.session() as conn:
        db.upsert_many(conn, "events", ev_rows, ["event_id"])
        db.upsert_many(conn, "fighters", f_rows, ["fighter_id"],
                       update_cols=["name", "name_norm", "nickname", "dob", "height_in", "reach_in", "stance",
                                    "weight_lbs", "ufcstats_url", "source", "retrieved_at"])
        db.upsert_many(conn, "bouts", b_rows, ["bout_id"])
        # stat lines attached to a fighter id that is no longer on that bout (identity re-resolved, e.g. a
        # provisional id replaced by the real profile) would otherwise remain as a duplicate third "side"
        conn.execute("""DELETE FROM bout_stats WHERE EXISTS (SELECT 1 FROM bouts b WHERE b.bout_id = bout_stats.bout_id
                        AND bout_stats.fighter_id IS NOT b.fighter1_id AND bout_stats.fighter_id IS NOT b.fighter2_id)""")
        db.upsert_many(conn, "bout_stats", stat_rows, ["bout_id", "fighter_id"])
        conn.execute("""DELETE FROM bout_round_stats WHERE EXISTS (SELECT 1 FROM bouts b WHERE b.bout_id = bout_round_stats.bout_id
                        AND bout_round_stats.fighter_id IS NOT b.fighter1_id AND bout_round_stats.fighter_id IS NOT b.fighter2_id)""")
        db.upsert_many(conn, "bout_round_stats", round_rows, ["bout_id", "fighter_id", "round"])
        for old, new in renames.items():
            if len(new) == 1:
                _repoint_fighter(conn, old, next(iter(new)))
        # provisional identities no longer referenced (their real profile has appeared) are removed
        conn.execute("""DELETE FROM fighters WHERE fighter_id LIKE 'prov:%' AND fighter_id NOT IN
                        (SELECT fighter1_id FROM bouts WHERE fighter1_id IS NOT NULL
                         UNION SELECT fighter2_id FROM bouts WHERE fighter2_id IS NOT NULL)""")
        _drop_dangling_fighter_refs(conn)
        # scheduled placeholders for events that have now been completed are superseded
        _supersede_placeholders(conn)
        conn.execute("DELETE FROM data_issues WHERE component=?", (M.INFO.name,))
        conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (MIRROR_FINGERPRINT_KEY, fingerprint))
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
MIRROR_FINGERPRINT_KEY = "ufcstats_mirror_fingerprint"
# Wikipedia titles that are not a fighter's own article (title resolution sometimes lands on a TUF season / list page)
_JUNK_TITLE_RE = re.compile(r"\b(ufc|ultimate fighter|list of|season|tournament)\b", re.I)


def _db_aliases(valid_ids: set[str]) -> list[tuple[str, str]]:
    """Known alternative names -> fighter id: names seen on ESPN cards and the fighter's own Wikipedia article title
    (e.g. UFCStats 'Abus Magomedov' = article 'Abusupiyan Magomedov'). A title shared by several fighters, or an
    alias that is the real name of a *different* fighter (e.g. 'Joe Ellenberger' redirects to his twin's article),
    is ambiguous and skipped."""
    names = db.query("SELECT fighter_id, name_norm FROM fighters")
    owners: dict[str, set[str]] = defaultdict(set)
    for r in names:
        if not r["fighter_id"].startswith("prov:"):      # provisional ids are placeholders, not competing owners
            owners[r["name_norm"]].add(r["fighter_id"])
    out: list[tuple[str, str]] = []

    def ok(key: str, fid: str) -> bool:
        return bool(key) and fid in valid_ids and not (owners.get(key, set()) - {fid})

    for r in db.query("SELECT alias_norm, fighter_id FROM fighter_aliases"):
        if ok(r["alias_norm"], r["fighter_id"]):
            out.append((r["alias_norm"], r["fighter_id"]))
    by_title: dict[str, set[str]] = defaultdict(set)
    for r in db.query("SELECT fighter_id, wiki_title FROM wiki_titles WHERE wiki_title IS NOT NULL"):
        if r["fighter_id"] in valid_ids:
            by_title[r["wiki_title"]].add(r["fighter_id"])
    for title, fids in by_title.items():
        if len(fids) != 1 or _JUNK_TITLE_RE.search(title):
            continue
        fid = next(iter(fids))
        key = N.normalize_name(title)
        if ok(key, fid):
            out.append((key, fid))
    return out


def _own_article(fighter_id: str, title: str, owners: dict[str, set[str]]) -> bool:
    """False for a resolved Wikipedia title that is not this fighter's article: a TUF season / list page (the
    'is MMA' description check accepts those), or the exact name of a *different* UFCStats fighter
    (e.g. 'Joe Ellenberger' redirects to his twin brother's article 'Jake Ellenberger')."""
    if _JUNK_TITLE_RE.search(title):
        return False
    named = owners.get(N.normalize_name(title), set())
    return not named or fighter_id in named


def _rescue_profile(key: str, on_date: str | None, division: str | None, unused: dict[str, dict]) -> str | None:
    """For a bout name with no matching profile: the unique *bout-less* UFCStats profile whose name is a close variant
    (same surname + given-name prefix/near-spelling, or one name's tokens contained in the other's), with a weight
    and age compatible with the bout. Returns None when there is no such profile or more than one."""
    from rapidfuzz import fuzz

    kt = key.split()
    if len(kt) < 2:
        return None
    on = N.to_date(on_date)
    limit = N.DIVISION_LIMIT_LBS.get(division or "")
    found = []
    for fid, f in unused.items():
        pk = f.get("name_norm") or N.normalize_name(f.get("name"))
        pt = pk.split()
        if len(pt) < 2 or pk == key:
            continue
        shared = set(kt) & set(pt)
        subset = len(shared) >= 2 and (set(kt) <= set(pt) or set(pt) <= set(kt))
        if not (subset or kt[-1] == pt[-1]):
            continue
        a, b = kt[0], pt[0]
        given_ok = subset or a == b or (min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a))) \
            or fuzz.ratio(key, pk) >= 75
        if not given_ok:
            continue
        w = f.get("weight_lbs")
        if limit and w and abs(w - limit) > 15:
            continue
        dob = N.to_date(f.get("dob"))
        if on and dob and not (18 <= (on - dob).days / 365.25 <= 45):
            continue
        found.append(fid)
    return found[0] if len(found) == 1 else None


def _repoint_fighter(conn, old: str, new: str) -> None:
    """Move everything recorded under a provisional fighter id to the real profile that replaced it."""
    conn.execute("UPDATE ranking_entries SET fighter_id=? WHERE fighter_id=?", (new, old))
    conn.execute("UPDATE scheduled_bouts SET fighter1_id=? WHERE fighter1_id=?", (new, old))
    conn.execute("UPDATE scheduled_bouts SET fighter2_id=? WHERE fighter2_id=?", (new, old))
    for table in ("nationality_evidence", "fighter_aliases", "wiki_titles"):
        conn.execute(f"UPDATE OR IGNORE {table} SET fighter_id=? WHERE fighter_id=?", (new, old))
        conn.execute(f"DELETE FROM {table} WHERE fighter_id=?", (old,))
    conn.execute("""UPDATE fighters SET
                      espn_id=COALESCE(espn_id, (SELECT espn_id FROM fighters WHERE fighter_id=?)),
                      wiki_title=COALESCE(wiki_title, (SELECT wiki_title FROM fighters WHERE fighter_id=?)),
                      sherdog_url=COALESCE(sherdog_url, (SELECT sherdog_url FROM fighters WHERE fighter_id=?))
                    WHERE fighter_id=?""", (old, old, old, new))
    conn.execute("DELETE FROM meta WHERE key=?", ("sherdog:" + old,))


def _drop_dangling_fighter_refs(conn) -> None:
    """References to provisional ids that no longer exist (unlinks them so they can be re-resolved)."""
    gone = "fighter_id LIKE 'prov:%' AND fighter_id NOT IN (SELECT fighter_id FROM fighters)"
    conn.execute(f"UPDATE ranking_entries SET fighter_id=NULL WHERE {gone}")
    for col in ("fighter1_id", "fighter2_id"):
        conn.execute(f"UPDATE scheduled_bouts SET {col}=NULL WHERE {gone.replace('fighter_id', col)}")
    for table in ("nationality_evidence", "fighter_aliases", "wiki_titles"):
        conn.execute(f"DELETE FROM {table} WHERE {gone}")
    conn.execute("DELETE FROM meta WHERE key LIKE 'sherdog:prov:%' AND substr(key, 9) NOT IN (SELECT fighter_id FROM fighters)")


def _supersede_placeholders(conn) -> int:
    """Scheduled (or since-cancelled) placeholder rows of events that now exist as completed UFCStats events are
    merged into the completed event: ids carried over, announced bouts and logged predictions re-pointed, row removed."""
    completed = [dict(r) for r in conn.execute(
        "SELECT event_id, name, date, espn_id, wiki_title FROM events WHERE status='completed'").fetchall()]
    by_date: dict[str, list[dict]] = defaultdict(list)
    by_espn: dict[str, dict] = {}
    for e in completed:
        by_date[e["date"]].append(e)
        if e["espn_id"]:
            by_espn[e["espn_id"]] = e
    n = 0
    for p in conn.execute("SELECT event_id, name, date, espn_id, wiki_title FROM events "
                          "WHERE status IN ('scheduled','cancelled')").fetchall():
        m = by_espn.get(p["espn_id"]) if p["espn_id"] else None
        if m is None:
            m = _match_event(p["name"], p["date"], by_date)
        if m is None or m["event_id"] == p["event_id"]:
            continue
        conn.execute("UPDATE events SET espn_id=COALESCE(espn_id, ?), wiki_title=COALESCE(wiki_title, ?) WHERE event_id=?",
                     (p["espn_id"], p["wiki_title"], m["event_id"]))
        conn.execute("UPDATE OR IGNORE scheduled_bouts SET event_id=? WHERE event_id=?", (m["event_id"], p["event_id"]))
        conn.execute("DELETE FROM scheduled_bouts WHERE event_id=?", (p["event_id"],))
        conn.execute("UPDATE predictions SET event_id=? WHERE event_id=?", (m["event_id"], p["event_id"]))
        conn.execute("DELETE FROM events WHERE event_id=?", (p["event_id"],))
        n += 1
    return n


def load_index() -> FighterIndex:
    fighters = db.query("SELECT fighter_id, name, name_norm, dob, weight_lbs FROM fighters")
    act_rows = db.query(
        """SELECT f AS fighter_id, MIN(e.date) AS first, MAX(e.date) AS last, GROUP_CONCAT(DISTINCT b.weight_class) AS divs
           FROM (SELECT bout_id, event_id, weight_class, fighter1_id AS f FROM bouts
                 UNION ALL SELECT bout_id, event_id, weight_class, fighter2_id AS f FROM bouts) b
           JOIN events e ON e.event_id=b.event_id WHERE f IS NOT NULL GROUP BY f""")
    activity = {r["fighter_id"]: {"first": r["first"], "last": r["last"],
                                  "divisions": set((r["divs"] or "").split(",")) - {""}} for r in act_rows}
    return FighterIndex(fighters, activity, _db_aliases({f["fighter_id"] for f in fighters}))


def _replace_issue(component: str, severity: str | None, code: str, message: str | None) -> None:
    """Record a recurring condition once: drop earlier issues with the same component/code (and record the new one
    when ``message`` is given), so each update does not add another copy of the same message."""
    try:
        with db.session() as conn:
            conn.execute("DELETE FROM data_issues WHERE component=? AND code=?", (component, code))
    except Exception:  # issue bookkeeping must never break an update step
        log.debug("could not clear issues", exc_info=True)
    if message is not None:
        db.record_issue(component, severity or "warning", code, message)


def _add_alias(conn, name: str, fighter_id: str, source: str) -> None:
    key = N.normalize_name(name)
    if key:
        conn.execute("INSERT OR IGNORE INTO fighter_aliases(alias_norm, fighter_id, source) VALUES (?,?,?)",
                     (key, fighter_id, source))


def _events_compatible(a: str | None, b: str | None) -> bool:
    """False when two event names cannot be the same card: different numbered events ('UFC 334' vs 'UFC 335'),
    or a numbered event vs a Fight Night / TUF Finale. Headliner names are not compared (main events change)."""
    na, nb = N.event_number(a), N.event_number(b)
    if na is not None and nb is not None:
        return na == nb
    if (na is None) != (nb is None):
        other = b if na is not None else a
        return N.event_type(other) not in ("fight_night", "tuf_finale")
    return True


def _match_event(name: str, d: str | None, events_by_date: dict[str, list[dict]]) -> dict | None:
    """Match an external event to a DB event by date (±1 day) and brand/headliner similarity."""
    if not d:
        return None
    dd = date.fromisoformat(d)
    cands = []
    seen: set[str] = set()
    for off in (0, -1, 1):
        for e in events_by_date.get((dd + timedelta(days=off)).isoformat(), []):
            if e["event_id"] not in seen and _events_compatible(name, e["name"]):
                seen.add(e["event_id"])
                cands.append(e)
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
            m = _resolve_ranked(index, e["fighter_name"], e.get("wiki_title"), div, on)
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


WIKI_REDIRECTS_KEY = "wiki_ranked_redirects"


def _resolve_ranked(index: FighterIndex, name: str, wiki_title: str | None, division: str, on: str,
                    redirects: dict[str, str | None] | None = None):
    div = division.split(":", 1)[1] if division.startswith("media:") else division
    div = div if div in N.DIVISIONS else None
    m = index.resolve(name, on_date=on, division=div)
    if m.fighter_id is None and wiki_title:
        m = index.resolve(wiki_title, on_date=on, division=div)
        # old revisions link to the article title of that time (e.g. a maiden name); its current title
        # (redirect target) is usually the name UFCStats uses now
        target = (redirects or {}).get(wiki_title)
        if m.fighter_id is None and target and target != wiki_title:
            m = index.resolve(target, on_date=on, division=div)
    return m


def _resolve_ranked_redirects(client) -> int:
    """Look up (once) where the article links of still-unlinked ranked fighters redirect to now."""
    known: dict[str, str | None] = json.loads(db.get_meta(WIKI_REDIRECTS_KEY) or "{}")
    titles = [r["wiki_title"] for r in db.query(
        "SELECT DISTINCT wiki_title FROM ranking_entries WHERE fighter_id IS NULL AND wiki_title IS NOT NULL "
        "AND division NOT LIKE '%P4P'") if r["wiki_title"] not in known]
    if not titles:
        return 0
    res = client.resolve_titles(titles)
    for t in titles:
        hit = res.get(t)
        known[t] = hit["title"] if hit and hit.get("is_mma") else None
    db.set_meta(WIKI_REDIRECTS_KEY, known)
    return sum(1 for t in titles if known[t] and known[t] != t)


def relink_ranking_entries(index: FighterIndex | None = None) -> int:
    """Re-resolve ranked fighters that are still unlinked in stored snapshots. Snapshots are stored once (immutable
    revisions), so names that only became resolvable later - new aliases / Wikipedia titles, a profile that appeared
    in the UFCStats mirror, a provisional id that was replaced - would otherwise stay unlinked forever."""
    rows = db.query("""SELECT r.rowid AS rid, r.division, r.fighter_name, r.wiki_title, r.nationality, s.published_at, s.source
                       FROM ranking_entries r JOIN rankings_snapshots s ON s.snapshot_id = r.snapshot_id
                       WHERE r.fighter_id IS NULL""")
    if not rows:
        return 0
    index = index or load_index()
    redirects = json.loads(db.get_meta(WIKI_REDIRECTS_KEY) or "{}")
    cache: dict[tuple, str | None] = {}
    updates, evidence = [], []
    for r in rows:
        k = (r["fighter_name"], r["wiki_title"], r["division"].split(":", 1)[-1], r["published_at"][:10])
        if k not in cache:
            cache[k] = _resolve_ranked(index, r["fighter_name"], r["wiki_title"], r["division"], r["published_at"][:10],
                                       redirects).fighter_id
        if cache[k]:
            updates.append((cache[k], r["rid"]))
            if r["nationality"]:
                evidence.append((cache[k], r["source"], r["nationality"], db.utcnow_iso()))
    if updates:
        with db.session() as conn:
            conn.executemany("UPDATE ranking_entries SET fighter_id=? WHERE rowid=?", updates)
            conn.executemany("INSERT INTO nationality_evidence(fighter_id, source, nationality, retrieved_at) VALUES (?,?,?,?) "
                             "ON CONFLICT(fighter_id, source) DO NOTHING", evidence)
    return len(updates)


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
    # one cross-check result per event (re-checking an event on a full refresh replaces, never double counts)
    label_checks: dict[str, str] = json.loads(db.get_meta("espn_label_checks_by_event") or "{}")
    # totals counted by older versions (no per-event record) are kept as a baseline until a full refresh re-checks all
    baseline = json.loads(db.get_meta("espn_label_checks_baseline") or "null")
    if baseline is None:
        baseline = ({"agree": 0, "disagree": 0} if db.get_meta("espn_label_checks_by_event") is not None
                    else json.loads(db.get_meta("espn_label_checks") or '{"agree":0,"disagree":0}'))
    if full:
        baseline = {"agree": 0, "disagree": 0}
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
                    label_checks[m["event_id"]] = "agree" if pair == main_db else "disagree"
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
        _replace_issue("espn", "warning", "upcoming_failed", f"ESPN upcoming events could not be loaded: {exc}")
    else:
        _replace_issue("espn", None, "upcoming_failed", None)
    db.set_meta("espn_label_checks_by_event", label_checks)
    db.set_meta("espn_label_checks_baseline", baseline)
    totals = {k: baseline.get(k, 0) + sum(1 for v in label_checks.values() if v == k) for k in ("agree", "disagree")}
    db.set_meta("espn_label_checks", totals)
    _replace_issue("espn", None, "main_event_label_disagreement", None)
    if totals["disagree"]:
        _replace_issue("espn", "info", "main_event_label_disagreement",
                        f"ESPN and UFCStats disagree on the main event for {totals['disagree']} of "
                        f"{sum(totals.values())} cross-checked events (UFCStats card order is used).")
    status = S.OK if failures == 0 else S.DEGRADED
    S.record_status(espn.INFO.name, status, records=len(cal), data_as_of=today.isoformat(),
                    notes=f"{len(cal)} calendar entries, {linked} cards linked this run, {n_up} upcoming events, "
                          f"{failures} failed requests; main-event cross-check agree={totals['agree']} disagree={totals['disagree']}")
    return {"calendar": len(cal), "linked": linked, "upcoming": n_up, "failures": failures}


def _pair_key(a: str, b: str) -> frozenset:
    return frozenset((N.normalize_name(a), N.normalize_name(b)))


SCHEDULED_GRACE_DAYS = 7    # a past 'scheduled' event is only declared cancelled after this many days without results


def _store_scheduled(cards: list[dict], source: str, index: FighterIndex) -> int:
    """Store scheduled (future) events + announced bouts from ESPN/Wikipedia/UFCStats."""
    today = date.today().isoformat()
    existing = db.query("SELECT event_id, name, date, status, espn_id, wiki_title FROM events")
    by_date: dict[str, list[dict]] = defaultdict(list)
    by_espn: dict[str, dict] = {}
    by_wiki: dict[str, dict] = {}
    for e in existing:
        by_date[e["date"]].append(e)
        if e["espn_id"]:
            by_espn.setdefault(e["espn_id"], e)
        if e["wiki_title"]:
            by_wiki.setdefault(e["wiki_title"], e)
    n = 0
    now = db.utcnow_iso()
    with db.session() as conn:
        for c in cards:
            d = c.get("date")
            if not d or d < today:
                continue
            # the same event already stored under its ESPN id / Wikipedia article (also when its date has moved)
            m = by_espn.get(c["espn_id"]) if c.get("espn_id") else None
            if m is None and c.get("wiki_title"):
                m = by_wiki.get(c["wiki_title"])
            same_event = m is not None
            if m is None:
                m = _match_event(c["name"], d, by_date)
            if m and m["status"] == "completed":
                continue
            # ESPN keeps cancelled / postponed cards in its schedule with a status flag; Wikipedia's list marks
            # them "Cancelled" / "Postponed" (EventRecord status 'cancelled')
            cancelled = bool(c.get("cancelled")) or c.get("status") == "cancelled"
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
                "event_type": N.event_type(c["name"]), "event_number": N.event_number(c["name"]),
                "status": "cancelled" if cancelled else "scheduled",
                "espn_id": c.get("espn_id"), "wiki_title": c.get("wiki_title"), "source": source, "retrieved_at": now,
            }
            if m:
                # merge: keep existing non-null fields, fill gaps, prefer the more specific name (with headliners)
                cur = conn.execute("SELECT * FROM events WHERE event_id=?", (eid,)).fetchone()
                merged = dict(cur)
                for k, v in row.items():
                    if v is not None and (merged.get(k) in (None, "") or k in ("espn_id", "wiki_title") and not merged.get(k)):
                        merged[k] = v
                if same_event:
                    # the source's own record of this event is authoritative for when/where (postponed / moved cards)
                    for k in ("date", "venue", "location_raw", "city", "region", "country"):
                        if row[k] is not None:
                            merged[k] = row[k]
                if ":" in c["name"] and ":" not in (merged.get("name") or ""):
                    merged["name"] = c["name"]
                    merged["event_type"] = N.event_type(c["name"])
                    merged["event_number"] = merged.get("event_number") or N.event_number(c["name"])
                # Status: a source flagging the card cancelled wins; it is listed as upcoming again only when the
                # source that cancelled it lists it again (another source's stale listing does not revive it).
                cancelled_by = conn.execute("SELECT value FROM meta WHERE key=?", ("cancelled_by:" + eid,)).fetchone()
                if cancelled:
                    merged["status"] = "cancelled"
                elif merged.get("status") != "cancelled" or not cancelled_by or cancelled_by["value"] == source:
                    merged["status"] = "scheduled"
                merged["retrieved_at"] = now
                db.upsert_many(conn, "events", [merged], ["event_id"])
                if merged["date"] != m["date"]:
                    by_date[m["date"]] = [e for e in by_date[m["date"]] if e["event_id"] != eid]
                    by_date[merged["date"]].append(m)
                m.update({k: merged[k] for k in ("name", "date", "status", "espn_id", "wiki_title")})
            else:
                db.upsert_many(conn, "events", [row], ["event_id"])
                m = {k: row[k] for k in ("event_id", "name", "date", "status", "espn_id", "wiki_title")}
                by_date[d].append(m)
            if m.get("espn_id"):
                by_espn.setdefault(m["espn_id"], m)
            if m.get("wiki_title"):
                by_wiki.setdefault(m["wiki_title"], m)
            if cancelled:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("cancelled_by:" + eid, source))
            elif m.get("status") == "scheduled":
                conn.execute("DELETE FROM meta WHERE key=?", ("cancelled_by:" + eid,))
            n += 0 if cancelled else 1
            bouts = c.get("bouts") or []
            if bouts:
                # keep when each bout was first announced (used to tell predictions made before the announcement)
                first_seen = {_pair_key(r["fighter1_name"], r["fighter2_name"]): r["first_seen_at"] for r in conn.execute(
                    "SELECT fighter1_name, fighter2_name, first_seen_at FROM scheduled_bouts WHERE event_id=? AND source=?",
                    (eid, source)).fetchall()}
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
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (eid, source, int(b.get("bout_order") or 0), int(bool(b.get("is_main_event"))), b["fighter1_name"],
                     b["fighter2_name"], ids[0], ids[1], b.get("weight_class"),
                     first_seen.get(_pair_key(b["fighter1_name"], b["fighter2_name"])) or now, now))
            if bouts:
                _fill_from_other_sources(conn, eid, source, index)
        _supersede_placeholders(conn)
        # scheduled events well in the past that never got results were cancelled (or renamed beyond recognition);
        # within the grace period they are only awaiting the results feed
        grace = (date.today() - timedelta(days=SCHEDULED_GRACE_DAYS)).isoformat()
        conn.execute("UPDATE events SET status='cancelled' WHERE status='scheduled' AND date < ?", (grace,))
    return n


def _fill_from_other_sources(conn, eid: str, source: str, index: FighterIndex) -> None:
    """An announced bout with one unresolved side: when another source lists the same event with the resolved
    fighter facing an identified opponent whose name is a plausible variant (same surname / fuzzy), use that id
    (e.g. Wikipedia 'Sharabutdin Magomedov' = ESPN/UFCStats 'Shara Magomedov')."""
    from rapidfuzz import fuzz

    rows = [dict(r) for r in conn.execute("SELECT * FROM scheduled_bouts WHERE event_id=?", (eid,)).fetchall()]
    mine = [r for r in rows if r["source"] == source]
    others = [r for r in rows if r["source"] != source]
    for r in mine:
        for side, opp in (("1", "2"), ("2", "1")):
            if r[f"fighter{side}_id"] is not None or r[f"fighter{opp}_id"] is None:
                continue
            known = r[f"fighter{opp}_id"]
            cands = set()
            for o in others:
                if known == o["fighter1_id"] and o["fighter2_id"]:
                    cands.add(o["fighter2_id"])
                elif known == o["fighter2_id"] and o["fighter1_id"]:
                    cands.add(o["fighter1_id"])
            if len(cands) != 1:
                continue
            cand = next(iter(cands))
            a = N.normalize_name(r[f"fighter{side}_name"]).split()
            b = N.normalize_name(index.names.get(cand, "")).split()
            if not a or not b:
                continue
            if not (set(a) & set(b) or fuzz.ratio(" ".join(a), " ".join(b)) >= 70):
                continue
            conn.execute(f"UPDATE scheduled_bouts SET fighter{side}_id=? WHERE event_id=? AND source=? "
                         "AND fighter1_name=? AND fighter2_name=?",
                         (cand, eid, source, r["fighter1_name"], r["fighter2_name"]))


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
    fight_week: dict[str, Any] = {}
    try:   # weigh-ins (missed weight) and late replacements from the event articles; upcoming cards re-read every run
        from .. import fight_week as FW

        fight_week = FW.build(client, progress=lambda p, m: progress(0.85 + 0.05 * p, m))
    except Exception as exc:     # optional enrichment: never fails the step
        log.warning("fight-week notes failed: %s", exc)
        fight_week = {"error": str(exc)}
    bonus: dict[str, Any] = {}
    try:   # fight-night bonuses (Fight / Performance of the Night) of completed events, for BonusCast
        from .. import bonuses as BA

        bonus = BA.build(client, progress=lambda p, m: progress(0.88 + 0.02 * p, m))
    except Exception as exc:     # optional enrichment: never fails the step
        log.warning("bonus awards failed: %s", exc)
        bonus = {"error": str(exc)}
    booking: dict[str, Any] = {}
    try:   # cancelled pairings + title-eliminator billing of the articles fight_week just read (cache, no request)
        from .. import booking_notes as BN

        booking = BN.build(progress=lambda p, m: progress(0.9, m))
    except Exception as exc:     # optional enrichment: never fails the step
        log.warning("booking notes failed: %s", exc)
        booking = {"error": str(exc)}
    try:   # point-in-time article states (rumour/report signal) for numbered events: new history + current articles
        from ..sources import wiki_event_history as H

        import os

        H.backfill(get_settings().model.horizons, client, progress=lambda p, m: progress(0.9 + 0.1 * p, m),
                   max_minutes=2.0 if os.environ.get("UFCP_QUICK") else 45.0)
    except UFCPError as exc:
        log.warning("event article history failed: %s", exc)
    S.record_status(W.INFO.name, S.OK if failures == 0 else S.DEGRADED, records=n, data_as_of=date.today().isoformat(),
                    notes=f"{n} scheduled events from 'List of UFC events'; {failures} event pages without a parsable card")
    return {"scheduled": n, "card_failures": failures, "fight_week": fight_week, "bonus_awards": bonus,
            "booking_notes": booking}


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
    from ..sources import rankings_history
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
    try:
        progress(0.92, "Following Wikipedia redirects of ranked fighters that are still unlinked")
        _resolve_ranked_redirects(client)
    except Exception as exc:      # optional enrichment: never fails the step
        log.warning("redirect lookup for unlinked ranked fighters failed: %s", exc)
    rankings_history.load()        # the boards from 2013 to our first own snapshot (a file in the repository, stored once)
    relink_ranking_entries()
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
    # titles stored by earlier versions that are not the fighter's own article (TUF season / list pages, a
    # redirect to a different fighter's article) would attribute someone else's popularity to the fighter
    owners: dict[str, set[str]] = defaultdict(set)
    for r in db.query("SELECT fighter_id, name_norm FROM fighters WHERE fighter_id NOT LIKE 'prov:%'"):
        owners[r["name_norm"]].add(r["fighter_id"])
    bad = [r["fighter_id"] for r in db.query("SELECT fighter_id, wiki_title FROM wiki_titles WHERE wiki_title IS NOT NULL")
           if not _own_article(r["fighter_id"], r["wiki_title"], owners)]
    if bad:
        with db.session() as conn:
            conn.executemany("UPDATE wiki_titles SET wiki_title=NULL, resolved_via='rejected (not own article)' "
                             "WHERE fighter_id=?", [(f,) for f in bad])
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
                if title and not _own_article(r["fighter_id"], title, owners):
                    title = None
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
    stopped_early = False
    import random as _random
    from ..sources.wikidata import BudgetExceeded

    _random.Random(0).shuffle(titles)       # time-neutral order (never prioritise by later importance)
    # shared-IP rate limit: the client waits as Retry-After says and slows down (429s are not failed titles);
    # at the time budget it stops and the next update resumes
    client.pageviews_deadline = time.monotonic() + max_minutes * 60
    for i, t in enumerate(titles):
        if i % 25 == 0:
            progress(0.3 + 0.7 * i / max(1, len(titles)), f"Pageviews {i}/{len(titles)}")
        start = "2015-07" if not t["fetched_through"] else t["fetched_through"]
        try:
            pv = client.pageviews_monthly(t["wiki_title"], start, last_month)
        except BudgetExceeded:
            stopped_early = True
            log.warning("pageviews: time budget of %.0f min used; %d titles left for the next update",
                        max_minutes, len(titles) - i)
            break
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
        _replace_issue("wikimedia_pageviews", "warning", "pageviews_incomplete", note)
    else:
        _replace_issue("wikimedia_pageviews", None, "pageviews_incomplete", None)
    S.record_status("wikimedia_pageviews", status, records=n_titles, data_as_of=last_month, notes=note)
    return {"titles": n_titles, "fetched": fetched, "errors": errors, "coverage": coverage, "stopped_early": stopped_early}


def step_wikidata(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Wikidata profiles (birthplace, residence, citizenship, other-language articles) of fighters with a UFC bout
    since 2005: new fighters, and every fighter again after 90 days (about 100 requests the first time)."""
    import os

    from ..sources import wikidata

    quick = bool(os.environ.get("UFCP_QUICK"))
    out = wikidata.update_profiles(progress=lambda p, m: progress(0.8 * p, m), full=full, max_minutes=1.0 if quick else 10.0)
    try:   # dated social-media follower counts (P8687): items never read for them (~35 requests once, then none -
        # the 90-day profile re-check above stores them from the same request)
        out["followers"] = wikidata.update_followers(progress=lambda p, m: progress(0.8 + 0.2 * p, m),
                                                     max_minutes=0.5 if quick else 3.0)
    except UFCPError as exc:
        log.warning("wikidata follower counts failed: %s", exc)
        out["followers"] = {"error": str(exc)}
    return out


def step_wikipedia_pageviews_intl(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Monthly pageviews of the fighters' articles in other languages (one request per article and month; resumes
    within a time budget - the first backfill of ~4,300 articles takes about 55 minutes with an access token)."""
    import os

    from ..sources import wikidata

    return wikidata.update_pageviews(progress=progress, max_minutes=1.0 if os.environ.get("UFCP_QUICK") else 20.0)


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


def fill_missing_divisions() -> int:
    """Division of finished bouts whose result names none ("UFC BMF Title Bout"), from the announced card of the same
    event. Only when every source of that card agrees; otherwise it stays empty. Runs at the end of every update,
    because an unchanged results file is not read again and a changed one stores the empty value again."""
    n = 0
    with db.session() as conn:
        # results stored before the BMF belt was told apart from a divisional title
        conn.execute("UPDATE bouts SET is_title_bout=0, is_interim_title=0 WHERE weight_class_raw LIKE '% BMF %' AND is_title_bout=1")
        for b in conn.execute("SELECT bout_id, event_id, fighter1_id AS a, fighter2_id AS b FROM bouts "
                              "WHERE weight_class IS NULL AND fighter1_id IS NOT NULL AND fighter2_id IS NOT NULL").fetchall():
            found = {r["weight_class"] for r in conn.execute(
                "SELECT DISTINCT weight_class FROM scheduled_bouts WHERE event_id=? AND weight_class IS NOT NULL "
                "AND ((fighter1_id=? AND fighter2_id=?) OR (fighter1_id=? AND fighter2_id=?))",
                (b["event_id"], b["a"], b["b"], b["b"], b["a"])).fetchall()}
            if len(found) == 1:
                div = found.pop()
                conn.execute("UPDATE bouts SET weight_class=?, is_womens=? WHERE bout_id=?",
                             (div, int(N.is_womens_division(div)), b["bout_id"]))
                n += 1
    return n


def step_finalize(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    from .validate import validate_core

    divisions = fill_missing_divisions()
    progress(0.0, "Linking ranked fighters that were not identified when their snapshot was stored")
    relinked = relink_ranking_entries()
    progress(0.2, "Resolving nationalities")
    nat = resolve_nationalities()
    progress(0.5, "Validating dataset")
    report = validate_core()
    db.set_meta("last_validation", report)
    return {"relinked_ranking_entries": relinked, "divisions_filled": divisions, "nationality": nat, "validation": report}


def step_roster(progress: Progress, full: bool = False) -> dict[str, Any]:
    """Current UFC roster (retired / released fighters, suspensions) from 'List of current UFC fighters'."""
    from ..errors import UFCPError
    from ..sources import roster

    out = roster.update(progress=lambda p, m: progress(0.3 * p, m))
    try:   # point-in-time roster (semi-monthly since 2012) for the backtest; only new dates are fetched
        out["history"] = roster.backfill_history(progress=lambda p, m: progress(0.3 + 0.7 * p, m))
    except UFCPError as exc:
        log.warning("roster history incomplete: %s", exc)
        out["history"] = {"error": str(exc)}
    try:   # withdrawal timing (Insights): matched from the roster history's dated notes
        from .. import withdrawals

        out["withdrawals"] = withdrawals.build(progress=lambda p, m: None)
    except Exception as exc:     # the stats page must never break the data update
        log.warning("withdrawal analysis failed: %s", exc)
        out["withdrawals"] = {"error": str(exc)}
    return out


def step_pre_ufc_records(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Pro records before the UFC debut (Wikipedia record tables as of the debut) - a fight-pick feature for debutants."""
    from ..sources import pre_ufc

    try:   # the first runs fill the table (about 1,300 articles); afterwards only new fighters are read
        have = db.query("SELECT COUNT(*) AS n FROM pre_ufc_records")[0]["n"]
    except Exception:
        have = 0
    return pre_ufc.update(progress=progress, max_minutes=60.0 if full or have < 1000 else 20.0)


def step_venues(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Venue of every event (from the event articles already downloaded: no request) and the capacity of new venues
    (20 venue articles per request; ~15 requests the first time, then only new venues). 3-minute budget."""
    import os

    from ..sources import venues

    return venues.update(progress=progress, max_minutes=0.5 if os.environ.get("UFCP_QUICK") else 3.0)


def step_contract_status(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """UFC contract-status sentences of the fighters' Wikipedia articles, dated by the first revision containing them
    (sources/contract_status.py). 8-minute budget per run; resumes where it stopped (first backfill: a few runs)."""
    import os

    from ..sources import contract_status

    return contract_status.update(progress=progress, max_minutes=0.5 if os.environ.get("UFCP_QUICK") else 8.0)


def step_espn_careers(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """ESPN: missing height / reach / stance / date of birth, and pre-UFC fight logs (seeded, then new fighters)."""
    from ..sources import espn_careers

    try:   # until every UFC fighter's log is in (about 2,800), read more per run; afterwards only new fighters
        have = db.query("SELECT COUNT(*) AS n FROM espn_log_status")[0]["n"]
    except Exception:
        have = 0
    import os

    if os.environ.get("UFCP_QUICK"):      # quick deploy: seed + physicals only, no long download
        return espn_careers.update(progress=progress, max_minutes=1.0)
    return espn_careers.update(progress=progress, max_minutes=60.0 if full or have < 2600 else 15.0)


def step_espn_odds(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """ESPN: betting favourite (who + no-vig probability only) and start time per bout; upcoming cards daily, then
    the historical backfill (ESPN's archived pre-fight lines) within a time budget."""
    import os

    from ..sources import espn_odds

    return espn_odds.update(progress=progress, max_minutes=1.0 if os.environ.get("UFCP_QUICK") else 20.0)


def step_odds_history(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Closing lines since 2013 (nlbair/ufc-data, CC BY 4.0): fills what ESPN never archived; one file, at most weekly.
    Hidden input of the fight picks (no-vig probabilities only, never shown or exported)."""
    from ..sources import odds_history

    return odds_history.update(progress=progress)


def step_fightmatrix(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """FightMatrix: pre-fight ratings and division ranks of every fighter on UFC cards (a hidden fight-pick input,
    v8). One card page per event, 3 s apart: the first build (about 770 cards since 2005, ~45 min) runs with a
    45-minute budget until it is complete; afterwards a run reads the new card(s), the upcoming cards and the
    profiles of their early-career fighters (a few minutes at most)."""
    import os

    from ..sources import fightmatrix

    try:
        have = db.query("SELECT COUNT(*) AS n FROM fightmatrix_status")[0]["n"]
    except Exception:
        have = 0
    if os.environ.get("UFCP_QUICK"):
        budget = 1.0
    else:
        budget = 45.0 if full or have < 700 else 10.0
    return fightmatrix.update(progress=progress, max_minutes=budget)


def step_news(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """MMA News and Sherdog article sitemaps: which fighters booking headlines name together (a MatchCast signal). Two or
    three requests per run; article pages are never read."""
    from ..sources import news

    return news.update(progress=progress)


def step_wiki_base(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Wikipedia: each fighter's infobox "fighting out of" and "team" as of a revision before their bouts (hidden
    KnockoutCast 5.0 test inputs: travel / time zones and camp, switched off). One Action API request per read
    through the polite fetcher (429 back-off); a 3-minute budget per run, resumable, so the first build (about 2,000
    reads for the 1,300 fighters with an article) completes over a couple of weeks of daily runs; afterwards a few
    reads a week (fighters reaching a read day)."""
    import os

    from ..sources import wiki_base

    return wiki_base.update(progress=progress, max_minutes=0.5 if os.environ.get("UFCP_QUICK") else 3.0)


def step_nac(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Nevada Athletic Commission: official weigh-in weights, hometowns and referees of the UFC cards held in Nevada
    (results PDFs, from 2024; a hidden test input and a possible BonusCast input, switched off). One results page per
    year (cached a day) and the new PDFs, 3 s apart, at most 2 minutes; needs poppler's pdftotext (nothing is
    recorded without it)."""
    import os

    from ..sources import nac

    return nac.update(progress=progress, max_minutes=0.5 if os.environ.get("UFCP_QUICK") else 2.0)


def step_youtube_views(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """Log view / like counts of the official UFC channel's latest videos (one feed request; never fails the run)."""
    from ..sources import youtube_feed

    return youtube_feed.update(progress=progress)


def step_hidden_benchmark(progress: Progress = _noop, full: bool = False) -> dict[str, Any]:
    """INTERNAL: log the external benchmark's current numbers (market_benchmark.py; a few requests, never fails the
    run, never exported)."""
    from .. import market_benchmark

    return market_benchmark.collect(progress=progress)


STEPS: dict[str, Callable[..., dict]] = {
    "ufcstats_mirror": step_ufcstats_mirror,
    "espn": step_espn,
    "wikipedia_events": step_wikipedia_events,
    "roster": step_roster,
    "wikipedia_rankings": step_wikipedia_rankings,
    "official_rankings": step_official_rankings,
    "wikipedia_pageviews": step_wikipedia_pageviews,
    "wikidata": step_wikidata,
    "wikipedia_pageviews_intl": step_wikipedia_pageviews_intl,
    "pre_ufc_records": step_pre_ufc_records,
    "venues": step_venues,
    "contract_status": step_contract_status,
    "espn_careers": step_espn_careers,
    "sherdog": step_sherdog,
    "ufcstats_direct": step_ufcstats_direct,
    "espn_odds": step_espn_odds,
    "odds_history": step_odds_history,
    "fightmatrix": step_fightmatrix,
    "news": step_news,
    "wiki_base": step_wiki_base,
    "nac": step_nac,
    "youtube_views": step_youtube_views,
    "hidden_benchmark": step_hidden_benchmark,
    "finalize": step_finalize,
}
STEP_SOURCE = {"ufcstats_mirror": "ufcstats_mirror", "espn": "espn", "wikipedia_events": "wikipedia", "roster": "wikipedia",
               "wikipedia_rankings": "wikipedia", "official_rankings": None, "wikipedia_pageviews": "wikimedia_pageviews",
               "wikidata": "wikidata", "wikipedia_pageviews_intl": "wikimedia_pageviews_intl", "pre_ufc_records": "wikipedia", "venues": "wikipedia",
               "contract_status": "wikipedia", "espn_careers": "espn",
               "sherdog": "sherdog", "ufcstats_direct": "ufcstats_direct", "espn_odds": "espn", "odds_history": None, "fightmatrix": None, "news": None, "wiki_base": None, "nac": None,
               "youtube_views": None,
               "hidden_benchmark": None, "finalize": None}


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
