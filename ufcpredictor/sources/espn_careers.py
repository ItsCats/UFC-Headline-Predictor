"""ESPN athlete data: missing physical attributes and full professional fight histories (incl. pre-UFC fights).

Two uses, both from ESPN's public JSON API (the same API the project already uses for schedules and nationality):

* **Physical attributes** (``athletes/{id}``): height, reach, stance and date of birth for fighters whose UFCStats
  profile lacks them. UFCStats only fills these in for fighters who stay in the UFC, so in older data a missing reach
  meant "short career" - a hidden hint about the result. Filling the gaps from a second source removes that hint.
  The values are stored in ``espn_physicals`` and re-applied to ``fighters`` wherever the mirror has nothing.
* **Fight histories** (``athletes/{id}/eventlog``): every professional fight ESPN lists, with its date, result and
  method. Fights before a fighter's first UFC bout form the pre-UFC record. Only fights dated before the UFC debut
  are counted, so the record is point-in-time; ESPN covers far more fighters than Wikipedia's record tables.

Requests are polite (the shared ESPN client waits 0.25 s between requests), uncached for the bulk backfill (the
results live in the database instead), resumable, and limited by a time budget per run. The raw data is not
republished; only derived counts feed the models.
"""
from __future__ import annotations

import gzip
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..logging_setup import get_logger
from . import espn as E

log = get_logger("sources.espn_careers")

EVENTLOG_URL = "https://sports.core.api.espn.com/v2/sports/mma/athletes/{athlete_id}/eventlog"
SEED_FILE = Path(__file__).resolve().parent.parent / "seed" / "espn_fight_log.json.gz"
LOG_VERSION = "1"


def _https(ref: str) -> str:
    return ref.replace("http://", "https://", 1)


def _league(ref: str) -> str:
    try:
        return ref.split("/leagues/")[1].split("/")[0]
    except IndexError:
        return "?"


def _method(result: dict | None) -> str:
    name = ((result or {}).get("name") or (result or {}).get("displayName") or "").lower()
    if "sub" in name:
        return "SUB"
    if "ko" in name:
        return "KO"
    if "dec" in name:
        return "DEC"
    return "OTHER"


# --------------------------------------------------------------------------- physical attributes
def _physicals(payload: dict) -> dict[str, Any]:
    st = payload.get("stance")
    stance = (st.get("text") if isinstance(st, dict) else st) or None
    h, r = payload.get("height"), payload.get("reach")
    dob = payload.get("dateOfBirth")
    return {"height_in": float(h) if isinstance(h, (int, float)) and 55 <= h <= 90 else None,
            "reach_in": float(r) if isinstance(r, (int, float)) and 55 <= r <= 95 else None,
            "stance": stance.title() if isinstance(stance, str) and stance.strip() else None,
            "dob": dob[:10] if isinstance(dob, str) and len(dob) >= 10 else None}


def apply_physicals() -> int:
    """Copy stored ESPN attributes into ``fighters`` wherever the primary source has none (idempotent)."""
    n = 0
    with db.session() as conn:
        for col in ("height_in", "reach_in", "stance", "dob"):
            cur = conn.execute(f"""UPDATE fighters SET {col} = (SELECT p.{col} FROM espn_physicals p
                                   WHERE p.fighter_id = fighters.fighter_id)
                                   WHERE ({col} IS NULL OR {col} = '') AND EXISTS (SELECT 1 FROM espn_physicals p
                                   WHERE p.fighter_id = fighters.fighter_id AND p.{col} IS NOT NULL)""")
            n += cur.rowcount
    return n


def update_physicals(max_minutes: float = 15.0, http=None) -> dict[str, int]:
    """Fetch ESPN attributes for UFC fighters missing any of height / reach / stance / date of birth."""
    db.init_db()
    http = E._client(http)
    todo = db.query("""SELECT f.fighter_id, f.espn_id FROM fighters f
                       WHERE f.espn_id IS NOT NULL AND f.fighter_id NOT IN (SELECT fighter_id FROM espn_physicals)
                         AND (f.reach_in IS NULL OR f.height_in IS NULL OR f.stance IS NULL OR f.stance = '' OR f.dob IS NULL)""")
    t0, rows, n = time.monotonic(), [], 0
    for r in todo:
        if time.monotonic() - t0 > max_minutes * 60:
            break
        n += 1
        try:
            data, _ = E._fetch_json(http, E.ATHLETE_URL.format(athlete_id=r["espn_id"]), {"lang": "en", "region": "us"},
                                    cache_ttl=None)
        except UFCPError as exc:
            log.info("ESPN athlete %s skipped: %s", r["espn_id"], exc)
            continue
        if isinstance(data, dict):
            rows.append({"fighter_id": r["fighter_id"], **_physicals(data), "fetched_at": db.utcnow_iso()})
        if len(rows) >= 50:
            _save_phys(rows)
            rows = []
    _save_phys(rows)
    filled = apply_physicals()
    return {"fetched": n, "remaining": len(todo) - n, "fields_filled": filled}


def _save_phys(rows: list[dict]) -> None:
    if rows:
        with db.session() as conn:
            db.upsert_many(conn, "espn_physicals", rows, ["fighter_id"])


# --------------------------------------------------------------------------- fight histories
def _debuts() -> dict[str, str]:
    q = """SELECT f, MIN(d) AS d FROM (SELECT b.fighter1_id AS f, e.date AS d FROM bouts b JOIN events e USING(event_id)
                                     UNION ALL SELECT b.fighter2_id, e.date FROM bouts b JOIN events e USING(event_id))
           WHERE f IS NOT NULL GROUP BY f"""
    return {r["f"]: r["d"] for r in db.query(q)}


def _fighter_log(http, fighter_id: str, espn_id: str, debut: str | None) -> list[dict]:
    """Non-UFC fights of one fighter dated before the UFC debut (all of them if not debuted yet)."""
    items: list[dict] = []
    page = 1
    while True:
        data, _ = E._fetch_json(http, EVENTLOG_URL.format(athlete_id=espn_id),
                                {"lang": "en", "region": "us", "page": page}, cache_ttl=None)
        ev = (data or {}).get("events") or {}
        items += [i for i in ev.get("items") or [] if isinstance(i, dict)]
        if page >= int(ev.get("pageCount") or 1) or page >= 6:
            break
        page += 1
    rows = []
    for it in items:
        comp_ref = (it.get("competition") or {}).get("$ref")
        if not comp_ref or not it.get("played", True):
            continue
        league = _league(comp_ref)
        if league == "ufc":
            continue                    # UFC fights come from UFCStats
        comp, _ = E._fetch_json(http, _https(comp_ref), None, cache_ttl=None)
        d = (comp or {}).get("date")
        day = d[:10] if isinstance(d, str) else None
        if not day or (debut and day >= debut):
            continue                    # after the UFC debut: not part of the pre-UFC record
        me = next((c for c in comp.get("competitors") or [] if str(c.get("id")) == str(espn_id)), None)
        opp = next((c for c in comp.get("competitors") or [] if str(c.get("id")) != str(espn_id)), None)
        if me is None:
            continue
        status_ref = (comp.get("status") or {}).get("$ref")
        status, _ = E._fetch_json(http, _https(status_ref), None, cache_ttl=None) if status_ref else ({}, None)
        st_type = (status or {}).get("type") or {}
        if st_type.get("completed") is False:
            continue
        won, lost = bool(me.get("winner")), bool(opp.get("winner")) if opp else False
        method = _method((status or {}).get("result"))
        res = "W" if won else "L" if lost else ("NC" if "no contest" in json.dumps(status).lower() else "D")
        rows.append({"fighter_id": fighter_id, "comp_id": str(comp.get("id")), "espn_id": str(espn_id), "league": league,
                     "date": day, "result": res, "method": method,
                     "opp_espn_id": str(opp.get("id")) if opp else None, "round": (status or {}).get("period")})
    return rows


def update_fight_logs(max_minutes: float = 30.0, http=None, progress: Callable[[float, str], None] | None = None,
                      only: list[str] | None = None) -> dict[str, int]:
    """Fetch the pre-UFC fight log of every UFC fighter with an ESPN id (resumable; upcoming-card fighters first)."""
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    import_seed()
    http = E._client(http)
    debut = _debuts()
    upcoming = {r["id"] for r in db.query(
        """SELECT DISTINCT fighter1_id AS id FROM scheduled_bouts s JOIN events e USING(event_id) WHERE e.date >= date('now')
           UNION SELECT DISTINCT fighter2_id FROM scheduled_bouts s JOIN events e USING(event_id) WHERE e.date >= date('now')""")}
    done = {r["fighter_id"]: r for r in db.query("SELECT fighter_id, debut, done_at FROM espn_log_status")}
    cands = db.query("SELECT fighter_id, espn_id FROM fighters WHERE espn_id IS NOT NULL")
    todo = []
    for r in cands:
        f = r["fighter_id"]
        if only is not None and f not in only:
            continue
        if f not in debut and f not in upcoming:
            continue
        old = done.get(f)
        if old and old["debut"] == debut.get(f):
            continue                    # a debuted fighter's pre-UFC log never changes
        todo.append((f, r["espn_id"]))
    # upcoming-card fighters first, then the most recent debuts
    todo.sort(key=lambda t: debut.get(t[0], "9999"), reverse=True)        # newest debuts first ...
    todo.sort(key=lambda t: 0 if t[0] in upcoming else 1)                 # ... after upcoming-card fighters (stable)
    t0, n_done, n_fights = time.monotonic(), 0, 0
    progress(0.0, f"ESPN fight logs: {len(todo)} fighters to read")
    for i, (f, eid) in enumerate(todo):
        if time.monotonic() - t0 > max_minutes * 60:
            log.warning("ESPN fight logs: time budget reached after %d/%d fighters; the rest continue next run", i, len(todo))
            break
        try:
            rows = _fighter_log(http, f, eid, debut.get(f))
        except UFCPError as exc:
            log.info("ESPN fight log %s skipped: %s", eid, exc)
            continue
        with db.session() as conn:
            conn.execute("DELETE FROM espn_fight_log WHERE fighter_id = ?", (f,))
            if rows:
                db.upsert_many(conn, "espn_fight_log", rows, ["fighter_id", "comp_id"])
            conn.execute("INSERT OR REPLACE INTO espn_log_status(fighter_id, espn_id, debut, n_fights, done_at, version) "
                         "VALUES (?,?,?,?,?,?)", (f, eid, debut.get(f), len(rows), db.utcnow_iso(), LOG_VERSION))
        n_done += 1
        n_fights += len(rows)
        if i % 25 == 0:
            progress(i / max(1, len(todo)), f"ESPN fight logs: {i}/{len(todo)} fighters, {n_fights} pre-UFC fights")
    return {"fighters_read": n_done, "pre_ufc_fights": n_fights, "remaining": len(todo) - n_done}


def summaries() -> dict[str, dict[str, Any]]:
    """Pre-UFC record per fighter from the ESPN logs, in the same shape as ``pre_ufc.summarise``."""
    from .pre_ufc import summarise

    try:
        rows = db.query("SELECT l.fighter_id, l.date, l.result, l.method, l.league FROM espn_fight_log l")
        status = {r["fighter_id"]: r["debut"] for r in db.query("SELECT fighter_id, debut FROM espn_log_status")}
    except Exception:
        return {}
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["fighter_id"], []).append({"date": r["date"], "result": r["result"], "method": r["method"],
                                                   "event": r["league"]})
    out = {}
    for f, recs in by.items():
        recs.sort(key=lambda x: x["date"])
        s = summarise(recs, status.get(f))
        if s["n_fights"]:
            out[f] = {**s, "source": "espn"}
    return out


# --------------------------------------------------------------------------- seed file (ships the backfill)
def export_seed(path: Path = SEED_FILE) -> int:
    """Write the fetched logs + physicals to a compact seed file shipped with the code (so a fresh database - e.g.
    the CI one - does not have to re-download thousands of ESPN pages)."""
    payload = {"version": LOG_VERSION, "written_at": datetime.now(timezone.utc).isoformat(),
               "status": db.query("SELECT * FROM espn_log_status"), "fights": db.query("SELECT * FROM espn_fight_log"),
               "physicals": db.query("SELECT * FROM espn_physicals")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    return len(payload["fights"])


def import_seed(path: Path = SEED_FILE) -> int:
    """Load the shipped seed into tables that do not have those fighters yet (never overwrites newer rows)."""
    if not path.exists():
        return 0
    try:
        have = {r["fighter_id"] for r in db.query("SELECT fighter_id FROM espn_log_status")}
    except Exception:
        return 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    status = [r for r in payload.get("status") or [] if r["fighter_id"] not in have]
    if not status and payload.get("physicals") is None:
        return 0
    new = {r["fighter_id"] for r in status}
    fights = [r for r in payload.get("fights") or [] if r["fighter_id"] in new]
    phys_have = {r["fighter_id"] for r in db.query("SELECT fighter_id FROM espn_physicals")}
    phys = [r for r in payload.get("physicals") or [] if r["fighter_id"] not in phys_have]
    with db.session() as conn:
        if status:
            db.upsert_many(conn, "espn_log_status", status, ["fighter_id"])
        if fights:
            db.upsert_many(conn, "espn_fight_log", fights, ["fighter_id", "comp_id"])
        if phys:
            db.upsert_many(conn, "espn_physicals", phys, ["fighter_id"])
    if phys:
        apply_physicals()
    return len(status)


def update(progress: Callable[[float, str], None] | None = None, max_minutes: float = 30.0) -> dict[str, Any]:
    """Pipeline step: seed import, missing physicals, then fight logs within the time budget."""
    out: dict[str, Any] = {"seeded": import_seed()}
    out["physicals"] = update_physicals(max_minutes=min(10.0, max_minutes / 3))
    out["fight_logs"] = update_fight_logs(max_minutes=max_minutes, progress=progress)
    out["physicals_reapplied"] = apply_physicals()
    return out
