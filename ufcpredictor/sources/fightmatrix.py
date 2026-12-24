"""FightMatrix pre-fight ratings and division ranks of UFC fighters (www.fightmatrix.com, public HTML, no account).

Purpose: a strength signal that counts every professional fight, regional circuits included (KnockoutCast 4.5,
fight-pick group "fm_all"). It matters most for debutants and fighters with a short UFC record, for whom the UFC
statistics say little: a debutant usually already has a rating and a division rank (for example "#212 Lightweight").

Checked 2026-11-19: ``robots.txt`` is ``User-agent: * / Disallow:`` (everything allowed); the Terms and Conditions
(``/terms-conditions/``, last updated 2018-08-16) contain no clause on automated access or reuse. The site is a
small independent project, so the reads are deliberately gentle: one request per UFC event (its card page), at
least ``MIN_INTERVAL`` seconds apart (the shared HTTP client also honours robots.txt), completed cards cached for
good, a time budget per run, a handful of upcoming cards and at most ``MAX_PROFILES`` fighter profiles per run. No
FightMatrix value is shown on the site; the "why" list only says which fighter has the stronger record counting fights
outside the UFC. (The Fight Simulator's data files carry the rating and rank as unlabelled model inputs, because its
model runs in the browser.)

Pages
-----
* ``/past-events-search/?org=UFC``: every UFC event (date, name, FightMatrix event id), one page.
* ``/event/{name}/{id}/``: the card with, per fighter, ``[#N DIV]`` = "the most recent generated quarterly rating
  prior to the fight" (the site's own wording; ``[NR]`` = not ranked) - e.g. UFC Freedom 250 (2026-06-14) lists the
  winner Justin Gaethje as #4 LW and Ilia Topuria as #1 LW, the order before their fight - and, per rating system
  (Elo K-170, modified Elo, Glicko-1), the rating before and after the fight.
* ``/upcoming-events/UFC/`` and ``/upcoming-events/{name}/{id}/``: upcoming cards with each fighter's current rank
  (the page also lists prices; those are never read).
* ``/fighter-profile/{name}/{id}/``: the fight history with the same before / after ratings; read only for
  fighters on upcoming cards with fewer than 3 UFC fights (their latest fights are not on UFC cards).

Storage (``db.SCHEMA``)
-----------------------
* ``fightmatrix_ranks``: one row per (FightMatrix event, fighter): our event / bout / fighter ids when linked, the
  event date, division, rank (NULL = unranked), the ratings before (``*_pre``) and after (``*_post``) the fight,
  ``capture`` = ``event`` (a completed card) or ``upcoming``.
* ``fightmatrix_status``: completed cards already read (resumable backfill, newest first).

Point in time: a completed bout's inputs are that bout's own *before* values (``ranks_by_bout``). The *after*
values are only ever used for a later bout (``current_ratings``: upcoming cards and the simulator's snapshots).
"""
from __future__ import annotations

import bisect
import html as _html
import math
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import quote

from .. import db
from ..errors import UFCPError
from ..http import HttpClient
from ..ingest.normalize import normalize_name
from ..logging_setup import get_logger

log = get_logger("sources.fightmatrix")

SOURCE = "fightmatrix"
BASE = "https://www.fightmatrix.com"
EVENTS_URL = BASE + "/past-events-search/"
UPCOMING_URL = BASE + "/upcoming-events/UFC/"
MIN_INTERVAL = 3.0              # seconds between requests (a small independent site)
LIST_TTL = 24 * 3600.0          # the event list and upcoming pages: at most once a day / every 12 h
UPCOMING_TTL = 12 * 3600.0
PROFILE_TTL = 3 * 24 * 3600.0   # an early-career fighter's profile (current rating), re-read at most every 3 days
MAX_PROFILES = 60               # profile reads per run
MAX_UPCOMING = 6                # upcoming cards read per run
BACKFILL_FROM = "2005-01-01"    # the fight-pick model's first training year
STATUS_VERSION = "1"
DATE_SLACK_DAYS = 1             # FightMatrix lists some events a day off ours (time zones)

ProgressFn = Callable[[float, str], None]

DIV_ABBR = {"HW": "Heavyweight", "LHW": "Light Heavyweight", "MW": "Middleweight", "WW": "Welterweight",
            "LW": "Lightweight", "FW": "Featherweight", "BW": "Bantamweight", "FLW": "Flyweight", "SW": "Strawweight",
            "SHW": "Super Heavyweight", "WFW": "Women's Featherweight", "WBW": "Women's Bantamweight",
            "WFLW": "Women's Flyweight", "WSW": "Women's Strawweight", "WAW": "Women's Atomweight",
            "W105": "Women's Atomweight", "W115": "Women's Strawweight", "W125": "Women's Flyweight",
            "W135": "Women's Bantamweight", "W145": "Women's Featherweight"}

_EVENT_ROW_RE = re.compile(r"<td[^>]*>\s*(\d{4}-\d{2}-\d{2})\s*</td>\s*<td[^>]*>.*?href='(/event/[^']+/(\d+)/)'[^>]*>"
                           r"([^<]+)</a>", re.S)
_RANK_RE = re.compile(r"\[#(\d+)\s+([A-Za-z0-9+]+)\]")
_PROFILE_RE = re.compile(r"href=['\"](?:https?://www\.fightmatrix\.com)?/fighter-profile/([^/'\"]+)/(\d+)/?['\"]")
_UPCOMING_RE = re.compile(r"href=['\"](/upcoming-events/(?!UFC/)[^'\"]+/(\d+)/)['\"]")


# =============================================================================== parsing (pure)
def parse_event_list(text: str) -> list[dict[str, str]]:
    """[{"fm_event_id", "date", "name", "path"}] from the UFC past-events page (newest first)."""
    out, seen = [], set()
    for d, path, eid, name in _EVENT_ROW_RE.findall(text or ""):
        if eid in seen:
            continue
        seen.add(eid)
        out.append({"fm_event_id": eid, "date": d, "name": _html.unescape(name).strip(), "path": path})
    return out


_STAT_RE = re.compile(r"LoadCustomData\('stat','([^']*)'\)")
RATING_KEYS = ("elo_pre", "elo_mod_pre", "glicko_pre")
POST_KEYS = ("elo_post", "elo_mod_post", "glicko_post")


def _pre_ratings(cell: str) -> dict[str, float | None]:
    """The three ratings of a completed card's fighter cell. The tooltip lists, per rating system (Elo K-170,
    modified Elo, Glicko-1), the value before the fight and (coloured) the value after it. The values *before* are
    the bout's inputs; the values *after* (``*_post``) are kept only as the rating the fighter carries into a later
    bout (``current_ratings``), never for the bout itself. Upcoming cards carry other tooltips: all None."""
    out = dict.fromkeys(RATING_KEYS + POST_KEYS)
    m = list(_STAT_RE.finditer(cell))
    if not m or "<span" not in m[-1].group(1):
        return out
    pre, post = [], []
    for p in m[-1].group(1).split("|")[1:]:
        try:
            v = float(re.sub(r"<[^>]+>", "", p))
        except ValueError:
            continue
        (post if p.startswith("<span") else pre).append(v)
    for k, v in zip(RATING_KEYS, pre[:3]):
        out[k] = v
    for k, v in zip(POST_KEYS, post[:3]):
        out[k] = v
    return out


def _fighter_cells(text: str) -> list[dict[str, Any]]:
    """Fighters in page order: name, FightMatrix id and the ``[#N DIV]`` rank written just before the profile link
    (``rank`` None = unranked)."""
    out = []
    last = 0
    for m in _PROFILE_RE.finditer(text or ""):
        seg = text[last:m.start()]
        last = m.end()
        # the rank tag sits in the same table cell, before the link; only look back to the cell start
        cell = seg[seg.rfind("<td"):] if "<td" in seg else seg[-600:]
        rk = _RANK_RE.findall(cell)
        name_m = re.match(r"[^>]*>(?:\s*<[^>]+>)*\s*([^<]+)", text[m.end():m.end() + 400])
        name = _html.unescape(name_m.group(1)).strip() if name_m else _html.unescape(m.group(1).replace("%20", " "))
        rank, div = (int(rk[-1][0]), rk[-1][1]) if rk else (None, None)
        out.append({"fm_fighter_id": m.group(2), "name": name, "rank": rank, "division": DIV_ABBR.get(div or "", div),
                    "unranked": int("[NR]" in cell), **_pre_ratings(cell)})
    return out


def parse_card(text: str) -> list[dict[str, Any]]:
    """Fighters listed on a FightMatrix card page (completed or upcoming), de-duplicated by FightMatrix id.

    Only the card table is read (from the first ``tblRank`` table), so the site's menus and side lists never count."""
    if not text:
        return []
    i = text.find("tblRank")
    body = text[i:] if i >= 0 else text
    j = body.find("id=\"comments\"")
    body = body[:j] if j > 0 else body
    seen, out = set(), []
    for f in _fighter_cells(body):
        if f["fm_fighter_id"] in seen:
            continue
        seen.add(f["fm_fighter_id"])
        out.append(f)
    return out


def parse_profile_rating(text: str) -> dict[str, float | None]:
    """The ratings a fighter carries into the next fight: the values *after* the most recent completed fight on the
    fighter-profile page (its rows are newest first; each row's tooltip lists, per rating system, the fighter's value
    before and after, then the opponent's). The same numbers the next card page will show as "before"."""
    out = dict.fromkeys(RATING_KEYS)
    i = (text or "").find("Complete Professional MMA Fight History")
    for m in _STAT_RE.finditer(text[i:] if i >= 0 else (text or "")):
        parts = m.group(1).split("|")
        if len(parts) < 18 or "<span" not in m.group(1):
            continue                          # a scheduled bout (no result yet) or another tooltip
        vals = parts[6:18]                    # (self before, self after, opponent before, opponent after) x 3
        try:
            post = [float(re.sub(r"<[^>]+>", "", vals[k])) for k in (1, 5, 9)]
        except ValueError:
            continue
        return dict(zip(RATING_KEYS, post))
    return out


def parse_upcoming_list(text: str) -> list[dict[str, str]]:
    out, seen = [], set()
    for path, eid in _UPCOMING_RE.findall(text or ""):
        if eid not in seen:
            seen.add(eid)
            out.append({"fm_event_id": "u" + eid, "path": path})
    return out


_UPCOMING_DATE_RE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|"
                               r"December)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})")


def parse_upcoming_date(text: str) -> str | None:
    m = _UPCOMING_DATE_RE.search(re.sub(r"<[^>]+>", " ", text or ""))
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%B %d %Y").date().isoformat()
    except ValueError:
        return None


# =============================================================================== linking to our ids
def _event_bouts(event_id: str) -> list[dict]:
    return db.query("SELECT bout_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM bouts WHERE event_id=?",
                    (event_id,))


def _scheduled_bouts(event_id: str) -> list[dict]:
    try:
        return db.query("SELECT NULL AS bout_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name "
                        "FROM scheduled_bouts WHERE event_id=?", (event_id,))
    except Exception:
        return []


def _our_event(day: str, upcoming: bool = False) -> str | None:
    d0 = date.fromisoformat(day)
    lo = (d0 - timedelta(days=DATE_SLACK_DAYS)).isoformat()
    hi = (d0 + timedelta(days=DATE_SLACK_DAYS)).isoformat()
    rows = db.query("SELECT event_id, date FROM events WHERE date BETWEEN ? AND ?" +
                    ("" if upcoming else " AND status='completed'"), (lo, hi))
    rows.sort(key=lambda r: (r["date"] != day, r["date"]))
    return rows[0]["event_id"] if rows else None


def link_fighters(cells: list[dict], bouts: list[dict]) -> list[dict]:
    """Our fighter / bout id per FightMatrix fighter: full normalised name, else a unique surname on the card."""
    names: dict[str, tuple[str, str | None]] = {}
    last: dict[str, list[tuple[str, str | None]]] = {}
    for b in bouts:
        for k in ("1", "2"):
            fid, nm = b.get(f"fighter{k}_id"), b.get(f"fighter{k}_name")
            if not fid:
                continue
            n = normalize_name(nm)
            names[n] = (fid, b.get("bout_id"))
            if n:
                last.setdefault(n.split()[-1], []).append((fid, b.get("bout_id")))
    out = []
    for c in cells:
        n = normalize_name(c["name"])
        hit = names.get(n)
        if hit is None and n:
            cand = last.get(n.split()[-1], [])
            hit = cand[0] if len(cand) == 1 else None
        if hit is None and n:     # names written without spaces ("Sean OMalley")
            squash = {k.replace(" ", ""): v for k, v in names.items()}
            hit = squash.get(n.replace(" ", ""))
        out.append({**c, "fighter_id": hit[0] if hit else None, "bout_id": hit[1] if hit else None})
    return out


# =============================================================================== fetching
def _client(http: HttpClient | None = None) -> HttpClient:
    return http or HttpClient(SOURCE, min_interval=MIN_INTERVAL)


def _store(fm_event_id: str, event_id: str | None, day: str, rows: list[dict], capture: str) -> int:
    now = db.utcnow_iso()
    with db.session() as conn:
        if capture == "upcoming":
            conn.execute("DELETE FROM fightmatrix_ranks WHERE fm_event_id=?", (fm_event_id,))
        for r in rows:
            conn.execute("INSERT OR REPLACE INTO fightmatrix_ranks(fm_event_id, fm_fighter_id, event_id, bout_id, "
                         "fighter_id, event_date, name, division, rank, unranked, elo_pre, elo_mod_pre, glicko_pre, "
                         "elo_post, elo_mod_post, glicko_post, capture, fetched_at) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (fm_event_id, r["fm_fighter_id"], event_id, r.get("bout_id"), r.get("fighter_id"), day,
                          r["name"], r.get("division"), r.get("rank"), r.get("unranked", 0), r.get("elo_pre"),
                          r.get("elo_mod_pre"), r.get("glicko_pre"), r.get("elo_post"), r.get("elo_mod_post"),
                          r.get("glicko_post"), capture, now))
    return sum(1 for r in rows if r.get("fighter_id"))


def backfill(max_minutes: float = 10.0, http: HttpClient | None = None, since: str = BACKFILL_FROM,
             progress: ProgressFn | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Completed UFC cards since ``since``, newest first, resumable (``fightmatrix_status``), at most
    ``max_minutes`` per run. Cards of the last two days are left for the next run (results still being entered)."""
    http = _client(http)
    now = now or datetime.now(timezone.utc)
    settle = (now - timedelta(days=2)).date().isoformat()
    out = {"listed": 0, "todo": 0, "events": 0, "fighters": 0, "linked": 0, "failed": 0, "stopped_early": False}
    try:
        lst = parse_event_list(http.get(EVENTS_URL, params={"org": "UFC"}, cache_ttl=LIST_TTL).text)
    except UFCPError as exc:
        log.warning("FightMatrix event list unavailable: %s", exc)
        out["error"] = str(exc)
        return out
    done = {r["fm_event_id"] for r in db.query("SELECT fm_event_id FROM fightmatrix_status WHERE version=?",
                                               (STATUS_VERSION,))}
    todo = [e for e in lst if since <= e["date"] < settle and e["fm_event_id"] not in done]
    out.update(listed=len(lst), todo=len(todo))
    t0 = time.monotonic()
    for k, ev in enumerate(todo):
        if time.monotonic() - t0 > max_minutes * 60:
            out["stopped_early"] = True
            log.info("FightMatrix backfill: %.0f min budget used after %d/%d cards; the rest continue next run",
                     max_minutes, k, len(todo))
            break
        if progress and k % 10 == 0:
            progress(k / max(1, len(todo)), f"FightMatrix ranks {k}/{len(todo)}")
        event_id = _our_event(ev["date"])
        n_link = n_cells = 0
        if event_id is not None:
            try:
                path = "/".join(quote(p, safe="%:'.,-()!&+") for p in ev["path"].split("/"))
                cells = parse_card(http.get(BASE + path, cache_ttl=float("inf")).text)
            except UFCPError as exc:
                out["failed"] += 1
                log.warning("FightMatrix card %s failed: %s", ev["fm_event_id"], exc)
                continue
            rows = link_fighters(cells, _event_bouts(event_id))
            n_cells, n_link = len(rows), _store(ev["fm_event_id"], event_id, ev["date"], rows, "event")
        with db.session() as conn:
            conn.execute("INSERT OR REPLACE INTO fightmatrix_status(fm_event_id, event_date, event_id, n_fighters, "
                         "n_linked, done_at, version) VALUES (?,?,?,?,?,?,?)",
                         (ev["fm_event_id"], ev["date"], event_id, n_cells, n_link, db.utcnow_iso(), STATUS_VERSION))
        out["events"] += 1
        out["fighters"] += n_cells
        out["linked"] += n_link
    out["remaining"] = len(todo) - out["events"] - out["failed"]
    return out


def update_upcoming(http: HttpClient | None = None, max_events: int = MAX_UPCOMING) -> dict[str, Any]:
    """Current ranks of the fighters on the next ``max_events`` UFC cards (each page cached UPCOMING_TTL), and the
    current ratings of those with fewer than FM_MAX_UFC_FIGHTS UFC fights (their profile pages)."""
    from ..fight_picks import FM_MAX_UFC_FIGHTS as early_max

    http = _client(http)
    out = {"events": 0, "linked": 0, "profiles": 0}
    try:
        lst = parse_upcoming_list(http.get(UPCOMING_URL, cache_ttl=UPCOMING_TTL).text)
    except UFCPError as exc:
        log.warning("FightMatrix upcoming list unavailable: %s", exc)
        return out
    for ev in lst[:max_events]:
        try:
            path = "/".join(quote(p, safe="%:'.,-()!&+") for p in ev["path"].split("/"))
            text = http.get(BASE + path, cache_ttl=UPCOMING_TTL).text
        except UFCPError as exc:
            log.warning("FightMatrix upcoming card %s failed: %s", ev["fm_event_id"], exc)
            continue
        day = parse_upcoming_date(text)
        event_id = _our_event(day, upcoming=True) if day else None
        if event_id is None:
            continue
        rows = link_fighters(parse_card(text), _scheduled_bouts(event_id) or _event_bouts(event_id))
        # upcoming cards show the rank, not the ratings: read them from the profile of each fighter with a short UFC
        # record (the only fighters whose FightMatrix values the model reads)
        for r in rows:
            if out["profiles"] >= MAX_PROFILES or not r.get("fighter_id") or \
                    _ufc_fights(r["fighter_id"], day) >= early_max:
                continue
            try:
                prof = http.get(f"{BASE}/fighter-profile/{quote(r['name'])}/{r['fm_fighter_id']}/",
                                cache_ttl=PROFILE_TTL)
            except UFCPError as exc:
                log.info("FightMatrix profile %s failed: %s", r["fm_fighter_id"], exc)
                continue
            r.update(parse_profile_rating(prof.text))
            out["profiles"] += 1
        out["linked"] += _store(ev["fm_event_id"], event_id, day, rows, "upcoming")
        out["events"] += 1
    return out


def _ufc_fights(fighter_id: str, before: str) -> int:
    rows = db.query("SELECT COUNT(*) n FROM bouts b JOIN events e USING(event_id) WHERE e.date < ? AND "
                    "(b.fighter1_id = ? OR b.fighter2_id = ?)", (before, fighter_id, fighter_id))
    return int(rows[0]["n"]) if rows else 0


def update(progress: ProgressFn | None = None, max_minutes: float = 10.0) -> dict[str, Any]:
    """Pipeline step: upcoming cards, then the resumable backfill of completed cards within ``max_minutes``."""
    out: dict[str, Any] = {"upcoming": update_upcoming()}
    out["backfill"] = backfill(max_minutes=max_minutes, progress=progress)
    out["coverage"] = coverage()
    return out


# =============================================================================== API for the model
def ranks_by_bout() -> dict[tuple[str, str], dict[str, Any]]:
    """{(bout_id, fighter_id): {"rank", "division", "unranked", "elo_pre", "glicko_pre"}} from completed cards
    (pre-fight values of that bout)."""
    try:
        rows = db.query("SELECT bout_id, fighter_id, rank, division, unranked, elo_pre, glicko_pre FROM fightmatrix_ranks "
                        "WHERE capture='event' AND bout_id IS NOT NULL AND fighter_id IS NOT NULL")
    except Exception:
        return {}
    return {(r["bout_id"], r["fighter_id"]): r for r in rows}


def current_ratings(fighter_ids, when: str) -> dict[str, dict[str, Any]]:
    """{fighter_id: {"elo_pre", "glicko_pre", "rank", "unranked"}} as a fighter stands before ``when``: the ratings
    *after* the fighter's last FightMatrix-read UFC card dated before ``when`` (the values the next card shows as
    "before", unless the fighter fought outside the UFC since) and that card's rank. Used for upcoming bouts and the
    simulator's snapshots; never for a completed bout (training reads that bout's own pre-fight row)."""
    ids = [f for f in dict.fromkeys(fighter_ids) if f]
    if not ids:
        return {}
    try:
        rows = db.query("SELECT fighter_id, event_date, rank, unranked, elo_post, glicko_post FROM fightmatrix_ranks "
                        "WHERE capture='event' AND event_date < ? AND fighter_id IN (%s) ORDER BY event_date"
                        % ",".join("?" * len(ids)), (when, *ids))
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for r in rows:                       # ascending: the last row wins
        out[r["fighter_id"]] = {"elo_pre": r["elo_post"], "glicko_pre": r["glicko_post"], "rank": r["rank"],
                                "unranked": r["unranked"]}
    return out


class RatingHistory:
    """Every fighter's rating and division rank after each UFC card read: ``at(fighter, when)`` = (rating, log1p(rank))
    after the last card before ``when`` (NaN without one). For models that look at many dates (MatchCast, CrownCast)."""

    def __init__(self) -> None:
        self._h: dict[str, tuple[list[str], list[tuple[float, float]]]] = {}
        try:
            rows = db.query("SELECT fighter_id, event_date, rank, COALESCE(elo_post, elo_pre) AS elo FROM fightmatrix_ranks "
                            "WHERE capture='event' AND fighter_id IS NOT NULL ORDER BY event_date")
        except Exception:
            rows = []
        for r in rows:
            days, vals = self._h.setdefault(r["fighter_id"], ([], []))
            days.append(r["event_date"])
            vals.append((math.nan if r["elo"] is None else float(r["elo"]),
                         math.nan if r["rank"] is None else math.log1p(float(r["rank"]))))

    def at(self, fighter_id: str, when: str) -> tuple[float, float]:
        h = self._h.get(fighter_id)
        i = bisect.bisect_left(h[0], when) - 1 if h else -1
        return h[1][i] if i >= 0 else (math.nan, math.nan)


def upcoming_ranks(event_id: str, fighter_ids=(), when: str | None = None) -> dict[str, dict[str, Any]]:
    """{fighter_id: row} for an upcoming card: the card's current rank (when FightMatrix lists the card) and the
    current ratings - from the fighter's profile when it was read (early-career fighters), else ``current_ratings``."""
    out: dict[str, dict[str, Any]] = {}
    if when:
        out.update(current_ratings(fighter_ids, when))
    try:
        rows = db.query("SELECT fighter_id, rank, division, unranked, elo_pre, glicko_pre FROM fightmatrix_ranks "
                        "WHERE event_id=? AND capture='upcoming' AND fighter_id IS NOT NULL", (event_id,))
    except Exception:
        rows = []
    for r in rows:
        cur = dict(out.get(r["fighter_id"], {}))
        cur.update(rank=r["rank"], unranked=r["unranked"])
        if r["elo_pre"] is not None:
            cur.update(elo_pre=r["elo_pre"], glicko_pre=r["glicko_pre"])
        out[r["fighter_id"]] = cur
    return out


def log_rank(rank) -> float:
    """log(rank) (1 = the division's best); NaN for unranked / unknown."""
    try:
        r = float(rank)
    except (TypeError, ValueError):
        return math.nan
    return math.log(r) if r >= 1 else math.nan


def coverage() -> dict[str, Any]:
    try:
        r = db.query("SELECT COUNT(*) n, SUM(fighter_id IS NOT NULL) linked, SUM(rank IS NOT NULL) ranked, "
                     "MIN(event_date) first, MAX(event_date) last FROM fightmatrix_ranks WHERE capture='event'")[0]
        r["cards"] = db.query("SELECT COUNT(*) n FROM fightmatrix_status")[0]["n"]
        return r
    except Exception:
        return {}
