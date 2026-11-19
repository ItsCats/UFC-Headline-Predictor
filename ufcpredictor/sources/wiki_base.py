"""Each fighter's training base ("fighting out of") from the English Wikipedia infobox, as of a revision *before*
the fights (KnockoutCast 5.0 test, item #16: travel and time zones crossed to the venue; ``travel.py``).

Access: the MediaWiki Action API only (the same programmatic interface and etiquette as ``sources/wikipedia.py``:
descriptive User-Agent, serial requests, ``maxlag``, the Wikimedia access token from the environment when set),
through :class:`sources.wikidata.PoliteFetcher` (waits ``Retry-After`` on HTTP 429, widens its spacing, stops at
its time budget). Without a token this shared IP gets about one request per 8-10 seconds, so the article is not
read before every bout but on a few bout days per fighter (``next_read``): at the second bout since
``BACKFILL_FROM`` (most articles are written after the debut), a year later when the article did not exist yet,
otherwise every ``ANCHOR_YEARS`` years of bouts. One request per read (the latest revision strictly before the read
day, infobox section only; revisions are immutable, so cached for good). Every fighter's first read comes before
anyone's second, and the backfill resumes where it stopped (done reads are rows of ``fighter_bases``, "no revision
yet" included). The same revision also gives the infobox "team" (``parse_team``, the camp test #20).

A bout uses the latest read dated on or before its own day, so the text always comes from a revision older than the
bout (point in time); the base can be up to ``ANCHOR_YEARS`` years stale. Geocoding is offline (``travel.py``).
"""
from __future__ import annotations

import bisect
import heapq
import re
import time
from datetime import date, timedelta
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..http import FOREVER, HttpClient
from ..logging_setup import get_logger
from .wikidata import BudgetExceeded, PoliteFetcher

log = get_logger("sources.wiki_base")

SOURCE = "wikipedia_base"
API_URL = "https://en.wikipedia.org/w/api.php"
BACKFILL_FROM = "2008-01-01"
ANCHOR_YEARS = 3                # a fighter's infobox is read again after this many years of bouts
MIN_INTERVAL = 1.0              # Action API spacing (PoliteFetcher widens it on 429)

ProgressFn = Callable[[float, str], None]

_FIELD_RE = re.compile(r"^[ \t]*\|[ \t]*(?:fightingoutof|fighting_out_of|fighting out of)[ \t]*=[ \t]*(.*)$",
                       re.I | re.M)
_REF_RE = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")


def parse_base(wikitext: str | None) -> str | None:
    """The first place of the infobox "fighting out of" field, as plain text ("Albuquerque, New Mexico, U.S."), or
    None when the field is missing or empty. A field listing several bases ("<br>") gives the first one."""
    if not wikitext:
        return None
    m = _FIELD_RE.search(wikitext)
    if not m:
        return None
    v = _REF_RE.sub("", m.group(1))
    v = re.split(r"<br\s*/?>|\n|;|\s/\s", v, maxsplit=1, flags=re.I)[0]
    for _ in range(3):
        v = _TEMPLATE_RE.sub("", v)
    v = _LINK_RE.sub(r"\1", v)
    v = re.sub(r"<[^>]+>|'''?|\[|\]|\(.*?\)", "", v)
    v = re.sub(r"\s+", " ", v).strip(" ,.;|")
    return v or None


_TEAM_RE = re.compile(r"^[ \t]*\|[ \t]*team[ \t]*=[ \t]*(.*)$", re.I | re.M)


def _clean(v: str) -> str:
    for _ in range(3):
        v = _TEMPLATE_RE.sub("", v)
    v = _LINK_RE.sub(r"\1", v)
    v = re.sub(r"<[^>]+>|'''?|\[|\]", "", v)
    return re.sub(r"\s+", " ", v).strip(" ,.;|")


def parse_team(wikitext: str | None) -> str | None:
    """The fighter's camp in the infobox "team" field as of that revision: the entry marked "present" when the
    field lists several, else the first one; None when missing (item #20, a point-in-time gym)."""
    if not wikitext:
        return None
    m = _TEAM_RE.search(wikitext)
    if not m:
        return None
    v = _REF_RE.sub("", m.group(1))
    parts = [p for p in (_clean(x) for x in re.split(r"<br\s*/?>|\s/\s|/(?=[A-Z])", v, flags=re.I)) if p]
    if not parts:
        return None
    cur = [p for p in parts if re.search(r"present|current", p, re.I)]
    t = re.sub(r"\(.*?\)|\(.*$", "", (cur or parts)[0]).strip(" ,.;|-–")
    return t or None


def next_read(days: list[str], reads: list[tuple[str, int | None]], every_years: int = ANCHOR_YEARS) -> str | None:
    """The next read day of one fighter (a bout day), or None. ``days``: the fighter's sorted bout days;
    ``reads``: (read day, revision id or None) already done, sorted. The first read is at the second bout (articles
    are usually written after the debut; the first bout when there is only one); after a read that found no
    article yet, the first bout at least a year later; otherwise the first bout ``every_years`` years later."""
    if not days:
        return None
    if not reads:
        return days[1] if len(days) > 1 else days[0]
    last, revid = reads[-1]
    gap = 365 if revid is None else 365 * every_years
    after = (date.fromisoformat(last) + timedelta(days=gap)).isoformat()
    return next((d for d in days if d >= after), None)


def _bouts_by_fighter(since: str) -> dict[str, list[tuple[str, str]]]:
    rows = db.query("""SELECT b.bout_id, e.date, b.fighter1_id, b.fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id
                       WHERE e.status='completed' AND e.date >= ? ORDER BY e.date""", (since,))
    out: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        for f in (r["fighter1_id"], r["fighter2_id"]):
            if f:
                out.setdefault(f, []).append((r["date"], r["bout_id"]))
    return out


def _query(fetcher: PoliteFetcher, params: dict[str, Any]) -> dict[str, Any]:
    full = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", **params}
    ttl: float | None = FOREVER
    for _ in range(4):
        data = fetcher.get(API_URL, params=full, cache_ttl=ttl).json()
        err = data.get("error") if isinstance(data, dict) else None
        if not err:
            return data
        if err.get("code") == "maxlag":
            time.sleep(min(float(err.get("lag", 5) or 5), 30.0) + 2.0)
            ttl = None
            continue
        raise UFCPError(f"Wikipedia API error {err.get('code')}", component=SOURCE)
    raise UFCPError("Wikipedia API kept reporting replication lag", component=SOURCE)


def update(progress: ProgressFn | None = None, max_minutes: float = 30.0, since: str = BACKFILL_FROM,
           fetcher: PoliteFetcher | None = None, every_years: int = ANCHOR_YEARS) -> dict[str, Any]:
    """Read the infobox of each fighter's article as of bout days since ``since`` (``next_read``: one request each),
    every fighter's first read before anyone's second, at most ``max_minutes``; resumable."""
    db.init_db()
    deadline = time.monotonic() + max_minutes * 60
    if fetcher is None:
        fetcher = PoliteFetcher(HttpClient(SOURCE, min_interval=MIN_INTERVAL, respect_robots=False, max_retries=0),
                                base_interval=MIN_INTERVAL, deadline=deadline)
    else:
        fetcher.deadline = deadline
    titles = {r["fighter_id"]: r["wiki_title"] for r in db.query(
        "SELECT fighter_id, wiki_title FROM wiki_titles WHERE wiki_title IS NOT NULL AND wiki_title != ''")}
    bouts = _bouts_by_fighter(since)
    reads: dict[str, list[tuple[str, int | None]]] = {}
    for r in db.query("SELECT fighter_id, as_of, revid FROM fighter_bases ORDER BY fighter_id, as_of"):
        reads.setdefault(r["fighter_id"], []).append((r["as_of"], r["revid"]))
    days = {f: [d for d, _ in fb] for f, fb in bouts.items() if f in titles}
    heap = []
    for f, ds in days.items():
        d = next_read(ds, reads.get(f, []), every_years)
        if d is not None:
            heapq.heappush(heap, (len(reads.get(f, [])), -len(ds), d, f))
    out = {"todo": len(heap), "done": 0, "with_base": 0, "no_revision": 0, "requests": 0, "stopped_early": False}
    try:
        while heap:
            k, nb, d, f = heapq.heappop(heap)
            if progress and out["done"] % 25 == 0:
                progress(out["done"] / max(1, out["done"] + len(heap) + 1), f"Wikipedia training bases {out['done']}")
            data = _query(fetcher, {"prop": "revisions", "titles": titles[f], "redirects": "1", "rvlimit": "1",
                                    "rvdir": "older", "rvstart": d + "T00:00:00Z", "rvprop": "ids|timestamp|content",
                                    "rvslots": "main", "rvsection": "0"})
            pages = (data.get("query") or {}).get("pages") or []
            rev = ((pages[0].get("revisions") or [None])[0] if pages else None) or {}
            text = ((rev.get("slots") or {}).get("main") or {}).get("content")
            base = parse_base(text)
            with db.session() as conn:
                conn.execute("INSERT OR REPLACE INTO fighter_bases(fighter_id, as_of, revid, rev_ts, base_raw, team_raw, "
                             "fetched_at) VALUES (?,?,?,?,?,?,?)", (f, d, rev.get("revid"), rev.get("timestamp"), base,
                                                                   parse_team(text), db.utcnow_iso()))
            out["done"] += 1
            out["with_base"] += base is not None
            out["no_revision"] += not rev
            reads.setdefault(f, []).append((d, rev.get("revid")))
            nxt = next_read(days[f], reads[f], every_years)
            if nxt is not None and nxt > d:
                heapq.heappush(heap, (k + 1, nb, nxt, f))
    except BudgetExceeded:
        out["stopped_early"] = True
    except UFCPError as exc:
        log.warning("Wikipedia training bases stopped: %s", exc)
        out["error"] = str(exc)
    out["requests"] = fetcher.n_requests
    out["n_429"] = fetcher.n_429
    return out


def _by_bout(column: str) -> dict[tuple[str, str], str]:
    try:
        reads = db.query(f"SELECT fighter_id, as_of, {column} AS v FROM fighter_bases ORDER BY fighter_id, as_of")
    except Exception:
        return {}
    by: dict[str, list[tuple[str, str | None]]] = {}
    for r in reads:
        by.setdefault(r["fighter_id"], []).append((r["as_of"], r["v"]))
    out: dict[tuple[str, str], str] = {}
    for f, fb in _bouts_by_fighter("1993-01-01").items():
        lst = by.get(f)
        if not lst:
            continue
        days = [a for a, _ in lst]
        for d, bid in fb:
            i = bisect.bisect_right(days, d)
            if i > 0 and lst[i - 1][1]:
                out[(bid, f)] = lst[i - 1][1]
    return out


def bases_by_bout() -> dict[tuple[str, str], str]:
    """{(bout_id, fighter_id): raw "fighting out of" text} from the latest read dated on or before the bout's day
    (each read is of a revision strictly before its own day, so before the bout)."""
    return _by_bout("base_raw")


def teams_by_bout() -> dict[tuple[str, str], str]:
    """{(bout_id, fighter_id): the infobox camp} from the same reads as ``bases_by_bout``."""
    return _by_bout("team_raw")
