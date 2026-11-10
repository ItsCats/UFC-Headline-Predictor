"""Wikipedia (MediaWiki Action API) + Wikimedia pageviews source.

What this source provides
-------------------------
* **Rankings** - the article "UFC rankings" mirrors the official UFC rankings. Every
  edit is a timestamped revision, so the *revision history* gives point-in-time
  rankings snapshots back to 2013 (used for leakage-safe features: "what was this
  fighter's rank N days before the event?"). Since 2026-06-20 the page carries both the
  official **Meta** rankings and the legacy **media** rankings.
* **Scheduled events** - "List of UFC events" (Scheduled + Past tables).
* **Fight cards** - individual event articles ("UFC 334", ...).
* **Title resolution** - fighter name -> article title (redirects, disambiguation).
* **Popularity** - monthly article pageviews from the Wikimedia REST API.

Access policy
-------------
Wikipedia's robots.txt asks *crawlers* not to fetch dynamically generated pages
(``Disallow: /w/``), which formally includes ``/w/api.php``. The Action API is, however,
the interface Wikimedia provides for programmatic clients and is governed by the
API etiquette and User-Agent policies (descriptive UA with contact information,
sequential requests, ``maxlag``, honour ``Retry-After``). We follow those rules, so the
API client is created with ``respect_robots=False``; nothing else (no article HTML)
is fetched, and no access restriction or challenge is ever bypassed.

All parsing lives in :mod:`ufcpredictor.sources.wiki_parsers` (pure functions, tested offline).
"""
from __future__ import annotations

import bisect
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import quote

from .. import db
from ..errors import BlockedError, NetworkError, ParseError, SourceUnavailableError, UFCPError
from ..http import FOREVER, HttpClient
from ..logging_setup import get_logger
from . import wiki_parsers as P
from .base import DEGRADED, OK, STALE, HealthResult, SourceInfo, status_for_exception

# Re-export the pure parsers so callers can use ``wikipedia.parse_*`` as in the contract.
from .wiki_parsers import (  # noqa: F401
    parse_event_card,
    parse_events_list,
    parse_rankings_label,
    parse_rankings_wikitext,
    validate_rankings,
)

log = get_logger("sources.wikipedia")

INFO = SourceInfo(
    name="wikipedia",
    description="English Wikipedia via the MediaWiki Action API (rankings history, event list, fight cards) "
                "and Wikimedia pageview statistics.",
    role="Point-in-time UFC rankings (revision history), scheduled events and announced cards, "
         "fighter nationality flags, article pageviews as a popularity signal.",
    homepage="https://en.wikipedia.org/wiki/UFC_rankings",
    terms_note="Uses the MediaWiki Action API per API:Etiquette (descriptive User-Agent, sequential requests, "
               "maxlag=5, Retry-After honoured; revisions cached forever). robots.txt rules target crawlers of "
               "dynamic pages; no article HTML is crawled. Content is CC BY-SA.",
)

API_URL = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
                 "all-access/user/{title}/monthly/{start}/{end}")
RANKINGS_TITLE = "UFC rankings"
EVENTS_TITLE = "List of UFC events"
PAGEVIEWS_FIRST_MONTH = "2015-07"
META_RANKINGS_START = "2026-06-20"  # first day of the official Meta (Elo-based) rankings

CURRENT_TTL = 3 * 3600          # current page text
LOOKUP_TTL = 6 * 3600           # "which revision was live at T" for recent T
TITLES_TTL = 7 * 24 * 3600      # title resolution
MAX_TITLES_PER_QUERY = 50
MAX_TITLES_URL_BYTES = 6000
_MAXLAG_RETRIES = 3
MAX_CONSECUTIVE_NETWORK_FAILURES = 3   # rankings backfill gives up (keeps what it has) after this many

_MMA_DESC_RE = re.compile(r"mixed martial art|\bMMA\b|\bUFC\b|\bfighter\b", re.I)
# "fighter" senses that are not about combat sports (\b already excludes "firefighter")
_NON_MMA_FIGHTER_RE = re.compile(
    r"\b(?:freedom|resistance|guerrilla|guerilla|rebel|militia|fire|foreign)\s+fighter|"
    r"\bfighter\s+(?:pilot|ace|aircraft|jet|plane|squadron|bomber|wing)|\bfighter-bomber", re.I)


def _is_mma_description(desc: str | None) -> bool:
    """Does a Wikidata short description describe an MMA fighter?"""
    if not desc:
        return False
    rest = _NON_MMA_FIGHTER_RE.sub(" ", desc)
    return bool(_MMA_DESC_RE.search(rest))


def _parse_iso(ts: str) -> datetime:
    """'2026-11-03T12:00:00Z' / '2026-11-03' -> aware UTC datetime."""
    s = ts.strip()
    if len(s) == 10:
        s += "T23:59:59Z"
    s = s.replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _auth_headers() -> dict[str, str]:
    """Wikimedia personal access token (env WIKIMEDIA_ACCESS_TOKEN, a GitHub secret in CI), if configured.
    Authenticated clients get a much higher rate limit (about 5,000 instead of 500 requests per hour)."""
    import os

    tok = (os.environ.get("WIKIMEDIA_ACCESS_TOKEN") or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


class WikipediaClient:
    """Thin, polite wrapper around the MediaWiki Action API and the pageviews REST API."""

    def __init__(self, http: HttpClient | None = None, pageviews_http: HttpClient | None = None) -> None:
        self.auth = _auth_headers()
        self.http = http or HttpClient(INFO.name, min_interval=1.0, respect_robots=False)
        # stay under the per-hour limit: ~4,800/h with a token, ~480/h without
        self.pageviews_http = pageviews_http or HttpClient("wikimedia_pageviews", min_interval=0.75 if self.auth else 7.5)
        self.last_index_truncated = False

    # ------------------------------------------------------------------ core
    def _api(self, params: dict[str, Any], *, cache_ttl: float | None) -> dict[str, Any]:
        """Run one Action API request; handles ``maxlag`` and API-level errors."""
        full = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", **params}
        force = False
        for attempt in range(_MAXLAG_RETRIES + 1):
            res = self.http.get(API_URL, params=full, headers=self.auth or None, cache_ttl=cache_ttl, force_refresh=force)
            try:
                data = res.json()
            except ValueError as exc:
                raise ParseError(f"Wikipedia API returned invalid JSON for {res.url}: {exc}", component=INFO.name,
                                 hint="Wikipedia may be serving an error page; retry later.") from exc
            if not isinstance(data, dict):
                raise ParseError(f"Wikipedia API returned {type(data).__name__} instead of a JSON object for {res.url}",
                                 component=INFO.name, hint="Wikipedia may be serving an error page; retry later.")
            err = data.get("error")
            if not err:
                if res.stale:
                    log.warning("wikipedia: using stale cached API response for %s", res.url)
                return data
            if res.from_cache and not force:
                # An API error arrives as HTTP 200 and is therefore cached like any response (for
                # revisions: forever). Never trust a cached error - ask the server again.
                log.info("wikipedia: cached API error for %s, re-requesting", res.url)
                force = True
                continue
            if not isinstance(err, dict):
                err = {"code": str(err)}
            code = err.get("code", "")
            if code == "maxlag" and attempt < _MAXLAG_RETRIES:
                wait = min(float(err.get("lag", 5) or 5), 30.0) + 2.0
                log.info("wikipedia: replication lag (maxlag), waiting %.0fs (attempt %d)", wait, attempt + 1)
                time.sleep(wait)
                force = True  # never reuse the cached error response
                continue
            if code in ("ratelimited",) and attempt < _MAXLAG_RETRIES:
                time.sleep(30.0)
                force = True
                continue
            raise SourceUnavailableError(
                f"Wikipedia API error '{code}': {err.get('info', '')}", component=INFO.name,
                hint="Wikipedia refused or failed the request; the app keeps the last good data.",
                details={"params": {k: v for k, v in params.items() if k != "titles"}, "error": err},
            )
        raise NetworkError("Wikipedia API kept reporting replication lag", component=INFO.name)

    @staticmethod
    def _page_revision(data: dict[str, Any], what: str) -> dict[str, Any] | None:
        pages = (data.get("query") or {}).get("pages") or []
        if not pages:
            return None
        page = pages[0]
        if page.get("missing") or page.get("invalid"):
            return None
        revs = page.get("revisions") or []
        if not revs:
            return None
        rev = revs[0]
        content = None
        slots = rev.get("slots") or {}
        if "main" in slots:
            content = slots["main"].get("content")
        elif "content" in rev:
            content = rev.get("content")
        return {"title": page.get("title"), "revid": rev.get("revid"), "timestamp": rev.get("timestamp"),
                "wikitext": content}

    # ------------------------------------------------------------------ pages
    def current_wikitext(self, title: str) -> dict[str, Any]:
        """Latest revision of ``title`` (redirects followed): ``{"title","revid","timestamp","wikitext"}``."""
        data = self._api({"prop": "revisions", "titles": title, "redirects": "1",
                          "rvprop": "ids|timestamp|content", "rvslots": "main"}, cache_ttl=CURRENT_TTL)
        rev = self._page_revision(data, title)
        if rev is None or rev.get("wikitext") is None:
            raise SourceUnavailableError(f"Wikipedia page '{title}' does not exist or has no content",
                                         component=INFO.name, hint="Check the article title (case-sensitive after the first letter).",
                                         details={"title": title})
        return rev

    def revisions_by_ids(self, revids: list[int | str], batch: int = 20) -> dict[int, dict[str, Any]]:
        """Fetch several immutable revisions per request (MediaWiki accepts up to 50 ``revids``).

        Returns {revid: {"title","revid","timestamp","wikitext"}}. Batching matters on shared IPs where
        Wikimedia rate-limits aggressively: 220 historical revisions cost ~11 requests instead of 220.
        """
        out: dict[int, dict[str, Any]] = {}
        ids = sorted({int(r) for r in revids})
        for i in range(0, len(ids), batch):
            chunk = ids[i:i + batch]
            data = self._api({"prop": "revisions", "revids": "|".join(str(r) for r in chunk),
                              "rvprop": "ids|timestamp|content", "rvslots": "main"}, cache_ttl=FOREVER)
            for page in (data.get("query") or {}).get("pages") or []:
                for rev in page.get("revisions") or []:
                    slots = rev.get("slots") or {}
                    content = slots["main"].get("content") if "main" in slots else rev.get("content")
                    if rev.get("revid") is not None and content is not None:
                        out[int(rev["revid"])] = {"title": page.get("title"), "revid": rev.get("revid"),
                                                  "timestamp": rev.get("timestamp"), "wikitext": content}
        return out

    def revision_by_id(self, revid: int | str) -> dict[str, Any]:
        """Content of one revision (immutable, cached forever)."""
        data = self._api({"prop": "revisions", "revids": str(revid), "rvprop": "ids|timestamp|content",
                          "rvslots": "main"}, cache_ttl=FOREVER)
        rev = self._page_revision(data, str(revid))
        if rev is None or rev.get("wikitext") is None:
            raise SourceUnavailableError(f"Wikipedia revision {revid} not found (deleted or suppressed?)",
                                         component=INFO.name, details={"revid": revid, "missing": True})
        return rev

    def revision_as_of(self, title: str, as_of_iso: str) -> dict[str, Any] | None:
        """Latest revision of ``title`` with timestamp <= ``as_of_iso`` (with content), or None if none existed."""
        as_of = _parse_iso(as_of_iso)
        # a lookup for a moment well in the past is immutable; for recent moments re-check periodically
        ttl = FOREVER if as_of < datetime.now(timezone.utc) - timedelta(days=2) else LOOKUP_TTL
        data = self._api({"prop": "revisions", "titles": title, "rvprop": "ids|timestamp", "rvlimit": "1",
                          "rvdir": "older", "rvstart": _iso_z(as_of)}, cache_ttl=ttl)
        rev = self._page_revision(data, title)
        if rev is None or rev.get("revid") is None:
            return None
        return self.revision_by_id(rev["revid"])

    def revision_index(self, title: str, start_iso: str | None = None, end_iso: str | None = None,
                       max_requests: int = 60) -> list[tuple[str, int]]:
        """All ``(timestamp, revid)`` pairs of ``title`` in [start, end], oldest first (no content).

        One request lists up to 500 revisions, so this is far cheaper than one lookup per date.
        ``self.last_index_truncated`` tells whether ``max_requests`` was hit (the list then ends early).
        """
        params: dict[str, Any] = {"prop": "revisions", "titles": title, "rvprop": "ids|timestamp",
                                  "rvlimit": "max", "rvdir": "newer"}
        if start_iso:
            params["rvstart"] = _iso_z(_parse_iso(start_iso) if len(start_iso) > 10 else
                                       datetime.fromisoformat(start_iso).replace(tzinfo=timezone.utc))
        if end_iso:
            params["rvend"] = _iso_z(_parse_iso(end_iso))
        out: list[tuple[str, int]] = []
        cont: dict[str, Any] = {}
        for _ in range(max_requests):
            data = self._api({**params, **cont}, cache_ttl=LOOKUP_TTL)
            pages = (data.get("query") or {}).get("pages") or []
            if pages and not pages[0].get("missing"):
                for r in pages[0].get("revisions") or []:
                    if r.get("revid") and r.get("timestamp"):
                        out.append((r["timestamp"], int(r["revid"])))
            if "continue" not in data:
                break
            cont = {k: v for k, v in data["continue"].items()}
        else:
            self.last_index_truncated = True
            log.warning("wikipedia: revision index of '%s' truncated after %d requests", title, max_requests)
            out.sort()
            return out
        self.last_index_truncated = False
        out.sort()
        return out

    # ------------------------------------------------------------------ titles
    def resolve_titles(self, names: list[str]) -> dict[str, dict[str, Any] | None]:
        """Resolve names to article titles (batched, redirects followed).

        Returns ``{name: {"title", "description", "is_mma"} | None}``; ``None`` = missing,
        invalid or a disambiguation page.
        """
        result: dict[str, dict[str, Any] | None] = {}
        clean: list[str] = []
        for n in names:
            if n in result or n in clean:
                continue
            s = (n or "").strip()
            if not s or any(c in s for c in "|[]{}<>#"):
                result[n] = None
                continue
            clean.append(n)
        for batch in _title_batches(clean):
            data = self._api({"titles": "|".join(s.strip() for s in batch), "redirects": "1",
                              "prop": "description|pageprops", "ppprop": "disambiguation"}, cache_ttl=TITLES_TTL)
            q = data.get("query") or {}
            hop: dict[str, str] = {}
            for key in ("normalized", "redirects"):
                for m in q.get(key) or []:
                    if m.get("from") and m.get("to"):
                        hop[m["from"]] = m["to"]
            pages = {p.get("title"): p for p in q.get("pages") or []}
            for n in batch:
                t = n.strip()
                seen = set()
                while t in hop and t not in seen:  # normalisation then redirect (possibly chained)
                    seen.add(t)
                    t = hop[t]
                page = pages.get(t)
                if not page or page.get("missing") or page.get("invalid"):
                    result[n] = None
                    continue
                if "disambiguation" in (page.get("pageprops") or {}):
                    result[n] = None
                    continue
                desc = page.get("description")
                result[n] = {"title": page.get("title"), "description": desc,
                             "is_mma": _is_mma_description(desc)}
        return result

    # ------------------------------------------------------------------ pageviews
    def pageviews_monthly(self, title: str, start_month: str, end_month: str) -> list[dict[str, Any]] | None:
        """Monthly user pageviews ``[{"month": "YYYY-MM", "views": int}]``; ``None`` when the API has no data (404).

        Months without data are omitted (never filled with zeros). Data exists from 2015-07.
        """
        sm, em = _month(start_month), _month(end_month)
        if not (title or "").strip():
            log.debug("wikipedia: pageviews requested for an empty title -> None")
            return None
        if sm < PAGEVIEWS_FIRST_MONTH:
            sm = PAGEVIEWS_FIRST_MONTH
        if em < sm:
            return []
        enc = quote(title.strip().replace(" ", "_"), safe="")
        url = PAGEVIEWS_URL.format(title=enc, start=sm.replace("-", "") + "0100", end=em.replace("-", "") + "0100")
        today = date.today()
        last_complete = (today.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
        # complete months older than the last one are final; otherwise re-check daily
        ttl = FOREVER if em < last_complete else 24 * 3600
        res = self.pageviews_http.get(url, headers=self.auth or None, cache_ttl=ttl, accept_status=(200, 404))
        if res.status == 404:
            return None
        try:
            data = res.json()
        except ValueError as exc:
            raise ParseError(f"Invalid pageviews JSON for '{title}': {exc}", component=INFO.name) from exc
        return P.parse_pageviews_json(data)

    def close(self) -> None:
        self.http.close()
        self.pageviews_http.close()


def _title_batches(names: list[str]) -> list[list[str]]:
    """Split names into API batches: <= 50 titles and a URL-encoded ``titles`` value of at most
    ``MAX_TITLES_URL_BYTES`` (long non-Latin names are 9 bytes per character once percent-encoded;
    Wikimedia answers over-long GET URLs with HTTP 414)."""
    batches: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for n in names:
        b = len(quote(n.strip(), safe="")) + 3   # + encoded "|"
        if cur and (len(cur) >= MAX_TITLES_PER_QUERY or size + b > MAX_TITLES_URL_BYTES):
            batches.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += b
    if cur:
        batches.append(cur)
    return batches


def _month(m: str) -> str:
    mm = re.match(r"^\s*(\d{4})-?(\d{2})", str(m))
    if not mm or not (1 <= int(mm.group(2)) <= 12):
        raise ValueError(f"month must look like 'YYYY-MM', got {m!r}")
    return f"{mm.group(1)}-{mm.group(2)}"


# ---------------------------------------------------------------------------- snapshots
def _safe_parse(parser: Callable[[str], Any], rev: dict[str, Any], what: str) -> Any:
    """Run a pure parser on a revision; an unexpected crash becomes a :class:`ParseError`.

    Callers handle ``UFCPError``; a parser bug on one odd revision must degrade the source, not
    crash the ingest job.
    """
    try:
        return parser(rev["wikitext"])
    except UFCPError:
        raise
    except Exception as exc:
        log.exception("wikipedia: %s parser crashed on '%s' rev %s", what, rev.get("title"), rev.get("revid"))
        raise ParseError(f"Unexpected {type(exc).__name__} while parsing the {what} of '{rev.get('title')}' "
                         f"(revision {rev.get('revid')}): {exc}", component=INFO.name,
                         hint="The page layout probably changed; the parser needs an update.",
                         details={"revid": rev.get("revid"), "title": rev.get("title")}) from exc


def _snapshot_from_revision(rev: dict[str, Any]) -> dict[str, Any]:
    """Build a RankingsSnapshot from a revision dict (raises ParseError on garbage)."""
    entries = _safe_parse(parse_rankings_wikitext, rev, "rankings")
    systems = sorted({e.get("system") for e in entries if e.get("system")})
    if len(systems) == 1:
        system = systems[0]
    elif systems:
        system = "meta"   # page carries both; Meta is the official system
    else:
        # unlabeled page: before 2026-06-20 the media panel was the only ranking system
        system = "media" if str(rev.get("timestamp") or "") < META_RANKINGS_START else None
    return {
        "source": "wikipedia",
        "published_at": rev.get("timestamp"),
        "revision_id": str(rev.get("revid")),
        "as_of_label": parse_rankings_label(rev["wikitext"]),
        "system": system,
        "systems": systems or ([system] if system else []),
        "entries": entries,
    }


def split_snapshot_by_system(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a mixed meta+media snapshot into one snapshot per ranking system.

    ``ranking_entries`` is keyed by (snapshot, division, rank, fighter) with no system column, so
    storing both systems under one snapshot would collide. The official system keeps the plain
    revision id; the other gets ``"<revid>:<system>"``. Unlabeled snapshots are returned unchanged.
    """
    systems = sorted({e.get("system") for e in snapshot["entries"] if e.get("system")})
    if len(systems) <= 1:
        return [snapshot]
    out = []
    primary = snapshot.get("system") or systems[0]
    for s in [primary] + [x for x in systems if x != primary]:
        snap = {**snapshot, "system": s, "systems": [s],
                "revision_id": snapshot["revision_id"] if s == primary else f"{snapshot['revision_id']}:{s}",
                "entries": [e for e in snapshot["entries"] if e.get("system") == s]}
        out.append(snap)
    return out


def fetch_current_rankings(client: WikipediaClient | None = None) -> dict[str, Any]:
    """Current "UFC rankings" page as a RankingsSnapshot (raises ParseError when implausible)."""
    client = client or WikipediaClient()
    rev = client.current_wikitext(RANKINGS_TITLE)
    snap = _snapshot_from_revision(rev)
    problems = validate_rankings(snap["entries"])
    if problems:
        raise ParseError(
            f"Current '{RANKINGS_TITLE}' revision {rev.get('revid')} failed validation: {'; '.join(problems[:5])}",
            component=INFO.name, details={"revid": rev.get("revid"), "problems": problems},
        )
    log.info("wikipedia: current rankings rev %s (%s): %d entries, system=%s",
             snap["revision_id"], snap["published_at"], len(snap["entries"]), snap["system"])
    return snap


def _lookup_revid(client: WikipediaClient, day: str) -> int | None:
    """Revid of the latest "UFC rankings" revision at the end of ``day`` (UTC), or None."""
    as_of = _parse_iso(day)
    ttl = FOREVER if as_of < datetime.now(timezone.utc) - timedelta(days=2) else LOOKUP_TTL
    data = client._api({"prop": "revisions", "titles": RANKINGS_TITLE, "rvprop": "ids|timestamp",
                        "rvlimit": "1", "rvdir": "older", "rvstart": _iso_z(as_of)}, cache_ttl=ttl)
    rev = client._page_revision(data, RANKINGS_TITLE)
    return int(rev["revid"]) if rev and rev.get("revid") else None


def fetch_rankings_history(
    dates: list[str],
    client: WikipediaClient | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Point-in-time rankings: for each ISO date the latest revision <= that date (end of day UTC).

    Revisions are de-duplicated by revid. Revisions that fail :func:`validate_rankings`
    (vandalism, half-finished edits, unparseable layouts) are skipped with a warning and a
    ``data_issues`` row instead of being returned. Snapshots are returned oldest first.
    """
    client = client or WikipediaClient()
    targets = []
    for d in sorted({str(d).strip() for d in dates if d and str(d).strip()}):
        try:
            _parse_iso(d)
        except ValueError:
            log.warning("wikipedia: rankings history: ignoring invalid date %r (expected ISO 'YYYY-MM-DD')", d)
            continue
        targets.append(d)
    if not targets:
        return []
    # Map every date to a revid. A revision index (500 revisions per request) is much cheaper
    # than one lookup per date when there are many dates.
    revids: dict[str, int | None] = {}
    if len(targets) >= 5:
        # index from one year before the earliest date (older revisions cannot be "latest <= date"
        # unless the page was not edited for a year - those dates fall back to a direct lookup)
        start = (_parse_iso(targets[0]) - timedelta(days=365)).date().isoformat()
        index = client.revision_index(RANKINGS_TITLE, start_iso=start, end_iso=_iso_z(_parse_iso(targets[-1])))
        stamps = [ts for ts, _ in index]
        truncated = client.last_index_truncated
        for d in targets:
            cut = _iso_z(_parse_iso(d))
            i = bisect.bisect_right(stamps, cut) - 1
            if i < 0 or (truncated and i == len(stamps) - 1):
                revids[d] = _lookup_revid(client, d)   # index cannot answer this date reliably
            else:
                revids[d] = index[i][1]
    else:
        for d in targets:
            revids[d] = _lookup_revid(client, d)
    unique = sorted({r for r in revids.values() if r is not None})
    log.info("wikipedia: rankings history: %d dates -> %d distinct revisions", len(targets), len(unique))
    snapshots: list[dict[str, Any]] = []
    n = len(unique)
    net_failures = 0   # consecutive network failures
    try:
        prefetched = client.revisions_by_ids(unique)
    except BlockedError as exc:
        # access refused: every further request would be refused as well - stop, do not fall back
        log.warning("wikipedia: rankings history stopped (batched fetch refused): %s", exc)
        db.record_issue(INFO.name, "error", "rankings_history_aborted",
                        f"Rankings history stopped after 0 snapshots: access refused ({exc})", {"remaining": n})
        return []
    except (NetworkError, UFCPError) as exc:   # transient failure: fall back to one request per revision
        log.warning("wikipedia: batched revision fetch failed (%s); fetching individually", exc)
        prefetched = {}
    for i, revid in enumerate(unique):
        if progress:
            try:
                progress(i, n)
            except Exception:  # a broken progress callback must not stop the backfill
                log.debug("progress callback failed", exc_info=True)
        try:
            rev = prefetched.get(int(revid)) or client.revision_by_id(revid)
        except BlockedError as exc:
            # every further request would be refused as well: stop instead of hammering the site
            log.warning("wikipedia: rankings history stopped at revision %d/%d: %s", i + 1, n, exc)
            db.record_issue(INFO.name, "error", "rankings_history_aborted",
                            f"Rankings history stopped after {len(snapshots)} snapshots: access refused ({exc})",
                            {"revid": revid, "remaining": n - i})
            break
        except UFCPError as exc:
            log.warning("wikipedia: could not fetch rankings revision %s: %s", revid, exc)
            db.record_issue(INFO.name, "warning", "rankings_revision_unavailable",
                            f"Rankings revision {revid} could not be fetched: {exc}", {"revid": revid})
            if isinstance(exc, NetworkError) and not exc.details.get("missing"):   # outage, not a deleted revision
                net_failures += 1
                if net_failures >= MAX_CONSECUTIVE_NETWORK_FAILURES:
                    log.warning("wikipedia: rankings history stopped after %d consecutive network failures",
                                net_failures)
                    db.record_issue(INFO.name, "error", "rankings_history_aborted",
                                    f"Rankings history stopped after {net_failures} consecutive network failures "
                                    f"({len(snapshots)} snapshots collected)", {"revid": revid, "remaining": n - i - 1})
                    break
            continue
        net_failures = 0
        try:
            snap = _snapshot_from_revision(rev)
            problems = validate_rankings(snap["entries"])
        except ParseError as exc:
            problems = [str(exc)]
            snap = None
        except Exception as exc:  # an unexpected parser crash on one revision must not stop the backfill
            log.exception("wikipedia: parser crashed on rankings revision %s", revid)
            problems = [f"parser error {type(exc).__name__}: {exc}"]
            snap = None
        if problems:
            log.warning("wikipedia: skipping rankings revision %s (%s): %s", revid, rev.get("timestamp"),
                        "; ".join(problems[:3]))
            db.record_issue(INFO.name, "warning", "rankings_revision_invalid",
                            f"Rankings revision {revid} ({rev.get('timestamp')}) failed validation and was skipped",
                            {"revid": revid, "timestamp": rev.get("timestamp"), "problems": problems[:20]})
            continue
        snapshots.append(snap)
    if progress:
        try:
            progress(n, n)
        except Exception:
            log.debug("progress callback failed", exc_info=True)
    snapshots.sort(key=lambda s: s["published_at"] or "")
    return snapshots


def fetch_scheduled_events(client: WikipediaClient | None = None) -> list[dict[str, Any]]:
    """Scheduled events from "List of UFC events" (EventRecords, status 'scheduled')."""
    client = client or WikipediaClient()
    rev = client.current_wikitext(EVENTS_TITLE)
    parsed = _safe_parse(parse_events_list, rev, "events list")
    return parsed["scheduled"]


def fetch_event_card(title: str, client: WikipediaClient | None = None) -> list[dict[str, Any]]:
    """Bouts of one event article in card order (main event first)."""
    client = client or WikipediaClient()
    rev = client.current_wikitext(title)
    return _safe_parse(parse_event_card, rev, "event card")


def health_check(client: WikipediaClient | None = None) -> HealthResult:
    """Fetch + parse the current rankings page. Never raises."""
    url = f"{API_URL}?titles={quote(RANKINGS_TITLE)}"
    t0 = time.time()
    try:
        client = client or WikipediaClient()
        rev = client.current_wikitext(RANKINGS_TITLE)
        entries = _safe_parse(parse_rankings_wikitext, rev, "rankings")
        problems = validate_rankings(entries)
        latency = int((time.time() - t0) * 1000)
        label = parse_rankings_label(rev["wikitext"])
        details = {"revid": rev.get("revid"), "timestamp": rev.get("timestamp"), "entries": len(entries),
                   "as_of_label": label}
        if problems:
            return HealthResult(INFO.name, DEGRADED, f"Rankings page parsed with problems: {'; '.join(problems[:3])}",
                                url, latency, {**details, "problems": problems})
        ts = rev.get("timestamp")
        if ts and _parse_iso(ts) < datetime.now(timezone.utc) - timedelta(days=45):
            return HealthResult(INFO.name, STALE, f"Rankings page not edited since {ts}", url, latency, details)
        return HealthResult(INFO.name, OK, f"{len(entries)} ranking entries ({label or 'no label'})",
                            url, latency, details)
    except Exception as exc:  # health checks never raise
        # BlockedError -> blocked, ParseError -> degraded, anything else (network, API error) -> down
        return HealthResult(INFO.name, status_for_exception(exc), f"{type(exc).__name__}: {exc}", url,
                            int((time.time() - t0) * 1000), {"hint": getattr(exc, "hint", None)})


__all__ = [
    "INFO", "WikipediaClient", "parse_rankings_wikitext", "parse_rankings_label", "validate_rankings",
    "parse_events_list", "parse_event_card", "fetch_current_rankings", "fetch_rankings_history",
    "fetch_scheduled_events", "fetch_event_card", "health_check", "split_snapshot_by_system",
]
