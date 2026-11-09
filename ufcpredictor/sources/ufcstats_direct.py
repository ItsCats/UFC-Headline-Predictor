"""UFCStats.com accessed directly (``http://ufcstats.com``).

Current behaviour (2026-11): automated clients receive a JavaScript **proof-of-work** page
("Checking your browser…", a SHA-256 nonce search that POSTs to ``/__c``; fixture
``tests/fixtures/ufcstats/challenge_page.html``). This module detects that page and reports the
source as ``blocked`` - **the challenge is intentionally not solved or bypassed**. Historical
UFCStats data comes from the GitHub mirror (``sources.ufcstats_mirror``) instead.

From some networks (e.g. this development sandbox) ``ufcstats.com`` does not even resolve over
plain HTTP; :func:`health_check` then reports ``down`` with the DNS error.

If a real page is served (it may work from home networks), :func:`fetch_upcoming_events` parses
``/statistics/events/upcoming``: rows ``tr.b-statistics__table-row`` with ``a.b-link`` (event name +
URL), ``span.b-statistics__date`` and the location in the following ``td``.
"""
from __future__ import annotations

import re
import socket
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from ..errors import BlockedError, NetworkError, ParseError
from ..http import HttpClient, looks_like_challenge
from ..ingest.normalize import parse_date, parse_location
from ..logging_setup import get_logger
from .base import BLOCKED, DOWN, OK, HealthResult, SourceInfo, status_for_exception

log = get_logger("sources.ufcstats_direct")

SOURCE = "ufcstats_direct"
BASE_URL = "http://ufcstats.com"
UPCOMING_URL = BASE_URL + "/statistics/events/upcoming"
CACHE_TTL = 6 * 3600.0

CHALLENGE_MESSAGE = (
    "ufcstats.com serves a JavaScript proof-of-work 'Checking your browser' challenge to automated "
    "clients. It is intentionally NOT bypassed; historical UFCStats data is read from the GitHub "
    "mirror instead."
)

INFO = SourceInfo(
    name=SOURCE,
    description="UFCStats.com accessed directly (upcoming events page)",
    role="Optional cross-check of upcoming events; normally blocked by a proof-of-work challenge",
    homepage=BASE_URL,
    terms_note="Anti-bot proof-of-work challenge is detected and never solved; the mirror dataset is used instead.",
)

_PROOF_OF_WORK_MARKERS = ("/__c", "checking your browser", "sha256(", "nonce")


def is_challenge_page(html: str | bytes | None) -> bool:
    """True for UFCStats' proof-of-work page (or any anti-bot challenge recognised by the HTTP layer)."""
    if not html:
        return False
    if isinstance(html, bytes):
        html = html[:50000].decode("utf-8", errors="ignore")
    low = html[:50000].lower()
    if looks_like_challenge(low):
        return True
    return sum(1 for m in _PROOF_OF_WORK_MARKERS if m in low) >= 3


def _event_id(url: str | None) -> str | None:
    if not url:
        return None
    m = re.search(r"/event-details/([0-9a-f]{8,})", url)
    return m.group(1) if m else None


def parse_upcoming_events_html(html: str) -> list[dict]:
    """Pure parser for ``/statistics/events/upcoming`` -> list[EventRecord] (status 'scheduled').

    Raises :class:`BlockedError` for the challenge page and :class:`ParseError` for anything that
    is not an events table or yields no parseable rows.
    """
    if is_challenge_page(html):
        raise BlockedError(CHALLENGE_MESSAGE, component=SOURCE)
    if not html or "b-statistics__table" not in html:
        raise ParseError("UFCStats upcoming page: no 'b-statistics__table' found (not an events listing?)",
                         component=SOURCE, details={"length": len(html or "")})
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.select("tr.b-statistics__table-row")
    events: list[dict] = []
    seen: set[tuple] = set()
    bad = 0
    for tr in rows:
        a = tr.select_one("a.b-link")
        if a is None:
            continue  # spacer rows (b-statistics__table-row_type_first) carry no link
        name = re.sub(r"\s+", " ", a.get_text(" ")).strip()
        date_el = tr.select_one("span.b-statistics__date")
        date_raw = re.sub(r"\s+", " ", date_el.get_text(" ")).strip() if date_el else None
        date = parse_date(date_raw)
        tds = tr.find_all("td")
        loc_raw = None
        if len(tds) >= 2:
            loc_raw = re.sub(r"\s+", " ", tds[1].get_text(" ")).strip() or None
        if not name or date is None:
            bad += 1
            continue
        url = a.get("href") or None
        # the same event can be listed twice (e.g. a highlighted "next event" row): keep the first
        key = ("url", url) if url else ("name", name.lower(), date)
        if key in seen:
            continue
        seen.add(key)
        loc = parse_location(loc_raw)
        events.append({
            "name": name, "wiki_title": None, "espn_id": None, "date": date, "venue": None,
            "location_raw": loc_raw, "city": loc["city"], "region": loc["region"], "country": loc["country"],
            "status": "scheduled", "source": "ufcstats", "ufcstats_url": url, "ufcstats_id": _event_id(url),
        })
    if not events:
        raise ParseError(f"UFCStats upcoming page: {len(rows)} table rows but no event could be parsed "
                         f"({bad} rows without name/date)", component=SOURCE)
    if bad:
        log.warning("UFCStats upcoming page: %d rows skipped (missing name or date)", bad)
    return events


def _default_client() -> HttpClient:
    # few retries: the usual failure is a deterministic challenge / DNS error
    return HttpClient(SOURCE, min_interval=2.0, max_retries=1, timeout=20)


def fetch_upcoming_events(http: HttpClient | None = None) -> list[dict]:
    """Fetch + parse the upcoming events page. Raises :class:`BlockedError` on the challenge page."""
    http = http or _default_client()
    try:
        res = http.get(UPCOMING_URL, cache_ttl=CACHE_TTL)
    except BlockedError as exc:
        if "challenge" in str(exc).lower():
            raise BlockedError(CHALLENGE_MESSAGE, component=SOURCE, details=exc.details) from exc
        raise
    return parse_upcoming_events_html(res.text)


def dns_status(host: str | None = None) -> tuple[bool, str]:
    """(resolves, message) for ``host`` (default ufcstats.com). Pure diagnostic; never raises."""
    host = host or urlsplit(BASE_URL).hostname or "ufcstats.com"
    try:
        infos = socket.getaddrinfo(host, 80, proto=socket.IPPROTO_TCP)
        return True, f"{host} resolves to {infos[0][4][0]}" if infos else f"{host} resolves"
    except (OSError, UnicodeError) as exc:
        return False, f"DNS lookup for {host} failed: {exc}"


def health_check(http: HttpClient | None = None) -> HealthResult:
    """``blocked`` for the proof-of-work page, ``down`` with the reason for DNS / connection failures,
    ``ok`` when a real events page parses. Never raises."""
    try:
        events = fetch_upcoming_events(http)
        return HealthResult(SOURCE, OK, f"UFCStats upcoming page parsed ({len(events)} events)",
                            checked_url=UPCOMING_URL, details={"events": len(events)})
    except BlockedError as exc:
        challenge = "challenge" in str(exc).lower() or "proof-of-work" in str(exc).lower()
        msg = CHALLENGE_MESSAGE if challenge else f"UFCStats refused access: {exc} (not bypassed)"
        return HealthResult(SOURCE, BLOCKED, msg, checked_url=UPCOMING_URL,
                            details={"challenge": challenge, "hint": exc.hint})
    except NetworkError as exc:  # includes SourceUnavailableError
        resolves, dns_msg = dns_status()
        if not resolves:
            msg = f"{dns_msg} - ufcstats.com cannot be resolved from this network (plain HTTP); " \
                  "the GitHub mirror is used instead."
        else:
            msg = f"{dns_msg}, but the request failed: {exc}"
        return HealthResult(SOURCE, DOWN, msg, checked_url=UPCOMING_URL,
                            details={"dns_ok": resolves, "error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:  # parse errors etc.
        return HealthResult(SOURCE, status_for_exception(exc), f"{type(exc).__name__}: {exc}",
                            checked_url=UPCOMING_URL, details={"hint": getattr(exc, "hint", None)})
