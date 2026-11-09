"""Sherdog (``https://www.sherdog.com``) - fighter nationality / date-of-birth fallback.

robots.txt allows crawling (``User-agent: * / Allow: /``); we still stay polite: one shared client
with ``min_interval=3.0`` s, long cache TTLs and at most a few search pages per lookup.

* Fighter page: ``<strong itemprop="nationality">``, ``<span itemprop="birthDate">Jul 19, 1987``,
  ``<span class="locality">`` (birthplace), ``<h1 itemprop="name"><span class="fn">``.
* Fight finder: ``/stats/fightfinder?SearchTxt=...`` -> ``table.fightfinder_result`` rows
  (``td a[href^="/fighter/"]`` = name/url, then nickname, height, weight, association), 20 per page,
  sorted alphabetically by *first name* (ties in arbitrary order), ``span.pagination a`` "Next »"
  for more pages (no page count is shown). The search matches *substrings* of every token, so
  "Jon Jones" also returns every "... Jones" - dozens of pages before reaching "J". Walking the pages
  linearly would never get there, so :func:`search_fighter` locates the target's first name with a
  bounded exponential + binary search over page numbers (a few requests even for common surnames).
"""
from __future__ import annotations

import re
import threading
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from ..config import get_settings
from ..errors import ParseError, SourceUnavailableError
from ..http import HttpClient
from ..ingest.normalize import canonical_country, normalize_name, parse_date, strip_accents
from ..logging_setup import get_logger
from .base import DEGRADED, OK, HealthResult, SourceInfo, status_for_exception

log = get_logger("sources.sherdog")

SOURCE = "sherdog"
BASE_URL = "https://www.sherdog.com"
SEARCH_URL = BASE_URL + "/stats/fightfinder"
SEARCH_TTL = 7 * 24 * 3600.0
MAX_SEARCH_PAGES = 12     # result pages per lookup: exponential + binary search covers ~64 pages (~1300 names)
FIGHTER_TTL = 30 * 24 * 3600.0
MAX_CANDIDATE_PAGES = 4   # fighter pages fetched to disambiguate same-name results by dob

INFO = SourceInfo(
    name=SOURCE,
    description="Sherdog fight finder + fighter pages (HTML)",
    role="Fallback for fighter nationality / date of birth when other sources have none",
    homepage=BASE_URL,
    terms_note="robots.txt allows crawling; requests are rate limited to one per 3 s and cached for weeks.",
)

_default_lock = threading.Lock()
_default_clients: dict[str, HttpClient] = {}


def _client(http: HttpClient | None) -> HttpClient:
    if http is not None:
        return http
    key = str(get_settings().data_dir)
    with _default_lock:
        if key not in _default_clients:
            _default_clients[key] = HttpClient(SOURCE, min_interval=3.0)
        return _default_clients[key]


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ------------------------------------------------------------------------------- parsers
def parse_fighter_html(html: str) -> dict:
    """``{"name","nationality","nationality_raw","dob","birthplace","nickname"}`` from a fighter page.

    Missing fields are None. Raises :class:`ParseError` if the page has no fighter name
    (i.e. it is not a Sherdog fighter page).
    """
    soup = BeautifulSoup(html or "", "html.parser")
    name_el = soup.select_one('h1[itemprop="name"] span.fn') or soup.select_one("span.fn")
    name = _clean(name_el.get_text(" ")) if name_el else ""
    if not name:
        raise ParseError("Sherdog fighter page: no fighter name (h1[itemprop=name] span.fn) found",
                         component=SOURCE, details={"length": len(html or "")})
    nat_el = soup.select_one('strong[itemprop="nationality"]')
    nat_raw = _clean(nat_el.get_text(" ")) if nat_el else None
    dob_el = soup.select_one('span[itemprop="birthDate"]')
    dob_raw = _clean(dob_el.get_text(" ")) if dob_el else None
    dob = parse_date(dob_raw) if dob_raw and dob_raw.upper() not in ("N/A", "NA", "UNKNOWN") else None
    if dob and not ("1900-01-01" <= dob <= "2015-01-01"):
        log.warning("Sherdog: implausible date of birth %r for %s ignored", dob_raw, name)
        dob = None
    loc_el = soup.select_one('span[itemprop="addressLocality"]') or soup.select_one("span.locality")
    nick_el = soup.select_one("span.nickname em") or soup.select_one("span.nickname")
    nickname = _clean(nick_el.get_text(" ")).strip('"') if nick_el else None
    return {
        "name": name,
        "nationality": canonical_country(nat_raw) if nat_raw else None,
        "nationality_raw": nat_raw or None,
        "dob": dob,
        "birthplace": (_clean(loc_el.get_text(" ")) or None) if loc_el else None,
        "nickname": nickname or None,
    }


def parse_search_html(html: str) -> dict:
    """Fight-finder results page -> ``{"results": [{"name","url","sherdog_id","nickname","height",
    "weight","association"}], "has_next": bool}``.

    A search page without a results table yields no results; a page that is not a fight-finder
    page at all raises :class:`ParseError`.
    """
    soup = BeautifulSoup(html or "", "html.parser")
    table = soup.select_one("table.fightfinder_result")
    if table is None:
        if soup.select_one("input#SearchTxt") is not None or "fightfinder" in (html or "")[:20000]:
            return {"results": [], "has_next": False}
        raise ParseError("Sherdog search: page has neither a results table nor the fight-finder form",
                         component=SOURCE)
    results = []
    for tr in table.select("tr"):
        if "table_head" in (tr.get("class") or []):
            continue
        a = tr.select_one('a[href^="/fighter/"]')
        if a is None:
            continue
        tds = tr.find_all("td")
        href = a.get("href")
        m = re.search(r"-(\d+)/?$", href or "")

        def cell(i: int) -> str | None:
            txt = _clean(tds[i].get_text(" ")).strip('"') if len(tds) > i else ""
            # Sherdog prints 0'0" / 0 lbs for unknown height / weight
            if not txt or txt.startswith("0'0\"") or txt.startswith("0 lbs"):
                return None
            return txt

        results.append({
            "name": _clean(a.get_text(" ")),
            "url": urljoin(BASE_URL, href),
            "sherdog_id": m.group(1) if m else None,
            "nickname": cell(2), "height": cell(3), "weight": cell(4), "association": cell(5),
        })
    has_next = any("next" in _clean(x.get_text(" ")).lower() for x in soup.select(".pagination a"))
    return {"results": results, "has_next": has_next}


# ------------------------------------------------------------------------------- fetchers
def _sort_key(name: str | None) -> str:
    """Sherdog's listing order key: first name token, accent-free, lower case, punctuation kept
    (observed order: "A.J. Jones" < "Aaron Jones" < "Aditya Jones" < "AJ Jones")."""
    toks = strip_accents(name or "").lower().split()
    return toks[0] if toks else ""


def _page_position(parsed: dict, target: str) -> str:
    """Where ``target`` lies relative to one result page: 'before' (target sorts after the page),
    'after' (target sorts before the page, or the page is past the end) or 'contains'."""
    res = parsed["results"]
    if not res:
        return "after"
    if _sort_key(res[-1]["name"]) < target:
        return "before"
    if _sort_key(res[0]["name"]) > target:
        return "after"
    return "contains"


def search_fighter(name: str, http: HttpClient | None = None, max_pages: int = MAX_SEARCH_PAGES) -> list[dict]:
    """Search the fight finder; returns ``[{"name","url",...}]`` from every result page fetched.

    The listing is sorted by first name, so the pages holding ``name``'s first name are located
    with an exponential probe (pages 2, 4, 8, ...) followed by a binary search, then extended to
    neighbouring pages that continue the same first name. At most ``max_pages`` pages are fetched;
    when that budget runs out before the name is reached a warning is logged and the results so far
    are returned (callers must treat "not found" as inconclusive in that case).
    """
    if not name or not name.strip():
        return []
    http = _client(http)
    query = name.strip()
    target = _sort_key(query)
    pages: dict[int, dict] = {}

    def budget() -> bool:
        return len(pages) < max(1, int(max_pages))

    def get(page: int) -> dict:
        params = {"SearchTxt": query} if page == 1 else \
            {"association": "", "weightclass": "", "SearchTxt": query, "page": page}
        res = http.get(SEARCH_URL, params=params, cache_ttl=SEARCH_TTL)
        pages[page] = parse_search_html(res.text)
        return pages[page]

    def collected() -> list[dict]:
        return [r for p in sorted(pages) for r in pages[p]["results"]]

    first = get(1)
    pos = _page_position(first, target)
    found = 1 if pos == "contains" else None
    absent = False                         # True once the listing proves the name is not there
    if pos == "before" and first["has_next"]:
        lo, hi, page = 1, None, 2          # lo: last page known to sort before the target
        while found is None and budget():
            parsed = get(page)
            pos = _page_position(parsed, target)
            if pos == "contains":
                found = page
            elif pos == "before":
                lo = page
                if not parsed["has_next"]:
                    absent = True          # end of the listing: the name is not there
                    break
                page *= 2
            else:
                hi = page
                break
        while found is None and hi is not None and hi - lo > 1 and budget():
            mid = (lo + hi) // 2
            parsed = get(mid)
            pos = _page_position(parsed, target)
            if pos == "contains":
                found = mid
            elif pos == "before":
                lo = mid
                if not parsed["has_next"]:
                    absent = True          # last page of the listing still sorts before the name
                    break
            else:
                hi = mid
        if found is None and hi is not None and hi - lo <= 1:
            absent = True                  # adjacent pages bracket the name: not listed
        if found is None and not absent:
            log.warning("Sherdog search %r: page budget (%d) exhausted before reaching first name %r; "
                        "result is inconclusive", query, max_pages, target)
    if found is not None:
        # the first name may continue on the previous / next pages
        q = found
        while q > 1 and pages[q]["results"] and _sort_key(pages[q]["results"][0]["name"]) == target:
            if q - 1 not in pages:
                if not budget():
                    break
                get(q - 1)
            q -= 1
        q = found
        while pages[q]["has_next"] and pages[q]["results"] and \
                _sort_key(pages[q]["results"][-1]["name"]) == target:
            if q + 1 not in pages:
                if not budget():
                    log.warning("Sherdog search %r: page budget (%d) exhausted while first name %r "
                                "continues on later pages", query, max_pages, target)
                    break
                get(q + 1)
            q += 1
    return collected()


def fetch_fighter(url: str, http: HttpClient | None = None) -> dict:
    """Fetch + parse one fighter page (cached 30 days); adds ``url``."""
    http = _client(http)
    if not url.startswith("http"):
        url = urljoin(BASE_URL, url)
    res = http.get(url, cache_ttl=FIGHTER_TTL)
    rec = parse_fighter_html(res.text)
    rec["url"] = url
    return rec


def lookup_nationality(name: str, dob: str | None = None, http: HttpClient | None = None) -> dict | None:
    """Nationality evidence for ``name`` or None.

    Only results whose name equals ``name`` after :func:`normalize_name` are considered. With one
    match it is accepted (unless both dates of birth are known and differ); with several matches a
    ``dob`` is required and the candidate with that date of birth is chosen. Never guesses.
    """
    http = _client(http)
    key = normalize_name(name)
    if not key:
        return None
    if dob:  # accept 'YYYY-MM-DD', ISO timestamps and other common formats; unparseable -> no dob
        dob = parse_date(str(dob)[:10]) or parse_date(str(dob))
    matches = [r for r in search_fighter(name, http) if normalize_name(r["name"]) == key]
    # same fighter listed twice (e.g. duplicate url) -> dedupe
    seen, uniq = set(), []
    for r in matches:
        if r["url"] not in seen:
            seen.add(r["url"])
            uniq.append(r)
    if not uniq:
        log.debug("Sherdog: no exact name match for %r", name)
        return None
    if len(uniq) > 1 and not dob:
        log.info("Sherdog: %d fighters named %r and no date of birth to disambiguate", len(uniq), name)
        return None
    chosen, how = None, None
    candidates = uniq if len(uniq) == 1 else uniq[:MAX_CANDIDATE_PAGES]
    for cand in candidates:
        try:
            rec = fetch_fighter(cand["url"], http)
        except (ParseError, SourceUnavailableError) as exc:
            log.warning("Sherdog: could not read %s: %s", cand["url"], exc)
            continue
        if normalize_name(rec.get("name")) != key:
            log.warning("Sherdog: page %s is for %r, not %r - ignored", cand["url"], rec.get("name"), name)
            continue
        if dob and rec.get("dob"):
            if rec["dob"] == dob:
                chosen, how = rec, "name+dob"
                break
            continue
        if len(uniq) == 1 and not (dob and rec.get("dob")):
            chosen, how = rec, "unique_name"
            break
    if chosen is None:
        return None
    return {**chosen, "source": SOURCE, "matched_by": how}


def health_check(http: HttpClient | None = None) -> HealthResult:
    """Search for a well-known fighter and check the parser still finds results. Never raises."""
    try:
        http = _client(http)
        res = http.get(SEARCH_URL, params={"SearchTxt": "Alex Pereira"}, cache_ttl=24 * 3600.0,
                       allow_stale_on_error=False)
        parsed = parse_search_html(res.text)
        n = len(parsed["results"])
        if n == 0:
            return HealthResult(SOURCE, DEGRADED, "Sherdog search returned no results for a known fighter "
                                "(layout change?)", checked_url=res.url, latency_ms=res.elapsed_ms)
        return HealthResult(SOURCE, OK, f"Sherdog fight finder OK ({n} results for a test query)",
                            checked_url=res.url, latency_ms=res.elapsed_ms)
    except Exception as exc:  # never raise from a health check
        return HealthResult(SOURCE, status_for_exception(exc), f"{type(exc).__name__}: {exc}",
                            checked_url=SEARCH_URL, details={"hint": getattr(exc, "hint", None)})
