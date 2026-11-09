"""Official UFC rankings page (``https://www.ufc.com/rankings``).

Access: the CDN refuses many datacenter / automated clients with **HTTP 403** (reported as
``blocked``, never bypassed). On 2026-11-09 the page *was* served (HTTP 200) to the development
sandbox; that capture is ``tests/fixtures/ufc_com/rankings_2026-11-09.html``.

Structure (verified on the capture):

* two blocks: "All Rankings" (``div.block-views-blockathlete-rankings-block-1``, 13 lists incl. the
  two pound-for-pound lists -> ``system='media'``) and "All Meta Rankings"
  (``div.block-views-blockathlete-rankings-meta-rankings``, 11 weight classes -> ``system='meta'``);
* one ``div.view-grouping`` per list; its name is in ``div.view-grouping-header`` ("Flyweight",
  "Men's Pound-for-Pound Top Rank", ...);
* the champion (or the #1 of a pound-for-pound list) sits in the table caption:
  ``.rankings--athlete--champion h5 a`` (``h6`` reads "Champion"; "Interim" is recognised too);
* contenders are ``tbody tr`` rows with ``td.views-field-weight-class-rank`` (meta block:
  ``td.views-field-meta-weight-class-rank``; 1..15, ties possible) and ``td.views-field-title a``
  (name; ``href`` = ``/athlete/<slug>``).
* The page states no publication date (``as_of_label`` is None unless a "Last updated" line exists).

Anything unexpected (fewer than 10 weight classes with >= 10 ranked fighters per ranking system,
non-numeric ranks, ranks > 16, duplicate lists) raises :class:`ParseError` instead of returning
partial data.
"""
from __future__ import annotations

import hashlib
import json
import re

from bs4 import BeautifulSoup

from ..errors import BlockedError, ParseError
from ..http import HttpClient
from ..ingest.normalize import canonical_division
from ..logging_setup import get_logger
from .base import BLOCKED, OK, HealthResult, SourceInfo, status_for_exception

log = get_logger("sources.ufc_com")

SOURCE = "ufc.com"
RANKINGS_URL = "https://www.ufc.com/rankings"
CACHE_TTL = 6 * 3600.0
MIN_DIVISIONS = 10
MIN_FIGHTERS = 10
MAX_RANK = 16  # 15 contenders + one tie

INFO = SourceInfo(
    name=SOURCE,
    description="UFC.com official rankings page (HTML)",
    role="Official rankings cross-check (usually blocked from datacenter networks; Wikipedia is primary)",
    homepage=RANKINGS_URL,
    terms_note="Official site; its CDN refuses many automated / datacenter clients (HTTP 403). "
               "Blocks are reported, never bypassed.",
)

_LAST_UPDATED_RE = re.compile(r"(Last\s+updated\s*:?\s*[A-Za-z0-9 ,.]+?\d{4})", re.I)


def _division_of(header: str) -> str | None:
    low = header.lower()
    if "pound" in low:
        return "Women's P4P" if "women" in low else "P4P"
    div = canonical_division(header)
    return div if div not in ("Catch Weight", "Open Weight") else None


def _slug(href: str | None) -> str | None:
    if not href:
        return None
    m = re.search(r"/athlete/([^/?#]+)", href)
    return m.group(1) if m else None


def _entry(division: str, rank: int, name: str, *, champion: bool = False, interim: bool = False,
           slug: str | None = None, system: str | None = None) -> dict:
    return {
        "division": division, "rank": rank, "is_champion": champion, "is_interim": interim,
        "fighter_name": name, "wiki_title": None, "nationality": None, "record_text": None,
        "next_fight_event": None, "next_fight_opponent": None, "note": None, "ufc_slug": slug,
        "system": system,
    }


def _rank_cell(tr):
    for td in tr.find_all("td"):
        cls = " ".join(td.get("class") or [])
        if "weight-class-rank" in cls and "rank-change" not in cls:
            return td
    return None


def _ranking_blocks(soup: BeautifulSoup) -> list[tuple[str | None, list]]:
    """[(system, [div.view-grouping, ...])]. The live page has two blocks: 'All Rankings'
    (``block-views-blockathlete-rankings-block-1`` -> system 'media') and 'All Meta Rankings'
    (``...-meta-rankings`` -> 'meta'). Pages without these wrappers -> one block, system None."""
    blocks = soup.select('div[class*="block-views-blockathlete-rankings"]')
    out = []
    for b in blocks:
        cls = " ".join(b.get("class") or [])
        heading = b.select_one("h2")
        label = (heading.get_text(" ", strip=True) if heading else "").lower()
        system = "meta" if ("meta" in cls or "meta" in label) else "media"
        groups = b.select("div.view-grouping")
        if groups:
            out.append((system, groups))
    if not out:
        out = [(None, soup.select("div.view-grouping"))]
    return out


def parse_rankings_html(html: str) -> list[dict]:
    """Pure parser: rankings HTML -> list[RankingEntry] (extra keys ``ufc_slug`` and ``system``
    = 'media' | 'meta' | None). Strictly validated (see :func:`validate_rankings`)."""
    if not html or "view-grouping" not in html:
        raise ParseError("UFC.com rankings: no 'view-grouping' blocks found (not a rankings page?)",
                         component=SOURCE, details={"length": len(html or "")})
    soup = BeautifulSoup(html, "html.parser")
    entries: list[dict] = []
    problems: list[str] = []
    for system, groups in _ranking_blocks(soup):
        seen: set[str] = set()
        for g in groups:
            header_el = g.select_one(".view-grouping-header")
            header = header_el.get_text(" ", strip=True) if header_el else ""
            division = _division_of(header)
            if division is None:
                problems.append(f"unknown list header {header!r}")
                continue
            if division in seen:
                raise ParseError(f"UFC.com rankings: list {division!r} appears twice in the "
                                 f"{system or 'main'} rankings block", component=SOURCE)
            seen.add(division)
            entries.extend(_parse_group(g, division, system))
    if problems:
        log.warning("UFC.com rankings: %s", "; ".join(problems))
    validate_rankings(entries)
    return entries


def _parse_group(g, division: str, system: str | None) -> list[dict]:
    is_p4p = division in ("P4P", "Women's P4P")
    rows: list[dict] = []
    champ_link = g.select_one(".rankings--athlete--champion h5 a")
    if champ_link and champ_link.get_text(strip=True):
        label_el = g.select_one(".rankings--athlete--champion h6")
        label = label_el.get_text(" ", strip=True).lower() if label_el else ""
        interim = "interim" in label
        name = champ_link.get_text(" ", strip=True)
        if is_p4p:
            rows.append(_entry(division, 1, name, slug=_slug(champ_link.get("href")), system=system))
        else:
            rows.append(_entry(division, 0, name, champion=not interim, interim=interim,
                               slug=_slug(champ_link.get("href")), system=system))
    for tr in g.select("tbody tr"):
        rank_el = _rank_cell(tr)
        name_el = tr.select_one("td.views-field-title a") or tr.select_one("td.views-field-title")
        if rank_el is None or name_el is None:
            continue
        name = name_el.get_text(" ", strip=True)
        if not name:
            continue
        rank_txt = rank_el.get_text(" ", strip=True)
        row_txt = tr.get_text(" ", strip=True).lower()
        if "interim" in row_txt and not is_p4p:
            clean = re.sub(r"\s*\(?interim champion\)?\s*", " ", name, flags=re.I).strip()
            rows.append(_entry(division, 0, clean, interim=True, slug=_slug(name_el.get("href")), system=system))
            continue
        m = re.fullmatch(r"#?\s*(\d{1,2})\s*T?", rank_txt)
        if not m:
            raise ParseError(f"UFC.com rankings: non-numeric rank {rank_txt!r} for {name!r} in {division}",
                             component=SOURCE)
        rank = int(m.group(1))
        if not 1 <= rank <= MAX_RANK:
            raise ParseError(f"UFC.com rankings: rank {rank} out of range 1..{MAX_RANK} in {division}",
                             component=SOURCE)
        if is_p4p and rank == 1 and any(r["rank"] == 1 for r in rows):
            continue  # the caption already listed the P4P #1
        rows.append(_entry(division, rank, name, slug=_slug(name_el.get("href")), system=system))
    return rows


def validate_rankings(entries: list[dict]) -> None:
    """Raise :class:`ParseError` unless, for every ranking system on the page, >= 10 weight classes
    list >= 10 contenders and no division has more than two champions (champion + interim)."""
    if not entries:
        raise ParseError("UFC.com rankings: no ranking entries parsed", component=SOURCE)
    systems = sorted({e.get("system") or "" for e in entries})
    for system in systems:
        per_div: dict[str, list[dict]] = {}
        for e in entries:
            if (e.get("system") or "") != system or e["division"] in ("P4P", "Women's P4P"):
                continue
            per_div.setdefault(e["division"], []).append(e)
        full = [d for d, rows in per_div.items() if sum(1 for r in rows if r["rank"] >= 1) >= MIN_FIGHTERS]
        label = system or "main"
        if len(full) < MIN_DIVISIONS:
            raise ParseError(
                f"UFC.com rankings ({label}): only {len(full)} weight classes with >= {MIN_FIGHTERS} ranked "
                f"fighters (expected >= {MIN_DIVISIONS}); found divisions {sorted(per_div)}",
                component=SOURCE, details={"counts": {d: len(r) for d, r in per_div.items()}},
            )
        for d, rows in per_div.items():
            n_champs = sum(1 for r in rows if r["rank"] == 0)
            if n_champs > 2:
                raise ParseError(f"UFC.com rankings ({label}): {n_champs} champions in {d} (expected <= 2)",
                                 component=SOURCE)


def parse_as_of_label(html: str) -> str | None:
    """'Last updated: Tuesday, Nov. 4, 2026' if the page states it, else None."""
    text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True) if html else ""
    m = _LAST_UPDATED_RE.search(text)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else None


def _utc_z(ts: str | None) -> str:
    from .octagon import utc_z

    return utc_z(ts)


def build_snapshot(html: str, fetched_at: str | None = None) -> dict:
    """RankingsSnapshot (entries of both ranking systems, each tagged with ``system``)."""
    entries = parse_rankings_html(html)
    canon = sorted((e.get("system") or "", e["division"], e["rank"], e["fighter_name"]) for e in entries)
    systems = {e.get("system") for e in entries}
    return {
        "source": SOURCE,
        "published_at": _utc_z(fetched_at),   # fetch time: the page carries no date
        "revision_id": hashlib.sha1(json.dumps(canon, ensure_ascii=False).encode("utf-8")).hexdigest()[:16],
        "as_of_label": parse_as_of_label(html),
        "system": next(iter(systems)) if len(systems) == 1 else None,
        "entries": entries,
    }


def fetch_rankings(http: HttpClient | None = None) -> dict:
    """Fetch + parse the official rankings -> RankingsSnapshot (source 'ufc.com').

    Raises :class:`BlockedError` on HTTP 403 / challenge pages (the usual outcome from datacenter IPs).
    """
    http = http or HttpClient(SOURCE, min_interval=2.0)
    res = http.get(RANKINGS_URL, cache_ttl=CACHE_TTL)
    snap = build_snapshot(res.text, res.fetched_at)
    if res.stale:
        snap["stale_cache"] = True
    return snap


def health_check(http: HttpClient | None = None) -> HealthResult:
    """Never raises; reports ``blocked`` with an explanation when the CDN refuses access."""
    try:
        http = http or HttpClient(SOURCE, min_interval=2.0)
        res = http.get(RANKINGS_URL, cache_ttl=0, allow_stale_on_error=False)
        snap = build_snapshot(res.text, res.fetched_at)
        n_div = len({e["division"] for e in snap["entries"]})
        return HealthResult(SOURCE, OK, f"UFC.com rankings parsed: {len(snap['entries'])} entries in {n_div} lists"
                            + (f" ({snap['as_of_label']})" if snap["as_of_label"] else ""),
                            checked_url=RANKINGS_URL, latency_ms=res.elapsed_ms)
    except BlockedError as exc:
        return HealthResult(SOURCE, BLOCKED, f"UFC.com refused automated access ({exc}). Its CDN blocks many "
                            "datacenter/automated clients; this is not bypassed - rankings come from Wikipedia.",
                            checked_url=RANKINGS_URL, details={"hint": exc.hint})
    except Exception as exc:  # never raise from a health check
        return HealthResult(SOURCE, status_for_exception(exc), f"{type(exc).__name__}: {exc}",
                            checked_url=RANKINGS_URL, details={"hint": getattr(exc, "hint", None)})


__all__ = ["INFO", "parse_rankings_html", "validate_rankings", "parse_as_of_label", "build_snapshot",
           "fetch_rankings", "health_check"]
