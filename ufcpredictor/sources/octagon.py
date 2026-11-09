"""Octagon API (``https://api.octagon-api.com/rankings``) - community mirror of the UFC rankings.

Payload: a JSON list of categories ``{"id","categoryName","champion": {"id","championName"},
"fighters": [{"id","name"}, ...]}`` (11 weight classes + men's / women's pound-for-pound).
The division ``fighters`` list excludes the champion and is ordered #1..#15; for the P4P lists the
``champion`` field is simply the #1 and the ``fighters`` list starts with that fighter again.

The payload carries **no date** and no nationality, so its freshness cannot be verified on its own:
:func:`health_check` reports ``stale`` ("freshness unverifiable") unless its champions agree with
the newest stored Wikipedia snapshot (:func:`compare_with`).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .. import db
from ..errors import ParseError
from ..http import HttpClient
from ..ingest.normalize import canonical_division, normalize_name
from ..logging_setup import get_logger
from .base import OK, STALE, HealthResult, SourceInfo, status_for_exception

log = get_logger("sources.octagon")

SOURCE = "octagon"
RANKINGS_URL = "https://api.octagon-api.com/rankings"
CACHE_TTL = 6 * 3600.0
AGREEMENT_OK = 0.8          # champion agreement ratio needed to call the snapshot current
MIN_DIVISIONS = 8           # a plausible payload covers at least this many weight classes

INFO = SourceInfo(
    name=SOURCE,
    description="Octagon API - unofficial JSON mirror of the UFC rankings",
    role="Cross-check of current champions / rankings (secondary to Wikipedia; carries no date)",
    homepage="https://api.octagon-api.com/",
    terms_note="Free community API without a publication date; used only as a cross-check.",
)


def _category_division(cat: dict) -> str | None:
    cid = str(cat.get("id") or "").lower()
    name = str(cat.get("categoryName") or cid.replace("-", " "))
    if "pound-for-pound" in cid or "pound-for-pound" in name.lower():
        return "Women's P4P" if ("women" in cid or "women" in name.lower()) else "P4P"
    return canonical_division(name)


def parse_rankings(payload: Any) -> list[dict]:
    """Pure parser -> list[RankingEntry] (source-specific extra key ``octagon_id``).

    Raises :class:`ParseError` when the payload does not look like the Octagon rankings list.
    """
    if not isinstance(payload, list) or not payload:
        raise ParseError(
            f"Octagon rankings: expected a non-empty JSON list of categories, found {type(payload).__name__}",
            component=SOURCE,
        )
    entries: list[dict] = []
    unknown: list[str] = []
    for cat in payload:
        if not isinstance(cat, dict) or not isinstance(cat.get("fighters"), list):
            raise ParseError("Octagon rankings: category without a 'fighters' list", component=SOURCE,
                             details={"category": str(cat)[:200]})
        division = _category_division(cat)
        if division is None or division in ("Catch Weight", "Open Weight"):
            unknown.append(str(cat.get("categoryName") or cat.get("id")))
            continue
        is_p4p = division in ("P4P", "Women's P4P")
        champ = cat.get("champion") if isinstance(cat.get("champion"), dict) else {}
        champ_name = str(champ.get("championName") or champ.get("name") or "").strip()
        if champ_name and not is_p4p:
            entries.append(_entry(division, 0, champ_name, champ.get("id"), is_champion=True))
        for i, f in enumerate(cat["fighters"]):
            if not isinstance(f, dict):
                raise ParseError(f"Octagon rankings: fighter entry #{i + 1} in {division} is not an object",
                                 component=SOURCE, details={"entry": str(f)[:200]})
            name = str(f.get("name") or "").strip()
            if not name:
                continue
            entries.append(_entry(division, i + 1, name, f.get("id")))
    if unknown:
        log.warning("Octagon: skipped unknown categories %s", unknown)
    divisions = {e["division"] for e in entries if e["division"] not in ("P4P", "Women's P4P")}
    if len(divisions) < MIN_DIVISIONS:
        raise ParseError(
            f"Octagon rankings: only {len(divisions)} weight classes parsed (expected >= {MIN_DIVISIONS})",
            component=SOURCE, details={"divisions": sorted(divisions)},
        )
    return entries


def _entry(division: str, rank: int, name: str, oid: str | None, is_champion: bool = False) -> dict:
    return {
        "division": division, "rank": rank, "is_champion": is_champion, "is_interim": False,
        "fighter_name": name, "wiki_title": None, "nationality": None, "record_text": None,
        "next_fight_event": None, "next_fight_opponent": None, "note": None, "octagon_id": oid,
    }


def content_hash(entries: list[dict]) -> str:
    """Stable hash of the parsed entries (used as ``revision_id``)."""
    canon = sorted((e["division"], e["rank"], e["fighter_name"]) for e in entries)
    return hashlib.sha1(json.dumps(canon, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def utc_z(ts: str | None) -> str:
    """Normalise an ISO timestamp to ``YYYY-MM-DDTHH:MM:SSZ`` (UTC); now when missing/invalid."""
    if not ts:
        return db.utcnow_iso()
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return db.utcnow_iso()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_snapshot(payload: Any, fetched_at: str | None = None) -> dict:
    """RankingsSnapshot from a raw payload (pure apart from the default timestamp)."""
    entries = parse_rankings(payload)
    return {
        "source": SOURCE,
        "published_at": utc_z(fetched_at),   # fetch time: the API publishes no date
        "revision_id": content_hash(entries),
        "as_of_label": None,
        "system": None,
        "entries": entries,
    }


def fetch_rankings(http: HttpClient | None = None) -> dict:
    """Fetch and parse the current Octagon rankings -> RankingsSnapshot (source 'octagon')."""
    http = http or HttpClient(SOURCE, min_interval=1.0)
    res = http.get(RANKINGS_URL, cache_ttl=CACHE_TTL)
    try:
        payload = res.json()
    except ValueError as exc:
        raise ParseError(f"Octagon returned invalid JSON: {exc}", component=SOURCE) from exc
    snap = build_snapshot(payload, res.fetched_at)
    if res.stale:
        snap["stale_cache"] = True
    return snap


def champions_of(snapshot_or_entries: dict | list[dict]) -> dict[str, set[str]]:
    """{division: {normalized champion names (incl. interim)}} for weight classes only."""
    entries = snapshot_or_entries.get("entries", []) if isinstance(snapshot_or_entries, dict) else snapshot_or_entries
    out: dict[str, set[str]] = {}
    for e in entries or []:
        div = e.get("division")
        if not div or div in ("P4P", "Women's P4P"):
            continue
        if e.get("is_champion") or e.get("is_interim") or e.get("rank") == 0:
            key = normalize_name(e.get("fighter_name"))
            if key:
                out.setdefault(div, set()).add(key)
    return out


def compare_with(snapshot: dict, octagon: dict | None = None) -> float:
    """Champion agreement ratio between ``octagon`` (default: freshly fetched) and ``snapshot``.

    Over divisions that have a champion in both: share where the Octagon champion is one of the
    snapshot's champions / interim champions (any ranking system). 0.0 when nothing is comparable.
    """
    octagon = octagon if octagon is not None else fetch_rankings()
    mine = champions_of(octagon)
    ref = champions_of(snapshot)
    common = [d for d in mine if d in ref]
    if not common:
        return 0.0
    agree = sum(1 for d in common if mine[d] & ref[d])
    return agree / len(common)


def latest_wikipedia_snapshot() -> dict | None:
    """Newest stored Wikipedia RankingsSnapshot (entries included) or None. Never raises."""
    try:
        rows = db.query(
            "SELECT snapshot_id, published_at, revision_id, as_of_label, system FROM rankings_snapshots "
            "WHERE source='wikipedia' ORDER BY published_at DESC, snapshot_id DESC LIMIT 1"
        )
        if not rows:
            return None
        snap = rows[0]
        entries = db.query(
            "SELECT division, rank, is_champion, is_interim, fighter_name FROM ranking_entries WHERE snapshot_id=?",
            (snap["snapshot_id"],),
        )
        for e in entries:
            e["is_champion"] = bool(e["is_champion"])
            e["is_interim"] = bool(e["is_interim"])
        return {"source": "wikipedia", "published_at": snap["published_at"], "revision_id": snap["revision_id"],
                "as_of_label": snap["as_of_label"], "system": snap["system"], "entries": entries}
    except Exception:
        log.debug("could not read the latest Wikipedia snapshot", exc_info=True)
        return None


def health_check(http: HttpClient | None = None, reference: dict | None = None) -> HealthResult:
    """Fetch + parse; ``ok`` only if champions agree (>= 80 %) with ``reference`` (default: newest
    stored Wikipedia snapshot), else ``stale`` "freshness unverifiable". Never raises."""
    try:
        http = http or HttpClient(SOURCE, min_interval=1.0)
        res = http.get(RANKINGS_URL, cache_ttl=0, allow_stale_on_error=False)
        try:
            payload = res.json()
        except ValueError as exc:
            raise ParseError(f"Octagon returned invalid JSON: {exc}", component=SOURCE) from exc
        snap = build_snapshot(payload, res.fetched_at)
        n = len(snap["entries"])
        ref = reference if reference is not None else latest_wikipedia_snapshot()
        details: dict[str, Any] = {"entries": n, "revision_id": snap["revision_id"]}
        if ref is None:
            return HealthResult(SOURCE, STALE, f"{n} ranking entries parsed, but the payload has no date and no "
                                "Wikipedia snapshot is stored to compare with - freshness unverifiable",
                                checked_url=RANKINGS_URL, latency_ms=res.elapsed_ms, details=details)
        ratio = compare_with(ref, snap)
        details.update({"champion_agreement": round(ratio, 3), "reference_published_at": ref.get("published_at")})
        if ratio >= AGREEMENT_OK:
            return HealthResult(SOURCE, OK, f"{n} entries; champions agree {ratio:.0%} with the Wikipedia snapshot "
                                f"of {ref.get('published_at')}", checked_url=RANKINGS_URL,
                                latency_ms=res.elapsed_ms, details=details)
        return HealthResult(SOURCE, STALE, f"freshness unverifiable: champions agree only {ratio:.0%} with the "
                            f"Wikipedia snapshot of {ref.get('published_at')} (payload carries no date)",
                            checked_url=RANKINGS_URL, latency_ms=res.elapsed_ms, details=details)
    except Exception as exc:  # never raise from a health check
        return HealthResult(SOURCE, status_for_exception(exc), f"{type(exc).__name__}: {exc}",
                            checked_url=RANKINGS_URL, details={"hint": getattr(exc, "hint", None)})
