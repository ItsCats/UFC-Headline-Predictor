"""Travel to the venue: distance and time zones crossed from each fighter's training base (KnockoutCast 5.0 test,
item #16; fight-pick group "travel").

* Base: the Wikipedia infobox "fighting out of" as of a revision before the bout (``sources/wiki_base.py``).
* Geocoding is offline: ``seed/geo_places.json.gz`` (built by ``scripts/build_geo_places.py`` from GeoNames, CC BY 4.0,
  via the geonamescache package; never fetched at run time) holds the coordinates and IANA time zone of every base
  and venue text seen when it was built, plus one fallback place per country (its most populous city). A text not
  in the table resolves through its country only (``precision`` "country"); no country, no place.
* Columns per fighter: ``travel_lkm`` = log(1 + great-circle km base -> venue), ``tz_cross`` = hours between the
  base's and the venue's UTC offsets on the fight day (0-12), ``tz_east`` = the same signed, positive when the fighter
  flew east (wrapped to -12..12). NaN without a base. The UTC offsets come from the standard library's zoneinfo, so
  daylight saving time on the fight day counts.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from .ingest.normalize import canonical_country, strip_accents

GEO_FILE = Path(__file__).resolve().parent / "seed" / "geo_places.json.gz"
TRAVEL_COLS = ["travel_lkm", "tz_cross", "tz_east"]

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia", "PR": "Puerto Rico"}
_STATE_NAMES = {v.lower(): k for k, v in US_STATES.items()}


def key(text: str | None) -> str:
    """Normalised lookup key of a place text."""
    t = strip_accents(text or "").lower()
    t = re.sub(r"[^a-z0-9, ]", " ", t)
    return ", ".join(p for p in (" ".join(x.split()) for x in t.split(",")) if p)


def split_place(text: str | None) -> tuple[str | None, str | None, str | None]:
    """(city, region, canonical country) of a place text: "Albuquerque, New Mexico, U.S." -> ("Albuquerque",
    "New Mexico", "United States"); "Las Vegas, NV" -> ("Las Vegas", "NV", "United States"); a lone US state or
    country is a region / country without a city."""
    parts = [p.strip() for p in re.sub(r"\.\s+(?=[A-Z]{3,}\b)", ", ", text or "").split(",") if p.strip()]
    parts = [re.sub(r"\s+by way of .*$", "", p, flags=re.I) for p in parts]
    if not parts:
        return None, None, None
    country = canonical_country(parts[-1])
    if country is None and len(parts[-1]) == 2 and parts[-1].upper() in US_STATES:
        country = "United States"
        parts = parts + ["United States"]
    elif country is None and parts[-1].lower() in _STATE_NAMES:
        country = "United States"
        parts = parts + ["United States"]
    if country is None:
        return parts[0], (parts[1] if len(parts) > 1 else None), None
    rest = parts[:-1]
    if not rest:
        return None, None, country
    return rest[0], (rest[1] if len(rest) > 1 else None), country


@lru_cache(maxsize=1)
def _table() -> dict:
    try:
        with gzip.open(GEO_FILE, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"places": {}, "countries": {}}


def place(text: str | None) -> dict | None:
    """{"lat", "lon", "tz", "precision"} of a place text (the table, else the country's fallback place), or None."""
    if not text:
        return None
    t = _table()
    hit = t["places"].get(key(text))
    if hit:
        return {"lat": hit[0], "lon": hit[1], "tz": hit[2], "precision": hit[3]}
    _c, _r, country = split_place(text)
    hit = t["countries"].get(country or "")
    if hit:
        return {"lat": hit[0], "lon": hit[1], "tz": hit[2], "precision": "country"}
    return None


def venue_text(city: str | None, region: str | None, country: str | None) -> str | None:
    parts = [p for p in (city, region, country) if p]
    return ", ".join(parts) if parts else None


def km(a: dict, b: dict) -> float:
    la1, lo1, la2, lo2 = (math.radians(x) for x in (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


@lru_cache(maxsize=20000)
def utc_offset(tz: str | None, day: str) -> float:
    """Hours east of UTC of ``tz`` at noon of ``day`` (NaN when the zone is unknown or tzdata is missing)."""
    if not tz:
        return math.nan
    try:
        from zoneinfo import ZoneInfo

        dt = datetime.fromisoformat(day[:10] + "T12:00:00").replace(tzinfo=ZoneInfo(tz))
        off = dt.utcoffset()
        return off.total_seconds() / 3600.0 if off is not None else math.nan
    except Exception:
        return math.nan


def travel_values(base_text: str | None, venue: dict | None, day: str) -> list[float]:
    """[travel_lkm, tz_cross, tz_east] of one fighter for one bout (NaN where unknown)."""
    b = place(base_text)
    if b is None or venue is None:
        return [math.nan] * 3
    east = utc_offset(venue.get("tz"), day) - utc_offset(b.get("tz"), day)
    if not math.isnan(east):
        east = (east + 12.0) % 24.0 - 12.0
        east = 12.0 if east == -12.0 else east
    return [math.log1p(km(b, venue)), abs(east), east]
