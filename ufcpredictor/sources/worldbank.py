"""World Bank open data API - country populations (indicator ``SP.POP.TOTL``).

Used only by the stats explorer (``insights_deep.geography``) for "UFC fighters per million
inhabitants". One request returns the most recent non-empty population value of every country::

    https://api.worldbank.org/v2/country/all/indicator/SP.POP.TOTL?format=json&per_page=400&mrnev=1

The response is cached by the shared :class:`~ufcpredictor.http.HttpClient` for 30 days (population
figures change once a year), so the API is contacted at most once a month; when it cannot be reached
the stale cached copy is used, and without any copy the caller simply leaves the per-capita column
empty. Licence: World Bank data is published under CC BY 4.0.
"""
from __future__ import annotations

from typing import Any

from ..http import HttpClient
from ..ingest.normalize import canonical_country
from ..logging_setup import get_logger

log = get_logger("sources.worldbank")

SOURCE = "worldbank"
POPULATION_URL = "https://api.worldbank.org/v2/country/all/indicator/SP.POP.TOTL"
CACHE_TTL = 30 * 24 * 3600.0
ATTRIBUTION = "World Bank, World Development Indicators: Population, total (SP.POP.TOTL), CC BY 4.0"

# World Bank names that the generic country normaliser does not know
_WB_ALIASES = {
    "Egypt, Arab Rep.": "Egypt", "West Bank and Gaza": "Palestine", "Korea, Rep.": "South Korea",
    "Venezuela, RB": "Venezuela", "Slovak Republic": "Slovakia", "Iran, Islamic Rep.": "Iran",
    "Kyrgyz Republic": "Kyrgyzstan", "Hong Kong SAR, China": "Hong Kong", "Macao SAR, China": "Macau",
    "Congo, Dem. Rep.": "DR Congo", "Congo, Rep.": "Republic of the Congo", "Turkiye": "Turkey",
    "Russian Federation": "Russia", "Czechia": "Czech Republic", "Viet Nam": "Vietnam",
    "Cote d'Ivoire": "Ivory Coast", "Syrian Arab Republic": "Syria", "Lao PDR": "Laos",
    "Yemen, Rep.": "Yemen", "Gambia, The": "Gambia", "Bahamas, The": "Bahamas",
}


def parse_population(payload: Any) -> dict[str, dict]:
    """``[meta, rows]`` -> ``{canonical country: {"population", "year", "iso3", "wb_name"}}``.

    Aggregates (regions, income groups) do not map to a country and are dropped.
    """
    if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
        return {}
    out: dict[str, dict] = {}
    for row in payload[1]:
        if not isinstance(row, dict) or row.get("value") in (None, ""):
            continue
        name = str((row.get("country") or {}).get("value") or "")
        iso3 = str(row.get("countryiso3code") or "")
        country = _WB_ALIASES.get(name) or canonical_country(name)
        if country is None:
            continue
        try:
            pop = int(row["value"])
        except (TypeError, ValueError):
            continue
        if pop <= 0 or country in out:
            continue
        out[country] = {"population": pop, "year": str(row.get("date") or ""), "iso3": iso3 or None, "wb_name": name}
    return out


def load_population(http: HttpClient | None = None) -> dict[str, dict]:
    """Latest population per canonical country (cached 30 days). Raises on network/parse failure."""
    http = http or HttpClient(SOURCE, min_interval=1.0)
    res = http.get(POPULATION_URL, params={"format": "json", "per_page": 400, "mrnev": 1}, cache_ttl=CACHE_TTL,
                   check_challenge=False)
    data = parse_population(res.json())
    if not data:
        raise ValueError("World Bank population response contained no country values")
    log.info("worldbank: population for %d countries (%s)", len(data), "cache" if res.from_cache else "fresh")
    return data
