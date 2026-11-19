"""Build ``ufcpredictor/seed/geo_places.json.gz``: offline coordinates and time zones of the fighters' training bases
and the venues (KnockoutCast 5.0 test #16, ``ufcpredictor/travel.py``).

Source: GeoNames (https://www.geonames.org, CC BY 4.0) through the ``geonamescache`` package's ``cities1000`` file
(every place with at least 1,000 people: name, alternate names, country, first-level division, coordinates, IANA
time zone). It is a build-time tool only - nothing is fetched and the package is not a run-time dependency:

    pip install geonamescache
    python scripts/build_geo_places.py [geonamescache data dir]

Every place text in the database (``fighter_bases.base_raw``, ``nac_weighins.hometown``, the events' city / region /
country) is resolved to the most populous GeoNames place of that name in that country (US: also in that state);
when the city is not found, its region; else the text is left to the per-country fallback (the country's most
populous place), which is also written for every country.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ufcpredictor import db, travel  # noqa: E402
from ufcpredictor.ingest.normalize import canonical_country, strip_accents  # noqa: E402


def _n(s: str) -> str:
    t = " ".join(strip_accents(s or "").lower().replace(".", " ").replace("-", " ").replace("'", "").split())
    return "saint " + t[3:] if t.startswith("st ") else t


def main(data_dir: str | None = None) -> None:
    if data_dir is None:
        import geonamescache

        data_dir = str(Path(geonamescache.__file__).parent / "data")
    cities = json.load(open(Path(data_dir) / "cities1000.json", encoding="utf-8"))
    countries = json.load(open(Path(data_dir) / "countries.json", encoding="utf-8"))
    canon: dict[str, str] = {}
    for cc, c in countries.items():
        nm = canonical_country(c["name"]) or c["name"]
        canon.setdefault(nm, cc)
    idx: dict[tuple[str, str], list[dict]] = defaultdict(list)
    best: dict[str, dict] = {}
    for c in cities.values():
        cc = c["countrycode"]
        names = {_n(c["name"])} | {_n(a) for a in c.get("alternatenames", []) if a.isascii() or strip_accents(a).isascii()}
        for nm in names:
            if nm:
                idx[(cc, nm)].append(c)
        if cc not in best or c["population"] > best[cc]["population"]:
            best[cc] = c

    def resolve(text: str):
        city, region, country = travel.split_place(text)
        cc = canon.get(country or "")
        if cc is None:
            return None
        state = None
        if cc == "US" and region:
            state = region.upper() if region.upper() in travel.US_STATES else travel._STATE_NAMES.get(region.lower())
        for nm, prec in ((city, "city"), (region, "region")):
            if not nm:
                continue
            cand = idx.get((cc, _n(nm)), [])
            if state and prec == "city":
                cand = [c for c in cand if c.get("admin1code") == state] or cand
            if cand:
                c = max(cand, key=lambda c: c["population"])
                return [round(c["latitude"], 4), round(c["longitude"], 4), c["timezone"], prec]
        return None

    texts: set[str] = set()
    for q in ("SELECT DISTINCT base_raw AS t FROM fighter_bases WHERE base_raw IS NOT NULL",
              "SELECT DISTINCT hometown AS t FROM nac_weighins WHERE hometown IS NOT NULL"):
        try:
            texts |= {r["t"] for r in db.query(q)}
        except Exception:
            pass
    for r in db.query("SELECT DISTINCT city, region, country FROM events"):
        t = travel.venue_text(r["city"], r["region"], r["country"])
        if t:
            texts.add(t)
    places, stats = {}, defaultdict(int)
    for t in sorted(texts):
        hit = resolve(t)
        stats[hit[3] if hit else "unresolved"] += 1
        if hit:
            places[travel.key(t)] = hit
    fallback = {nm: [round(best[cc]["latitude"], 4), round(best[cc]["longitude"], 4), best[cc]["timezone"]]
                for nm, cc in canon.items() if cc in best}
    out = {"source": "GeoNames cities1000 via geonamescache (CC BY 4.0)", "places": places, "countries": fallback}
    with gzip.open(travel.GEO_FILE, "wt", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"), sort_keys=True)
    print(f"{len(texts)} texts: {dict(stats)}; {len(fallback)} country fallbacks -> {travel.GEO_FILE}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
