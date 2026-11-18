"""Point-in-time features from Wikidata and the multi-language pageviews (shared by CardCast, MatchCast and later
CrownCast / BonusCast).

* :class:`IntlPopularity` - monthly views of each fighter's articles in every language read
  (``fighter_pageviews``: English + ``sources.wikidata.PV_LANGS``). Only full calendar months before the cutoff
  month are used, exactly like the English-only :class:`~ufcpredictor.features.context.Popularity`, with the same
  coverage gate (features stay NaN until >= 95% of the articles have been downloaded) and the same as-of rule for
  which fighters were looked up.
* :class:`GeoTies` - birthplace / residence / citizenship countries (Wikidata) and a hand-made **regional affinity**
  table: which fighter countries draw at an event held in a given country (Caucasus & Central Asia at Abu Dhabi,
  Baku, Doha, Riyadh; Australia / New Zealand / the Pacific at Perth, Sydney, Auckland; Brazil at Rio / Sao Paulo;
  Mexico and Spanish-speaking America at Mexico City; UK & Ireland at London, Manchester, Dublin; France and the
  francophone world at Paris ...). Whether Wikidata knows a fighter's birthplace depends on how notable they became
  *later*, so Wikidata countries are only used for fighters who were already notable at the cutoff by Wikipedia's own
  MMA notability rule (three fights in a top promotion: :func:`notable_at` - three UFC bouts before the cutoff, or
  ranked / champion). The stored nationality counts for everyone, as in the existing host-country feature.
"""
from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict

import numpy as np

from .. import db

# Wikipedia language editions read for each host country (English-speaking hosts: none -> "local" views = 0)
HOST_LANGS: dict[str, tuple[str, ...]] = {
    "Brazil": ("pt",), "Portugal": ("pt",), "Mexico": ("es",), "Argentina": ("es",), "Chile": ("es",),
    "Uruguay": ("es",), "Peru": ("es",), "Colombia": ("es",), "Spain": ("es",), "France": ("fr",),
    "Germany": ("de",), "Austria": ("de",), "Switzerland": ("de", "fr"), "Poland": ("pl",), "Japan": ("ja",),
    "South Korea": ("ko",), "China": ("zh",), "Macau": ("zh",), "Singapore": ("zh",), "Russia": ("ru",),
    "Kazakhstan": ("kk", "ru"), "Azerbaijan": ("az", "ru"), "Georgia": ("ka",), "United Arab Emirates": ("ar", "ru"),
    "Qatar": ("ar", "ru"), "Saudi Arabia": ("ar", "ru"), "Bahrain": ("ar", "ru"), "Kuwait": ("ar", "ru"),
    "Italy": ("it",), "Czech Republic": ("cs",), "Ukraine": ("uk",), "Canada": ("fr",),
}

_CIS = ["Russia", "Georgia", "Armenia", "Azerbaijan", "Kazakhstan", "Kyrgyzstan", "Uzbekistan", "Tajikistan", "Turkmenistan"]
_ARAB = ["United Arab Emirates", "Saudi Arabia", "Qatar", "Bahrain", "Kuwait", "Oman", "Jordan", "Lebanon", "Iraq", "Syria",
         "Palestine", "Egypt", "Morocco", "Algeria", "Tunisia", "Libya"]
_HISPANIC_AMERICAS = ["Mexico", "Argentina", "Chile", "Peru", "Colombia", "Venezuela", "Ecuador", "Bolivia", "Paraguay",
                      "Uruguay", "Panama", "Costa Rica", "Guatemala", "Honduras", "El Salvador", "Nicaragua", "Cuba",
                      "Dominican Republic", "Puerto Rico"]
_FRANCOPHONE = ["France", "Belgium", "Switzerland", "Luxembourg", "Cameroon", "Senegal", "Ivory Coast", "DR Congo",
                "Republic of the Congo", "Gabon", "Morocco", "Algeria", "Tunisia", "Haiti"]
_BALKANS = ["Croatia", "Serbia", "Bosnia and Herzegovina", "Slovenia", "Montenegro", "North Macedonia", "Albania", "Kosovo"]
_NORDIC_BENELUX = ["Sweden", "Norway", "Denmark", "Finland", "Iceland", "Netherlands", "Belgium", "Luxembourg"]
_SE_ASIA = ["Philippines", "Indonesia", "Thailand", "Malaysia", "Singapore", "Vietnam", "Myanmar", "Cambodia"]
# (fighter countries, event countries): a fighter from the first list has a regional tie to events in the second
AFFINITY_GROUPS: list[tuple[str, list[str], list[str]]] = [
    ("Caucasus & Central Asia", _CIS, ["United Arab Emirates", "Qatar", "Saudi Arabia", "Bahrain", "Kuwait", "Azerbaijan",
                                       "Kazakhstan", "Uzbekistan", "Russia", "Georgia", "Armenia"]),
    ("Arab world", _ARAB, ["United Arab Emirates", "Qatar", "Saudi Arabia", "Bahrain", "Kuwait", "Jordan", "Egypt"]),
    ("Australia, New Zealand & Pacific", ["Australia", "New Zealand", "Samoa", "Tonga", "Fiji", "Papua New Guinea"],
     ["Australia", "New Zealand"]),
    ("Brazil & Portugal", ["Brazil", "Portugal"], ["Brazil", "Portugal"]),
    ("Mexico & Spanish-speaking America", _HISPANIC_AMERICAS,
     ["Mexico", "Argentina", "Chile", "Uruguay", "Peru", "Colombia", "Panama", "Puerto Rico"]),
    ("Spain & Spanish-speaking America", ["Spain"] + _HISPANIC_AMERICAS, ["Spain"]),
    ("UK & Ireland", ["United Kingdom", "Ireland"], ["United Kingdom", "Ireland"]),
    ("France & francophone", _FRANCOPHONE, ["France", "Belgium", "Switzerland"]),
    ("German-speaking", ["Germany", "Austria", "Switzerland"], ["Germany", "Austria", "Switzerland"]),
    ("Nordics & Benelux", _NORDIC_BENELUX, ["Sweden", "Denmark", "Norway", "Finland", "Netherlands", "Belgium"]),
    ("Poland", ["Poland"], ["Poland"]),
    ("Czechia & Slovakia", ["Czech Republic", "Slovakia"], ["Czech Republic", "Slovakia"]),
    ("Balkans", _BALKANS, _BALKANS),
    ("Greater China", ["China", "Hong Kong", "Macau", "Taiwan"], ["China", "Macau", "Hong Kong", "Singapore"]),
    ("Japan", ["Japan"], ["Japan"]),
    ("Korea", ["South Korea"], ["South Korea"]),
    ("Southeast Asia", _SE_ASIA, ["Singapore", "Philippines", "Thailand", "Indonesia", "Malaysia"]),
    ("Canada", ["Canada"], ["Canada"]),
    ("Italy", ["Italy"], ["Italy"]),
]
AFFINITY: dict[str, set[str]] = defaultdict(set)      # event country -> fighter countries with a regional tie
for _name, _fighters, _events in AFFINITY_GROUPS:
    for _e in _events:
        AFFINITY[_e].update(_fighters)
for _e in list(AFFINITY):
    AFFINITY[_e].add(_e)


def affinity(event_country: str | None) -> set[str]:
    """Fighter countries with a regional tie to an event held in ``event_country`` (always includes the country)."""
    if not event_country:
        return set()
    return AFFINITY.get(event_country, {event_country})


NOTABLE_UFC_BOUTS = 3       # WP:NMMA - three fights for a top-tier promotion


def notable_at(n_fights: float | None, ranked_or_champion: bool = False) -> float:
    """1.0 when a fighter was notable enough for a Wikipedia article at the cutoff (point-in-time proxy), else 0.0."""
    try:
        n = float(n_fights)
    except (TypeError, ValueError):
        n = 0.0
    return 1.0 if ranked_or_champion or (not math.isnan(n) and n >= NOTABLE_UFC_BOUTS) else 0.0


class IntlPopularity:
    """Monthly views per fighter: English, all other read languages summed, and per language (for "local")."""

    MIN_COVERAGE = 0.95
    FIRST_MONTH = "2015-07"
    LOOKUP_SINCE = "2014-01-01"

    def __init__(self):
        self.en: dict[str, tuple[list[str], np.ndarray]] = {}
        self.lang: dict[tuple[str, str], tuple[list[str], np.ndarray]] = {}
        self.intl: dict[str, tuple[list[str], np.ndarray]] = {}
        self.first_en: dict[str, str] = {}
        try:
            rows = db.query("SELECT fighter_id, lang, month, views FROM fighter_pageviews ORDER BY fighter_id, lang, month")
            checked = {r["fighter_id"] for r in db.query("SELECT fighter_id FROM wiki_titles")}
            en_titles = {r["fighter_id"] for r in db.query("SELECT fighter_id FROM wiki_titles WHERE wiki_title IS NOT NULL")}
            n_en = len({r["wiki_title"] for r in db.query("SELECT wiki_title FROM wiki_titles WHERE wiki_title IS NOT NULL")})
            en_done = db.query("SELECT COUNT(*) n FROM pageviews_fetch WHERE status IN ('ok','missing')")[0]["n"]
            from ..sources.wikidata import pageview_titles

            n_int = len(pageview_titles())
            int_done = db.query("SELECT COUNT(*) n FROM wiki_pageviews_fetch WHERE status IN ('ok','missing')")[0]["n"]
        except Exception:          # tables missing in an old database
            rows, checked, en_titles, n_en, en_done, n_int, int_done = [], set(), set(), 0, 0, 0, 0
        self.checked = checked
        self.en_titles = en_titles
        self.coverage_en = en_done / n_en if n_en else 0.0
        self.coverage_intl = int_done / n_int if n_int else 0.0
        self.enabled_en = n_en > 0 and self.coverage_en >= self.MIN_COVERAGE
        self.enabled = self.enabled_en and n_int > 0 and self.coverage_intl >= self.MIN_COVERAGE
        acc: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
        for r in rows:
            acc[(r["fighter_id"], r["lang"])].append((r["month"], int(r["views"])))
        intl_acc: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for (f, lang), vals in acc.items():
            months = [m for m, _ in vals]
            arr = np.array([v for _, v in vals], dtype=float)
            if lang == "en":
                self.en[f] = (months, arr)
                pos = [m for m, v in vals if v > 0]
                if pos:
                    self.first_en[f] = pos[0]
            else:
                self.lang[(f, lang)] = (months, arr)
                for m, v in vals:
                    intl_acc[f][m] += v
        for f, d in intl_acc.items():
            ms = sorted(d)
            self.intl[f] = (ms, np.array([d[m] for m in ms], dtype=float))

    @staticmethod
    def _mean3(ser, cut_month: str) -> float:
        """Mean monthly views over the 3 calendar months before the cutoff month (missing months count as 0)."""
        if ser is None:
            return 0.0
        months, views = ser
        y, m = int(cut_month[:4]), int(cut_month[5:7])
        want = []
        for _ in range(3):
            m -= 1
            if m == 0:
                y, m = y - 1, 12
            want.append(f"{y:04d}-{m:02d}")
        tot = 0.0
        for w in want:
            i = bisect.bisect_left(months, w)
            if i < len(months) and months[i] == w:
                tot += views[i]
        return tot / 3.0

    def article_existed(self, f: str, cutoff: str) -> float:
        """1/0 = the fighter's English article had views before the cutoff month; NaN when that cannot be told."""
        cut = cutoff[:7]
        if not self.enabled_en or cut <= "2015-08" or f not in self.checked:
            return math.nan
        if f not in self.en_titles:
            return 0.0
        first = self.first_en.get(f)
        return 1.0 if first is not None and first < cut else 0.0

    def features(self, f: str, cutoff: str, last_bout_date: str | None, host_langs: tuple[str, ...] = ()
                 ) -> tuple[float, float, float]:
        """(log1p all-language views, log1p non-English views, log1p host-language views) - 3 full months before the
        cutoff month; NaN when unknown (gate off, cutoff before Oct 2015, fighter not looked up as of the cutoff)."""
        nan = (math.nan, math.nan, math.nan)
        cut = cutoff[:7]
        if not self.enabled or cut <= "2015-09" or f not in self.checked:
            return nan
        if not isinstance(last_bout_date, str) or last_bout_date < self.LOOKUP_SINCE or last_bout_date >= cutoff:
            return nan
        en = self._mean3(self.en.get(f), cut)
        intl = self._mean3(self.intl.get(f), cut)
        local = sum(self._mean3(self.lang.get((f, lg)), cut) for lg in host_langs)
        return math.log1p(en + intl), math.log1p(intl), math.log1p(local)

    def monthly(self, f: str) -> list[dict]:
        """All-language monthly views of a fighter (for pages / other models)."""
        out: dict[str, float] = defaultdict(float)
        for ser in [self.en.get(f), self.intl.get(f)]:
            if ser:
                for m, v in zip(*ser):
                    out[m] += v
        return [{"month": m, "views": int(v)} for m, v in sorted(out.items())]


class GeoTies:
    """Wikidata countries per fighter: birth country, residence countries, citizenships, country for sport."""

    def __init__(self):
        self.birth: dict[str, str] = {}
        self.others: dict[str, set[str]] = defaultdict(set)
        try:
            places = {r["qid"]: r["country"] for r in db.query("SELECT qid, country FROM wikidata_places")}
            countries = {r["qid"]: r["name"] for r in db.query("SELECT qid, name FROM wikidata_countries")}
            rows = db.query("SELECT fighter_id, birth_place_qid, residence_qids, citizenship_qids, sport_country_qid "
                            "FROM wikidata_fighters WHERE qid IS NOT NULL")
        except Exception:
            places, countries, rows = {}, {}, []
        for r in rows:
            f = r["fighter_id"]
            b = places.get(r["birth_place_qid"]) or countries.get(r["birth_place_qid"])
            if b:
                self.birth[f] = b
            for q in json.loads(r["residence_qids"] or "[]"):
                c = places.get(q) or countries.get(q)
                if c:
                    self.others[f].add(c)
            for q in json.loads(r["citizenship_qids"] or "[]") + ([r["sport_country_qid"]] if r["sport_country_qid"] else []):
                c = countries.get(q)
                if c:
                    self.others[f].add(c)
        self.available = bool(rows)

    def countries(self, f: str, nationality: str | None = None) -> set[str]:
        out = set(self.others.get(f, ()))
        if f in self.birth:
            out.add(self.birth[f])
        if isinstance(nationality, str) and nationality:
            out.add(nationality)
        return out

    def ties(self, f: str, event_country: str | None, nationality: str | None, notable: float
             ) -> tuple[float, float]:
        """(Wikidata tie to the host country itself: born / resident / citizen there; regional affinity tie: the stored
        nationality or, for a fighter notable at the cutoff, any Wikidata country in ``affinity(event_country)``).

        The stored nationality is used as the existing host-country feature uses it (unknown = 0). Wikidata countries
        count only for fighters notable at the cutoff (``notable`` = 1, see :func:`notable_at`); NaN leaves the
        Wikidata tie unknown and the affinity tie nationality-only."""
        if not event_country:
            return math.nan, math.nan
        aff = affinity(event_country)
        nat_tie = float(isinstance(nationality, str) and nationality in aff)
        gate_unknown = isinstance(notable, float) and math.isnan(notable)
        if not self.available or gate_unknown:
            return math.nan, nat_tie
        if notable < 0.5:
            return 0.0, nat_tie
        wd = set(self.others.get(f, ())) | ({self.birth[f]} if f in self.birth else set())
        return float(event_country in wd), float(bool(nat_tie) or bool(wd & aff))
