"""Normalisation helpers shared by every source adapter.

Names, weight classes, countries and event types arrive in many spellings
("Light heavyweight", "UFC Light Heavyweight Title Bout", "{{flagicon|IRE}}",
"USA", "Las Vegas, Nevada, USA"...). These functions map them to canonical values.
They never invent data: unknown inputs return ``None``.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime

# --------------------------------------------------------------------------- names
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_DISAMBIG_RE = re.compile(r"\s*\((?:fighter|mixed martial artist|mma|wrestler|boxer|kickboxer|judoka|martial artist|born \d{4})\)\s*$", re.I)


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    # characters NFKD does not decompose
    return s.translate(str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ß": "ss", "ı": "i", "æ": "ae"}))


def normalize_name(name: str | None, drop_suffix: bool = True) -> str:
    """Canonical comparison key: lowercase ASCII, no punctuation, single spaces.

    >>> normalize_name("José Aldo Jr.")
    'jose aldo'
    >>> normalize_name("Waldo Cortes-Acosta")
    'waldo cortes acosta'
    """
    if not name:
        return ""
    s = _DISAMBIG_RE.sub("", name.strip())
    s = strip_accents(s).lower()
    s = s.replace("’", "'").replace("`", "'")
    s = re.sub(r"[\-‐–—_/.]", " ", s)
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    s = s.replace("'", "")
    parts = [p for p in s.split() if p]
    if drop_suffix and len(parts) > 2 and parts[-1] in _SUFFIXES:
        parts = parts[:-1]
    return " ".join(parts)


def name_tokens(name: str | None) -> list[str]:
    return normalize_name(name).split()


def last_name_key(name: str | None) -> str:
    toks = name_tokens(name)
    return toks[-1] if toks else ""


# ---------------------------------------------------------------------- divisions
DIVISIONS = [
    "Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight", "Lightweight",
    "Featherweight", "Bantamweight", "Flyweight",
    "Women's Featherweight", "Women's Bantamweight", "Women's Flyweight", "Women's Strawweight",
]
MEN_DIVISIONS = DIVISIONS[:8]
WOMEN_DIVISIONS = DIVISIONS[8:]
DIVISION_LIMIT_LBS = {
    "Heavyweight": 265, "Light Heavyweight": 205, "Middleweight": 185, "Welterweight": 170,
    "Lightweight": 155, "Featherweight": 145, "Bantamweight": 135, "Flyweight": 125,
    "Women's Featherweight": 145, "Women's Bantamweight": 135, "Women's Flyweight": 125, "Women's Strawweight": 115,
}
# ordering used for "adjacent division" (superfight) logic
DIVISION_INDEX = {d: i for i, d in enumerate(MEN_DIVISIONS)} | {d: i for i, d in enumerate(WOMEN_DIVISIONS)}
OTHER_WEIGHTS = {"Catch Weight", "Open Weight"}

_DIV_PATTERNS = [
    (r"women'?s?\s+featherweight", "Women's Featherweight"),
    (r"women'?s?\s+bantamweight", "Women's Bantamweight"),
    (r"women'?s?\s+flyweight", "Women's Flyweight"),
    (r"women'?s?\s+strawweight", "Women's Strawweight"),
    (r"\bw\.?\s*(?:bantamweight)", "Women's Bantamweight"),
    (r"\bw\.?\s*(?:flyweight)", "Women's Flyweight"),
    (r"\bw\.?\s*(?:strawweight)", "Women's Strawweight"),
    (r"\bw\.?\s*(?:featherweight)", "Women's Featherweight"),
    (r"light[\s\-]?heavyweight", "Light Heavyweight"),
    (r"super[\s\-]?heavyweight", "Heavyweight"),
    (r"heavyweight", "Heavyweight"),
    (r"middleweight", "Middleweight"),
    (r"welterweight", "Welterweight"),
    (r"lightweight", "Lightweight"),
    (r"featherweight", "Featherweight"),
    (r"bantamweight", "Bantamweight"),
    (r"flyweight", "Flyweight"),
    (r"strawweight", "Women's Strawweight"),   # the UFC only has a women's strawweight division
    (r"catch\s*weight", "Catch Weight"),
    (r"open\s*weight", "Open Weight"),
]


def canonical_division(text: str | None, womens_hint: bool | None = None) -> str | None:
    """Map any weight-class string to a canonical division (or Catch/Open Weight)."""
    if not text:
        return None
    t = strip_accents(text).lower().replace("’", "'")
    if re.search(r"pound[\s\-]?for[\s\-]?pound|p4p", t):
        return "Women's P4P" if "women" in t else "P4P"
    for pat, div in _DIV_PATTERNS:
        if re.search(pat, t):
            if womens_hint and div in MEN_DIVISIONS and f"Women's {div}" in DIVISIONS:
                return f"Women's {div}"
            return div
    return None


def is_womens_division(div: str | None) -> bool:
    return isinstance(div, str) and div.startswith("Women's")


def base_division(div: object) -> str:
    """Division name without "Women's " (the key of the weight tables); "" when there is none. A missing value read by
    pandas is NaN, a float that is true, so ``div or ""`` does not catch it."""
    return div.replace("Women's ", "") if isinstance(div, str) else ""


def parse_title_bout(weight_class_raw: str | None) -> tuple[bool, bool]:
    """(is_ufc_title_bout, is_interim). Tournament 'title' bouts (TUF, Road to UFC) and the symbolic "BMF" belt are not
    UFC titles."""
    if not weight_class_raw:
        return False, False
    t = weight_class_raw.lower()
    if "tournament" in t or "ultimate fighter" in t or "road to ufc" in t or re.search(r"\bbmf\b", t):
        return False, False
    is_title = ("title" in t or "championship" in t) and "ufc" in t
    return is_title, is_title and "interim" in t


# ---------------------------------------------------------------------- methods
def canonical_method(method_raw: str | None) -> str | None:
    if not method_raw:
        return None
    m = method_raw.strip().lower()
    if m.startswith("ko") or m.startswith("tko") or "doctor" in m:
        return "KO/TKO"
    if m.startswith("sub"):
        return "SUB"
    if "unanimous" in m:
        return "DEC_U"
    if "split" in m:
        return "DEC_S"
    if "majority" in m:
        return "DEC_M"
    if m.startswith("decision"):
        return "DEC_U"
    if m.startswith("dq") or "disqual" in m:
        return "DQ"
    if "overturn" in m:
        return "OVERTURNED"
    if "could not continue" in m:
        return "CNC"
    return "OTHER"


def parse_time_format(tf: str | None) -> int | None:
    """'5 Rnd (5-5-5-5-5)' -> 5, 'No Time Limit' -> None."""
    if not tf:
        return None
    m = re.match(r"\s*(\d+)\s*Rnd", tf)
    return int(m.group(1)) if m else None


def round_lengths(tf: str | None) -> list[int]:
    """Round lengths in minutes: '3 Rnd (5-5-5)' -> [5,5,5]; '1 Rnd + OT (12-3)' -> [12,3]."""
    if not tf:
        return []
    m = re.search(r"\(([\d\-]+)\)", tf)
    if not m:
        return []
    return [int(x) for x in m.group(1).split("-") if x.isdigit()]


def mmss_to_seconds(t: str | None) -> int | None:
    if not t:
        return None
    m = re.match(r"\s*(\d+):(\d{1,2})\s*$", str(t))
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def total_fight_seconds(round_: int | None, time_sec: int | None, time_format: str | None) -> int | None:
    if not round_ or time_sec is None:
        return None
    lengths = round_lengths(time_format)
    if not lengths:
        return (round_ - 1) * 300 + time_sec
    prior = sum(lengths[: round_ - 1]) * 60 if round_ - 1 <= len(lengths) else (round_ - 1) * 300
    return prior + time_sec


# ---------------------------------------------------------------------- countries
# Canonical = sovereign country (England/Scotland/Wales/N. Ireland -> United Kingdom).
_COUNTRY_ALIASES: dict[str, str] = {}


def _add(canonical: str, *aliases: str) -> None:
    _COUNTRY_ALIASES[canonical.lower()] = canonical
    for a in aliases:
        _COUNTRY_ALIASES[a.lower()] = canonical


_add("United States", "usa", "us", "u.s.", "u.s", "united states of america", "america")
_add("Brazil", "bra", "brasil")
_add("Russia", "rus", "russian federation")
_add("United Kingdom", "gbr", "uk", "u.k.", "great britain", "britain", "england", "eng", "scotland", "sco",
     "wales", "wal", "northern ireland", "nir")
_add("Ireland", "irl", "ire", "republic of ireland")
_add("Canada", "can")
_add("Mexico", "mex")
_add("Australia", "aus")
_add("New Zealand", "nzl", "nz")
_add("Japan", "jpn", "jap")
_add("South Korea", "kor", "korea", "republic of korea", "korea, south")
_add("China", "chn", "people's republic of china", "prc")
_add("Taiwan", "tpe", "twn", "chinese taipei")
_add("Philippines", "phi")
_add("Thailand", "tha")
_add("Indonesia", "ina", "idn")
_add("Singapore", "sgp", "sin")
_add("India", "ind")
_add("Georgia", "geo")
_add("Armenia", "arm")
_add("Azerbaijan", "aze")
_add("Kazakhstan", "kaz")
_add("Kyrgyzstan", "kgz")
_add("Uzbekistan", "uzb")
_add("Tajikistan", "tjk")
_add("Turkmenistan", "tkm")
_add("Mongolia", "mgl", "mng")
_add("Ukraine", "ukr")
_add("Belarus", "blr")
_add("Moldova", "mda", "mld")
_add("Lithuania", "ltu", "lit")
_add("Latvia", "lat", "lva")
_add("Estonia", "est")
_add("Poland", "pol")
_add("Czech Republic", "cze", "czechia")
_add("Slovakia", "svk")
_add("Hungary", "hun")
_add("Romania", "rou", "rom")
_add("Bulgaria", "bul", "bgr")
_add("Serbia", "srb", "ser")
_add("Croatia", "cro", "hrv")
_add("Bosnia and Herzegovina", "bih", "bosnia")
_add("Slovenia", "slo", "svn")
_add("Montenegro", "mne")
_add("North Macedonia", "mkd", "macedonia")
_add("Albania", "alb")
_add("Kosovo", "kos", "xkx")
_add("Greece", "gre", "grc")
_add("Cyprus", "cyp")
_add("Turkey", "tur", "türkiye", "turkiye")
_add("Germany", "ger", "deu")
_add("Austria", "aut")
_add("Switzerland", "sui", "che", "swi")
_add("France", "fra")
_add("Belgium", "bel")
_add("Netherlands", "ned", "nld", "holland", "the netherlands")
_add("Luxembourg", "lux")
_add("Denmark", "den", "dnk")
_add("Sweden", "swe")
_add("Norway", "nor")
_add("Finland", "fin")
_add("Iceland", "isl")
_add("Spain", "esp")
_add("Portugal", "por", "prt")
_add("Italy", "ita")
_add("Malta", "mlt")
_add("Israel", "isr")
_add("Lebanon", "lbn", "lib")
_add("Jordan", "jor")
_add("Iraq", "irq")
_add("Iran", "iri", "irn")
_add("Syria", "syr")
_add("Palestine", "ple", "pse")
_add("Saudi Arabia", "ksa", "sau")
_add("United Arab Emirates", "uae", "are")
_add("Qatar", "qat")
_add("Bahrain", "brn", "bhr")
_add("Kuwait", "kuw", "kwt")
_add("Oman", "oma", "omn")
_add("Egypt", "egy")
_add("Morocco", "mar")
_add("Algeria", "alg", "dza")
_add("Tunisia", "tun")
_add("Libya", "lba", "lby")
_add("Nigeria", "ngr", "nga")
_add("Cameroon", "cmr")
_add("Ghana", "gha")
_add("Senegal", "sen")
_add("Ivory Coast", "civ", "côte d'ivoire", "cote d'ivoire")
_add("DR Congo", "cod", "democratic republic of the congo", "congo, dr", "dr congo", "drc")
_add("Republic of the Congo", "cgo", "cog", "congo")
_add("Angola", "ang", "ago")
_add("South Africa", "rsa", "zaf")
_add("Zimbabwe", "zim", "zwe")
_add("Kenya", "ken")
_add("Uganda", "uga")
_add("Ethiopia", "eth")
_add("Somalia", "som")
_add("Tanzania", "tan", "tza")
_add("Rwanda", "rwa")
_add("Gabon", "gab")
_add("Argentina", "arg")
_add("Chile", "chi", "chl")
_add("Peru", "per")
_add("Colombia", "col")
_add("Venezuela", "ven")
_add("Ecuador", "ecu")
_add("Bolivia", "bol")
_add("Paraguay", "par", "pry")
_add("Uruguay", "uru", "ury")
_add("Panama", "pan")
_add("Costa Rica", "crc", "cri")
_add("Guatemala", "gua", "gtm")
_add("Honduras", "hon", "hnd")
_add("El Salvador", "esa", "slv")
_add("Nicaragua", "nca", "nic")
_add("Cuba", "cub")
_add("Dominican Republic", "dom")
_add("Puerto Rico", "pur", "pri")
_add("Jamaica", "jam")
_add("Haiti", "hai", "hti")
_add("Trinidad and Tobago", "tto", "tri")
_add("Suriname", "sur")
_add("Guyana", "guy")
_add("Belize", "blz")
_add("Afghanistan", "afg")
_add("Pakistan", "pak")
_add("Bangladesh", "ban", "bgd")
_add("Nepal", "nep", "npl")
_add("Sri Lanka", "sri", "lka")
_add("Vietnam", "vie", "vnm", "viet nam")
_add("Malaysia", "mas", "mys")
_add("Myanmar", "mya", "mmr", "burma")
_add("Cambodia", "cam", "khm")
_add("Hong Kong", "hkg")
_add("Macau", "mac")
_add("Samoa", "sam", "wsm")
_add("Tonga", "tga", "ton")
_add("Fiji", "fij", "fji")
_add("Guam", "gum")
_add("Papua New Guinea", "png")
# Regions that some sources list instead of the sovereign country:
_COUNTRY_ALIASES["chechnya"] = "Russia"
_COUNTRY_ALIASES["dagestan"] = "Russia"
_COUNTRY_ALIASES["soviet union"] = "Russia"
_COUNTRY_ALIASES["ussr"] = "Russia"
_COUNTRY_ALIASES["yugoslavia"] = "Serbia"

COUNTRY_NAMES = sorted(set(_COUNTRY_ALIASES.values()))

# US states / Canadian provinces appear as the 2nd location component on UFCStats.
_US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware", "florida",
    "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska",
    "nevada", "new hampshire", "new jersey", "new mexico", "new york", "north carolina", "north dakota", "ohio",
    "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota", "tennessee", "texas",
    "utah", "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming", "district of columbia",
    "washington, d.c.", "d.c.",
}


def canonical_country(text: str | None) -> str | None:
    """Map a country name / IOC / FIFA / ISO-3 code (as used by flag templates) to a canonical country."""
    if not text:
        return None
    t = strip_accents(str(text)).strip().strip(".").lower()
    t = re.sub(r"\s+", " ", t)
    if t in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[t]
    t2 = re.sub(r"^the ", "", t)
    if t2 in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[t2]
    return None


def parse_location(location: str | None) -> dict[str, str | None]:
    """'Las Vegas, Nevada, USA' -> city/region/country (country canonical)."""
    out = {"city": None, "region": None, "country": None}
    if not location:
        return out
    parts = [p.strip() for p in re.split(r",", location) if p.strip()]
    if not parts:
        return out
    country = canonical_country(parts[-1])
    if country is None and parts[-1].lower() in _US_STATES:
        country = "United States"
        out["region"] = parts[-1]
        out["city"] = parts[0] if len(parts) > 1 else None
        out["country"] = country
        return out
    if country is None:
        # e.g. 'U.S.' or wiki-markup leftovers; try every component from the right
        for p in reversed(parts):
            c = canonical_country(p)
            if c:
                country = c
                break
            if p.lower() in _US_STATES:
                country = "United States"
                break
    out["country"] = country
    out["city"] = parts[0]
    if len(parts) >= 3:
        out["region"] = parts[1]
    return out


# ---------------------------------------------------------------------- events
_NUMBERED_RE = re.compile(r"^\s*UFC\s+(\d{1,4})\b", re.I)
_FN_NUMBER_RE = re.compile(r"Fight Night\s+(\d{1,4})\b", re.I)


def event_type(name: str | None) -> str:
    """numbered | fight_night | tuf_finale | special | other. Uses only the event *brand*, never the headliner names."""
    if not name:
        return "special"
    if _NUMBERED_RE.match(name):
        return "numbered"
    low = name.lower()
    if "road to ufc" in low or "contender series" in low:
        return "other"          # developmental shows - not UFC cards with a UFC-booked main event
    if low.startswith("noche ufc"):
        return "fight_night"
    if "ultimate fighter" in low or low.startswith("tuf"):
        return "tuf_finale"
    if ("fight night" in low or re.search(r"\bufc on (espn|abc|fox|fx|fuel|versus|spike|cbs|paramount)", low)
            or low.startswith("ufc live") or low.startswith("ufc fight night")):
        return "fight_night"
    return "special"


def event_number(name: str | None) -> int | None:
    if not name:
        return None
    m = _NUMBERED_RE.match(name)
    return int(m.group(1)) if m else None


def fight_night_number(name: str | None) -> int | None:
    if not name:
        return None
    m = _FN_NUMBER_RE.search(name)
    return int(m.group(1)) if m else None


def strip_headliners(name: str | None) -> str:
    """'UFC 334: Gane vs. Hokit' -> 'UFC 334'. Used to make sure features never see headliner names."""
    if not name:
        return ""
    return re.split(r":\s*", name, maxsplit=1)[0].strip()


def headliners_from_event_name(name: str | None) -> tuple[str, str] | None:
    """'UFC 334: Gane vs. Hokit' -> ('Gane', 'Hokit'). Only used to read *announced* main events."""
    if not name or ":" not in name:
        return None
    tail = name.split(":", 1)[1].strip()
    m = re.match(r"(.+?)\s+vs\.?\s+(.+?)(?:\s+\d+)?\s*$", tail, re.I)
    if not m:
        return None
    a, b = m.group(1).strip(), m.group(2).strip()
    if "team" in a.lower() or "team" in b.lower():
        return None
    return a, b


# ---------------------------------------------------------------------- dates
def parse_date(text: str | None) -> str | None:
    """Parse many date formats to 'YYYY-MM-DD'. Returns None when unparseable (never guesses)."""
    if not text:
        return None
    s = str(text).strip()
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%b. %d, %Y", "%d %B %Y", "%Y-%m-%dT%H:%MZ",
                "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    try:
        from dateutil import parser as _p

        return _p.parse(s, fuzzy=False).date().isoformat()
    except (ValueError, OverflowError, ImportError):
        return None


def to_date(d: str | date | datetime | None) -> date | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    p = parse_date(d)
    return date.fromisoformat(p) if p else None


def parse_height_inches(text: str | None) -> float | None:
    """'5\\' 11"' -> 71.0"""
    if not text:
        return None
    m = re.match(r"\s*(\d+)'\s*(\d+)?", str(text))
    if not m:
        return None
    return float(int(m.group(1)) * 12 + int(m.group(2) or 0))


def parse_inches(text: str | None) -> float | None:
    if not text:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(text))
    return float(m.group(1)) if m else None


def parse_landed_of(text: str | None) -> tuple[int | None, int | None]:
    """'20 of 47' -> (20, 47)."""
    if not text:
        return None, None
    m = re.match(r"\s*(\d+)\s+of\s+(\d+)", str(text))
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


# ---------------------------------------------------------------------- regions (for "regional draw" features)
_REGIONS: dict[str, list[str]] = {
    "North America": ["United States", "Canada", "Puerto Rico", "Guam"],
    "Latin America": ["Mexico", "Brazil", "Argentina", "Chile", "Peru", "Colombia", "Venezuela", "Ecuador", "Bolivia",
                      "Paraguay", "Uruguay", "Panama", "Costa Rica", "Guatemala", "Honduras", "El Salvador", "Nicaragua",
                      "Cuba", "Dominican Republic", "Jamaica", "Haiti", "Trinidad and Tobago", "Suriname", "Guyana", "Belize"],
    "Europe": ["United Kingdom", "Ireland", "France", "Germany", "Netherlands", "Belgium", "Luxembourg", "Switzerland", "Austria",
               "Italy", "Spain", "Portugal", "Malta", "Denmark", "Sweden", "Norway", "Finland", "Iceland", "Poland",
               "Czech Republic", "Slovakia", "Hungary", "Romania", "Bulgaria", "Serbia", "Croatia", "Bosnia and Herzegovina",
               "Slovenia", "Montenegro", "North Macedonia", "Albania", "Kosovo", "Greece", "Cyprus", "Lithuania", "Latvia",
               "Estonia", "Ukraine", "Belarus", "Moldova"],
    "CIS & Caucasus": ["Russia", "Georgia", "Armenia", "Azerbaijan", "Kazakhstan", "Kyrgyzstan", "Uzbekistan", "Tajikistan",
                       "Turkmenistan"],
    "Middle East & North Africa": ["United Arab Emirates", "Saudi Arabia", "Qatar", "Bahrain", "Kuwait", "Oman", "Jordan",
                                   "Lebanon", "Iraq", "Iran", "Syria", "Palestine", "Israel", "Turkey", "Egypt", "Morocco",
                                   "Algeria", "Tunisia", "Libya"],
    "Africa": ["Nigeria", "Cameroon", "Ghana", "Senegal", "Ivory Coast", "DR Congo", "Republic of the Congo", "Angola",
               "South Africa", "Zimbabwe", "Kenya", "Uganda", "Ethiopia", "Somalia", "Tanzania", "Rwanda", "Gabon"],
    "Asia": ["China", "Japan", "South Korea", "Taiwan", "Hong Kong", "Macau", "Mongolia", "Philippines", "Thailand",
             "Indonesia", "Singapore", "Malaysia", "Vietnam", "Myanmar", "Cambodia", "India", "Pakistan", "Bangladesh",
             "Nepal", "Sri Lanka", "Afghanistan"],
    "Oceania": ["Australia", "New Zealand", "Samoa", "Tonga", "Fiji", "Papua New Guinea"],
}
COUNTRY_REGION = {c: r for r, cs in _REGIONS.items() for c in cs}


def country_region(country: str | None) -> str | None:
    return COUNTRY_REGION.get(country) if country else None
