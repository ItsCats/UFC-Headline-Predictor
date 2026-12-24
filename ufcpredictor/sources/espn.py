"""ESPN source adapter (public JSON APIs, no key).

Endpoints used
--------------
* ``site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard``
    - ``?dates=YYYY``               -> ``leagues[0].calendar`` *and* ``events[]`` for the whole year
    - ``?dates=YYYYMMDD[-YYYYMMDD]`` -> ``events[]`` in a date window (windows longer than
      ~1 year are rejected by ESPN with HTTP 400; windows may cross a year boundary)
    - no ``dates``                  -> the "current" event + the current year's calendar
* ``site.web.api.espn.com/apis/common/v3/sports/mma/ufc/fightcenter/{event_id}`` (one call per
  event) -> per-bout ``matchNumber`` (1 = main event), ``note`` (e.g. ``"Women's Bantamweight -
  Main Event - Title Fight"``), ``types[].text`` (e.g. ``"UFC Interim Featherweight Title"``),
  ``status.result`` (``name``/``displayName``/``description``: method + detail), ``cardSegment``.
* ``sports.core.api.espn.com/v2/sports/mma/athletes/{id}`` -> ``citizenship``, ``dateOfBirth``.
* ``site.api.espn.com/apis/site/v2/sports/mma/ufc/rankings`` -> **stale (~late 2021)**; only used
  by :func:`rankings_health` to report staleness, never as a feature source.

Findings from the live API (checked 2026-11-09, see tests/test_espn.py for the fixtures)
------------------------------------------------------------------------------------------
* Card ordering: in the scoreboard, ``competitions`` run from the first early-prelim bout to the
  main event, so **the last competition is the main event**. Verified against fightcenter
  ``matchNumber == 1`` / ``note`` containing "Main Event" for every UFC event of 2010 (24 events),
  2016 (41), 2022 (45) and 2026 (43): the reversed scoreboard order equalled the fightcenter
  ``matchNumber`` order in all of them, and ``matchNumber`` 1 always carried "Main Event".
  (Named-headliner checks only "failed" for nicknames such as "Shogun" / "The Korean Zombie".)
* Results: the scoreboard carries **no method** for older bouts; for recent ones (2026) only a
  ``details`` entry "Unofficial Winner Kotko|Decision|Submission". ``status.period`` is the final
  round and ``status.displayClock`` the time in that round. Method/title data come from the
  fightcenter endpoint (``status.result.name``: ``kotko``, ``tko---doctors-stoppage``,
  ``submission``, ``decision---unanimous|split|majority``, ``decision---split-draw``, ``draw``,
  ``no-contest``, ``dq``). ``competition.notes`` does not exist. Scheduled rounds:
  ``format.regulation.periods``. A no-contest has ``winner == False`` on both sides.
* TBA placeholders: future cards use athletes ``TBA`` (id 2431356) and ``Opponent TBA``
  (id 4402367) with ``flag.alt == "default"``; unknown nationalities also use ``"default"``.
* Calendars include "Dana White's Contender Series" weeks, "The Ultimate Fighter ... Semifinal"
  episodes (sometimes with no competitions at all) and possibly "Road to UFC"; those are flagged
  and excluded from :func:`list_events`. TUF *Finales* and "Noche UFC" are real UFC events.
* Event ``date`` is the UTC start of the first bout; the local date can differ (UFC 325 in Sydney
  starts 2026-01-31T22:00Z = 1 Feb local), so dates are converted with the venue's time zone.
"""
from __future__ import annotations

import math
import re
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from ..config import get_settings
from ..errors import ParseError, SourceUnavailableError, UFCPError
from ..fight_day import page_ttl
from ..http import FOREVER, FetchResult, HttpClient
from ..ingest.normalize import (
    canonical_country,
    canonical_division,
    canonical_method,
    event_type,
    mmss_to_seconds,
    parse_title_bout,
)
from ..logging_setup import get_logger
from .base import DEGRADED, OK, STALE, HealthResult, SourceInfo, status_for_exception

log = get_logger("sources.espn")

SOURCE = "espn"
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
FIGHTCENTER_URL = "https://site.web.api.espn.com/apis/common/v3/sports/mma/ufc/fightcenter/{event_id}"
ATHLETE_URL = "https://sports.core.api.espn.com/v2/sports/mma/athletes/{athlete_id}"
RANKINGS_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/rankings"

SIX_HOURS = 6 * 3600.0
LIVE_TTL = 15 * 60.0   # an event in progress: results change by the minute (fight-night refreshes must see them)
ONE_DAY = 24 * 3600.0
THIRTY_DAYS = 30 * ONE_DAY

INFO = SourceInfo(
    name=SOURCE,
    description="ESPN public JSON APIs (scoreboard / fightcenter / athletes)",
    role="Upcoming UFC cards incl. bout order and announced main events, completed-bout fallback "
         "(method/round/title), fighter nationality and date of birth",
    homepage="https://www.espn.com/mma/schedule/_/league/ufc",
    terms_note="Unauthenticated public JSON endpoints; low request volume, responses cached. "
               "ESPN's rankings endpoint is stale (~2021) and is never used as a feature source.",
)

# ESPN placeholder athletes used on not-yet-matched bouts.
TBA_ATHLETE_IDS = frozenset({"2431356", "4402367"})
_TBA_RE = re.compile(r"\b(?:tba|tbd)\b", re.I)

# Event categories (see classify_event_name)
CAT_UFC = "ufc"
CAT_DWCS = "dwcs"
CAT_ROAD_TO_UFC = "road_to_ufc"
CAT_TUF_EPISODE = "tuf_episode"
CAT_NON_UFC = "non_ufc"
EXCLUDED_CATEGORIES = frozenset({CAT_DWCS, CAT_ROAD_TO_UFC, CAT_TUF_EPISODE, CAT_NON_UFC})
_EXCLUDE_REASONS = {
    CAT_DWCS: "Dana White's Contender Series (not a UFC event)",
    CAT_ROAD_TO_UFC: "Road to UFC (tournament series, not a UFC event card)",
    CAT_TUF_EPISODE: "The Ultimate Fighter episode (not a UFC event card)",
    CAT_NON_UFC: "not a UFC-branded event",
}

# fightcenter status.result.name -> canonical method (None = unknown / not applicable)
_RESULT_METHOD = {
    "kotko": "KO/TKO",
    "tko---doctors-stoppage": "KO/TKO",
    "submission": "SUB",
    "decision---unanimous": "DEC_U",
    "decision---split": "DEC_S",
    "decision---majority": "DEC_M",
    "decision---split-draw": "DEC_S",
    "decision---majority-draw": "DEC_M",
    "decision---unanimous-draw": "DEC_U",
    "dq": "DQ",
    "disqualification": "DQ",
    "draw": None,
    "no-contest": None,
}
# scoreboard details "Unofficial Winner <X>" -> canonical method (decision type unknown -> None)
_DETAIL_METHOD = {"kotko": "KO/TKO", "submission": "SUB", "tko": "KO/TKO", "ko": "KO/TKO", "dq": "DQ"}


# =============================================================================== helpers
_default_lock = threading.Lock()
_default_clients: dict[str, HttpClient] = {}


def _client(http: HttpClient | None) -> HttpClient:
    """Return ``http`` or a shared default client (one per data directory)."""
    if http is not None:
        return http
    key = str(get_settings().data_dir)
    with _default_lock:
        c = _default_clients.get(key)
        if c is None:
            c = HttpClient(SOURCE, min_interval=0.25)
            _default_clients[key] = c
        return c


def _fetch_json(http: HttpClient, url: str, params: dict | None = None, **kw) -> tuple[Any, FetchResult]:
    res = http.get(url, params=params, **kw)
    try:
        return res.json(), res
    except ValueError as exc:
        raise ParseError(
            f"ESPN returned invalid JSON for {res.url}: {exc}", component=SOURCE,
            hint="ESPN may be serving an error page; retry later.", details={"url": res.url},
        ) from exc


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def _parse_utc(iso: str | None) -> datetime | None:
    """ESPN timestamps: '2026-11-07T22:00Z', '2016-07-10T02:00:00.000+00:00', '...:00Z'."""
    if not iso or not isinstance(iso, str):
        return None
    s = iso.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        m = re.match(r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2})", s)
        if not m:
            return None
        try:
            dt = datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}:{m.group(3)}:00+00:00")
        except ValueError:  # e.g. month 13 / hour 25
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _pos_int(v: Any) -> int | None:
    """``v`` if it is a positive int (bools excluded: ``True`` is an int in Python), else None."""
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _dicts(seq: Any) -> list[dict]:
    """The dict items of ``seq`` (malformed / null list items are dropped)."""
    return [x for x in seq if isinstance(x, dict)] if isinstance(seq, list) else []


def _iso_z(dt: datetime | None) -> str | None:
    return dt.strftime("%Y-%m-%dT%H:%MZ") if dt else None


# ---- time zones (local event date) --------------------------------------------------
_US_TZ = {
    "America/New_York": "CT DC DE FL GA IN KY MA MD ME MI NC NH NJ NY OH PA RI SC VA VT WV",
    "America/Chicago": "AL AR IA IL KS LA MN MO MS ND NE OK SD TN TX WI",
    "America/Denver": "CO MT NM UT WY ID",
    "America/Phoenix": "AZ",
    "America/Los_Angeles": "CA NV OR WA",
    "America/Anchorage": "AK",
    "Pacific/Honolulu": "HI",
}
_US_STATE_TZ = {st: tz for tz, sts in _US_TZ.items() for st in sts.split()}
_CA_PROVINCE_TZ = {
    "ON": "America/Toronto", "PQ": "America/Toronto", "QC": "America/Toronto", "NS": "America/Halifax",
    "NB": "America/Halifax", "NL": "America/St_Johns", "MB": "America/Winnipeg", "SK": "America/Regina",
    "AB": "America/Edmonton", "BC": "America/Vancouver",
}
_AU_STATE_TZ = {
    "NSW": "Australia/Sydney", "ACT": "Australia/Sydney", "VIC": "Australia/Melbourne", "TAS": "Australia/Hobart",
    "QLD": "Australia/Brisbane", "SA": "Australia/Adelaide", "NT": "Australia/Darwin", "WA": "Australia/Perth",
}
_COUNTRY_TZ = {
    "United States": "America/New_York", "Canada": "America/Toronto", "Australia": "Australia/Sydney",
    "Brazil": "America/Sao_Paulo", "Mexico": "America/Mexico_City", "Argentina": "America/Argentina/Buenos_Aires",
    "Chile": "America/Santiago", "Colombia": "America/Bogota", "Peru": "America/Lima", "Uruguay": "America/Montevideo",
    "Puerto Rico": "America/Puerto_Rico", "Panama": "America/Panama", "United Kingdom": "Europe/London",
    "Ireland": "Europe/Dublin", "Germany": "Europe/Berlin", "France": "Europe/Paris", "Netherlands": "Europe/Amsterdam",
    "Belgium": "Europe/Brussels", "Sweden": "Europe/Stockholm", "Norway": "Europe/Oslo", "Denmark": "Europe/Copenhagen",
    "Finland": "Europe/Helsinki", "Poland": "Europe/Warsaw", "Czech Republic": "Europe/Prague",
    "Croatia": "Europe/Zagreb", "Serbia": "Europe/Belgrade", "Italy": "Europe/Rome", "Spain": "Europe/Madrid",
    "Portugal": "Europe/Lisbon", "Switzerland": "Europe/Zurich", "Austria": "Europe/Vienna",
    "Hungary": "Europe/Budapest", "Romania": "Europe/Bucharest", "Bulgaria": "Europe/Sofia",
    "Greece": "Europe/Athens", "Turkey": "Europe/Istanbul", "Russia": "Europe/Moscow", "Ukraine": "Europe/Kyiv",
    "Azerbaijan": "Asia/Baku", "Georgia": "Asia/Tbilisi", "Kazakhstan": "Asia/Almaty",
    "United Arab Emirates": "Asia/Dubai", "Qatar": "Asia/Qatar", "Saudi Arabia": "Asia/Riyadh",
    "Bahrain": "Asia/Bahrain", "Kuwait": "Asia/Kuwait", "Israel": "Asia/Jerusalem", "Japan": "Asia/Tokyo",
    "South Korea": "Asia/Seoul", "China": "Asia/Shanghai", "Macau": "Asia/Macau", "Hong Kong": "Asia/Hong_Kong",
    "Taiwan": "Asia/Taipei", "Singapore": "Asia/Singapore", "Philippines": "Asia/Manila",
    "Thailand": "Asia/Bangkok", "Indonesia": "Asia/Jakarta", "Malaysia": "Asia/Kuala_Lumpur",
    "India": "Asia/Kolkata", "New Zealand": "Pacific/Auckland", "South Africa": "Africa/Johannesburg",
    "Egypt": "Africa/Cairo", "Morocco": "Africa/Casablanca", "Nigeria": "Africa/Lagos",
}


def _venue_timezone(address: dict | None) -> str | None:
    if not address:
        return None
    state = (address.get("state") or "").strip().upper()
    country_raw = address.get("country")
    country = canonical_country(country_raw) if country_raw else None
    if country is None and state in _US_STATE_TZ:
        country = "United States"
    if country == "United States" and state in _US_STATE_TZ:
        return _US_STATE_TZ[state]
    if country == "Canada" and state in _CA_PROVINCE_TZ:
        return _CA_PROVINCE_TZ[state]
    if country == "Australia" and state in _AU_STATE_TZ:
        return _AU_STATE_TZ[state]
    return _COUNTRY_TZ.get(country or "")


def local_event_date(start_iso: str | None, address: dict | None = None) -> str | None:
    """Local calendar date (YYYY-MM-DD) of an ESPN UTC timestamp at the venue.

    Falls back to the UTC date when the venue time zone is unknown (or the tz database is
    unavailable); events start in the afternoon/evening local time, so this only matters for
    venues far east of UTC (e.g. Australia), all of which are mapped.
    """
    dt = _parse_utc(start_iso)
    if dt is None:
        return None
    tz_name = _venue_timezone(address)
    if tz_name:
        try:
            from zoneinfo import ZoneInfo

            return dt.astimezone(ZoneInfo(tz_name)).date().isoformat()
        except Exception:  # tzdata missing (e.g. bare Windows Python) -> UTC date
            log.debug("time zone %s unavailable; using UTC date for %s", tz_name, start_iso)
    return dt.date().isoformat()


# ---- names / categories -----------------------------------------------------------
def classify_event_name(name: str | None) -> str:
    """Category of an ESPN calendar entry: ufc | dwcs | road_to_ufc | tuf_episode | non_ufc."""
    low = (name or "").lower().replace("’", "'")
    if "contender series" in low or low.startswith("dwcs") or "lookin' for a fight" in low:
        return CAT_DWCS
    if "road to ufc" in low:
        return CAT_ROAD_TO_UFC
    if "ultimate fighter" in low or low.startswith("tuf"):
        return CAT_UFC if "finale" in low else CAT_TUF_EPISODE
    if re.search(r"\bufc\b", low):
        return CAT_UFC
    return CAT_NON_UFC


def is_tba_name(name: str | None) -> bool:
    return not name or bool(_TBA_RE.search(name))


def _event_id_from_ref(ref: str | None) -> str | None:
    if not ref:
        return None
    m = re.search(r"/events/(\d+)", ref)
    return m.group(1) if m else None


def _flag_country(athlete: dict | None) -> str | None:
    if not athlete:
        return None
    flag = athlete.get("flag")
    alt = flag.get("alt") if isinstance(flag, dict) else None
    raw = alt if alt and alt.lower() != "default" else athlete.get("country")
    return canonical_country(raw) if raw else None


def _check_year_plausible(dt: datetime | None, what: str) -> None:
    if dt is None:
        return
    now = datetime.now(timezone.utc)
    if dt.year < 1993 or dt > now + timedelta(days=3 * 366):
        raise ParseError(
            f"ESPN {what} has an implausible date {dt.isoformat()} (expected 1993..{now.year + 3})",
            component=SOURCE,
        )


# =============================================================================== parsers
def _validate_scoreboard(payload: Any, what: str) -> None:
    if not isinstance(payload, dict) or not isinstance(payload.get("leagues"), list):
        found = type(payload).__name__ if not isinstance(payload, dict) else sorted(payload)[:8]
        raise ParseError(
            f"ESPN scoreboard ({what}): expected an object with 'leagues' and 'events', found {found}",
            component=SOURCE, details={"what": what},
        )
    if "events" in payload and not isinstance(payload["events"], list):
        raise ParseError(f"ESPN scoreboard ({what}): 'events' is not a list", component=SOURCE)


_ESTIMATE_ADDRESS = {"country": "USA", "state": "NY"}


def parse_calendar(payload: dict) -> list[dict]:
    """Event list from a scoreboard payload (``events[]`` merged with ``leagues[0].calendar``).

    Returns every entry (including excluded categories) as
    ``{"espn_id","name","start_iso","date","is_ufc_numbered_or_fn","category","excluded",
    "exclude_reason","event_type","status","venue","city","region","country","date_is_estimate"}``
    sorted by start time. ``start_iso`` is the start of the first bout when the event object is
    present (calendar ``startDate`` = main-card start otherwise).
    """
    _validate_scoreboard(payload, "calendar")
    out: dict[str, dict] = {}
    for ev in payload.get("events") or []:
        if not isinstance(ev, dict) or not ev.get("id") or not ev.get("name"):
            continue
        out[str(ev["id"])] = _event_header(ev)
    leagues = payload.get("leagues") or []
    league0 = leagues[0] if leagues and isinstance(leagues[0], dict) else {}
    for entry in _dicts(league0.get("calendar")):
        ev_ref = entry.get("event")
        eid = _event_id_from_ref(ev_ref.get("$ref") if isinstance(ev_ref, dict) else None)
        name = entry.get("label")
        if not eid or not name or eid in out:
            continue
        dt = _parse_utc(entry.get("startDate"))
        _check_year_plausible(dt, f"calendar entry '{name}'")
        cat = classify_event_name(name)
        etype = event_type(name)
        out[eid] = {
            "espn_id": eid, "name": name, "start_iso": _iso_z(dt),
            # no venue in a calendar entry: ESPN schedules are US-centric, so estimate the date in
            # US Eastern time (exact for US events; may be a day early for Asia-Pacific cards)
            "date": local_event_date(entry.get("startDate"), _ESTIMATE_ADDRESS), "date_is_estimate": True,
            "category": cat, "excluded": cat in EXCLUDED_CATEGORIES, "exclude_reason": _EXCLUDE_REASONS.get(cat),
            "event_type": etype, "is_ufc_numbered_or_fn": cat == CAT_UFC and etype in ("numbered", "fight_night"),
            "status": None, "venue": None, "city": None, "region": None, "country": None,
        }
    rows = sorted(out.values(), key=lambda r: (r["start_iso"] or "", r["espn_id"]))
    return rows


def _status_of(st: dict | None) -> tuple[str | None, str | None, bool]:
    t = st.get("type") if isinstance(st, dict) else None
    t = t if isinstance(t, dict) else {}
    name = t.get("name") if isinstance(t.get("name"), str) else None
    state = t.get("state")
    cancelled = bool(name) and any(k in name.upper() for k in ("CANCEL", "POSTPONE", "FORFEIT"))
    if state not in ("pre", "in", "post"):
        state = None
    return state, name, cancelled


def _event_header(ev: dict) -> dict:
    name = ev.get("name")
    dt = _parse_utc(ev.get("date"))
    _check_year_plausible(dt, f"event '{name}'")
    venues = _dicts(ev.get("venues"))
    venue = venues[0] if venues else {}
    comps = _dicts(ev.get("competitions"))
    if not venue and comps and isinstance(comps[-1].get("venue"), dict):
        venue = comps[-1]["venue"]
    addr = venue.get("address") if isinstance(venue.get("address"), dict) else {}
    city = addr.get("city")
    state = addr.get("state")
    country_raw = addr.get("country")
    country = canonical_country(country_raw) if country_raw else None
    if country is None and (state or "").upper() in _US_STATE_TZ:
        country = "United States"
    parts = [p for p in (city, state, country_raw or country) if p]
    state_name, status_name, cancelled = _status_of(ev.get("status"))
    cat = classify_event_name(name)
    etype = event_type(name)
    return {
        "espn_id": str(ev.get("id")), "name": name, "start_iso": _iso_z(dt),
        "date": local_event_date(ev.get("date"), addr), "date_is_estimate": False,
        "category": cat, "excluded": cat in EXCLUDED_CATEGORIES, "exclude_reason": _EXCLUDE_REASONS.get(cat),
        "event_type": etype, "is_ufc_numbered_or_fn": cat == CAT_UFC and etype in ("numbered", "fight_night"),
        "status": state_name, "status_detail": status_name, "cancelled": cancelled,
        "venue": venue.get("fullName"), "city": city, "region": state, "country": country,
        "location_raw": ", ".join(parts) or None,
    }


def parse_fightcenter(payload: Any, expected_event_id: str | None = None) -> dict[str, dict]:
    """Per-competition enrichment from the fightcenter endpoint, keyed by competition id.

    Values: ``{"match_number","note","is_main_event_note","title_raw","is_title_bout",
    "is_interim_title","card_segment","result_name","method","method_raw","method_detail",
    "weight_class_raw","nationalities": {athlete_id: country}}``.
    Raises :class:`ParseError` when the payload is not a fightcenter document for the expected event.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("event"), dict):
        raise ParseError("ESPN fightcenter: expected an object with 'event' and 'cards'", component=SOURCE)
    got = str(payload["event"].get("id") or "")
    if expected_event_id and got != str(expected_event_id):
        raise ParseError(
            f"ESPN fightcenter returned event {got!r}, expected {expected_event_id!r}", component=SOURCE,
        )
    out: dict[str, dict] = {}
    cards = payload.get("cards") or {}
    if not isinstance(cards, dict):
        raise ParseError("ESPN fightcenter: 'cards' is not an object", component=SOURCE)
    for seg_key, card in cards.items():
        for c in _dicts((card or {}).get("competitions") if isinstance(card, dict) else None):
            cid = str(c.get("id") or "")
            if not cid:
                continue
            titles = [t.get("text") for t in _dicts(c.get("types")) if isinstance(t.get("text"), str) and t.get("text")]
            title_raw = next((t for t in titles if "title" in t.lower() or "championship" in t.lower()), None)
            is_title, is_interim = parse_title_bout(title_raw)
            st = c.get("status") if isinstance(c.get("status"), dict) else {}
            res = st.get("result") if isinstance(st.get("result"), dict) else {}
            rname = str(res.get("name") or "").strip().lower() or None
            method_raw = res.get("displayName") or None
            if rname in _RESULT_METHOD:
                method = _RESULT_METHOD[rname]
            elif rname and rname.startswith("submission"):
                method = "SUB"
            elif rname and rname.startswith("decision"):
                method = canonical_method(method_raw) if method_raw else None
            elif method_raw:
                method = canonical_method(method_raw)
            else:
                method = None
            note = c.get("note") or None
            nats = {}
            for comp in _dicts(c.get("competitors")):
                ath = comp.get("athlete") if isinstance(comp.get("athlete"), dict) else {}
                aid = str(comp.get("id") or ath.get("id") or "")
                if aid:
                    nats[aid] = _flag_country(ath)
            out[cid] = {
                "match_number": _pos_int(c.get("matchNumber")),
                "note": note,
                "is_main_event_note": bool(note and "main event" in note.lower()),
                "title_raw": title_raw, "is_title_bout": is_title, "is_interim_title": is_interim,
                "card_segment": ((c.get("cardSegment") or {}).get("name")) or seg_key,
                "result_name": rname, "method": method, "method_raw": method_raw,
                "method_detail": res.get("description") or res.get("displayDescription") or None,
                "weight_class_raw": (c.get("type") or {}).get("text"),
                "nationalities": nats,
            }
    return out


def _competitor_side(comp: dict) -> dict:
    ath = comp.get("athlete") or {}
    name = (ath.get("displayName") or ath.get("fullName") or "").strip()
    aid = str(comp.get("id") or ath.get("id") or "") or None
    placeholder = (aid in TBA_ATHLETE_IDS) or is_tba_name(name)
    record = None
    for r in comp.get("records") or []:
        if isinstance(r, dict) and r.get("type") == "total":
            record = r.get("summary")
    record = record or comp.get("displayRecord")
    return {
        "name": name or "TBA", "espn_id": None if placeholder else aid,
        "nationality": None if placeholder else _flag_country(ath),
        "placeholder": placeholder, "winner": comp.get("winner") is True, "order": comp.get("order"),
        "record": record,
    }


def _detail_method(comp_json: dict) -> tuple[str | None, str | None]:
    for d in comp_json.get("details") or []:
        text = ((d or {}).get("type") or {}).get("text") or ""
        m = re.match(r"\s*Unofficial Winner\s+(.+)$", text, re.I)
        if m:
            raw = m.group(1).strip()
            return _DETAIL_METHOD.get(raw.lower()), raw
    return None, None


def parse_event(event_json: dict, fightcenter: dict[str, dict] | None = None) -> dict:
    """Build an ``event_card`` dict from one scoreboard ``events[]`` object (+ optional fightcenter map).

    Bout order: fightcenter ``matchNumber`` when available, otherwise the reversed scoreboard order
    (last competition = main event; see module docstring for the evidence).
    """
    if not isinstance(event_json, dict) or not event_json.get("id") or not event_json.get("name"):
        raise ParseError("ESPN event object without id/name", component=SOURCE)
    header = _event_header(event_json)
    warnings: list[str] = []
    comps = event_json.get("competitions")
    if comps is None:
        comps = []
    if not isinstance(comps, list):
        raise ParseError(f"ESPN event {header['espn_id']}: 'competitions' is not a list", component=SOURCE)
    comps = _dicts(comps)
    fc = fightcenter or {}

    # scoreboard order is early prelims -> main event; reverse it
    ordered = list(reversed(comps))
    if fc:
        def key(item):
            idx, c = item
            mn = (fc.get(str(c.get("id"))) or {}).get("match_number")
            return (0, mn, idx) if mn is not None else (1, 0, idx)
        ordered = [c for _, c in sorted(enumerate(ordered), key=key)]
        sb_main = str(comps[-1].get("id")) if comps else None
        fc_main = next((cid for cid, v in fc.items() if v.get("is_main_event_note")), None)
        if sb_main and fc_main and sb_main != fc_main:
            warnings.append(f"scoreboard last bout ({sb_main}) differs from fightcenter main event ({fc_main}); "
                            "using fightcenter")

    bouts: list[dict] = []
    skipped = 0
    for c in ordered:
        competitors = _dicts(c.get("competitors"))
        if len(competitors) != 2:
            skipped += 1
            continue
        competitors = sorted(competitors, key=lambda x: (x.get("order") is None, x.get("order") or 0))
        a, b = (_competitor_side(x) for x in competitors)
        cid = str(c.get("id") or "")
        enr = fc.get(cid) or {}
        # nationality from fightcenter when the scoreboard flag is missing
        for side in (a, b):
            if side["nationality"] is None and side["espn_id"] and enr.get("nationalities"):
                side["nationality"] = enr["nationalities"].get(side["espn_id"])
        state, status_name, bout_cancelled = _status_of(c.get("status"))
        wc_raw = enr.get("weight_class_raw") or (c.get("type") or {}).get("abbreviation") or (c.get("type") or {}).get("text")
        periods = ((c.get("format") or {}).get("regulation") or {}).get("periods")
        winner = a if a["winner"] else b if b["winner"] else None
        if a["winner"] and b["winner"]:
            warnings.append(f"bout {cid}: both competitors flagged as winner; winner left unknown")
            winner = None
        is_tba = a["placeholder"] or b["placeholder"]
        st = c.get("status") if isinstance(c.get("status"), dict) else {}
        method = method_raw = method_detail = None
        result = None
        rnd = time_txt = None
        if state == "post" and not is_tba:
            if enr:
                method, method_raw, method_detail = enr.get("method"), enr.get("method_raw"), enr.get("method_detail")
            else:
                method, method_raw = _detail_method(c)
            rname = enr.get("result_name")
            if winner is not None:
                result = "win"
            elif rname and "draw" in rname:
                result = "draw"
            elif rname == "no-contest":
                result = "nc"
            rnd = _pos_int(st.get("period"))
            clock = st.get("displayClock")
            time_txt = clock if isinstance(clock, str) and re.match(r"^\d{1,2}:\d{2}$", clock) else None
        bouts.append({
            "bout_order": len(bouts),
            "is_main_event": False,
            "weight_class": canonical_division(wc_raw),
            "weight_class_raw": wc_raw,
            "scheduled_rounds": _pos_int(periods),
            "fighter1_name": a["name"], "fighter2_name": b["name"],
            "fighter1_ref": {"espn_id": a["espn_id"], "nationality": a["nationality"], "record": a["record"],
                             **({"placeholder": True} if a["placeholder"] else {})},
            "fighter2_ref": {"espn_id": b["espn_id"], "nationality": b["nationality"], "record": b["record"],
                             **({"placeholder": True} if b["placeholder"] else {})},
            "winner_name": winner["name"] if (winner and state == "post" and not is_tba) else None,
            "is_tba": is_tba,
            # --- extras (not in the minimal CardBout contract) ---
            "espn_competition_id": cid or None,
            "start_iso": _iso_z(_parse_utc(c.get("date") or c.get("startDate"))),
            "status": state, "status_detail": status_name, "cancelled": bout_cancelled,
            "card_segment": enr.get("card_segment"),
            "is_title_bout": enr.get("is_title_bout") if enr else None,
            "is_interim_title": enr.get("is_interim_title") if enr else None,
            "title_raw": enr.get("title_raw"),
            "result": result, "method": method, "method_raw": method_raw, "method_detail": method_detail,
            "round": rnd, "time": time_txt, "time_sec": mmss_to_seconds(time_txt),
        })
    # main event = top of the card; a cancelled bout cannot headline (ESPN normally drops cancelled
    # bouts from the card, so this only matters for odd payloads)
    main = next((b for b in bouts if not b["cancelled"]), None)
    if main is not None:
        main["is_main_event"] = True
        if main is not bouts[0]:
            bouts.remove(main)
            bouts.insert(0, main)
            for i, b in enumerate(bouts):
                b["bout_order"] = i
            warnings.append("top bout of the card is cancelled; the next bout is treated as the main event")
    if skipped:
        warnings.append(f"{skipped} competition(s) without exactly two competitors were skipped")
    if comps and not bouts:
        raise ParseError(
            f"ESPN event {header['espn_id']} ('{header['name']}') has {len(comps)} competitions but none "
            "could be parsed (expected two competitors each)", component=SOURCE,
        )
    if not comps and header["status"] == "post" and not header["excluded"]:
        warnings.append("completed event without any bouts in the ESPN payload")
    return {
        **header,
        "bouts": bouts,
        "enriched": bool(fc),
        "source": SOURCE,
        "warnings": warnings,
    }


def flatten_completed_bouts(card: dict) -> list[dict]:
    """Flattened completed bouts of one parsed event card (TBA / unfinished / cancelled bouts skipped)."""
    out = []
    if card.get("excluded") or card.get("cancelled"):
        return out
    for b in card.get("bouts") or []:
        if b.get("status") != "post" or b.get("is_tba") or b.get("cancelled"):
            continue
        n1 = b["fighter1_ref"].get("nationality")
        n2 = b["fighter2_ref"].get("nationality")
        out.append({
            "event_name": card["name"], "event_date": card["date"], "espn_event_id": card["espn_id"],
            "event_country": card.get("country"),
            "espn_competition_id": b.get("espn_competition_id"),
            "bout_order": b["bout_order"], "is_main_event": b["is_main_event"],
            "weight_class": b["weight_class"], "weight_class_raw": b.get("weight_class_raw"),
            "fighter1_name": b["fighter1_name"], "fighter2_name": b["fighter2_name"],
            "fighter1_espn_id": b["fighter1_ref"].get("espn_id"), "fighter2_espn_id": b["fighter2_ref"].get("espn_id"),
            "winner_name": b["winner_name"], "result": b.get("result"),
            "method": b.get("method"), "method_raw": b.get("method_raw"), "method_detail": b.get("method_detail"),
            "round": b.get("round"), "time_sec": b.get("time_sec"),
            "is_title_bout": b.get("is_title_bout"), "is_interim_title": b.get("is_interim_title"),
            "scheduled_rounds": b.get("scheduled_rounds"),
            "fighter1_nationality": n1, "fighter2_nationality": n2, "nationalities": [n1, n2],
            "source": SOURCE,
        })
    return out


def parse_athlete(payload: Any) -> dict | None:
    """``{"espn_id","name","nationality","nationality_raw","dob"}`` or None for placeholders."""
    if not isinstance(payload, dict) or not payload.get("id"):
        raise ParseError("ESPN athlete: expected an object with 'id'", component=SOURCE)
    aid = str(payload["id"])
    name = payload.get("displayName") or payload.get("fullName")
    if aid in TBA_ATHLETE_IDS or is_tba_name(name):
        return None
    raw = payload.get("citizenship")
    if not raw:
        flag = payload.get("flag") or {}
        alt = flag.get("alt") if isinstance(flag, dict) else None
        raw = alt if alt and alt.lower() != "default" else None
    dob = None
    dob_raw = payload.get("dateOfBirth")
    if isinstance(dob_raw, str) and re.match(r"^\d{4}-\d{2}-\d{2}", dob_raw):
        try:
            dob = date.fromisoformat(dob_raw[:10]).isoformat()
        except ValueError:
            log.warning("ESPN athlete %s: invalid dateOfBirth %r ignored", aid, dob_raw)
    return {"espn_id": aid, "name": name, "nationality": canonical_country(raw) if raw else None,
            "nationality_raw": raw, "dob": dob}


# ---- rankings (stale endpoint) -------------------------------------------------------
def parse_rankings(payload: Any) -> list[dict]:
    """Flatten ESPN's rankings payload: ``{"division","list_type","rank","is_champion","fighter_name","espn_id","defenses"}``."""
    if not isinstance(payload, dict) or not isinstance(payload.get("rankings"), list):
        raise ParseError("ESPN rankings: expected an object with a 'rankings' list", component=SOURCE)
    out = []
    for r in _dicts(payload["rankings"]):
        rtype = str(r.get("type") or "")
        if "pound-for-pound" in rtype:
            division = "Women's P4P" if rtype.startswith("womens") else "P4P"
        else:
            division = canonical_division(((r.get("weightClass") or {}).get("text")) or r.get("name"))
        is_champ_list = rtype.endswith("-champions")
        for x in _dicts(r.get("ranks")):
            ath = x.get("athlete") if isinstance(x.get("athlete"), dict) else {}
            out.append({
                "division": division, "list_type": "champions" if is_champ_list else "rankings",
                "rank": x.get("current"), "is_champion": is_champ_list,
                "fighter_name": ath.get("displayName"), "espn_id": str(ath.get("id") or "") or None,
                "defenses": x.get("defenses"), "record_text": x.get("recordSummary"),
            })
    if not out:
        raise ParseError("ESPN rankings: payload contains no ranked athletes", component=SOURCE)
    return out


def bouts_from_scoreboard(payload: dict) -> list[dict]:
    """Lightweight bout list from a scoreboard payload (no fightcenter): used for staleness checks."""
    _validate_scoreboard(payload, "bouts")
    out = []
    for ev in _dicts(payload.get("events")):
        if classify_event_name(ev.get("name")) in EXCLUDED_CATEGORIES:
            continue
        venues = _dicts(ev.get("venues"))
        addr = venues[0].get("address") if venues and isinstance(venues[0].get("address"), dict) else None
        edate = local_event_date(ev.get("date"), addr)
        for c in _dicts(ev.get("competitions")):
            comps = _dicts(c.get("competitors"))
            if len(comps) != 2:
                continue
            state, _, _ = _status_of(c.get("status"))
            winner = next((str(x.get("id")) for x in comps if x.get("winner") is True), None)
            periods = ((c.get("format") or {}).get("regulation") or {}).get("periods")
            out.append({
                "date": edate, "event_name": ev.get("name"), "status": state,
                "weight_class": canonical_division((c.get("type") or {}).get("abbreviation")),
                "scheduled_rounds": periods if isinstance(periods, int) else None,
                "fighter_ids": [str(x.get("id")) for x in comps],
                "fighter_names": [((x.get("athlete") or {}).get("displayName")) for x in comps],
                "winner_id": winner,
            })
    return out


def assess_rankings_staleness(rankings_payload: Any, recent_bouts: list[dict], today: str | date,
                              window_days: int = 365) -> dict:
    """Decide whether ESPN's rankings are current, by checking its *division champions* against
    bouts of the last ``window_days`` days (``recent_bouts`` from :func:`bouts_from_scoreboard`).

    A champion is *contradicted* if they lost a completed bout in the window, *inactive* if they
    did not appear at all, *verified* if they won a 5-round bout in their division.
    Returns ``{"status": ok|degraded|stale, "message", "champions": [...], counts...}``.
    """
    ranks = parse_rankings(rankings_payload)
    if isinstance(today, datetime):
        today_d = today.date()
    elif isinstance(today, date):
        today_d = today
    else:
        today_d = date.fromisoformat(str(today)[:10])
    start = (today_d - timedelta(days=window_days)).isoformat()
    window = [b for b in recent_bouts if b.get("date") and start <= b["date"] <= today_d.isoformat()]
    champs: dict[str, dict] = {}
    divisional = [r for r in ranks if r["division"] not in (None, "P4P", "Women's P4P") and r["espn_id"]]
    for r in divisional:  # explicit "<division>-champions" lists first
        if r["list_type"] == "champions":
            champs.setdefault(r["division"], r)
    for r in divisional:  # otherwise the #1 of the division list
        if r["list_type"] == "rankings" and r["rank"] == 1:
            champs.setdefault(r["division"], r)
    details = []
    n_contra = n_inactive = n_verified = 0
    for div, c in sorted(champs.items()):
        cid = c["espn_id"]
        mine = sorted((b for b in window if cid in b["fighter_ids"]), key=lambda b: b["date"])
        done = [b for b in mine if b.get("status") == "post"]
        lost = [b for b in done if b.get("winner_id") and b["winner_id"] != cid]
        won5 = [b for b in done if b.get("winner_id") == cid and (b.get("scheduled_rounds") or 0) >= 5
                and b.get("weight_class") == div]
        if lost:
            verdict = "contradicted"
            b = lost[-1]
            opp = next((n for i, n in zip(b["fighter_ids"], b["fighter_names"]) if i != cid), None)
            why = f"lost to {opp} on {b['date']} ({b['event_name']})"
            n_contra += 1
        elif not mine:
            verdict, why = "inactive", f"no UFC bout in the last {window_days} days"
            n_inactive += 1
        elif won5:
            verdict, why = "verified", f"won a 5-round {div} bout on {won5[-1]['date']}"
            n_verified += 1
        else:
            verdict, why = "unverified", "fought recently but no 5-round win in the division"
        details.append({"division": div, "champion": c["fighter_name"], "verdict": verdict, "reason": why})
    n = len(details)
    if n == 0:
        return {"status": DEGRADED, "message": "ESPN rankings contain no division champions to verify",
                "champions": [], "n_champions": 0, "n_contradicted": 0, "n_inactive": 0, "n_verified": 0}
    bad = n_contra + n_inactive
    if bad >= max(2, math.ceil(n / 3)):
        examples = "; ".join(f"{d['champion']} ({d['division']}): {d['reason']}"
                             for d in [x for x in details if x["verdict"] in ("contradicted", "inactive")][:3])
        status = STALE
        message = (f"ESPN rankings look stale: {bad}/{n} listed champions lost or were inactive in the "
                   f"{window_days} days before {today_d.isoformat()} - e.g. {examples}. Not used as a feature source.")
    elif n_contra == 0 and n_verified >= n / 2:
        status = OK
        message = f"ESPN champions consistent with recent results ({n_verified}/{n} verified by 5-round wins)"
    else:
        status = DEGRADED
        message = (f"ESPN rankings freshness unclear: {n_contra} contradicted, {n_inactive} inactive, "
                   f"{n_verified} verified of {n} champions")
    return {"status": status, "message": message, "champions": details, "n_champions": n,
            "n_contradicted": n_contra, "n_inactive": n_inactive, "n_verified": n_verified}


# =============================================================================== fetchers
def _fetch_scoreboard(http: HttpClient, dates: str | None, cache_ttl: float, **kw) -> tuple[dict, FetchResult]:
    params = {"dates": dates} if dates else None
    data, res = _fetch_json(http, SCOREBOARD_URL, params, cache_ttl=cache_ttl, **kw)
    _validate_scoreboard(data, f"dates={dates}")
    return data, res


def _year_ttl(year: int) -> float:
    cur = datetime.now(timezone.utc).year
    return THIRTY_DAYS if year < cur - 1 else (ONE_DAY if year < cur else SIX_HOURS)


def list_events(year: int, http: HttpClient | None = None, include_excluded: bool = False) -> list[dict]:
    """UFC events of ``year`` from ESPN (``scoreboard?dates=YYYY``), sorted by start time.

    Dana White's Contender Series, Road to UFC, TUF episodes and non-UFC entries carry
    ``excluded=True`` + ``exclude_reason`` and are dropped unless ``include_excluded``.
    """
    http = _client(http)
    data, _ = _fetch_scoreboard(http, str(int(year)), _year_ttl(int(year)))
    rows = parse_calendar(data)
    n_ex = sum(1 for r in rows if r["excluded"])
    if n_ex:
        log.debug("ESPN %s: %d calendar entries excluded (DWCS/Road to UFC/TUF episodes/non-UFC)", year, n_ex)
    return rows if include_excluded else [r for r in rows if not r["excluded"]]


def fetch_fightcenter(espn_id: str, http: HttpClient | None = None, cache_ttl: float = SIX_HOURS,
                      **kw) -> dict[str, dict]:
    """Fightcenter enrichment map for one event (see :func:`parse_fightcenter`)."""
    http = _client(http)
    data, _ = _fetch_json(http, FIGHTCENTER_URL.format(event_id=espn_id), {"region": "us", "lang": "en"},
                          cache_ttl=cache_ttl, **kw)
    return parse_fightcenter(data, expected_event_id=str(espn_id))


def _missing_methods(card: dict) -> bool:
    """A finished bout with a winner but no method (ESPN fills the method in after the winner)."""
    return any(b.get("status") == "post" and b.get("result") == "win" and not b.get("method")
               for b in card.get("bouts") or [] if not b.get("cancelled"))


def _build_card(event_json: dict, http: HttpClient, enrich: bool, completed_ttl: float = FOREVER) -> dict:
    eid = str(event_json.get("id"))
    fc = None
    fc_warning = None
    if enrich and event_json.get("competitions"):
        state, _, _ = _status_of(event_json.get("status"))
        try:
            fc = fetch_fightcenter(eid, http, cache_ttl=completed_ttl if state == "post" else LIVE_TTL if state == "in"
                                   else page_ttl(SIX_HOURS, str(event_json.get("date") or "")))
        except UFCPError as exc:
            fc_warning = f"fightcenter enrichment unavailable ({type(exc).__name__}: {exc}); " \
                         "method/title fields unknown"
            log.warning("ESPN event %s: %s", eid, fc_warning)
    card = parse_event(event_json, fc)
    if fc is not None and _missing_methods(card):
        # the fightcenter copy was taken while ESPN had posted winners but not yet methods (fight night): it must not be
        # kept as the final word, so fetch it again
        try:
            fc = fetch_fightcenter(eid, http, cache_ttl=SIX_HOURS, force_refresh=True)
            card = parse_event(event_json, fc)
        except UFCPError as exc:
            log.info("ESPN event %s: fightcenter refresh failed: %s", eid, exc)
    if fc_warning:
        card["warnings"].append(fc_warning)
    return card


def _age_seconds(res, now: datetime) -> float:
    """How old a cached response is (infinite when unknown)."""
    try:
        return (now - datetime.fromisoformat(res.fetched_at)).total_seconds()
    except (TypeError, ValueError):
        return float("inf")


def _find_event(payload: dict, espn_id: str) -> dict | None:
    return next((e for e in _dicts(payload.get("events")) if str(e.get("id")) == espn_id), None)


def event_card(espn_id: str, start_iso: str, http: HttpClient | None = None, enrich: bool = True) -> dict:
    """Card of one ESPN event, found via a date-window scoreboard query around ``start_iso``.

    Returns ``{"espn_id","name","date","venue","city","country","status": pre|in|post, "bouts": [CardBout], ...}``.
    Completed events are cached forever, future/live ones for 6 h (10 minutes near a card in a refresh run, see
    ``fight_day.page_ttl``). ``enrich`` adds fightcenter
    data (method, title flags, explicit main-event note); its failure only adds a warning.
    """
    http = _client(http)
    espn_id = str(espn_id)
    start = _parse_utc(start_iso)
    if start is None:
        d = None
        try:
            d = date.fromisoformat(str(start_iso)[:10])
        except ValueError:
            pass
        if d is None:
            raise ParseError(f"event_card: invalid start_iso {start_iso!r} (expected ISO date/time)",
                             component=SOURCE, hint="Pass the 'start_iso' value returned by list_events().")
        start = datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    likely_done = start < now - timedelta(days=2)
    for pad in (2, 10):
        window = f"{_ymd((start - timedelta(days=pad)).date())}-{_ymd((start + timedelta(days=pad)).date())}"
        data, res = _fetch_scoreboard(http, window, FOREVER if likely_done else page_ttl(SIX_HOURS, start.date().isoformat()))
        ev = _find_event(data, espn_id)
        if res.from_cache and not res.stale and (
                ev is None or (likely_done and _status_of(ev.get("status"))[0] != "post")):
            # cached copy predates the event (not listed yet / re-dated) or was taken while it was
            # still scheduled -> refresh once
            data, res = _fetch_scoreboard(http, window, SIX_HOURS, force_refresh=True)
            ev = _find_event(data, espn_id)
        elif (ev is not None and res.from_cache and not res.stale and not likely_done and start <= now + timedelta(hours=1)
              and _status_of(ev.get("status"))[0] != "post" and _age_seconds(res, now) > LIVE_TTL):
            # a copy taken before or during fight night (e.g. by the previous fight-night refresh) while the card was
            # still on: the results have moved on since, so do not trust it for 6 hours
            data, res = _fetch_scoreboard(http, window, SIX_HOURS, force_refresh=True)
            ev = _find_event(data, espn_id) or ev
        if ev is not None:
            # a card that ended in the last two days: ESPN can still be filling in methods, so no permanent cache yet
            card = _build_card(ev, http, enrich, completed_ttl=FOREVER if likely_done else 3600)
            if res.stale:
                card["warnings"].append("served from a stale cached copy (ESPN unreachable)")
            return card
    raise SourceUnavailableError(
        f"ESPN event {espn_id} not found in the scoreboard around {start.date().isoformat()} (+-10 days)",
        component=SOURCE, hint="The event may have been removed or re-dated; refresh the event list.",
        details={"espn_id": espn_id, "start_iso": start_iso},
    )


def upcoming_events(today: str, http: HttpClient | None = None, enrich: bool = True) -> list[dict]:
    """Event cards for UFC events dated >= ``today`` (rest of this year + next year), sorted by date."""
    http = _client(http)
    t = date.fromisoformat(str(today)[:10])
    payloads = []
    # one page holds the cards of the rest of the year; a refresh run on fight day reads it again (late replacements)
    data, res = _fetch_scoreboard(http, f"{_ymd(t - timedelta(days=1))}-{t.year}1231", page_ttl(SIX_HOURS))
    payloads.append((data, res))
    data2, res2 = _fetch_scoreboard(http, str(t.year + 1), page_ttl(SIX_HOURS, f"{t.year + 1}-01-01"))
    payloads.append((data2, res2))
    seen: set[str] = set()
    cards = []
    for p, pres in payloads:
        for ev in _dicts(p.get("events")):
            eid = str(ev.get("id") or "")
            if not eid or eid in seen:
                continue
            seen.add(eid)
            try:
                header = _event_header(ev)
                if header["excluded"] or not header["date"] or header["date"] < t.isoformat():
                    continue
                card = _build_card(ev, http, enrich)
            except ParseError as exc:  # skip just this event, keep the rest of the schedule
                log.warning("ESPN upcoming: event %s (%s) skipped: %s", eid, ev.get("name"), exc)
                continue
            if pres.stale:
                card["warnings"].append("served from a stale cached copy (ESPN unreachable)")
            cards.append(card)
    cards.sort(key=lambda c: (c["date"] or "", c["start_iso"] or ""))
    return cards


def completed_bouts_for_year(year: int, http: HttpClient | None = None,
                             progress: Callable[[int, int], None] | None = None) -> list[dict]:
    """Flattened completed bouts of every UFC event in ``year`` (fallback when UFCStats is unreachable).

    One scoreboard call for the year + one fightcenter call per completed event (cached forever).
    Fields: ``event_name, event_date, bout_order (0=main), is_main_event, weight_class, fighter1_name,
    fighter2_name, winner_name, result (win|draw|nc), method (canonical or None), method_raw, round,
    time_sec, is_title_bout (None if fightcenter unavailable), scheduled_rounds, nationalities`` ...
    """
    http = _client(http)
    data, _ = _fetch_scoreboard(http, str(int(year)), _year_ttl(int(year)))
    events = [e for e in _dicts(data.get("events"))
              if classify_event_name(e.get("name")) not in EXCLUDED_CATEGORIES
              and _status_of(e.get("status"))[0] == "post"]
    out: list[dict] = []
    skipped = 0
    for i, ev in enumerate(events):
        try:
            card = _build_card(ev, http, enrich=True)
        except ParseError as exc:  # one malformed event must not discard the whole year
            skipped += 1
            log.warning("ESPN %s: event %s (%s) skipped: %s", year, ev.get("id"), ev.get("name"), exc)
            card = None
        if card is not None:
            out.extend(flatten_completed_bouts(card))
        if progress:
            try:
                progress(i + 1, len(events))
            except Exception:  # a broken callback must not abort ingestion
                log.debug("progress callback failed", exc_info=True)
    if events and not out:
        raise ParseError(f"ESPN {year}: {len(events)} completed events but no completed bouts parsed"
                         + (f" ({skipped} events failed to parse)" if skipped else ""), component=SOURCE)
    if skipped:
        log.warning("ESPN %s: %d of %d completed events could not be parsed and were skipped",
                    year, skipped, len(events))
    return out


def athlete(espn_id: str, http: HttpClient | None = None) -> dict | None:
    """``{"espn_id","name","nationality","nationality_raw","dob"}``; None for placeholders / unknown ids."""
    if not espn_id or str(espn_id) in TBA_ATHLETE_IDS:
        return None
    http = _client(http)
    try:
        data, _ = _fetch_json(http, ATHLETE_URL.format(athlete_id=espn_id), {"lang": "en", "region": "us"},
                              cache_ttl=THIRTY_DAYS)
    except SourceUnavailableError as exc:
        if (exc.details or {}).get("status") == 404:
            return None
        raise
    return parse_athlete(data)


# =============================================================================== health
def _health_from_exc(url: str, exc: BaseException) -> HealthResult:
    status = status_for_exception(exc)
    return HealthResult(SOURCE, status, f"{type(exc).__name__}: {exc}", checked_url=url,
                        details={"hint": getattr(exc, "hint", None)})


def health_check(http: HttpClient | None = None) -> HealthResult:
    """Fetch the default scoreboard and check it carries a calendar. Never raises."""
    url = SCOREBOARD_URL
    try:
        http = _client(http)
        data, res = _fetch_scoreboard(http, None, 300, allow_stale_on_error=False)
        rows = parse_calendar(data)
        if not rows:
            return HealthResult(SOURCE, DEGRADED, "ESPN scoreboard reachable but the calendar is empty",
                                checked_url=url, latency_ms=res.elapsed_ms)
        today = datetime.now(timezone.utc).date().isoformat()
        nxt = next((r for r in rows if not r["excluded"] and (r["date"] or "") >= today), None)
        msg = f"ESPN scoreboard OK ({len(rows)} calendar entries"
        msg += f"; next UFC event: {nxt['name']} on {nxt['date']})" if nxt else "; no upcoming UFC event listed)"
        return HealthResult(SOURCE, OK, msg, checked_url=url, latency_ms=res.elapsed_ms,
                            details={"calendar_entries": len(rows), "next_event": nxt["name"] if nxt else None})
    except Exception as exc:  # health checks never raise
        return _health_from_exc(url, exc)


def rankings_health(http: HttpClient | None = None, today: str | date | None = None) -> HealthResult:
    """Report whether ESPN's rankings endpoint is current. Expected result: ``stale``. Never raises."""
    url = RANKINGS_URL
    try:
        http = _client(http)
        if isinstance(today, datetime):
            t = today.date()
        elif isinstance(today, date):
            t = today
        else:
            t = date.fromisoformat(str(today)[:10]) if today else datetime.now(timezone.utc).date()
        payload, res = _fetch_json(http, RANKINGS_URL, None, cache_ttl=ONE_DAY)
        window = f"{_ymd(t - timedelta(days=364))}-{_ymd(t)}"
        sb, _ = _fetch_scoreboard(http, window, ONE_DAY)
        verdict = assess_rankings_staleness(payload, bouts_from_scoreboard(sb), t)
        return HealthResult("espn_rankings", verdict["status"], verdict["message"], checked_url=url,
                            latency_ms=res.elapsed_ms,
                            details={k: v for k, v in verdict.items() if k not in ("status", "message")})
    except Exception as exc:
        h = _health_from_exc(url, exc)
        h.source = "espn_rankings"
        return h
