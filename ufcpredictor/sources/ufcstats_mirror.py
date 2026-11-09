"""UFCStats data via the open-source ``scrape_ufc_stats`` mirror on GitHub.

UFCStats.com itself currently answers automated clients with a JavaScript
proof-of-work challenge (which we do not bypass). The ``Greco1899/scrape_ufc_stats``
project republishes the same UFCStats tables as CSV files and refreshes them daily,
so this module downloads those files with conditional requests (ETag): when the files
have not changed nothing is re-downloaded.

Card order is preserved from UFCStats, where the first bout listed for an event is its
main event, which is the training label of the whole system.
"""
from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from typing import Any

from ..errors import ParseError
from ..http import HttpClient
from ..ingest import normalize as N
from ..logging_setup import get_logger
from .base import BLOCKED, DOWN, OK, HealthResult, SourceInfo, status_for_exception

log = get_logger("sources.ufcstats_mirror")

INFO = SourceInfo(
    name="ufcstats_mirror",
    description="UFCStats.com tables republished daily as CSV by the open-source scrape_ufc_stats project (GitHub).",
    role="Primary historical data: every UFC event, bout (card order -> main event), result, method, round-by-round stats, fighter physicals.",
    homepage="https://github.com/Greco1899/scrape_ufc_stats",
    terms_note="Public GitHub repository (raw.githubusercontent.com publishes no robots.txt rules). Files are re-validated with ETags.",
)

BASE_URL = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/"
FILES = {
    "events": "ufc_event_details.csv",
    "results": "ufc_fight_results.csv",
    "stats": "ufc_fight_stats.csv",
    "fighter_details": "ufc_fighter_details.csv",
    "fighter_tott": "ufc_fighter_tott.csv",
}
REQUIRED_COLUMNS = {
    "events": {"EVENT", "URL", "DATE", "LOCATION"},
    "results": {"EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "ROUND", "TIME", "TIME FORMAT", "URL"},
    "stats": {"EVENT", "BOUT", "ROUND", "FIGHTER", "KD", "SIG.STR.", "TOTAL STR.", "TD", "SUB.ATT", "REV.", "CTRL",
              "HEAD", "BODY", "LEG", "DISTANCE", "CLINCH", "GROUND"},
    "fighter_details": {"FIRST", "LAST", "NICKNAME", "URL"},
    "fighter_tott": {"FIGHTER", "HEIGHT", "WEIGHT", "REACH", "STANCE", "DOB", "URL"},
}


def _client() -> HttpClient:
    return HttpClient(INFO.name, min_interval=0.5, timeout=120)


def _id_from_url(url: str | None) -> str | None:
    if not url:
        return None
    m = re.search(r"/(?:event|fight|fighter)-details/([0-9a-f]+)", url.strip())
    return m.group(1) if m else None


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _reader(text: str, kind: str) -> list[dict[str, str]]:
    text = text.lstrip("﻿")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ParseError(f"{FILES[kind]} is empty", component=INFO.name)
    missing = REQUIRED_COLUMNS[kind] - set(rows[0].keys())
    if missing:
        raise ParseError(f"{FILES[kind]} is missing columns {sorted(missing)} (format changed?)", component=INFO.name,
                         details={"columns": list(rows[0].keys())})
    return rows


def download(http: HttpClient | None = None) -> dict[str, Any]:
    """Fetch all files. Returns {kind: FetchResult}. Raises on failure of any file."""
    http = http or _client()
    return {kind: http.get(BASE_URL + fname, cache_ttl=0) for kind, fname in FILES.items()}


# ------------------------------------------------------------------ parsers
def parse_events(text: str) -> list[dict[str, Any]]:
    out = []
    for r in _reader(text, "events"):
        eid = _id_from_url(r["URL"])
        name = _clean(r["EVENT"])
        date = N.parse_date(_clean(r["DATE"]))
        if not eid or not name or not date:
            log.warning("skipping malformed event row: %r", r)
            continue
        loc = N.parse_location(_clean(r["LOCATION"]))
        out.append({
            "event_id": eid, "name": name, "date": date, "location_raw": _clean(r["LOCATION"]) or None,
            "city": loc["city"], "region": loc["region"], "country": loc["country"],
            "event_type": N.event_type(name), "event_number": N.event_number(name),
            "status": "completed", "ufcstats_url": r["URL"].strip(),
        })
    if len(out) < 50:
        raise ParseError(f"only {len(out)} events parsed from {FILES['events']}", component=INFO.name)
    return out


def _headliner_key(name: str) -> str:
    """'Noche UFC: Lopes vs. Silva' and 'UFC Fight Night: Lopes vs. Silva' -> 'lopes vs silva'."""
    tail = name.split(":", 1)[1] if ":" in name else name
    return N.normalize_name(tail)


def parse_results(text: str, events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (bouts, issues). Bouts keep UFCStats card order: bout_order 0 = main event."""
    rows = _reader(text, "results")
    by_name = {e["name"]: e for e in events}
    by_tail: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        by_tail[_headliner_key(e["name"])].append(e)
    issues: list[dict[str, Any]] = []
    bouts: list[dict[str, Any]] = []
    order_counter: dict[str, int] = defaultdict(int)
    unmatched: dict[str, int] = defaultdict(int)
    seen_ids: set[str] = set()
    for r in rows:
        ev_name = _clean(r["EVENT"])
        ev = by_name.get(ev_name)
        if ev is None:
            cands = by_tail.get(_headliner_key(ev_name), [])
            ev = cands[0] if len(cands) == 1 else None
        if ev is None:
            unmatched[ev_name] += 1
            continue
        bid = _id_from_url(r["URL"])
        bout_txt = _clean(r["BOUT"])
        parts = [p.strip() for p in bout_txt.split(" vs. ")]
        if not bid or len(parts) != 2 or not all(parts):
            issues.append({"code": "bad_bout_row", "message": f"Unparseable bout row in {ev_name}: {bout_txt!r}"})
            continue
        if bid in seen_ids:
            continue
        seen_ids.add(bid)
        f1, f2 = parts
        outcome = _clean(r["OUTCOME"]).upper()
        if outcome == "W/L":
            result, winner = "win", f1
        elif outcome == "L/W":
            result, winner = "win", f2
        elif outcome == "D/D":
            result, winner = "draw", None
        else:
            result, winner = "nc", None
        wc_raw = _clean(r["WEIGHTCLASS"])
        is_title, is_interim = N.parse_title_bout(wc_raw)
        division = N.canonical_division(wc_raw)
        if division is None and "superfight" in wc_raw.lower():
            division = "Open Weight"
        rnd = int(r["ROUND"]) if _clean(r["ROUND"]).isdigit() else None
        tsec = N.mmss_to_seconds(_clean(r["TIME"]))
        tf = _clean(r["TIME FORMAT"]) or None
        method = N.canonical_method(_clean(r["METHOD"]))
        if method == "OVERTURNED":
            result, winner = "nc", None
        order = order_counter[ev["event_id"]]
        order_counter[ev["event_id"]] += 1
        bouts.append({
            "bout_id": bid, "event_id": ev["event_id"], "bout_order": order, "is_main_event": int(order == 0),
            "fighter1_name": f1, "fighter2_name": f2, "winner_name": winner, "result": result,
            "method": method, "method_raw": _clean(r["METHOD"]) or None, "round": rnd, "time_sec": tsec,
            "total_time_sec": N.total_fight_seconds(rnd, tsec, tf), "scheduled_rounds": N.parse_time_format(tf),
            "time_format": tf, "weight_class": division, "weight_class_raw": wc_raw or None,
            "is_title_bout": int(is_title), "is_interim_title": int(is_interim),
            "is_womens": int(N.is_womens_division(division) or "women" in wc_raw.lower()),
            "referee": _clean(r.get("REFEREE")) or None, "details": _clean(r.get("DETAILS")) or None,
            "_ev_raw": ev_name, "_bout_txt": bout_txt,   # keys used to join the stats file (removed before storage)
        })
    for name, n in unmatched.items():
        issues.append({"code": "results_event_unmatched",
                       "message": f"{n} bout(s) of '{name}' have no matching event row in the events file; skipped",
                       "severity": "info"})
    if len(bouts) < 500:
        raise ParseError(f"only {len(bouts)} bouts parsed from {FILES['results']}", component=INFO.name)
    return bouts, issues


_STAT_PAIRS = {"SIG.STR.": "sig", "TOTAL STR.": "total", "TD": "td"}
_STAT_LANDED = {"HEAD": "head_landed", "BODY": "body_landed", "LEG": "leg_landed", "DISTANCE": "distance_landed",
                "CLINCH": "clinch_landed", "GROUND": "ground_landed"}


def parse_stats(text: str) -> dict[tuple[str, str, str], dict[str, int | None]]:
    """Aggregate per-round rows to bout totals keyed by (event_name, bout_text, fighter_name).

    Each value also carries ``"rounds"``: {round number: the same counts for that round}."""
    rows = _reader(text, "stats")
    agg: dict[tuple[str, str, str], dict[str, int | None]] = {}
    for r in rows:
        key = (_clean(r["EVENT"]), _clean(r["BOUT"]), _clean(r["FIGHTER"]))
        if not key[2]:
            continue
        a = agg.setdefault(key, {})
        rnd_txt = _clean(r["ROUND"]).lower().replace("round", "").strip()
        rnd = int(rnd_txt) if rnd_txt.isdigit() else None
        per = a.setdefault("rounds", {}).setdefault(rnd, {}) if rnd is not None else None

        def add(field: str, v: int | None) -> None:
            if per is not None:
                per[field] = v if per.get(field) is None else (per[field] + (v or 0))
            if v is None:
                a.setdefault(field, None)
                return
            a[field] = (a.get(field) or 0) + v

        def as_int(x: str) -> int | None:
            # counts are published as "1", "1.0" or "" (missing)
            x = _clean(x)
            try:
                v = float(x)
            except ValueError:
                return None
            return int(v) if v == v and v >= 0 and v == int(v) else None

        add("kd", as_int(r["KD"]))
        for col, pre in _STAT_PAIRS.items():
            l, t = N.parse_landed_of(r[col])
            add(f"{pre}_landed", l)
            add(f"{pre}_attempted", t)
        for col, field in _STAT_LANDED.items():
            l, _ = N.parse_landed_of(r[col])
            add(field, l)
        add("sub_att", as_int(r["SUB.ATT"]))
        add("rev", as_int(r["REV."]))
        add("ctrl_sec", N.mmss_to_seconds(_clean(r["CTRL"])))
    return agg


def parse_fighters(details_text: str, tott_text: str) -> list[dict[str, Any]]:
    details = {_id_from_url(r["URL"]): r for r in _reader(details_text, "fighter_details")}
    out = []
    for r in _reader(tott_text, "fighter_tott"):
        fid = _id_from_url(r["URL"])
        name = _clean(r["FIGHTER"])
        if not fid or not name:
            continue
        d = details.get(fid, {})
        weight = N.parse_inches(_clean(r["WEIGHT"]).replace("lbs.", ""))
        out.append({
            "fighter_id": fid, "name": name, "name_norm": N.normalize_name(name),
            "nickname": _clean(d.get("NICKNAME")) or None,
            "dob": N.parse_date(_clean(r["DOB"])) if _clean(r["DOB"]) not in ("", "--") else None,
            "height_in": N.parse_height_inches(_clean(r["HEIGHT"])),
            "reach_in": N.parse_inches(_clean(r["REACH"])) if _clean(r["REACH"]) not in ("", "--") else None,
            "stance": _clean(r["STANCE"]) or None,
            "weight_lbs": weight,
            "ufcstats_url": r["URL"].strip(),
        })
    if len(out) < 500:
        raise ParseError(f"only {len(out)} fighters parsed", component=INFO.name)
    return out


def health_check(http: HttpClient | None = None) -> HealthResult:
    url = BASE_URL + FILES["events"]
    try:
        http = http or _client()
        res = http.get(url, cache_ttl=0)
        events = parse_events(res.text)
        newest = max(e["date"] for e in events)
        status = OK if not res.stale else "stale"
        msg = f"{len(events)} events; newest completed event {newest}" + (" (served from stale cache)" if res.stale else "")
        return HealthResult(INFO.name, status, msg, url, res.elapsed_ms, {"newest_event": newest})
    except Exception as exc:  # health checks never raise
        st = status_for_exception(exc)
        return HealthResult(INFO.name, st if st in (BLOCKED, DOWN) else st, f"{type(exc).__name__}: {exc}", url)
