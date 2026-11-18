"""Add-to-calendar files for the static site (iCalendar, RFC 5545).

* ``/calendar/ufc-schedule.ics`` - every upcoming UFC event. Calendar apps that *subscribe* to it (Google, Apple,
  Outlook) re-read it every few hours, so new events, start times and main events appear on their own.
* ``/calendar/<event slug>.ics`` - one event, for a one-off "add to calendar" download.

An event runs from the first fight to three hours after the main card starts when ESPN has start times; before
that it is an all-day entry on the event date. Each entry links back to the event's predictions page. Only who the
model picks is mentioned - no odds.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from .seo import DISCLAIMER, SITE, SITE_URL, pct

FEED = "/calendar/ufc-schedule.ics"
MAIN_CARD_HOURS = 3


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\r\n", "\\n").replace("\n", "\\n")


def _fold(line: str) -> str:
    """Lines longer than 75 octets are folded (CRLF + space), never inside a UTF-8 character."""
    out, cur, n = [], "", 0
    for ch in line:
        b = len(ch.encode("utf-8"))
        if n + b > (75 if not out else 74):
            out.append(cur)
            cur, n = "", 0
        cur += ch
        n += b
    out.append(cur)
    return "\r\n ".join(out)


def _utc(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)


def _stamp(d: datetime) -> str:
    return d.strftime("%Y%m%dT%H%M%SZ")


def times(ev: dict) -> tuple[datetime, datetime] | tuple[date, date] | None:
    """(start, end) as UTC datetimes when ESPN has start times, else (date, next day) for an all-day entry."""
    st = (ev.get("page_data") or {}).get("start") or {}
    try:
        if st.get("first_bout_utc"):
            first = _utc(st["first_bout_utc"])
            main = _utc(st["main_card_utc"]) if st.get("main_card_utc") else first
            return first, max(main, first) + timedelta(hours=MAIN_CARD_HOURS)
        if ev.get("date"):
            d = date.fromisoformat(ev["date"][:10])
            return d, d + timedelta(days=1)
    except ValueError:
        return None
    return None


def details(ev: dict) -> str:
    """Plain-text description: main event, the model's pick for it, start times, link, disclaimer."""
    pd = ev.get("page_data") or {}
    lines = []
    main = next((fd["bout"] for fd in ev.get("fight_data", []) if fd["bout"].get("is_main_event")), None)
    ann = (ev.get("res") or {}).get("announced_main_event")
    if main:
        pk = main.get("pick") or {}
        lines.append(f"Main event: {main['fighter1']['name']} vs. {main['fighter2']['name']}")
        if pk.get("winner"):
            lines.append(f"Model pick: {pk['winner']} ({pct(pk.get('p_win'))})")
    elif ann:
        lines.append(f"Main event: {ann['fighter1']} vs. {ann['fighter2']}")
    st = pd.get("start") or {}
    if st.get("main_card_utc"):
        lines.append(f"Main card starts {_utc(st['main_card_utc']).strftime('%H:%M')} UTC")
    lines.append(f"Predictions for every fight: {SITE_URL()}/predictions/{ev['slug']}")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def vevent(ev: dict, now: datetime) -> list[str] | None:
    t = times(ev)
    if not t:
        return None
    a, b = t
    lines = ["BEGIN:VEVENT", f"UID:{ev['slug']}@{SITE_URL().split('://')[-1]}", f"DTSTAMP:{_stamp(now)}"]
    if isinstance(a, datetime):
        lines += [f"DTSTART:{_stamp(a)}", f"DTEND:{_stamp(b)}"]
    else:
        lines += [f"DTSTART;VALUE=DATE:{a.strftime('%Y%m%d')}", f"DTEND;VALUE=DATE:{b.strftime('%Y%m%d')}"]
    lines += [f"SUMMARY:{_esc(ev['name'])}", f"DESCRIPTION:{_esc(details(ev))}",
              f"URL:{SITE_URL()}/predictions/{ev['slug']}"]
    if ev.get("location"):
        lines.append(f"LOCATION:{_esc(ev['location'])}")
    lines += ["TRANSP:TRANSPARENT", "END:VEVENT"]
    return lines


def calendar(evs: list[dict], name: str, now: datetime) -> str:
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", f"PRODID:-//{SITE}//UFC schedule//EN", "CALSCALE:GREGORIAN",
             "METHOD:PUBLISH", f"X-WR-CALNAME:{_esc(name)}", "X-WR-CALDESC:Upcoming UFC events with MMA Predictor's picks",
             "REFRESH-INTERVAL;VALUE=DURATION:PT6H", "X-PUBLISHED-TTL:PT6H"]
    for ev in evs:
        lines += vevent(ev, now) or []
    lines.append("END:VCALENDAR")
    return "".join(_fold(x) + "\r\n" for x in lines)


def google_event_link(ev: dict) -> str | None:
    """Google Calendar 'create event' link prefilled with this event."""
    t = times(ev)
    if not t:
        return None
    a, b = t
    dates = f"{_stamp(a)}/{_stamp(b)}" if isinstance(a, datetime) else f"{a.strftime('%Y%m%d')}/{b.strftime('%Y%m%d')}"
    q = {"action": "TEMPLATE", "text": ev["name"], "dates": dates, "details": details(ev)}
    if ev.get("location"):
        q["location"] = ev["location"]
    return "https://calendar.google.com/calendar/render?" + urlencode(q, quote_via=quote)


def feed_links() -> dict[str, str]:
    """Subscribe links for the whole schedule (calendar apps re-read a subscribed feed on their own)."""
    https = SITE_URL() + FEED
    webcal = "webcal://" + https.split("://", 1)[-1]
    return {"ics": FEED, "webcal": webcal,
            "google": "https://calendar.google.com/calendar/r?" + urlencode({"cid": webcal}, quote_via=quote),
            "outlook": "https://outlook.live.com/calendar/0/addfromweb?"
                       + urlencode({"url": https, "name": "UFC schedule (MMA Predictor)"}, quote_via=quote)}


def write(out: Path, events: list[dict], now: datetime | None = None) -> dict[str, Any]:
    """Writes the feed and one file per event; adds ``calendar`` links to each upcoming event's page data
    (call before the page data is written)."""
    now = now or datetime.now(timezone.utc).replace(microsecond=0)
    real = [ev for ev in events if not ev.get("hypothetical") and times(ev)]
    d = out / "calendar"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.ics"):
        old.unlink()
    (d / "ufc-schedule.ics").write_bytes(calendar(real, "UFC schedule (MMA Predictor)", now).encode("utf-8"))
    for ev in real:
        (d / f"{ev['slug']}.ics").write_bytes(calendar([ev], ev["name"], now).encode("utf-8"))
        if ev.get("page_data") is not None:
            ev["page_data"]["calendar"] = {"ics": f"/calendar/{ev['slug']}.ics", "google": google_event_link(ev),
                                           "timed": isinstance(times(ev)[0], datetime)}
    return {"events": len(real), "feed": FEED}
