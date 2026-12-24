"""When to rebuild the site around a UFC card, and a small loop that waits for those moments.

GitHub starts scheduled workflow runs hours late (median 7.6 h, worst 14.6 h, November-December 2026), so a cron line
cannot refresh the site "an hour before the card". A run started through the API begins within seconds. So the export
publishes the start times of the cards around today (``data/fight_day.json``, see ``export.fight_day_payload``), and the
workflow ``fight-day.yml`` runs this module, which sleeps until the next planned moment and then starts
``update-and-deploy.yml`` as a refresh run.

    python -m ufcpredictor.fight_day <json file or url>                 # print the plan
    python -m ufcpredictor.fight_day <json file or url> --check         # exit code 3 when nothing is due in the budget
    python -m ufcpredictor.fight_day <json file or url> --run "<command>" --again "<command>"
                                                                        # wait, and run the first command at each moment

Standard library only: the workflow runs it on the runner's own Python without installing anything.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple

# before the first bout: late replacements and the morning's lines, the last news, the final lines (a refresh run takes
# about 11 minutes, so the last one is online well before the first bout)
BEFORE = (timedelta(hours=5), timedelta(hours=2), timedelta(minutes=50))
# after the first bout, for a card of the usual length: the prelims, most of the main card, everything incl. bonuses
RESULTS = (timedelta(hours=2, minutes=30), timedelta(hours=5), timedelta(hours=7))
USUAL_PRELIMS = timedelta(hours=3)      # first bout -> main card: 58 of the 85 cards of 2025-26; numbered ones 3.5-4 h
AFTER_MAIN = timedelta(hours=4)         # main card start -> last refresh
USUAL_START = timedelta(hours=22)       # UTC, used when ESPN has no start time yet: more than half start at 21-22 UTC
MIN_GAP = timedelta(minutes=20)         # refreshes closer together than this are one refresh (the later one)
BUDGET = timedelta(hours=5, minutes=15)     # how long one job waits (a GitHub job may run 6 hours)
TICK_DAYS = (4, 5, 6)                   # Friday to Sunday (UTC): the days of fight-day.yml's hourly schedule
AHEAD = timedelta(hours=36)             # a weekday card: the timer keeps itself running from this long before a refresh
HANDOVER = timedelta(minutes=15)        # it starts its successor at least this long before the refresh
ATTEMPTS = 3
RETRY_SECONDS = 30.0
NOTHING_DUE = 3                         # exit code of --check

REFRESH_TTL = 10 * 60.0                 # refresh runs: how old a cached page about a near card may be
REFRESH_DAYS = 2


class Refresh(NamedTuple):
    at: datetime
    why: str


# --------------------------------------------------------------------------- the plan (pure)
def _utc(s: Any) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _card_refreshes(card: Any) -> list[Refresh]:
    day = _utc(card.get("date")) if isinstance(card, dict) else None      # midnight UTC of the event's date
    if day is None:
        return []
    first = _utc(card.get("first_bout_utc")) or day + USUAL_START
    main = _utc(card.get("main_card_utc"))
    prelims = main - first if main else USUAL_PRELIMS
    if not timedelta(0) <= prelims <= timedelta(hours=6):                 # wrong times in the source
        prelims = USUAL_PRELIMS
    length = (prelims + AFTER_MAIN) / (USUAL_PRELIMS + AFTER_MAIN)        # 1.0 = a card of the usual length
    # From midnight UTC after the event's (local) date on, the pipeline no longer lists the card as upcoming and makes no
    # picks for it, so the last refresh before a card that starts after midnight UTC runs by 23:30.
    last_call = day + timedelta(hours=23, minutes=30)
    name = card.get("event") or "UFC card"
    return ([Refresh(min(first - d, last_call), f"{name}: before the first bout") for d in BEFORE]
            + [Refresh(first + d * length, f"{name}: results") for d in RESULTS])


def planned(cards: Iterable[Any]) -> list[Refresh]:
    """Every refresh of ``cards`` (rows of data/fight_day.json) in time order; it depends on the cards only, not on the
    time of day, so every job finds the same moments."""
    out: list[Refresh] = []
    for r in sorted(r for c in cards for r in _card_refreshes(c)):
        if out and r.at - out[-1].at < MIN_GAP:
            out[-1] = r
        else:
            out.append(r)
    return out


def due(cards: Iterable[Any], now: datetime, budget: timedelta = BUDGET) -> list[Refresh]:
    """The refreshes a job that starts ``now`` waits for. A moment that has come is never due again: the job that waited
    for it has started that refresh, so the next job must not start it a second time."""
    return [r for r in planned(cards) if now < r.at <= now + budget]


def covered(r: Refresh, budget: timedelta = BUDGET) -> bool:
    """Whether the hourly schedule (Friday to Sunday) can start a job that waits for ``r``."""
    return (r.at - budget).weekday() in TICK_DAYS and r.at.weekday() in TICK_DAYS


def next_start(cards: Iterable[Any], begin: datetime, now: datetime, budget: timedelta = BUDGET) -> datetime | None:
    """When the job that began at ``begin``, and has sent what was due until ``now``, starts its own successor.

    None = never, the job just ends: nothing is planned in the next 36 hours, or the hourly schedule covers the next
    refresh (every Saturday and Sunday card). Only a weekday card keeps one job waiting after the other."""
    r = next((r for r in planned(cards) if r.at > now), None)
    if r is None or r.at > now + AHEAD or covered(r, budget):
        return None
    return max(now, min(begin + budget, r.at - HANDOVER))


# --------------------------------------------------------------------------- waiting
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _say(msg: str) -> None:
    print(f"{_now():%H:%M:%S} UTC  {msg}", flush=True)


def wait_and_dispatch(todo: Iterable[Refresh], dispatch: Callable[[], bool], now: Callable[[], datetime] = _now,
                      sleep: Callable[[float], None] = _sleep) -> int:
    """Sleep until each moment and call ``dispatch`` (True = started). Returns how many could not be started."""
    failed = 0
    for r in todo:
        while (left := (r.at - now()).total_seconds()) > 0:
            sleep(left)
        for attempt in range(ATTEMPTS):
            if attempt:
                sleep(RETRY_SECONDS)
            if dispatch():
                _say(f"started - {r.why}")
                break
        else:
            failed += 1
            _say(f"could not start - {r.why}")
    return failed


# --------------------------------------------------------------------------- fresh pages in a refresh run
def page_ttl(normal: float, day: str | None = None, now: datetime | None = None) -> float:
    """How long (seconds) a cached page about an upcoming card is good for: ``normal``, but only ``REFRESH_TTL`` in a
    refresh run (``UFCP_REFRESH`` is set by update-and-deploy.yml) - 50 minutes before a card the lines of six hours ago
    are no use. ``day``: the card's date; pages of cards more than ``REFRESH_DAYS`` away keep ``normal``."""
    if not os.environ.get("UFCP_REFRESH"):
        return normal
    if day and day[:10] > ((now or _now()) + timedelta(days=REFRESH_DAYS)).date().isoformat():
        return normal
    return min(normal, REFRESH_TTL)


# --------------------------------------------------------------------------- command line
def load_cards(source: str) -> list[Any]:
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "mmapredictor-fight-day"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
    else:
        raw = Path(source).read_bytes()
    return json.loads(raw).get("cards") or []


def _command(line: str) -> Callable[[], bool]:
    return lambda: subprocess.run(shlex.split(line)).returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ufcpredictor.fight_day", description=__doc__.split("\n")[0])
    ap.add_argument("source", help="data/fight_day.json: a file or a URL")
    ap.add_argument("--budget-minutes", type=float, default=BUDGET.total_seconds() / 60, help="how far to look ahead")
    ap.add_argument("--check", action="store_true", help=f"exit with {NOTHING_DUE} when nothing is due in the budget")
    ap.add_argument("--run", metavar="COMMAND", help="wait, and run this command at each moment that is due")
    ap.add_argument("--again", metavar="COMMAND",
                    help="with --run: starts this job again when the next refresh is on a weekday (see next_start)")
    a = ap.parse_args(argv)
    cards, now = load_cards(a.source), _now()
    todo = due(cards, now, timedelta(minutes=a.budget_minutes))
    for r in planned(cards):
        state = "past" if r.at <= now else "due" if r in todo else "later"
        print(f"{r.at:%Y-%m-%d %H:%M} UTC  {state:5}  {r.why}")
    _say(f"{len(todo)} refresh(es) due in the next {a.budget_minutes / 60:.1f} hours")
    if not a.run:
        return NOTHING_DUE if a.check and not todo else 0
    failed = wait_and_dispatch(todo, _command(a.run), _now, _sleep)
    at = next_start(cards, now, _now(), timedelta(minutes=a.budget_minutes)) if a.again else None
    if at:
        _say(f"the next refresh is outside the hourly schedule: this timer starts itself again at {at:%H:%M} UTC")
        failed += wait_and_dispatch([Refresh(at, "the next timer job")], _command(a.again), _now, _sleep)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
