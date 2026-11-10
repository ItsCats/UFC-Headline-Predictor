"""Point-in-time resolution of the rankings' "next fight" event text to an event.

Wikipedia's *UFC rankings* tables (2020-08 onwards) list each ranked fighter's next event and opponent, e.g.
``UFC 335`` / ``UFC Fight Night 296`` / ``UFC on ESPN 58``. The text is turned into an ``event_id`` using only what
was public when the snapshot was published - the event code itself, earlier snapshots and the event schedule - and
**never** where the listed fighters actually fought later (that would be look-ahead):

* numbered codes (``UFC 335``) map directly to the event with that number;
* distinctive names (``UFC Freedom 250``) and Wikipedia event titles stored on scheduled events
  (``UFC Fight Night 296``) map by exact (normalised) name;
* ordinal Fight Night codes (``UFC Fight Night 296``) are numbered in date order, so code *n* is the
  (*n* - offset)-th Fight Night in the schedule. The offset is fitted per snapshot on the snapshots of the previous
  weeks: a listed code must be an event on/after that snapshot's date, and a code that has disappeared from a later
  snapshot (while higher codes are still listed) must have taken place before it. The offset is only used when it
  is clearly the most consistent one *and* Fight Night is the only ordinal brand in use: from 2026 (Paramount
  era, announced in August 2025) every non-numbered card is a numbered "UFC Fight Night". The ESPN era (2019-2025)
  split those cards over three numberings (``UFC Fight Night`` / ``UFC on ESPN`` / ``UFC on ABC``) and the schedule
  does not say which card belongs to which, so ordinal codes of that era stay unresolved (measured: an offset fitted
  on the visible Fight Night codes alone mis-mapped 8 of 20 codes in 2023-24).

Anything ambiguous is left unresolved (``None``).
"""
from __future__ import annotations

import bisect
import re
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from ..ingest import normalize as N

_ORDINAL_RE = re.compile(r"^ufc (fight night|on espn|on abc|on fox|on fx|on fuel tv|on versus|on spike)\s+(\d+)$")
FIGHT_NIGHT_FAMILY = "fight night"
SINGLE_BRAND_SINCE = "2026-01-01"   # Paramount era: "UFC Fight Night N" is the only ordinal numbering
REGIME_DAYS = 75          # brands seen in the snapshots of this window decide whether ordinal codes can be resolved
LISTED_SLACK_DAYS = 1     # a listed code is an event on/after the snapshot day (minus this slack)
GONE_SLACK_DAYS = 1       # a vanished code took place before the snapshot day (plus this slack)
MAX_AHEAD_DAYS = 365      # a resolved event must lie within this many days of the snapshot
MIN_CONSTRAINTS = 4       # fewer offset constraints than this -> do not trust any offset


def code_key(text: str | None) -> str:
    """Normalised event code without headliners: 'UFC 334: Gane vs. Hokit' -> 'ufc 334'."""
    return N.normalize_name(N.strip_headliners(text or ""))


def ordinal_code(text: str | None) -> tuple[str, int] | None:
    """('fight night', 296) for 'UFC Fight Night 296'; None for numbered / named events."""
    m = _ORDINAL_RE.match(code_key(text))
    return (m.group(1), int(m.group(2))) if m else None


@dataclass
class _Event:
    event_id: str
    date: str
    event_type: str
    event_number: int | None


class EventCodeResolver:
    """Maps next-fight event text of a given snapshot to an ``event_id`` (or None)."""

    def __init__(self, events: list[dict], snapshots: list[tuple[str, list[str]]]):
        """``events``: rows with event_id, name, date, event_type, event_number, status, wiki_title.
        ``snapshots``: (published date YYYY-MM-DD, [next-fight event texts]) in publication order."""
        today = pd.Timestamp.today().strftime("%Y-%m-%d")
        evs: list[_Event] = []
        self._by_number: dict[int, list[_Event]] = defaultdict(list)
        self._by_name: dict[str, list[_Event]] = defaultdict(list)
        self._own_code: dict[str, int] = {}      # event -> its own Fight Night number when its name / title states one
        for e in events:
            if not e.get("date") or e.get("event_type") == "other" or e.get("status") == "cancelled":
                continue
            if e.get("status") == "scheduled" and e["date"] < today:
                continue      # stale scheduled twin of a completed card
            ev = _Event(e["event_id"], e["date"], e.get("event_type") or "", e.get("event_number"))
            evs.append(ev)
            num = ev.event_number if ev.event_number is not None else N.event_number(e.get("name"))
            if num is not None and ev.event_type == "numbered":
                self._by_number[int(num)].append(ev)
            for nm in (e.get("wiki_title"), e.get("name")):
                oc = ordinal_code(nm)
                if oc and oc[0] == FIGHT_NIGHT_FAMILY:
                    self._own_code[ev.event_id] = oc[1]
                k = code_key(nm)
                # named events only when the name is distinctive (has digits, not a bare brand)
                if k and any(ch.isdigit() for ch in k) and ev not in self._by_name[k]:
                    self._by_name[k].append(ev)
        evs.sort(key=lambda e: (e.date, e.event_id))
        self.events = {e.event_id: e for e in evs}
        self._fn = [e for e in evs if e.event_type == "fight_night"]
        self._fn_dates = [e.date for e in self._fn]
        self._snap_dates = [d for d, _ in snapshots]
        self._snap_codes: list[dict[str, set[int]]] = []
        for _, texts in snapshots:
            fam: dict[str, set[int]] = defaultdict(set)
            for t in texts:
                oc = ordinal_code(t)
                if oc:
                    fam[oc[0]].add(oc[1])
            self._snap_codes.append(fam)
        self._offset_cache: dict[int, int | None] = {}

    # ------------------------------------------------------------------ public
    def date_of(self, event_id: str | None) -> str | None:
        e = self.events.get(event_id) if event_id else None
        return e.date if e else None

    def resolve(self, text: str | None, snapshot_index: int) -> str | None:
        if not text or snapshot_index < 0 or snapshot_index >= len(self._snap_dates):
            return None
        pub = self._snap_dates[snapshot_index]
        key = code_key(text)
        if not key:
            return None
        num = N.event_number(N.strip_headliners(text))
        if num is not None:
            return self._unique(self._by_number.get(num, []), pub)
        named = self._unique(self._by_name.get(key, []), pub)
        if named is not None:
            return named
        oc = ordinal_code(text)
        if oc is None or oc[0] != FIGHT_NIGHT_FAMILY:
            return None
        off = self.offset(snapshot_index)
        if off is None:
            return None
        k = oc[1] - off
        if not 0 <= k < len(self._fn):
            return None
        ev = self._fn[k]
        if self._own_code.get(ev.event_id, oc[1]) != oc[1]:
            return None       # the schedule names that card differently: the offset does not hold here
        lo = (pd.Timestamp(pub) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        hi = (pd.Timestamp(pub) + pd.Timedelta(days=MAX_AHEAD_DAYS)).strftime("%Y-%m-%d")
        return ev.event_id if lo <= ev.date <= hi else None

    # ------------------------------------------------------------------ internals
    def _unique(self, cands: list[_Event], pub: str) -> str | None:
        """The one candidate plausibly meant at ``pub`` (a past card up to a month old, or one within a year)."""
        lo = (pd.Timestamp(pub) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        hi = (pd.Timestamp(pub) + pd.Timedelta(days=MAX_AHEAD_DAYS)).strftime("%Y-%m-%d")
        ok = {e.event_id for e in cands if lo <= e.date <= hi}
        return next(iter(ok)) if len(ok) == 1 else None

    def _window(self, i: int) -> list[int]:
        lo = (pd.Timestamp(self._snap_dates[i]) - pd.Timedelta(days=REGIME_DAYS)).strftime("%Y-%m-%d")
        j0 = bisect.bisect_left(self._snap_dates, lo)
        return list(range(j0, i + 1))

    def single_brand(self, i: int) -> bool:
        """Fight Night is the only ordinal brand listed in the recent snapshots (2026+: no ESPN/ABC numbering)."""
        if self._snap_dates[i] < SINGLE_BRAND_SINCE:
            return False
        fams = set()
        for j in self._window(i):
            fams |= {f for f, v in self._snap_codes[j].items() if v}
        return fams == {FIGHT_NIGHT_FAMILY}

    def offset(self, i: int) -> int | None:
        """code number - ordinal of the Fight Night event, fitted on the snapshots of the last REGIME_DAYS days."""
        if i in self._offset_cache:
            return self._offset_cache[i]
        out = None
        if self.single_brand(i) and self._fn:
            win = self._window(i)
            lower: list[tuple[int, str]] = []     # (code, event must be on/after this date)
            upper: list[tuple[int, str]] = []     # (code, event must be on/before this date)
            for a, j in enumerate(win):
                codes = self._snap_codes[j].get(FIGHT_NIGHT_FAMILY, set())
                d = (pd.Timestamp(self._snap_dates[j]) - pd.Timedelta(days=LISTED_SLACK_DAYS)).strftime("%Y-%m-%d")
                lower += [(n, d) for n in codes]
                for n in codes:
                    for j2 in win[a + 1:]:
                        later = self._snap_codes[j2].get(FIGHT_NIGHT_FAMILY, set())
                        if n not in later and later and max(later) > n:
                            d2 = (pd.Timestamp(self._snap_dates[j2]) + pd.Timedelta(days=GONE_SLACK_DAYS)).strftime("%Y-%m-%d")
                            upper.append((n, d2))
                            break
            lower = sorted(set(lower))
            upper = sorted(set(upper))
            if len(lower) + len(upper) >= MIN_CONSTRAINTS:
                cur = self._snap_codes[i].get(FIGHT_NIGHT_FAMILY, set()) or {n for n, _ in lower}
                pub = self._snap_dates[i]
                k_lo = bisect.bisect_left(self._fn_dates, (pd.Timestamp(pub) - pd.Timedelta(days=REGIME_DAYS)).strftime("%Y-%m-%d"))
                k_hi = bisect.bisect_right(self._fn_dates, (pd.Timestamp(pub) + pd.Timedelta(days=180)).strftime("%Y-%m-%d"))
                cands = {n - k for n in cur for k in range(k_lo, k_hi)}

                def violations(o: int) -> int:
                    v = 0
                    for n, d in lower:
                        k = n - o
                        if not 0 <= k < len(self._fn) or self._fn_dates[k] < d:
                            v += 1
                    for n, d in upper:
                        k = n - o
                        if not 0 <= k < len(self._fn) or self._fn_dates[k] > d:
                            v += 1
                    return v

                scored = sorted((violations(o), o) for o in cands)
                if scored:
                    best_v, best_o = scored[0]
                    second = scored[1][0] if len(scored) > 1 else 10 ** 9
                    n_con = len(lower) + len(upper)
                    # clearly the most consistent offset, with (almost) no contradictions
                    if best_v <= max(1, n_con // 20) and second >= best_v + 2:
                        out = best_o
        self._offset_cache[i] = out
        return out
