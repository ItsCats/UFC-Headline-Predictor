"""Betting favourite and start time of each UFC bout, from ESPN's public JSON API (no account, no key).

Purpose: honest comparisons on the site ("model picked 8 of 12 winners, betting favourites 9 of 12", "where the
model disagrees with the favourite"). The site does **not** promote gambling, so only two derived facts are kept:
*who* the favourite was and the no-vig implied probability (for internal comparisons), plus (v2, ``bout_props``)
no-vig probabilities of the total-rounds, method-of-victory and opening lines as hidden inputs of the fight-pick
model. Sportsbook names, links, promotions and raw prices are never stored, and nothing here is meant to be shown as
a betting line or exported.

Endpoints
---------
* ``sports.core.api.espn.com/v2/sports/mma/leagues/ufc/events/{event}`` (one call per event):
  ``competitions[]`` with ``id``, ``date`` (UTC), ``matchNumber`` (1 = main event), ``cardSegment``
  (``{"name": "main" | "prelims1" | "prelims2", "description": "Main Card" ...}``), ``competitors[]``
  (``id`` = ESPN athlete id, ``order``) and an ``odds`` ``$ref`` **only when ESPN holds lines for that bout**.
* ``.../events/{event}/competitions/{competition}/odds`` -> ``items[]``, one per provider, each with
  ``homeAthleteOdds`` / ``awayAthleteOdds`` (``favorite``, ``moneyLine`` (American), ``current.moneyLine.decimal``,
  ``athlete.$ref``).

Findings from the live API (checked 2026-11-16)
-----------------------------------------------
* ``competition.date`` is the scheduled start of the bout's *card segment* (early prelims / prelims / main card),
  not an individual walk-out time: every main-card bout, the main event included, carries the main-card start.
* Upcoming events: lines appear bout by bout (a month out, UFC 335 had a line for the main event only; a week out
  most of the card). One provider with ``priority`` 1.
* Completed events: ESPN still serves the pre-fight lines. Events from 2019 onward carry 5-12 providers with
  ``priority`` 0 (incl. a "Consensus" line); sampled events up to and including 2018 have none. Some providers are
  *in-play* feeds (name contains "Live", e.g. -2500 late in a fight); those are always skipped. The archived
  pre-fight lines look like closing lines (favourites win about two thirds of the time, as expected; in-play lines
  would "predict" almost every winner) - see ``coverage()``.
* (checked 2026-11-18) Many books also carry ``overUnder`` (total rounds, e.g. 2.5) with ``overOdds`` /
  ``underOdds`` (archived from 2019; 2,880 decisive bouts 2019-2026), and the ESPN BET book (from late 2023) an
  ``open`` / ``close`` moneyline per side and ``close.victoryMethod`` / ``current.victoryMethod`` prices
  (``koTkoDq``, ``submission``, ``points``) - see ``parse_props`` and ``props_coverage()``.

Storage (see ``db.SCHEMA``)
---------------------------
* ``bout_favourites``: one row per ESPN competition. Upcoming bouts are refreshed on every run (the latest line);
  once the bout's segment has started the row is frozen (``is_final = 1``) and never overwritten, so a live
  capture is always a pre-fight line. ``capture`` = ``pre_fight`` (captured before the start by the daily step) or
  ``archive`` (read after the event from ESPN's stored pre-fight lines by the backfill).
* ``bout_props`` (v2): per competition, as no-vig probabilities only, the total-rounds (over / under) line and
  P(over) (most non-live books from 2019), the six-way method of victory (ESPN BET's ``victoryMethod``, from late
  2023) and the opening vs closing P(win) (books with an ``open`` line, from late 2023). Internal inputs of the
  fight-pick model's method / round parts (``props_by_bout``): never shown on the site or exported.
* ``bout_start_times``: segment start per competition (upcoming and backfilled events).
* ``espn_odds_status``: backfill progress per ESPN event (resumable, newest events first, time budget per run).

ESPN ids are stored next to our ids, so the mapping to ``fighters`` / ``events`` / ``bouts`` is redone offline on
every run (:func:`relink`): a bout captured while upcoming gets its ``bout_id`` once the results are ingested.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from .. import db
from ..errors import SourceUnavailableError, UFCPError
from ..fight_day import page_ttl
from ..http import HttpClient
from ..ingest.normalize import normalize_name
from ..logging_setup import get_logger
from . import espn as E

log = get_logger("sources.espn_odds")

SOURCE = "espn"
CORE_EVENT_URL = "https://sports.core.api.espn.com/v2/sports/mma/leagues/ufc/events/{event_id}"
ODDS_URL = CORE_EVENT_URL + "/competitions/{competition_id}/odds"
BACKFILL_FROM = "2015-01-01"          # first season of the model's out-of-sample test period
STATUS_VERSION = "2"                  # 2: also total-rounds / method-of-victory / opening lines (bout_props)
UPCOMING_TTL = 6 * 3600.0             # the daily step re-reads lines at most every 6 h (refresh runs: see page_ttl)
# bounds on the bookmaker margin (sum of the implied probabilities); outside them the prices are garbage
MIN_OVERROUND, MAX_OVERROUND = 0.97, 1.30

ProgressFn = Callable[[float, str], None]


# =============================================================================== parsing (pure)
_ATHLETE_RE = re.compile(r"/athletes/(\d+)")


def athlete_id_from_ref(ref: str | None) -> str | None:
    m = _ATHLETE_RE.search(ref or "")
    return m.group(1) if m else None


def american_to_decimal(ml: Any) -> float | None:
    """American moneyline -> decimal odds (``-200`` -> 1.5, ``+150`` -> 2.5); None when not a usable price."""
    if isinstance(ml, str):
        try:
            ml = float(ml.replace("+", "").strip())
        except ValueError:
            return None
    if not isinstance(ml, (int, float)) or isinstance(ml, bool) or ml != ml:
        return None
    if ml >= 100:
        return 1.0 + ml / 100.0
    if ml <= -100:
        return 1.0 + 100.0 / -ml
    return None             # |ml| < 100 is not a valid American price ("EVEN" is +100)


def _side_decimal(side: dict) -> float | None:
    """Current decimal price of one side: ``current.moneyLine.decimal``, else the American ``moneyLine``."""
    cur = ((side.get("current") or {}).get("moneyLine") or {}) if isinstance(side.get("current"), dict) else {}
    dec = cur.get("decimal") if isinstance(cur, dict) else None
    if isinstance(dec, (int, float)) and not isinstance(dec, bool) and dec > 1.0:
        return float(dec)
    d = american_to_decimal(side.get("moneyLine"))
    if d is None and isinstance(cur, dict):
        d = american_to_decimal(cur.get("american"))
    return d


def _is_live_provider(provider: dict) -> bool:
    return "live" in str(provider.get("name") or "").lower()


def _provider_rank(item: dict, idx: int) -> tuple:
    p = item.get("provider") or {}
    prio = p.get("priority")
    consensus = "consensus" in str(p.get("name") or "").lower()
    # priority 1 (ESPN's featured line) first, then a consensus line, then the rest in ESPN's order
    return (0 if prio == 1 else (1 if consensus else 2), idx)


def parse_odds(payload: Any) -> dict | None:
    """Favourite of one competition from an odds payload.

    Returns ``{"athletes": (espn_a, espn_b), "p": (p_a, p_b), "favourite_espn_id", "p_favourite"}`` (no-vig
    probabilities ``(1/d_i) / sum(1/d)``), or None when no pre-fight line with prices for both sides exists.
    ``favourite_espn_id`` is None for a pick'em (equal prices and no unique ``favorite`` flag).
    """
    if not isinstance(payload, dict):
        return None
    items = [i for i in E._dicts(payload.get("items")) if not _is_live_provider(i.get("provider") or {})]
    for _, item in sorted(((_provider_rank(it, k), it) for k, it in enumerate(items)), key=lambda t: t[0]):
        home, away = item.get("homeAthleteOdds"), item.get("awayAthleteOdds")
        if not isinstance(home, dict) or not isinstance(away, dict):
            continue
        ids = (athlete_id_from_ref((home.get("athlete") or {}).get("$ref")),
               athlete_id_from_ref((away.get("athlete") or {}).get("$ref")))
        dh, da = _side_decimal(home), _side_decimal(away)
        if not all(ids) or ids[0] == ids[1] or dh is None or da is None:
            continue
        over = 1.0 / dh + 1.0 / da
        if not MIN_OVERROUND <= over <= MAX_OVERROUND:
            continue
        ph, pa = (1.0 / dh) / over, (1.0 / da) / over
        if abs(ph - pa) > 1e-9:
            fav, pf = (ids[0], ph) if ph > pa else (ids[1], pa)
        else:
            flags = [i for i, s in zip(ids, (home, away)) if s.get("favorite") is True]
            fav, pf = (flags[0] if len(flags) == 1 else None), 0.5
        return {"athletes": ids, "p": (round(ph, 4), round(pa, 4)), "favourite_espn_id": fav,
                "p_favourite": round(pf, 4)}
    return None


MAX_PROP_OVERROUND = 1.60     # six-way method-of-victory books carry a bigger margin than a moneyline
# a total below one round is not a round total: ESPN BET quoted "0.5" on 88 bouts of 2025 that went the distance as
# often as 2.5-round bouts (51%) with only 22% round-1 finishes, so such lines are skipped
TOTAL_MIN_LINE = 1.0


def _price(v: Any) -> float | None:
    """Decimal price from ``{"decimal": ..}`` / ``{"american": ..}`` / a bare American number."""
    if isinstance(v, dict):
        dec = v.get("decimal")
        if isinstance(dec, (int, float)) and not isinstance(dec, bool) and dec > 1.0:
            return float(dec)
        return american_to_decimal(v.get("american"))
    return american_to_decimal(v)


def _no_vig(decimals: list[float | None], max_over: float = MAX_OVERROUND) -> list[float] | None:
    if any(d is None for d in decimals):
        return None
    inv = [1.0 / d for d in decimals]
    s = sum(inv)
    if not MIN_OVERROUND <= s <= max_over:
        return None
    return [round(v / s, 4) for v in inv]


def _side_method(side: dict) -> list[float | None] | None:
    """KO/TKO (incl. DQ), submission, decision decimal prices of one side (``current``, else ``close``)."""
    for key in ("current", "close"):
        vm = (side.get(key) or {}).get("victoryMethod") if isinstance(side.get(key), dict) else None
        if isinstance(vm, dict):
            out = [_price(vm.get(k)) for k in ("koTkoDq", "submission", "points")]
            if all(out):
                return out
    return None


def parse_props(payload: Any, athletes: tuple | None = None) -> dict | None:
    """Total rounds, method of victory and opening line of one competition (no-vig probabilities only).

    ``athletes``: ESPN athlete ids in card order; the per-fighter values follow it (default: the books' home / away
    order). Returns ``{"athletes", "total_rounds", "p_over", "n_total_books", "method": (p1_ko, p1_sub, p1_dec,
    p2_ko, p2_sub, p2_dec) | None, "p1_open", "p1_close"}`` or None when the payload has none of them.

    * Total rounds: every non-live book with ``overUnder`` and over / under prices; the line most books quote
      (ties: the Consensus line, then the lower line), P(over) averaged over the books on that line.
    * Method of victory (ESPN BET, from late 2023): ``victoryMethod`` prices of both sides, six-way no-vig.
    * Opening line: the first book with ``open`` and closing (``close`` / ``current``) moneylines for both sides.
    """
    if not isinstance(payload, dict):
        return None
    items = [i for i in E._dicts(payload.get("items")) if not _is_live_provider(i.get("provider") or {})]
    totals: dict[float, list[float]] = {}
    consensus_line = None
    method = p_open = p_close = None
    order = tuple(athletes) if athletes and all(athletes) else None
    for it in items:
        home, away = it.get("homeAthleteOdds"), it.get("awayAthleteOdds")
        if not isinstance(home, dict) or not isinstance(away, dict):
            continue
        ids = (athlete_id_from_ref((home.get("athlete") or {}).get("$ref")),
               athlete_id_from_ref((away.get("athlete") or {}).get("$ref")))
        if not all(ids) or ids[0] == ids[1]:
            continue
        if order is None:
            order = ids
        if set(ids) != set(order):
            continue
        s1, s2 = (home, away) if ids[0] == order[0] else (away, home)
        line = it.get("overUnder")
        cur = it.get("current") if isinstance(it.get("current"), dict) else {}
        if isinstance(line, (int, float)) and not isinstance(line, bool) and TOTAL_MIN_LINE <= line < 5:
            nv = _no_vig([_price(it.get("overOdds")) or _price(cur.get("over")),
                          _price(it.get("underOdds")) or _price(cur.get("under"))])
            if nv is not None:
                totals.setdefault(float(line), []).append(nv[0])
                if "consensus" in str((it.get("provider") or {}).get("name") or "").lower():
                    consensus_line = float(line)
        if method is None:
            m1, m2 = _side_method(s1), _side_method(s2)
            if m1 and m2:
                method = _no_vig(m1 + m2, MAX_PROP_OVERROUND)
        if p_open is None:
            o = _no_vig([_price((s1.get("open") or {}).get("moneyLine")), _price((s2.get("open") or {}).get("moneyLine"))])
            c = _no_vig([_price((s1.get("close") or {}).get("moneyLine")) or _side_decimal(s1),
                         _price((s2.get("close") or {}).get("moneyLine")) or _side_decimal(s2)])
            if o is not None and c is not None:
                p_open, p_close = o[0], c[0]
    if not totals and method is None and p_open is None:
        return None
    total = p_over = None
    n_books = 0
    if totals:
        total = max(totals, key=lambda ln: (len(totals[ln]), ln == consensus_line, -ln))
        p_over = round(sum(totals[total]) / len(totals[total]), 4)
        n_books = len(totals[total])
    return {"athletes": order, "total_rounds": total, "p_over": p_over, "n_total_books": n_books,
            "method": tuple(method) if method else None, "p1_open": p_open, "p1_close": p_close}


def parse_core_event(payload: Any) -> list[dict]:
    """Competitions of a core-API event in card order (first prelim ... main event).

    Each: ``{"competition_id", "start_utc", "card_segment", "match_number", "athletes": (a, b), "has_odds"}``.
    ``match_number`` 1 = main event (ESPN ``matchNumber``; when missing, the reversed card position - the last
    competition is the main event). TBA placeholders keep their ids (they never map to a fighter).
    """
    if not isinstance(payload, dict):
        return []
    comps = E._dicts(payload.get("competitions"))
    out = []
    n = len(comps)
    for k, c in enumerate(comps):
        cid = str(c.get("id") or "")
        if not cid:
            continue
        sides = sorted(E._dicts(c.get("competitors")), key=lambda s: (s.get("order") or 99))
        ath = tuple(str(s.get("id") or athlete_id_from_ref((s.get("athlete") or {}).get("$ref")) or "") or None
                    for s in sides[:2])
        if len(ath) < 2:
            ath = (ath + (None, None))[:2]
        seg = c.get("cardSegment") if isinstance(c.get("cardSegment"), dict) else {}
        out.append({
            "competition_id": cid,
            "start_utc": E._iso_z(E._parse_utc(c.get("date"))),
            "card_segment": seg.get("name") or None,
            "match_number": E._pos_int(c.get("matchNumber")) or (n - k),
            "athletes": ath,
            "has_odds": isinstance(c.get("odds"), dict),
        })
    return out


# =============================================================================== fetching
def _fetch_event(http: HttpClient, espn_event_id: str, cache_ttl: float | None) -> list[dict]:
    data, _ = E._fetch_json(http, CORE_EVENT_URL.format(event_id=espn_event_id), {"lang": "en", "region": "us"},
                            cache_ttl=cache_ttl)
    return parse_core_event(data)


def _fetch_odds(http: HttpClient, espn_event_id: str, competition_id: str, cache_ttl: float | None,
                athletes: tuple | None = None) -> dict | None:
    """``{"fav": parse_odds(..), "props": parse_props(..)}`` of one competition; None when ESPN has neither."""
    try:
        data, _ = E._fetch_json(http, ODDS_URL.format(event_id=espn_event_id, competition_id=competition_id),
                                {"lang": "en", "region": "us"}, cache_ttl=cache_ttl)
    except SourceUnavailableError as exc:
        if (exc.details or {}).get("status") == 404:
            return None
        raise
    fav, props = parse_odds(data), parse_props(data, athletes)
    return None if fav is None and props is None else {"fav": fav, "props": props}


# =============================================================================== mapping to our ids
class _Linker:
    """ESPN ids -> our event / fighter / bout ids (loaded once per run)."""

    def __init__(self) -> None:
        self.fighter_by_espn = {r["espn_id"]: r["fighter_id"] for r in db.query(
            "SELECT fighter_id, espn_id FROM fighters WHERE espn_id IS NOT NULL")}
        self.event_by_espn: dict[str, str] = {}
        for r in db.query("SELECT event_id, espn_id, status FROM events WHERE espn_id IS NOT NULL "
                          "ORDER BY CASE status WHEN 'completed' THEN 0 WHEN 'scheduled' THEN 1 ELSE 2 END"):
            self.event_by_espn.setdefault(r["espn_id"], r["event_id"])
        self._bouts: dict[str, list[dict]] = {}

    def event_bouts(self, event_id: str | None) -> list[dict]:
        """Our bouts of the event: completed bouts, else announced ones (``kind`` = bout | scheduled)."""
        if not event_id:
            return []
        if event_id not in self._bouts:
            rows = [dict(r, kind="bout") for r in db.query(
                "SELECT bout_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM bouts WHERE event_id=?",
                (event_id,))]
            if not rows:
                seen = set()
                for r in db.query("SELECT fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM scheduled_bouts "
                                  "WHERE event_id=? ORDER BY source='espn' DESC", (event_id,)):
                    key = frozenset((r["fighter1_id"] or r["fighter1_name"], r["fighter2_id"] or r["fighter2_name"]))
                    if key not in seen:
                        seen.add(key)
                        rows.append(dict(r, bout_id=None, kind="scheduled"))
            self._bouts[event_id] = rows
        return self._bouts[event_id]

    def link(self, espn_event_id: str, athletes: tuple, known: tuple = (None, None),
             names: dict[str, str] | None = None) -> dict:
        """``{"event_id", "bout_id", "fighter1_id", "fighter2_id", "ids_by_espn"}`` for one competition.

        Fighters: ``fighters.espn_id``; else the opponent of the other (mapped) fighter on our card of that event;
        else ``names`` (ESPN display names, matched against our card of that event); else ``known`` (earlier link).
        """
        event_id = self.event_by_espn.get(str(espn_event_id))
        bouts = self.event_bouts(event_id)
        ids = [self.fighter_by_espn.get(a) if a else None for a in athletes]
        for i in (0, 1):
            if ids[i] is None and names and athletes[i] in names:
                ids[i] = _match_name(names[athletes[i]], bouts)
        for i, j in ((0, 1), (1, 0)):
            if ids[i] is None and ids[j] is not None:
                opp = {(b["fighter2_id"] if b["fighter1_id"] == ids[j] else b["fighter1_id"])
                       for b in bouts if ids[j] in (b["fighter1_id"], b["fighter2_id"])}
                opp.discard(None)
                if len(opp) == 1:
                    ids[i] = opp.pop()
        for i in (0, 1):
            if ids[i] is None:
                ids[i] = known[i]
        pair = {x for x in ids if x}
        bout_id = None
        if len(pair) == 2:
            bout_id = next((b["bout_id"] for b in bouts if {b["fighter1_id"], b["fighter2_id"]} == pair), None)
        # fighter1_id / fighter2_id follow ESPN's athlete order (fighter1_espn_id / fighter2_espn_id)
        return {"event_id": event_id, "bout_id": bout_id, "fighter1_id": ids[0], "fighter2_id": ids[1],
                "ids_by_espn": {a: x for a, x in zip(athletes, ids) if a}}


def _match_name(espn_name: str | None, bouts: list[dict]) -> str | None:
    """Fighter id on our card of the same event whose name matches ``espn_name`` (exact, else unique fuzzy)."""
    key = normalize_name(espn_name)
    if not key:
        return None
    cands: dict[str, str] = {}
    for b in bouts:
        for s in ("1", "2"):
            if b.get(f"fighter{s}_id"):
                cands[b[f"fighter{s}_id"]] = normalize_name(b.get(f"fighter{s}_name"))
    exact = {fid for fid, nm in cands.items() if nm == key}
    if len(exact) == 1:
        return exact.pop()
    from rapidfuzz import fuzz

    fuzzy = {fid for fid, nm in cands.items() if nm and fuzz.token_sort_ratio(nm, key) >= 85}
    return fuzzy.pop() if len(fuzzy) == 1 else None


def _names_for(http: HttpClient, linker: _Linker, athletes: Iterable[str | None]) -> dict[str, str]:
    """ESPN display names of athletes that do not map through ``fighters.espn_id`` (athlete endpoint, cached 30 d)."""
    out = {}
    for a in athletes:
        if a and a not in linker.fighter_by_espn and a not in E.TBA_ATHLETE_IDS:
            try:
                info = E.athlete(a, http)
            except UFCPError as exc:
                log.debug("ESPN athlete %s: %s", a, exc)
                continue
            if info and info.get("name"):
                out[a] = info["name"]
    return out


# =============================================================================== storage
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _store_event(espn_event_id: str, comps: list[dict], odds: dict[str, dict | None], linker: _Linker,
                 names: dict[str, str], capture: str, now: datetime, prune: bool = False) -> dict[str, int]:
    """Write start times + favourites of one event. ``odds[cid]`` absent = not fetched (keep any existing row)."""
    fetched_at = now.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    n_fav = n_new = n_props = 0
    with db.session() as conn:
        existing = {r["espn_competition_id"]: dict(r) for r in conn.execute(
            "SELECT * FROM bout_favourites WHERE espn_event_id=?", (str(espn_event_id),)).fetchall()}
        for c in comps:
            cid = c["competition_id"]
            ex = existing.get(cid)
            link = linker.link(espn_event_id, c["athletes"],
                               known=(ex["fighter1_id"], ex["fighter2_id"]) if ex else (None, None), names=names)
            a, b = c["athletes"]
            conn.execute(
                "INSERT INTO bout_start_times(espn_competition_id, espn_event_id, event_id, fighter1_id, fighter2_id, "
                "fighter1_espn_id, fighter2_espn_id, start_utc, card_segment, match_number) VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(espn_competition_id) DO UPDATE SET espn_event_id=excluded.espn_event_id, "
                "event_id=excluded.event_id, fighter1_id=COALESCE(excluded.fighter1_id, fighter1_id), "
                "fighter2_id=COALESCE(excluded.fighter2_id, fighter2_id), fighter1_espn_id=excluded.fighter1_espn_id, "
                "fighter2_espn_id=excluded.fighter2_espn_id, start_utc=excluded.start_utc, "
                "card_segment=excluded.card_segment, match_number=excluded.match_number",
                (cid, str(espn_event_id), link["event_id"], link["fighter1_id"], link["fighter2_id"], a, b,
                 c["start_utc"], c["card_segment"], c["match_number"]))
            got = odds.get(cid)
            if got is not None and got.get("props") is not None:
                n_props += _store_props(conn, str(espn_event_id), c, got["props"], link, capture, fetched_at)
            o = got.get("fav") if got is not None else None
            if o is None or (ex and ex["is_final"]):
                # not fetched / no line now (an earlier capture is kept) / frozen line: only refresh the links
                if ex:
                    fav_id = link["ids_by_espn"].get(ex["favourite_espn_id"]) or ex["favourite_id"]
                    conn.execute("UPDATE bout_favourites SET event_id=?, bout_id=?, fighter1_id=?, fighter2_id=?, "
                                 "favourite_id=? WHERE espn_competition_id=?",
                                 (link["event_id"] or ex["event_id"], link["bout_id"], link["fighter1_id"],
                                  link["fighter2_id"], fav_id, cid))
                continue
            fav_id = link["ids_by_espn"].get(o["favourite_espn_id"]) if o["favourite_espn_id"] else None
            final = 1 if capture == "archive" else 0
            conn.execute(
                "INSERT INTO bout_favourites(espn_competition_id, espn_event_id, event_id, bout_id, fighter1_id, "
                "fighter2_id, fighter1_espn_id, fighter2_espn_id, favourite_espn_id, favourite_id, p_favourite, source, "
                "fetched_at, is_final, capture) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(espn_competition_id) DO UPDATE SET event_id=excluded.event_id, bout_id=excluded.bout_id, "
                "fighter1_id=excluded.fighter1_id, fighter2_id=excluded.fighter2_id, "
                "fighter1_espn_id=excluded.fighter1_espn_id, fighter2_espn_id=excluded.fighter2_espn_id, "
                "favourite_espn_id=excluded.favourite_espn_id, favourite_id=excluded.favourite_id, "
                "p_favourite=excluded.p_favourite, fetched_at=excluded.fetched_at, is_final=excluded.is_final, "
                "capture=excluded.capture WHERE bout_favourites.is_final = 0",
                (cid, str(espn_event_id), link["event_id"], link["bout_id"], link["fighter1_id"], link["fighter2_id"],
                 a, b, o["favourite_espn_id"], fav_id, o["p_favourite"], SOURCE, fetched_at, final, capture))
            n_fav += 1
            n_new += ex is None
        if prune:   # bouts dropped from an upcoming card: forget their (never final) lines and start times
            keep = {c["competition_id"] for c in comps}
            for cid, ex in existing.items():
                if cid not in keep and not ex["is_final"]:
                    conn.execute("DELETE FROM bout_favourites WHERE espn_competition_id=?", (cid,))
            for (cid,) in conn.execute("SELECT espn_competition_id FROM bout_props WHERE espn_event_id=? AND "
                                       "is_final=0", (str(espn_event_id),)).fetchall():
                if cid not in keep:
                    conn.execute("DELETE FROM bout_props WHERE espn_competition_id=?", (cid,))
            for (cid,) in conn.execute("SELECT espn_competition_id FROM bout_start_times WHERE espn_event_id=?",
                                       (str(espn_event_id),)).fetchall():
                if cid not in keep:
                    conn.execute("DELETE FROM bout_start_times WHERE espn_competition_id=?", (cid,))
    return {"favourites": n_fav, "new": n_new, "props": n_props}


def _store_props(conn, espn_event_id: str, c: dict, pr: dict, link: dict, capture: str, fetched_at: str) -> int:
    """Upsert one competition's props (``parse_props``) in card order; a frozen row is never overwritten."""
    if tuple(pr.get("athletes") or ()) != tuple(c["athletes"]):
        return 0
    m = pr.get("method") or (None,) * 6
    final = 1 if capture == "archive" else 0
    cur = conn.execute(
        "INSERT INTO bout_props(espn_competition_id, espn_event_id, event_id, bout_id, fighter1_id, fighter2_id, "
        "fighter1_espn_id, fighter2_espn_id, total_rounds, p_over, n_total_books, p1_ko, p1_sub, p1_dec, p2_ko, "
        "p2_sub, p2_dec, p1_open, p1_close, fetched_at, is_final, capture) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(espn_competition_id) DO UPDATE SET event_id=excluded.event_id, bout_id=excluded.bout_id, "
        "fighter1_id=excluded.fighter1_id, fighter2_id=excluded.fighter2_id, total_rounds=excluded.total_rounds, "
        "p_over=excluded.p_over, n_total_books=excluded.n_total_books, p1_ko=excluded.p1_ko, "
        "p1_sub=excluded.p1_sub, p1_dec=excluded.p1_dec, p2_ko=excluded.p2_ko, p2_sub=excluded.p2_sub, "
        "p2_dec=excluded.p2_dec, p1_open=excluded.p1_open, p1_close=excluded.p1_close, "
        "fetched_at=excluded.fetched_at, is_final=excluded.is_final, capture=excluded.capture "
        "WHERE bout_props.is_final = 0",
        (c["competition_id"], espn_event_id, link["event_id"], link["bout_id"], link["fighter1_id"],
         link["fighter2_id"], c["athletes"][0], c["athletes"][1], pr.get("total_rounds"), pr.get("p_over"),
         pr.get("n_total_books") or 0, *m, pr.get("p1_open"), pr.get("p1_close"), fetched_at, final, capture))
    return int(cur.rowcount > 0)


def freeze_started(now: datetime | None = None) -> int:
    """Mark every pre-fight line whose bout (card segment) has started as final: it is never overwritten again."""
    now_s = E._iso_z(now or _now())
    with db.session() as conn:
        conn.execute(
            "UPDATE bout_props SET is_final=1 WHERE is_final=0 AND espn_competition_id IN "
            "(SELECT espn_competition_id FROM bout_start_times WHERE start_utc IS NOT NULL AND start_utc <= ?)",
            (now_s,))
        cur = conn.execute(
            "UPDATE bout_favourites SET is_final=1 WHERE is_final=0 AND espn_competition_id IN "
            "(SELECT espn_competition_id FROM bout_start_times WHERE start_utc IS NOT NULL AND start_utc <= ?)",
            (now_s,))
        return cur.rowcount or 0


def relink() -> dict[str, int]:
    """Re-map stored rows to our ids (offline): new ``fighters.espn_id`` links, results ingested since the capture."""
    linker = _Linker()
    n = 0
    with db.session() as conn:
        for table in ("bout_favourites", "bout_props", "bout_start_times"):
            for r in [dict(x) for x in conn.execute(f"SELECT * FROM {table}").fetchall()]:
                link = linker.link(r["espn_event_id"], (r["fighter1_espn_id"], r["fighter2_espn_id"]),
                                   known=(r["fighter1_id"], r["fighter2_id"]))
                upd = {"event_id": link["event_id"] or r["event_id"],
                       "fighter1_id": link["fighter1_id"], "fighter2_id": link["fighter2_id"]}
                if table != "bout_start_times":
                    upd["bout_id"] = link["bout_id"]
                    if r.get("favourite_espn_id"):
                        upd["favourite_id"] = link["ids_by_espn"].get(r["favourite_espn_id"]) or r["favourite_id"]
                if any(upd[k] != r[k] for k in upd):
                    sets = ", ".join(f"{k}=?" for k in upd)
                    conn.execute(f"UPDATE {table} SET {sets} WHERE espn_competition_id=?",
                                 (*upd.values(), r["espn_competition_id"]))
                    n += 1
    return {"relinked": n}


# =============================================================================== pipeline step
def update_upcoming(http: HttpClient | None = None, now: datetime | None = None,
                    progress: ProgressFn | None = None) -> dict[str, Any]:
    """Every scheduled event with an ESPN id (and events of the last two days): start times + latest lines."""
    http = E._client(http)
    now = now or _now()
    since = (now - timedelta(days=2)).date().isoformat()
    events = db.query("SELECT espn_id, MIN(date) AS date FROM events WHERE espn_id IS NOT NULL AND status != 'cancelled' "
                      "AND (status='scheduled' OR date >= ?) GROUP BY espn_id ORDER BY date", (since,))
    linker = _Linker()
    out = {"events": 0, "bouts": 0, "with_line": 0, "failed": 0}
    for k, ev in enumerate(events):
        eid = ev["espn_id"]
        if progress:
            progress(k / max(1, len(events)), f"ESPN lines: upcoming event {k + 1}/{len(events)}")
        ttl = page_ttl(UPCOMING_TTL, ev["date"], now)     # a refresh run just before the card needs the lines of now
        try:
            comps = _fetch_event(http, eid, ttl)
            # lines of bouts that have started are never read here (they could be in-play); a bout without a
            # pre-fight capture gets ESPN's archived line from the backfill once the event is over
            odds = {c["competition_id"]: _fetch_odds(http, eid, c["competition_id"], ttl, c["athletes"])
                    for c in comps if c["has_odds"] and not _started(c, now)}
            odds = {cid: o for cid, o in odds.items() if o is not None}    # no line now: keep an earlier capture
            names = _names_for(http, linker, (a for c in comps for a in c["athletes"]))
            _store_event(eid, comps, odds, linker, names, "pre_fight", now,
                         prune=not any(_started(c, now) for c in comps))
        except UFCPError as exc:
            out["failed"] += 1
            log.warning("ESPN lines for event %s failed: %s", eid, exc)
            continue
        out["events"] += 1
        out["bouts"] += len(comps)
        out["with_line"] += sum(1 for o in odds.values() if o.get("fav") is not None)
    out["frozen"] = freeze_started(now)
    return out


def _started(c: dict, now: datetime) -> bool:
    s = E._parse_utc(c.get("start_utc"))
    return s is not None and s <= now


def backfill(max_minutes: float = 20.0, http: HttpClient | None = None, now: datetime | None = None,
             since: str = BACKFILL_FROM, progress: ProgressFn | None = None) -> dict[str, Any]:
    """Completed UFC events since ``since``: ESPN's archived pre-fight lines + start times, newest events first.

    Resumable (``espn_odds_status``) and limited by ``max_minutes``. Responses are not cached (the results live in
    the database). Lines of bouts already captured before the start are kept (frozen).
    """
    http = E._client(http)
    now = now or _now()
    freeze_started(now)         # a pre-fight capture of a bout that has started is never replaced by the archive
    settle = (now - timedelta(days=1)).date().isoformat()   # events of the last day may still be running
    todo = db.query(
        "SELECT e.espn_id, MAX(e.date) AS date FROM events e LEFT JOIN espn_odds_status s ON s.espn_event_id=e.espn_id "
        "AND (s.version=? OR s.n_lines=0) WHERE e.status='completed' AND e.espn_id IS NOT NULL AND e.date >= ? "
        "AND e.date < ? AND s.espn_event_id IS NULL GROUP BY e.espn_id ORDER BY date DESC",
        (STATUS_VERSION, since, settle))
    linker = _Linker()
    t0 = time.monotonic()
    out = {"todo": len(todo), "events": 0, "bouts": 0, "with_line": 0, "failed": 0, "stopped_early": False}
    for k, ev in enumerate(todo):
        if time.monotonic() - t0 > max_minutes * 60:
            out["stopped_early"] = True
            log.warning("ESPN lines backfill: time budget of %.0f min used after %d/%d events; the rest continue "
                        "next run", max_minutes, k, len(todo))
            break
        if progress and k % 5 == 0:
            progress(k / max(1, len(todo)), f"ESPN lines backfill {k}/{len(todo)}")
        eid = ev["espn_id"]
        try:
            comps = _fetch_event(http, eid, None)
            odds = {c["competition_id"]: _fetch_odds(http, eid, c["competition_id"], None, c["athletes"])
                    for c in comps if c["has_odds"]}
            names = _names_for(http, linker, (a for c in comps for a in c["athletes"]))
            _store_event(eid, comps, odds, linker, names, "archive", now)
        except UFCPError as exc:
            out["failed"] += 1
            log.warning("ESPN lines backfill: event %s failed: %s", eid, exc)
            continue
        n_odds = sum(1 for v in odds.values() if v is not None and v.get("fav") is not None)
        with db.session() as conn:
            conn.execute("INSERT OR REPLACE INTO espn_odds_status(espn_event_id, event_date, n_competitions, n_lines, "
                         "done_at, version) VALUES (?,?,?,?,?,?)",
                         (eid, ev["date"], len(comps), n_odds, db.utcnow_iso(), STATUS_VERSION))
        out["events"] += 1
        out["bouts"] += len(comps)
        out["with_line"] += n_odds
    out["remaining"] = len(todo) - out["events"] - out["failed"]
    return out


def update(progress: ProgressFn | None = None, max_minutes: float = 20.0) -> dict[str, Any]:
    """Pipeline step: upcoming lines + start times, then the historical backfill within ``max_minutes``."""
    prog = progress or (lambda p, m: None)
    out: dict[str, Any] = {"upcoming": update_upcoming(progress=lambda p, m: prog(0.2 * p, m))}
    out["backfill"] = backfill(max_minutes=max_minutes, progress=lambda p, m: prog(0.2 + 0.75 * p, m))
    out.update(relink())
    out["coverage"] = coverage()
    return out


# =============================================================================== API for the rest of the site
def favourites_by_bout() -> dict[str, tuple[str, float]]:
    """``{bout_id: (favourite_id, p_favourite)}`` for completed bouts with a known favourite (pick'ems left out).

    ``p_favourite`` is the no-vig implied probability of the favourite (> 0.5) - for internal comparisons only.
    """
    return {r["bout_id"]: (r["favourite_id"], r["p_favourite"]) for r in db.query(
        "SELECT bout_id, favourite_id, p_favourite FROM bout_favourites "
        "WHERE bout_id IS NOT NULL AND favourite_id IS NOT NULL AND p_favourite IS NOT NULL")}


# captures that are pre-fight lines by construction: ``pre_fight`` is read before the bout's segment starts and frozen
# afterwards; ``archive`` is ESPN's stored pre-fight (closing) line with in-play feeds skipped (see the docstring)
PRE_FIGHT_CAPTURES = ("pre_fight", "archive")


def lines_by_bout() -> dict[str, tuple[str | None, float]]:
    """``{bout_id: (favourite_id or None, p_favourite)}`` for completed bouts with a pre-fight line, pick'ems included
    (``favourite_id`` None, ``p_favourite`` 0.5). Lines whose favourite is not mapped to our fighters are left out.

    For the fight-pick model's market feature (internal; the numbers are never exported)."""
    rows = db.query(
        "SELECT bout_id, favourite_id, favourite_espn_id, p_favourite FROM bout_favourites WHERE bout_id IS NOT NULL "
        "AND p_favourite IS NOT NULL AND capture IN (%s)" % ",".join("?" * len(PRE_FIGHT_CAPTURES)), PRE_FIGHT_CAPTURES)
    out: dict[str, tuple[str | None, float]] = {}
    for r in rows:
        if r["favourite_id"]:
            out[r["bout_id"]] = (r["favourite_id"], float(r["p_favourite"]))
        elif r["favourite_espn_id"] is None:          # pick'em
            out[r["bout_id"]] = (None, 0.5)
    return out


_PROP_COLS = ("fighter1_id, fighter2_id, total_rounds, p_over, n_total_books, p1_ko, p1_sub, p1_dec, p2_ko, p2_sub, "
              "p2_dec, p1_open, p1_close")


def _props_row(r: dict) -> dict[str, Any] | None:
    """A bout_props row keyed by our fighter ids: ``{"total_rounds", "p_over", "method": {fighter_id: (p_ko, p_sub,
    p_dec)} | None, "open": {fighter_id: p_win} | None, "close": {..} | None}``; None without both fighters."""
    f1, f2 = r["fighter1_id"], r["fighter2_id"]
    if not f1 or not f2 or f1 == f2:
        return None
    m = [r[k] for k in ("p1_ko", "p1_sub", "p1_dec", "p2_ko", "p2_sub", "p2_dec")]
    have_total = r["total_rounds"] is not None and r["p_over"] is not None
    return {"total_rounds": float(r["total_rounds"]) if have_total else None,
            "p_over": float(r["p_over"]) if have_total else None,
            "method": {f1: tuple(float(v) for v in m[:3]), f2: tuple(float(v) for v in m[3:])}
            if all(v is not None for v in m) else None,
            "open": {f1: float(r["p1_open"]), f2: 1.0 - float(r["p1_open"])} if r["p1_open"] is not None else None,
            "close": {f1: float(r["p1_close"]), f2: 1.0 - float(r["p1_close"])} if r["p1_close"] is not None else None}


def props_by_bout() -> dict[str, dict[str, Any]]:
    """``{bout_id: _props_row}`` for completed bouts with pre-fight total-rounds / method / opening lines.

    For the fight-pick model's method and round inputs (internal; the numbers are never exported or shown)."""
    try:
        rows = db.query("SELECT bout_id, %s FROM bout_props WHERE bout_id IS NOT NULL AND capture IN (%s)"
                        % (_PROP_COLS, ",".join("?" * len(PRE_FIGHT_CAPTURES))), PRE_FIGHT_CAPTURES)
    except Exception:
        return {}
    out = {}
    for r in rows:
        v = _props_row(r)
        if v is not None:
            out[r["bout_id"]] = v
    return out


def upcoming_props(event_id: str, f1_id: str, f2_id: str) -> dict[str, Any] | None:
    """The latest total-rounds / method / opening lines of an announced bout (``_props_row``); None without."""
    if not (event_id and f1_id and f2_id):
        return None
    try:
        r = _pair_row("bout_props", _PROP_COLS, event_id, f1_id, f2_id)
    except Exception:
        return None
    return _props_row(r) if r else None


def props_coverage() -> list[dict]:
    """Completed bouts per year with a total-rounds line, method-of-victory odds and an opening line (diagnostics)."""
    return db.query(
        "SELECT substr(e.date,1,4) AS year, COUNT(b.bout_id) AS bouts, COUNT(p.total_rounds) AS with_total, "
        "COUNT(p.p1_ko) AS with_method, COUNT(p.p1_open) AS with_open "
        "FROM bouts b JOIN events e ON e.event_id=b.event_id LEFT JOIN bout_props p ON p.bout_id=b.bout_id "
        "WHERE e.date >= ? GROUP BY year ORDER BY year", (BACKFILL_FROM,))


def upcoming_line(event_id: str, f1_id: str, f2_id: str) -> tuple[str | None, float] | None:
    """Like :func:`upcoming_favourite`, but a pick'em is ``(None, 0.5)`` instead of None. None = no line."""
    if not (event_id and f1_id and f2_id):
        return None
    r = _pair_row("bout_favourites", "favourite_id, favourite_espn_id, p_favourite", event_id, f1_id, f2_id)
    if not r or r["p_favourite"] is None:
        return None
    if r["favourite_id"]:
        return r["favourite_id"], float(r["p_favourite"])
    return (None, 0.5) if r["favourite_espn_id"] is None else None


def _pair_row(table: str, cols: str, event_id: str, f1: str, f2: str) -> dict | None:
    rows = db.query(f"SELECT {cols} FROM {table} WHERE event_id=? AND ((fighter1_id=? AND fighter2_id=?) OR "
                    f"(fighter1_id=? AND fighter2_id=?)) LIMIT 1", (event_id, f1, f2, f2, f1))
    return rows[0] if rows else None


def upcoming_favourite(event_id: str, f1_id: str, f2_id: str) -> tuple[str, float] | None:
    """``(favourite_id, p_favourite)`` of a bout on ``event_id`` (latest line, or the last one before the start)."""
    if not (event_id and f1_id and f2_id):
        return None
    r = _pair_row("bout_favourites", "favourite_id, p_favourite", event_id, f1_id, f2_id)
    if not r or not r["favourite_id"] or r["p_favourite"] is None:
        return None
    return r["favourite_id"], r["p_favourite"]


def bout_start_utc(event_id: str, f1_id: str, f2_id: str) -> str | None:
    """Scheduled UTC start (``YYYY-MM-DDTHH:MMZ``) of the bout's card segment, as ESPN lists it."""
    if not (event_id and f1_id and f2_id):
        return None
    r = _pair_row("bout_start_times", "start_utc", event_id, f1_id, f2_id)
    return r["start_utc"] if r else None


def event_start_times(event_id: str) -> dict[str, str | None]:
    """``{"first_bout_utc", "main_card_utc", "main_event_utc"}`` of an event (UTC, ``YYYY-MM-DDTHH:MMZ``).

    * ``first_bout_utc``: earliest competition start (the first prelim bout).
    * ``main_card_utc``: earliest start in ESPN's ``main`` card segment; when ESPN gives no segments, the latest
      distinct start time on the card (ESPN dates each bout with its segment's start, so the main card is the
      last-starting group).
    * ``main_event_utc``: ESPN's start of the main event (``matchNumber`` 1). ESPN lists the main card's start for
      it, not the (later) walk-out time.
    All None when ESPN has no times for the event.
    """
    rows = db.query("SELECT start_utc, card_segment, match_number FROM bout_start_times "
                    "WHERE event_id=? AND start_utc IS NOT NULL", (event_id,))
    out: dict[str, str | None] = {"first_bout_utc": None, "main_card_utc": None, "main_event_utc": None}
    if not rows:
        return out
    starts = sorted(r["start_utc"] for r in rows)
    out["first_bout_utc"] = starts[0]
    main_seg = sorted(r["start_utc"] for r in rows if r["card_segment"] == "main")
    out["main_card_utc"] = main_seg[0] if main_seg else starts[-1]
    main = min(rows, key=lambda r: (r["match_number"] if r["match_number"] is not None else 999))
    out["main_event_utc"] = main["start_utc"]
    return out


def coverage() -> dict[str, Any]:
    """Counts for diagnostics: upcoming bouts with a line, completed bouts with a favourite by year, and how often
    the favourite won (a sanity check that the archived lines are pre-fight lines)."""
    up = db.query(
        "SELECT COUNT(*) AS bouts, SUM(f.favourite_id IS NOT NULL) AS with_favourite "
        "FROM bout_start_times t JOIN events e ON e.event_id=t.event_id "
        "LEFT JOIN bout_favourites f ON f.espn_competition_id=t.espn_competition_id "
        "WHERE e.status='scheduled'")[0]
    by_year = db.query(
        "SELECT substr(e.date,1,4) AS year, COUNT(b.bout_id) AS bouts, COUNT(f.bout_id) AS with_favourite, "
        "SUM(CASE WHEN f.bout_id IS NOT NULL AND b.winner_id IS NOT NULL THEN 1 ELSE 0 END) AS decided, "
        "SUM(CASE WHEN f.favourite_id = b.winner_id THEN 1 ELSE 0 END) AS favourite_won "
        "FROM bouts b JOIN events e ON e.event_id=b.event_id "
        "LEFT JOIN bout_favourites f ON f.bout_id=b.bout_id AND f.favourite_id IS NOT NULL "
        "WHERE e.date >= ? GROUP BY year ORDER BY year", (BACKFILL_FROM,))
    first = db.query("SELECT MIN(e.date) AS d FROM bout_favourites f JOIN events e ON e.event_id=f.event_id")[0]["d"]
    return {"upcoming_bouts": up["bouts"] or 0, "upcoming_with_favourite": up["with_favourite"] or 0,
            "first_event_with_line": first, "by_year": by_year, "props_by_year": props_coverage()}
