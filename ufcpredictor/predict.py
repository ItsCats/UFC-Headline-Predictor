"""Live prediction for an upcoming (or hypothetical) UFC event.

Flow: resolve the event -> load today's point-in-time state -> known bookings from
announced cards and the rankings' "next fight" column -> candidate pool -> stage-A
retrieval -> candidate matchups -> calibrated probabilities from every model -> explanations.
Every prediction is logged so it can be scored once the real main event is known.
"""
from __future__ import annotations

import json
import math
import re
import threading
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from . import db
from .backtest import label, load_report
from .config import get_settings
from .errors import DataValidationError, EventResolutionError, ModelError, NotTrainedError
from .features.builder import BOOKING_WINDOW_AFTER, EventSpec, FeatureContext, stage_a_matrix
from .features.candidates import generate_pairs
from .features.dataset import fingerprint
from .ingest import normalize as N
from .logging_setup import get_logger
from .training import load_bundle, score_all

log = get_logger("predict")

DISCLAIMER = ("These are statistical model estimates of who the UFC will book as the main event, learned from historical "
              "booking patterns. They are not guarantees, inside information or betting advice. The 'other' share is the "
              "model's probability that the main event is a pairing not listed (e.g. a debut, a returning star, a catch-weight "
              "booking or a fighter outside the candidate set).")

_lock = threading.Lock()
_live: dict[str, Any] = {}


# ===================================================================== live context
def live_context() -> FeatureContext:
    """FeatureContext cached until the database changes."""
    fp = fingerprint(get_settings().model)
    with _lock:
        if _live.get("fp") != fp:
            log.info("building live feature context (%s)", fp)
            _live.clear()
            _live["ctx"] = FeatureContext(get_settings().model)
            _live["fp"] = fp
        return _live["ctx"]


def live_cutoff() -> str:
    """Use everything known up to now (features use data strictly before the cutoff)."""
    return (date.today() + timedelta(days=1)).isoformat()


def current_frame() -> pd.DataFrame:
    """Point-in-time features of every pool fighter as of now (for profiles / dashboard)."""
    ctx = live_context()
    cutoff = live_cutoff()
    with _lock:
        # keyed on the cutoff too: a server left running past midnight must not keep yesterday's layoffs / activity
        if "ff" in _live and _live.get("ff_cutoff") == cutoff:
            return _live["ff"]
    spec = EventSpec(None, "current", (date.today() + timedelta(days=60)).isoformat(), "numbered", None)
    ff = ctx.fighter_frame(spec, cutoff, bookings=known_bookings(None, ctx))
    with _lock:
        _live["ff"] = ff
        _live["ff_cutoff"] = cutoff
    return ff


# ===================================================================== events
def upcoming_events() -> list[dict[str, Any]]:
    today = date.today().isoformat()
    evs = db.query("SELECT * FROM events WHERE status='scheduled' AND date>=? ORDER BY date", (today,))
    out = []
    for e in evs:
        bouts = db.query("SELECT * FROM scheduled_bouts WHERE event_id=? ORDER BY is_main_event DESC, bout_order", (e["event_id"],))
        sources = sorted({b["source"] for b in bouts} | {e["source"]})
        out.append({**e, "announced_main_event": announced_main(e, bouts), "sources": sources,
                    "days_until": (date.fromisoformat(e["date"]) - date.today()).days})
    return out


def announced_main(event: dict, bouts: list[dict] | None = None) -> dict | None:
    """Main event if a source has announced it (card position 0 / marked main event, or 'A vs. B' in the official name)."""
    bouts = bouts if bouts is not None else db.query("SELECT * FROM scheduled_bouts WHERE event_id=?", (event["event_id"],))
    mains = [b for b in bouts if b["is_main_event"]]
    if mains:
        # prefer ESPN (structured card order), then Wikipedia
        mains.sort(key=lambda b: {"espn": 0, "wikipedia": 1}.get(b["source"], 2))
        b = mains[0]
        return {"fighter1": b["fighter1_name"], "fighter2": b["fighter2_name"], "fighter1_id": b["fighter1_id"],
                "fighter2_id": b["fighter2_id"], "source": b["source"]}
    hl = N.headliners_from_event_name(event.get("name"))
    if hl:
        return {"fighter1": hl[0], "fighter2": hl[1], "fighter1_id": None, "fighter2_id": None, "source": "event title"}
    return None


def _numbered_cadence() -> tuple[int | None, str | None, float]:
    rows = db.query("SELECT event_number, date FROM events WHERE event_number IS NOT NULL ORDER BY date")
    if not rows:
        return None, None, 28.0
    recent = [r for r in rows if r["date"] >= (date.today() - timedelta(days=730)).isoformat()]
    gaps = []
    for a, b in zip(recent, recent[1:]):
        if b["event_number"] > a["event_number"]:
            gaps.append((date.fromisoformat(b["date"]) - date.fromisoformat(a["date"])).days / (b["event_number"] - a["event_number"]))
    last = rows[-1]
    return last["event_number"], last["date"], float(np.median(gaps)) if gaps else 28.0


_VS_RE = re.compile(r"(.+?)\s+vs\.?\s+(.+?)(?:\s+\d+)?\s*$", re.I)


def _headliner_key(text: str | None) -> frozenset[str] | None:
    """{'prochazka', 'stirling'} for 'UFC Fight Night: Procházka vs. Stirling' or 'Procházka vs Stirling'."""
    if not text:
        return None
    tail = text.split(":", 1)[1] if ":" in text else text
    m = _VS_RE.match(tail.strip())
    if not m:
        return None
    a, b = N.normalize_name(m.group(1)), N.normalize_name(m.group(2))
    return frozenset((a, b)) if a and b and a != b else None


def _validate_date(value: str | None) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return date.fromisoformat(str(value).strip()[:10]).isoformat()
    except ValueError:
        raise DataValidationError(f"Invalid date {value!r}; use YYYY-MM-DD (e.g. 2027-03-07).",
                                  hint="Give the event date as YYYY-MM-DD or leave it empty.") from None


def _find_event(q: str, rows: list[dict]) -> tuple[dict | None, str | None]:
    """Tiered lookup (rows sorted newest first). Generic brand names ('UFC Fight Night', 'Noche UFC') never match
    an arbitrary card of that brand: a query with headliners must match the full name or the headliners."""
    qn_full = N.normalize_name(q)
    qn = N.normalize_name(N.strip_headliners(q))
    num = N.event_number(q)
    fn_num = N.fight_night_number(q)
    q_heads = _headliner_key(q)
    tiers = [
        lambda e: e["event_id"] == q,
        lambda e: N.normalize_name(e["name"]) == qn_full,
        lambda e: num is not None and e.get("event_number") == num,
        lambda e: fn_num is not None and N.fight_night_number(e["name"]) == fn_num,
        # distinctive base names only ('UFC Freedom 250', 'UFC on FOX 30'): a base without digits is just a brand
        lambda e: (num is None and fn_num is None and any(ch.isdigit() for ch in qn)
                   and N.normalize_name(N.strip_headliners(e["name"])) == qn),
        # headliners ('Procházka vs Stirling'); if a brand is given too it must agree ('UFC Fight Night: Smith vs.
        # Jones' is not UFC 235: Jones vs. Smith)
        lambda e: (num is None and fn_num is None and q_heads is not None
                   and _headliner_key(e["name"]) == q_heads
                   and (":" not in q or N.event_type(q) == N.event_type(e["name"]))),
    ]
    # within a tier prefer upcoming cards (soonest first), then past ones (newest first): two cards can share a
    # name ('UFC Fight Night: Dallas') or headliners (rematches)
    today = date.today().isoformat()
    upcoming = sorted((e for e in rows if e["status"] == "scheduled" and (e.get("date") or "") >= today),
                      key=lambda e: e["date"])
    ordered = upcoming + [e for e in rows if not (e["status"] == "scheduled" and (e.get("date") or "") >= today)]
    for t in tiers:
        for e in ordered:
            if t(e):
                return e, None
    if q_heads is None and num is None and fn_num is None and qn:
        # brand only ('UFC Fight Night'): the next upcoming card of that brand
        nxt = [e for e in rows if e["status"] == "scheduled" and (e.get("date") or "") >= today
               and N.normalize_name(N.strip_headliners(e["name"])) == qn]
        if nxt:
            e = min(nxt, key=lambda r: r["date"])
            return e, f"'{q}' matched the next upcoming event of that name: {e['name']} ({e['date']})."
    return None, None


def resolve_event(query: str, date_override: str | None = None, country: str | None = None,
                  event_type: str | None = None) -> dict[str, Any]:
    """Find a scheduled event matching the query, or build a clearly-labelled hypothetical one."""
    q = (query or "").strip()
    if not q:
        raise EventResolutionError("No event given.")
    date_override = _validate_date(date_override)
    notes: list[str] = []
    rows = db.query("SELECT * FROM events WHERE status IN ('scheduled','completed') ORDER BY date DESC")
    num = N.event_number(q)
    fn_num = N.fight_night_number(q)
    match, match_note = _find_event(q, rows)
    if match_note:
        notes.append(match_note)
    if match:
        if match["status"] == "completed" and not date_override:
            notes.append("This event has already taken place - the prediction is computed as of today and is shown for "
                         "reference only (use the Model Performance page for honest historical evaluation).")
        ev = dict(match)
        ev["hypothetical"] = False
        ev["date_estimated"] = False
    else:
        if num is None and fn_num is None and not date_override:
            raise EventResolutionError(f"Could not find an event matching '{q}'.",
                                       details={"query": q})
        ev = {"event_id": None, "name": q.strip(), "location_raw": None, "country": None, "venue": None,
              "event_type": N.event_type(q), "event_number": num, "status": "hypothetical", "hypothetical": True,
              "date_estimated": False}
        if date_override:
            ev["date"] = date_override
        elif num is not None:
            last_num, last_date, cadence = _numbered_cadence()
            if last_num is None or num <= last_num:
                raise EventResolutionError(f"'{q}' is not in the schedule and its date cannot be estimated; please give a date.")
            ev["date"] = (date.fromisoformat(last_date) + timedelta(days=round(cadence * (num - last_num)))).isoformat()
            ev["date_estimated"] = True
            notes.append(f"'{q}' has not been scheduled yet. Its date ({ev['date']}) is estimated from the recent pace of "
                         f"numbered events (one every {cadence:.0f} days since UFC {last_num} on {last_date}). "
                         "Location is unknown, so home-country effects are not applied.")
        else:
            raise EventResolutionError(f"'{q}' is not in the schedule; please provide a date for a hypothetical event.")
        notes.append("Hypothetical event: not found in any source's schedule.")
    if date_override:
        ev["date"] = date_override
    if country:
        ev["country"] = N.canonical_country(country) or country
    if event_type:
        ev["event_type"] = event_type
    if ev.get("event_type") == "other":
        notes.append("Developmental shows (Road to UFC / Contender Series) were excluded from training; estimates are unreliable.")
    ev["notes"] = notes
    return ev


# ===================================================================== bookings
def known_bookings(event: dict | None, ctx: FeatureContext) -> dict[str, dict]:
    """Announced bouts on OTHER upcoming cards (ESPN / Wikipedia / UFCStats) + rankings 'next fight' column."""
    today = date.today().isoformat()
    rows = db.query(
        """SELECT s.*, e.date AS event_date, e.name AS event_name FROM scheduled_bouts s JOIN events e ON e.event_id=s.event_id
           WHERE e.date >= ? AND e.status='scheduled'""", (today,))
    out: dict[str, dict] = {}
    ev_id = event.get("event_id") if event else None
    for r in rows:
        if ev_id and r["event_id"] == ev_id:
            continue
        for fid, opp in ((r["fighter1_id"], r["fighter2_name"]), (r["fighter2_id"], r["fighter1_name"])):
            if fid and fid not in out:
                out[fid] = {"date": r["event_date"], "event": r["event_name"], "opponent": opp, "source": r["source"]}
    snap = ctx.ranks.at(live_cutoff())
    if snap:
        evs = {N.normalize_name(N.strip_headliners(e["name"])): e for e in db.query(
            "SELECT name, date, event_id FROM events WHERE status='scheduled'")}
        by_id = {e["event_id"]: e for e in evs.values()}
        for fid, ev_text in snap.next_fight.items():
            if fid in out or not ev_text:
                continue
            # the event the rankings text names, resolved like the training features (features/next_fight.py)
            resolved = snap.next_fight_event.get(fid)
            if resolved and resolved not in by_id and ctx.ranks.events is not None \
                    and (ctx.ranks.events.date_of(resolved) or today) < today:
                continue        # outdated listing: that card has already taken place
            e = by_id.get(resolved) if resolved else evs.get(N.normalize_name(N.strip_headliners(ev_text)))
            if e and ev_id and e["event_id"] == ev_id:
                continue
            if e is None and ev_text and event and N.normalize_name(N.strip_headliners(ev_text)) == N.normalize_name(N.strip_headliners(event.get("name", ""))):
                continue
            out[fid] = {"date": e["date"] if e else None, "event": ev_text, "opponent": None,
                        "source": f"{snap.source} rankings 'next fight'"}
    return out


def booking_features(bookings: dict[str, dict], event_date: str, cutoff: str) -> dict[str, dict]:
    """The subset of known bookings the model may see as 'booked': bouts on another card between the cutoff and
    the target event + BOOKING_WINDOW_AFTER days (the training-time proxy's window, FeatureContext.booking_proxy).
    A fighter booked months after the target event was never 'booked' in training, so those are dropped.

    The proxy's second bound (only bouts within BOOKING_KNOWN_DAYS of the cutoff) models which cards were already
    announced in the past; live, the announced cards are known exactly, so it is not applied. Otherwise an event
    more than 56 days away would ignore the bookings closest to it (UFC 337 would still rank the UFC 336 main
    event, four weeks earlier, as its favourite). Bookings without a date (rankings 'next fight' text for a card
    not in the schedule) are kept. The full dict is still used for display."""
    end = (date.fromisoformat(event_date) + timedelta(days=BOOKING_WINDOW_AFTER)).isoformat()
    start = (date.fromisoformat(cutoff) - timedelta(days=1)).isoformat()      # live cutoff is tomorrow; today's cards count
    return {f: b for f, b in bookings.items() if not b.get("date") or start <= b["date"] <= end}


def same_card_bookings(event: dict) -> dict[str, dict]:
    if not event.get("event_id"):
        return {}
    rows = db.query("SELECT * FROM scheduled_bouts WHERE event_id=? AND is_main_event=0", (event["event_id"],))
    out = {}
    for r in rows:
        for fid, opp in ((r["fighter1_id"], r["fighter2_name"]), (r["fighter2_id"], r["fighter1_name"])):
            if fid:
                out[fid] = {"opponent": opp, "source": r["source"]}
    return out


# ===================================================================== summaries
def fighter_summary(fid: str, ff: pd.DataFrame, ctx: FeatureContext, bookings: dict | None = None) -> dict[str, Any]:
    r = ff.loc[fid] if fid in ff.index else None
    st = ctx.history.state_at(live_cutoff(), [fid])
    s = st.iloc[0] if len(st) else None
    name = ctx.names.get(fid, fid)

    def num(x):
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    rec = "0-0-0"
    last = None
    if s is not None:
        rec = f"{int(s['wins'])}-{int(s['losses'])}-{int(s['draws'])}" + (f" ({int(s['ncs'])} NC)" if s["ncs"] else "")
        last = {"date": s["date"], "event": s["event_name"], "opponent": s["opp_name"],
                "result": s["res"], "method": s["method"], "round": None if pd.isna(s["round"]) else int(s["round"])}
    booking = (bookings or {}).get(fid)
    rank = None
    if r is not None and not pd.isna(r.get("rank_official", math.nan)):
        rank = int(r["rank_official"])
    elif r is not None and (r["is_champion"] or r["is_interim"]):
        rank = 0
    return {
        "fighter_id": fid, "name": name, "nationality": ctx.nat.get(fid),
        "division": (r["division"] if r is not None and isinstance(r["division"], str)
                     else (s["division"] if s is not None and isinstance(s.get("division"), str) else None)),
        "rank": rank, "rank_source": None if r is None else r.get("rank_source"),
        "is_champion": bool(r is not None and r["is_champion"] > 0), "is_interim_champion": bool(r is not None and r["is_interim"] > 0),
        "ufc_record": rec,
        "win_streak": int(s["win_streak"]) if s is not None else 0, "loss_streak": int(s["loss_streak"]) if s is not None else 0,
        "last_fight": last,
        "days_since_last_fight": None if s is None else int((pd.Timestamp(date.today()) - s["date_ts"]).days),
        "age": None if r is None else (None if pd.isna(r["age"]) else round(float(r["age"]), 1)),
        "elo": None if s is None else round(float(s["post_elo"]), 1),
        "elo_rank_division": None if r is None or pd.isna(r["elo_rank_div"]) else int(r["elo_rank_div"]),
        "main_events": int(s["main_events"]) if s is not None else 0,
        "title_fights": int(s["title_fights"]) if s is not None else 0,
        "title_fight_wins": int(s["title_wins"]) if s is not None else 0,
        "title_defenses": 0 if r is None else int(r["title_defenses_career"]),
        "booked": None if not booking else {"event": booking.get("event"), "date": booking.get("date"),
                                            "opponent": booking.get("opponent"), "source": booking.get("source")},
        "pageviews_monthly": None if r is None or pd.isna(r["pv_3m"]) else int(round(math.expm1(float(r["pv_3m"])))),
        "roster_status": _roster_status(fid, None if s is None else s["date"]),
    }


INACTIVE_DAYS = 3 * 365


def _roster_status(fid: str, last_fight: str | None = None) -> dict[str, Any] | None:
    """Roster status; fighters the roster check does not cover (no UFC bout in the last 3 years) are 'inactive'."""
    from .sources import roster

    st = roster.describe(roster.statuses().get(fid))
    if st is None and last_fight and (date.today() - date.fromisoformat(str(last_fight)[:10])).days > INACTIVE_DAYS:
        return {"code": "inactive", "label": f"Inactive - no UFC fight since {str(last_fight)[:4]}", "date": str(last_fight)[:10]}
    return st


# ===================================================================== explanations
NEUTRAL_THRESHOLD = 0.05


def _fmt_rank(fs: dict) -> str:
    div = fs.get("division") or ""
    sp = f" {div}" if div else ""
    if fs["is_champion"]:
        return f"{div} champion".strip()
    if fs["is_interim_champion"]:
        return f"interim{sp} champion"
    if fs["rank"] is not None and fs["rank"] > 0:
        return f"#{fs['rank']}{sp}"
    if fs["rank"] == 0:
        # champion slot of the rankings snapshot but not the current champion per title-fight results
        return f"listed as{sp} champion in the rankings"
    if fs["elo_rank_division"]:
        return f"unranked{sp} (Elo #{fs['elo_rank_division']} in division)"
    return f"unranked{sp}"


def explain(row: pd.Series, contrib: pd.Series | None, fs1: dict, fs2: dict, event: dict) -> dict[str, Any]:
    ups, downs = [], []
    if contrib is not None:
        c = contrib.sort_values()
        for feat, v in c.items():
            if abs(v) < NEUTRAL_THRESHOLD:
                continue
            item = {"label": label(feat), "detail": _detail(feat, row), "impact": round(float(v), 3)}
            (ups if v > 0 else downs).append(item)
        ups = sorted(ups, key=lambda x: -x["impact"])[:6]
        downs = sorted(downs, key=lambda x: x["impact"])[:6]
    title = bool(row.get("is_title_fight", 0) > 0)
    champ = [f for f in (fs1, fs2) if f["is_champion"] or f["is_interim_champion"]]
    if title and champ and len(champ) == 2 and row.get("champ_superfight", 0) > 0:
        championship = (f"Champion-vs-champion superfight: {fs1['name']} ({_fmt_rank(fs1)}) vs "
                        f"{fs2['name']} ({_fmt_rank(fs2)}).")
    elif title and champ:
        ch = champ[0]
        other = fs2 if ch is fs1 else fs1
        interim = ch["is_interim_champion"] and not ch["is_champion"]
        championship = (f"{'Interim ' if interim else ''}{ch['division']} title fight: {ch['name']} "
                        f"({'interim champion' if interim else 'champion'}, {ch['title_defenses']} career defenses) "
                        f"vs {other['name']} ({_fmt_rank(other)}).")
    elif champ:
        ch = champ[0]
        championship = (f"Non-title bout: {ch['name']} ({_fmt_rank(ch)}) would be fighting outside the title "
                        "division, so no belt is expected to be on the line.")
    else:
        best = min((f["rank"] for f in (fs1, fs2) if f["rank"] is not None and f["rank"] > 0), default=None)
        championship = ("Non-title bout" + (f" between ranked contenders (best rank #{best}); the winner could move "
                                            "into title contention." if best is not None and best <= 5 else "."))
    avail = []
    for f in (fs1, fs2):
        if f["booked"]:
            avail.append(f"{f['name']} is already booked: {f['booked']['event']}"
                         + (f" vs {f['booked']['opponent']}" if f["booked"].get("opponent") else "") + f" ({f['booked']['source']}).")
        elif f["days_since_last_fight"] is not None:
            d = f["days_since_last_fight"]
            avail.append(f"{f['name']}: no known booking; last fought {d} days ago"
                         + (" (long layoff)." if d > 450 else " (very recent - quick turnaround needed)." if d < 70 else "."))
    summary = (f"{fs1['name']} ({_fmt_rank(fs1)}, {fs1['ufc_record']} UFC, {fs1['main_events']} main events) vs "
               f"{fs2['name']} ({_fmt_rank(fs2)}, {fs2['ufc_record']} UFC, {fs2['main_events']} main events).")
    if row.get("prior_meetings", 0) > 0:
        summary += f" Rematch ({int(row['prior_meetings'])} previous meeting(s))."
    if (row.get("nf_this_mutual") or 0) > 0:
        summary += " The UFC rankings already list this bout as the fighters' next fight, on this event."
    elif (row.get("nf_mutual_other") or 0) > 0:
        summary += " The UFC rankings list this bout for a different event."
    return {"summary": summary, "factors_up": ups, "factors_down": downs, "championship": championship,
            "availability": " ".join(avail)}


def _detail(feat: str, row: pd.Series) -> str:
    v = row.get(feat)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "unknown"
    if feat == "division_gap":
        return "same weight class" if v == 0 else f"{v:.0f} class(es) apart"
    if feat.startswith("n_layoff") or feat.endswith("_count") or feat in ("champions_in_pair", "interims_in_pair",
                                                                         "former_champions_in_pair", "prior_meetings"):
        return f"{v:.0f} of 2" if feat != "prior_meetings" else f"{v:.0f}"
    if feat.startswith(("queue", "challenger_queue", "retrieval_")):
        return f"#{v:.0f}"
    if feat in ("nf_this_mutual", "nf_mutual_other", "nf_mutual_unresolved", "nf_this_rule_top"):
        return "yes" if v > 0 else "no"
    if feat.startswith(("is_", "div_", "booked_any", "booked_both", "both_", "any_", "champ", "title_x", "same_")):
        return "yes" if v > 0 else "no"
    if "days" in feat:
        return f"{v:.0f} days"
    if feat.startswith("pv_"):
        return f"~{math.expm1(v):,.0f} views/month"
    if feat.startswith("rank"):
        return "unranked" if v >= 20 else ("champion" if v == 0 else f"#{v:.0f}")
    if "elo" in feat or feat.startswith("win_prob"):
        return f"{v:.2f}" if feat.startswith("win_prob") else f"{v:.0f}"
    return f"{v:.2f}" if abs(v) < 10 and v != int(v) else f"{v:.0f}"


# ===================================================================== main entry
def predict_event(query: str, *, date_override: str | None = None, country: str | None = None,
                  event_type: str | None = None, top_n: int = 10, log_prediction: bool = True) -> dict[str, Any]:
    bundle = load_bundle()
    meta = bundle["meta"]
    event = resolve_event(query, date_override, country, event_type)
    ctx = live_context()
    cfg = get_settings().model
    today = date.today()
    ev_date = date.fromisoformat(event["date"])
    days_ahead = (ev_date - today).days
    warnings: list[str] = list(event.pop("notes", []))
    if days_ahead < 0:
        warnings.append("The event date is in the past.")
    h = float(min(max(days_ahead, min(cfg.horizons)), max(cfg.horizons)))
    if days_ahead < min(cfg.horizons) or days_ahead > max(cfg.horizons):
        warnings.append(f"The model was evaluated for predictions {min(cfg.horizons)}-{max(cfg.horizons)} days before an event; "
                        f"this event is {days_ahead} days away, so the estimate is less reliable.")
    spec = EventSpec(event.get("event_id"), event["name"], event["date"],
                     event.get("event_type") if event.get("event_type") in ("numbered", "fight_night", "tuf_finale", "special") else "fight_night",
                     event.get("country"), event.get("city"))
    bookings = known_bookings(event, ctx)
    same_card = same_card_bookings(event)
    if same_card:
        warnings.append(f"{len(same_card)} fighter(s) already booked in other bouts on this card were excluded.")
    # retired / released (not on the current UFC roster) or suspended past the event date: cannot fight on it
    from .sources import roster

    unavailable = roster.unavailable(event["date"])
    if unavailable:
        n_off = sum(1 for v in unavailable.values() if v and v["code"] != "suspended")
        n_sus = len(unavailable) - n_off
        warnings.append(f"Left out {n_off} fighter(s) no longer on the UFC roster (retired or released)"
                        + (f" and {n_sus} suspended past the event date" if n_sus else "") + ".")
    cutoff = live_cutoff()
    from .features.builder import article_for_features

    art, _ = article_for_features(ctx.articles.get((event.get("event_id"), 0)) if event.get("event_id") else None)
    ff = ctx.fighter_frame(spec, cutoff, bookings=booking_features(bookings, event["date"], cutoff),
                           exclude=set(same_card) | set(unavailable), article=art)
    XA = stage_a_matrix(ff, spec, h).reindex(columns=meta["stage_a_columns"])
    sc = bundle["stage_a"].score(XA)
    pairs = generate_pairs(ff, sc, cfg, max_pairs=cfg.max_pairs)
    P = ctx.pair_frame(ff, pairs, spec, cutoff, h, retrieval_scores=sc)
    X = P.reindex(columns=meta["columns"]).astype(float)
    groups = np.zeros(len(P), dtype=int)
    probs = score_all(bundle, X, groups, event_type=spec.event_type)
    if not probs:
        raise ModelError("Every model in the trained bundle failed to score this event's candidates.",
                         hint="Retrain the model (Data Sources -> 'Train') and check data/logs/ufcpredictor.log.")
    sel = meta["selected_model"] if meta["selected_model"] in probs else next(iter(probs))
    if "segmented" in probs:        # numbered event + backtest showed the numbered specialists are better there
        sel = "segmented"
    # joint scheduling: a fighter likely to headline an EARLIER unannounced event is unlikely to headline this one
    avail, joint_note = _availability_after_earlier_events(event, days_ahead)
    if avail:
        f1 = P["fighter1_id"].to_numpy(dtype=object)
        f2 = P["fighter2_id"].to_numpy(dtype=object)
        w = np.array([avail.get(a, 1.0) * avail.get(b, 1.0) for a, b in zip(f1, f2)])
        for name, (pn, pon) in list(probs.items()):
            adj = pn * w
            tot = adj.sum() + float(pon[0])
            if tot > 0:
                probs[name] = (adj / tot, np.full_like(pon, float(pon[0]) / tot))
        warnings.append(joint_note)
    p, po = probs[sel]
    p_other = float(po[0])
    learned = [n for n in probs if n not in ("rank_heuristic", "elo_baseline")]
    stack = np.vstack([probs[n][0] for n in learned]) if learned else None
    contrib = None
    if "conditional_logit" in bundle["models"]:
        try:
            cdf = bundle["models"]["conditional_logit"].contributions(X)
            if cdf is not None:
                contrib = cdf - cdf.mean(axis=0)     # relative to the average candidate of this event
        except Exception:
            log.debug("contributions failed", exc_info=True)
    order = np.argsort(-p)[:top_n]
    matchups = []
    summaries: dict[str, dict] = {}

    def fsum(fid):
        if fid not in summaries:
            summaries[fid] = fighter_summary(fid, ff, ctx, bookings)
        return summaries[fid]

    for rank, i in enumerate(order, 1):
        row = P.iloc[i]
        f1, f2 = fsum(row["fighter1_id"]), fsum(row["fighter2_id"])
        if f2["is_champion"] and not f1["is_champion"]:
            f1, f2 = f2, f1
        rng = [float(stack[:, i].min()), float(stack[:, i].max())] if stack is not None else None
        matchups.append({
            "rank": rank, "fighter1": f1, "fighter2": f2, "probability": float(p[i]), "probability_range": rng,
            "division": row["division"] if isinstance(row["division"], str) else None,
            "is_title_fight": bool(row["is_title_fight"] > 0), "is_rematch": bool(row["prior_meetings"] > 0),
            "explanation": explain(row, None if contrib is None else contrib.iloc[i], f1, f2, event),
        })
    # fighter marginals
    marg: dict[str, float] = {}
    opp: dict[str, list[tuple[float, str]]] = {}
    for i in range(len(P)):
        a, b = P["fighter1_id"].iat[i], P["fighter2_id"].iat[i]
        marg[a] = marg.get(a, 0.0) + p[i]
        marg[b] = marg.get(b, 0.0) + p[i]
        opp.setdefault(a, []).append((p[i], b))
        opp.setdefault(b, []).append((p[i], a))
    fighters = []
    for fid, pf in sorted(marg.items(), key=lambda x: -x[1])[: max(top_n, 15)]:
        mo = sorted(opp[fid], reverse=True)[:3]
        fighters.append({"fighter": fsum(fid), "probability": float(pf),
                         "most_likely_opponents": [{"name": ctx.names.get(o, o), "probability": float(q)} for q, o in mo]})
    # announced main event cross-check
    ann = announced_main(event) if event.get("event_id") else None
    ann_out = None
    if ann:
        ids = [ann.get("fighter1_id"), ann.get("fighter2_id")]
        index = None
        if not all(ids):
            from .ingest.pipeline import load_index
            index = load_index()
            ids = [ids[k] or index.resolve(ann[f"fighter{k + 1}"], on_date=event["date"]).fighter_id for k in range(2)]
        mrank = mprob = None
        if all(ids):
            hit = np.where(((P["fighter1_id"] == ids[0]) & (P["fighter2_id"] == ids[1])) |
                           ((P["fighter1_id"] == ids[1]) & (P["fighter2_id"] == ids[0])))[0]
            if len(hit):
                mprob = float(p[hit[0]])
                mrank = int((p > mprob).sum() + 1)
        ann_out = {"fighter1": ann["fighter1"], "fighter2": ann["fighter2"], "source": ann["source"],
                   "model_rank": mrank, "model_probability": mprob}
        warnings.append("The main event has already been announced; the ranking below is the model's independent "
                        "estimate (it does not read the announcement).")
    report = load_report()
    summary = next((c for c in (report or {}).get("comparison", []) if c["model"] == sel), None)
    warnings += _data_warnings()
    result = {
        "event": {"event_id": event.get("event_id"), "name": event["name"], "date": event["date"],
                  "date_estimated": bool(event.get("date_estimated")), "location": event.get("location_raw"),
                  "country": event.get("country"), "event_type": spec.event_type,
                  "hypothetical": bool(event.get("hypothetical")), "notes": []},
        "as_of": db.utcnow_iso(), "days_ahead": days_ahead,
        "model": {"name": sel, "version": meta["version"], "trained_at": meta["trained_at"],
                  "backtest_top1": summary.get("top1") if summary else None,
                  "backtest_top3": summary.get("top3") if summary else None},
        "announced_main_event": ann_out, "matchups": matchups, "other_probability": p_other,
        "fighters": fighters, "data_warnings": warnings, "disclaimer": DISCLAIMER,
        "n_candidates": int(len(P)),
    }
    _remember_for_schedule(event, result, marg, announced=bool(ann_out))
    if log_prediction:
        _log(result)
    return result


# ===================================================================== joint scheduling
JOINT_WINDOW_DAYS = 120      # headlining an event this soon before the target makes headlining the target unlikely
_SCHEDULE: dict[tuple[str, str], dict[str, Any]] = {}   # (event name, date) -> fighter headline probabilities


def _remember_for_schedule(event: dict, result: dict, marg: dict[str, float], announced: bool) -> None:
    key = (event["name"], event["date"])
    _SCHEDULE[key] = {"date": event["date"], "name": event["name"], "announced": announced,
                      "event_id": event.get("event_id"), "fighters": {f: float(q) for f, q in marg.items() if q >= 0.005},
                      "day": date.today().isoformat()}


def _earlier_events(event: dict) -> list[dict]:
    """Unannounced events between today and the target (within JOINT_WINDOW_DAYS before it) with fighter headline
    probabilities: predicted earlier in this process, else today's logged predictions."""
    today = date.today().isoformat()
    lo = (date.fromisoformat(event["date"]) - timedelta(days=JOINT_WINDOW_DAYS)).isoformat()
    out: dict[tuple[str, str], dict] = {}
    for key, e in _SCHEDULE.items():
        if e["day"] == today and max(today, lo) <= e["date"] < event["date"] and key != (event["name"], event["date"]):
            if not e["announced"] and (e["event_id"] is None or e["event_id"] != event.get("event_id")):
                out[key] = e
    try:
        rows = db.query(
            """SELECT p.event_name, p.event_date, p.payload FROM predictions p
               JOIN (SELECT event_name, MAX(id) id FROM predictions WHERE created_at >= ? GROUP BY event_name) l
                 ON l.id = p.id
               WHERE p.main_event_announced = 0 AND p.event_date >= ? AND p.event_date < ? AND p.event_date >= ?""",
            (today, today, event["date"], lo))
    except Exception:
        rows = []
    for r in rows:
        key = (r["event_name"], r["event_date"])
        if key in out or r["event_name"] == event["name"]:
            continue
        try:
            payload = json.loads(r["payload"])
        except (TypeError, ValueError):
            continue
        fighters = {f["fighter"]["fighter_id"]: float(f["probability"]) for f in payload.get("fighters", [])}
        out[key] = {"date": r["event_date"], "name": r["event_name"], "fighters": fighters}
    return sorted(out.values(), key=lambda e: e["date"])


def _availability_after_earlier_events(event: dict, days_ahead: int) -> tuple[dict[str, float], str]:
    """{fighter_id: P(not headlining an earlier unannounced event)} and a note for the prediction's warnings."""
    if event.get("date") is None or days_ahead < 0:
        return {}, ""
    earlier = _earlier_events(event)
    avail: dict[str, float] = {}
    for e in earlier:
        for fid, q in e["fighters"].items():
            avail[fid] = avail.get(fid, 1.0) * max(0.0, 1.0 - min(q, 1.0))
    avail = {f: a for f, a in avail.items() if a < 0.995}
    if not avail:
        return {}, ""
    top = sorted(avail.items(), key=lambda x: x[1])[:2]
    ctx = live_context()
    names = ", ".join(f"{ctx.names.get(f, f)} ({1 - a:.0%})" for f, a in top)
    note = (f"Adjusted for {len(earlier)} earlier event(s) without an announced main event "
            f"({', '.join(e['name'] for e in earlier[:3])}{'...' if len(earlier) > 3 else ''}): fighters likely to "
            f"headline those are less likely to headline this one - e.g. {names} chance of headlining earlier.")
    return avail, note


def _data_warnings() -> list[str]:
    out = []
    for s in db.query("SELECT source, status, last_success_at, notes FROM source_status"):
        if s["status"] in ("down", "blocked", "stale", "degraded") and s["source"] in ("ufcstats_mirror", "wikipedia", "espn"):
            out.append(f"Data source '{s['source']}' is {s['status']} (last success {s['last_success_at'] or 'never'}); "
                       "some information may be out of date.")
    return out


def _log(res: dict[str, Any]) -> None:
    try:
        top = res["matchups"][0] if res["matchups"] else None
        with db.session() as conn:
            conn.execute(
                "INSERT INTO predictions(created_at, event_id, event_name, event_date, days_ahead, model_version, "
                "main_event_announced, top_pair, top_prob, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (res["as_of"], res["event"]["event_id"], res["event"]["name"], res["event"]["date"], res["days_ahead"],
                 res["model"]["version"], int(res["announced_main_event"] is not None),
                 f"{top['fighter1']['name']} vs {top['fighter2']['name']}" if top else None,
                 top["probability"] if top else None, json.dumps(res, default=str)))
    except Exception:
        log.warning("could not log prediction", exc_info=True)


def _completed_event_for(r: dict, payload: dict) -> dict | None:
    """The completed event a logged prediction was about, or None if it cannot be identified unambiguously.

    Completed events usually carry a different event_id than the scheduled card that was predicted (results come
    from another source), so the fallback must not simply take any completed event within a day of the logged
    date: fight weeks with a TUF finale / two cards on adjacent days exist, and a hypothetical event's estimated
    date says nothing about which card it will be."""
    if r["event_id"]:
        ev = db.query("SELECT * FROM events WHERE event_id=? AND status='completed'", (r["event_id"],))
        if ev:
            return ev[0]
    pev = payload.get("event") or {}
    name = r["event_name"] or pev.get("name") or ""
    num = N.event_number(name)
    if num is not None:
        ev = db.query("SELECT * FROM events WHERE status='completed' AND event_number=? ORDER BY date", (num,))
        return ev[0] if len(ev) == 1 else None
    if pev.get("date_estimated") or not r["event_date"]:
        return None
    d = r["event_date"]
    cands = db.query("SELECT * FROM events WHERE status='completed' AND date BETWEEN date(?, '-1 day') AND date(?, '+1 day') "
                     "ORDER BY date", (d, d))
    if not cands:
        return None
    full, heads, fn_num = N.normalize_name(name), _headliner_key(name), N.fight_night_number(name)
    etype = pev.get("event_type") or N.event_type(name)

    def key(e: dict) -> tuple:
        return (N.normalize_name(e["name"]) == full,
                heads is not None and _headliner_key(e["name"]) == heads,
                fn_num is not None and N.fight_night_number(e["name"]) == fn_num,
                e["date"] == d,
                (e.get("event_type") or N.event_type(e["name"])) == etype)

    scored = sorted(((key(e), e) for e in cands), key=lambda x: x[0], reverse=True)
    best_key, best = scored[0]
    if not best_key[4] and not any(best_key[:3]):
        return None                         # nothing on those dates looks like the predicted card
    if len(scored) > 1 and scored[1][0] == best_key:
        return None                         # two equally plausible cards: do not guess
    return best


def score_logged_predictions() -> int:
    """Fill in outcomes for logged predictions whose event has since completed (prospective track record)."""
    rows = db.query("SELECT id, event_id, event_name, event_date, payload FROM predictions WHERE scored_at IS NULL")
    n = 0
    for r in rows:
        try:
            payload = json.loads(r["payload"] or "{}")
        except ValueError:
            payload = {}
        ev = _completed_event_for(r, payload)
        if not ev:
            continue
        main = db.query("SELECT fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM bouts WHERE event_id=? AND bout_order=0",
                        (ev["event_id"],))
        if not main:
            continue
        m = main[0]
        rank = prob = None
        for mu in payload.get("matchups", []):
            ids = {mu["fighter1"]["fighter_id"], mu["fighter2"]["fighter_id"]}
            if ids == {m["fighter1_id"], m["fighter2_id"]}:
                rank, prob = mu["rank"], mu["probability"]
                break
        with db.session() as conn:
            conn.execute("UPDATE predictions SET outcome_pair=?, outcome_rank=?, outcome_prob=?, scored_at=? WHERE id=?",
                         (f"{m['fighter1_name']} vs {m['fighter2_name']}", rank, prob, db.utcnow_iso(), r["id"]))
        n += 1
    return n
