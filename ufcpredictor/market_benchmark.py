"""INTERNAL hidden benchmark: Polymarket prices for UFC questions, logged to score MatchCast / CrownCast later.

**Never public.** The site does not show or promote gambling or prediction markets. Nothing in this module is
exported (``export.py`` never reads these tables or the artifact), registered as a data source, recorded as a data
issue, or written to ``fetch_log``; log and progress messages use the neutral label "hidden benchmark". The only
outputs are the DB tables below and ``data/artifacts/internal/hidden_benchmark_eval.json``. No model reads them:
predictions are unchanged.

What is logged (each pipeline run, daily and fight-night)
---------------------------------------------------------
Polymarket's public read-only Gamma API (``https://gamma-api.polymarket.com``, no key; robots.txt answers 404 = no
rules, polymarket.com's own robots.txt allows everything). One listing request per 50 open UFC events (``GET
/events?tag_slug=ufc&closed=false``, gzip required above 50 per page) plus at most ``MAX_REFRESH`` ``GET
/events/{id}`` requests for events that left the open listing (to pick up their resolution). Two question types:

* ``next_fight``: "UFC: Who will X fight next?" - one binary market per listed opponent Y ("Will X fight Y next?"),
  resolved by the next *officially announced* (dated) UFC opponent. Benchmark for MatchCast.
* ``division_champion``: "Who will be UFC <division> champion at the end of <year>?", and ``title_window``: "Who will
  become a UFC champion in <year>?" (any division). Benchmark for CrownCast's 1-year view.

Placeholder outcomes ("Fighter A", "Placeholder B", not yet launched) are skipped; "Other" is logged but never
mapped. Prices are Gamma's ``outcomePrices`` (the Yes price) with best bid / ask / last trade; the CLOB is not needed.

Storage (``db.SCHEMA``)
-----------------------
* ``polymarket_markets``: one row per outcome market, fighter ids mapped with the shared entity resolution only on an
  exact / unambiguous name match (otherwise NULL), resolution (``resolved_yes``, ``resolved_at``) once closed.
* ``polymarket_prices``: append-only snapshot per open outcome per run.
* ``benchmark_model_probs``: the model's probability for the same question on the same day, written by the track
  step (:func:`snapshot_matchcast` from ``matchcast.track``, :func:`snapshot_crowncast` from ``live_record.run``).
* ``collector_runs``: outcome of every run.

Evaluation (:func:`evaluate`, CLI ``python -m ufcpredictor benchmark``)
----------------------------------------------------------------------
On resolved questions only, pairs (market price, model probability) taken on the same UTC day, at least
``min_lead_days`` before resolution. Each question counts once (its daily losses are averaged); the last pair is
reported too. Brier score and log loss (probabilities clipped to [1e-4, 1 - 1e-4]), lower is better. Questions the
model has no number for (an opponent outside MatchCast's candidates, a current champion, a fighter outside the
forecast) are left out for **both**, so the comparison is always on the same questions.

Caveats: CrownCast's number is P(first UFC title, undisputed or interim, within 1 year of the forecast); the markets
ask about undisputed champions at a fixed date, so the ``one_year`` subset (market window 300-430 days ahead) is the
closest match. "Who will X fight next" resolves on the announcement, MatchCast predicts the next opponent.

Fail-soft: 20 s timeout, no retries, any error is recorded in ``collector_runs`` and the step returns normally.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.robotparser
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable
from urllib.parse import urlencode, urlsplit

from . import db
from .config import get_settings
from .ingest.normalize import DIVISIONS, canonical_division
from .logging_setup import get_logger

log = get_logger("benchmark")

COLLECTOR = "hidden_benchmark"
GAMMA = "https://gamma-api.polymarket.com"
PAGE_SIZE = 50
MAX_PAGES = 4                 # 200 open UFC events at most (50 on 2026-11-19)
MAX_REFRESH = 8               # closed events re-read per run for their resolution
TIMEOUT = 20.0
MIN_INTERVAL = 0.5            # seconds between requests
EPS = 1e-4
ONE_YEAR_DAYS = (300, 430)    # market windows that roughly match CrownCast's 1-year horizon
ARTIFACT = "hidden_benchmark_eval.json"
MODEL_FOR_KIND = {"next_fight": "matchcast", "division_champion": "crowncast", "title_window": "crowncast"}
_CONFIDENT = {"exact", "exact+context", "variant"}


class FetchError(RuntimeError):
    pass


class RobotsDisallowed(FetchError):
    pass


# =============================================================================== parsing (pure)
_NEXT_RE = re.compile(r"\bwho\s+will\s+(.+?)\s+fight\s+next\b", re.I)
_DIV_RE = re.compile(r"\bwho\s+will\s+be\s+(?:the\s+)?ufc\s+(.+?)\s+champion\b", re.I)
_ANY_RE = re.compile(r"\bwho\s+will\s+become\s+(?:a|the\s+next)\s+ufc\s+champion\b", re.I)
_PLACEHOLDER_RE = re.compile(r"^(?:fighter|placeholder|person|player|option|candidate|opponent)\s+[a-z0-9]{1,2}$", re.I)


def classify_event(title: str | None) -> dict[str, Any] | None:
    """Question type of a Gamma event title, or None for anything else (bouts, pound-for-pound, props...)."""
    t = (title or "").strip()
    m = _NEXT_RE.search(t)
    if m:
        name = re.sub(r"^(?:ufc\s*:\s*)", "", m.group(1).strip(), flags=re.I).strip(" ?")
        return {"kind": "next_fight", "subject_name": name, "division": None} if name else None
    m = _DIV_RE.search(t)
    if m:
        div = canonical_division(m.group(1))
        return {"kind": "division_champion", "subject_name": None, "division": div} if div in DIVISIONS else None
    if _ANY_RE.search(t):
        return {"kind": "title_window", "subject_name": None, "division": None}
    return None


def _json_list(v: Any) -> list | None:
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v.strip():
        try:
            out = json.loads(v)
        except ValueError:
            return None
        return out if isinstance(out, list) else None
    return None


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def parse_outcomes(event: dict) -> list[dict[str, Any]]:
    """The binary outcome markets of one Gamma event (placeholders and unlaunched outcomes dropped)."""
    out = []
    for m in event.get("markets") or []:
        if not isinstance(m, dict) or m.get("id") is None:
            continue
        name = str(m.get("groupItemTitle") or "").strip()
        is_other = bool(m.get("negRiskOther")) or name.lower() == "other"
        if not name or _PLACEHOLDER_RE.match(name):
            continue
        outcomes, prices = _json_list(m.get("outcomes")), _json_list(m.get("outcomePrices"))
        if not outcomes or [str(o).lower() for o in outcomes][:2] != ["yes", "no"]:
            continue
        price_yes = _num(prices[0]) if prices else None
        closed = bool(m.get("closed"))
        if not closed and (not m.get("active") or price_yes is None):
            continue                               # not launched yet
        resolved = None
        status = str(m.get("umaResolutionStatus") or "").lower()
        if closed and price_yes in (0.0, 1.0) and status in ("", "resolved"):
            resolved = int(price_yes)
        out.append({"market_id": str(m["id"]), "question": m.get("question"), "outcome_name": name,
                    "is_other": int(is_other), "price_yes": price_yes, "best_bid": _num(m.get("bestBid")),
                    "best_ask": _num(m.get("bestAsk")), "last_trade": _num(m.get("lastTradePrice")),
                    "closed": int(closed), "resolved_yes": resolved,
                    "resolved_at": (str(m.get("closedTime") or "") or None) if resolved is not None else None,
                    "end_date": m.get("endDate") or event.get("endDate")})
    return out


# =============================================================================== fetching
class _Fetcher:
    """A few polite GETs: robots.txt checked per host, fixed timeout, no retries, nothing written to fetch_log."""

    def __init__(self, transport=None):
        import httpx

        s = get_settings()
        self.user_agent = s.user_agent
        self.client = httpx.Client(timeout=httpx.Timeout(TIMEOUT, connect=10.0), follow_redirects=True,
                                   headers={"User-Agent": s.user_agent, "Accept": "application/json",
                                            "Accept-Encoding": "gzip"},
                                   transport=transport, trust_env=True)
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last = 0.0
        self.requests = 0

    def _get(self, url: str):
        import httpx

        wait = MIN_INTERVAL - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        self.requests += 1
        try:
            return self.client.get(url)
        except httpx.HTTPError as exc:
            raise FetchError(f"request failed ({type(exc).__name__})") from exc

    def _allowed(self, url: str) -> bool:
        p = urlsplit(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            r = self._get(base + "/robots.txt")
            if r.status_code >= 500:            # RFC 9309: server error -> assume complete disallow
                raise RobotsDisallowed(f"robots.txt answered HTTP {r.status_code}")
            text = r.text if r.status_code == 200 else ""
            if not text.strip() or "<html" in text[:500].lower():
                self._robots[base] = None       # 4xx or no rules file: all allowed
            else:
                rp = urllib.robotparser.RobotFileParser()
                rp.parse(text.splitlines())
                self._robots[base] = rp
        rp = self._robots[base]
        return rp is None or rp.can_fetch(self.user_agent, url)

    def get_json(self, path: str, params: dict | None = None) -> Any:
        url = GAMMA + path + ("?" + urlencode(params) if params else "")
        if not self._allowed(url):
            raise RobotsDisallowed("robots.txt disallows the request")
        r = self._get(url)
        if r.status_code != 200:
            raise FetchError(f"HTTP {r.status_code}")
        try:
            return r.json()
        except ValueError as exc:
            raise FetchError("response is not JSON") from exc

    def close(self) -> None:
        self.client.close()


# =============================================================================== storage
class _Mapper:
    """Name -> fighter id with the shared entity resolution, accepted only for exact / unambiguous matches."""

    def __init__(self, index=None):
        self._index = index

    @property
    def index(self):
        if self._index is None:
            from .ingest.pipeline import load_index

            self._index = load_index()
        return self._index

    def __call__(self, name: str | None, division: str | None = None) -> tuple[str | None, str]:
        if not name:
            return None, "empty"
        m = self.index.resolve(name, on_date=date.today(), division=division)
        return (m.fighter_id, m.method) if m.fighter_id and m.method in _CONFIDENT else (None, m.method)


def store(events: Iterable[dict], fetched_at: str, mapper: _Mapper) -> dict[str, int]:
    """Upsert the outcome metadata of the relevant events and append a price snapshot of every open outcome."""
    known = {r["market_id"]: r["first_seen_at"] for r in db.query("SELECT market_id, first_seen_at FROM polymarket_markets")}
    m_rows, p_rows = [], []
    for ev in events:
        info = classify_event(ev.get("title"))
        if info is None or ev.get("id") is None:
            continue
        subj_id = mapper(info["subject_name"])[0] if info["kind"] == "next_fight" else None
        for o in parse_outcomes(ev):
            fid, how = (None, "other") if o["is_other"] else mapper(o["outcome_name"], info["division"])
            m_rows.append({"market_id": o["market_id"], "event_id": str(ev["id"]), "event_slug": ev.get("slug"),
                           "event_title": ev.get("title"), "kind": info["kind"], "subject_name": info["subject_name"],
                           "subject_fighter_id": subj_id, "division": info["division"], "question": o["question"],
                           "outcome_name": o["outcome_name"], "outcome_fighter_id": fid, "map_method": how,
                           "is_other": o["is_other"], "end_date": o["end_date"],
                           "first_seen_at": known.get(o["market_id"]) or fetched_at, "last_seen_at": fetched_at,
                           "closed": o["closed"], "resolved_yes": o["resolved_yes"], "resolved_at": o["resolved_at"]})
            if not o["closed"] and o["price_yes"] is not None:
                p_rows.append({"market_id": o["market_id"], "fetched_at": fetched_at, "price_yes": o["price_yes"],
                               "best_bid": o["best_bid"], "best_ask": o["best_ask"], "last_trade": o["last_trade"]})
    with db.session() as conn:
        db.upsert_many(conn, "polymarket_markets", m_rows, ["market_id"])
        db.upsert_many(conn, "polymarket_prices", p_rows, ["market_id", "fetched_at"])
    return {"outcomes": len(m_rows), "snapshots": len(p_rows),
            "mapped": sum(1 for r in m_rows if r["outcome_fighter_id"]),
            "resolved": sum(1 for r in m_rows if r["resolved_yes"] is not None)}


def _record_run(status: str, n_rows: int | None, message: str | None, started: str) -> None:
    from .sources.youtube_feed import record_run

    record_run(COLLECTOR, status, n_rows, message, started)


def collect(progress: Callable[[float, str], None] | None = None, transport=None,
            mapper: _Mapper | None = None) -> dict[str, Any]:
    """One run of the collector (a handful of requests). Never raises; returns neutral counts only."""
    progress = progress or (lambda p, m: None)
    started = db.utcnow_iso()
    out: dict[str, Any] = {"status": "ok", "outcomes": 0, "snapshots": 0, "requests": 0}
    if get_settings().offline and transport is None:
        out.update(status="offline")
        _record_run("offline", 0, "offline mode: nothing fetched", started)
        return out
    mapper = mapper or _Mapper()
    fetcher = None
    try:
        fetcher = _Fetcher(transport)
        progress(0.1, "Hidden benchmark: reading open questions")
        events: list[dict] = []
        for page in range(MAX_PAGES):
            batch = fetcher.get_json("/events", {"tag_slug": "ufc", "closed": "false", "limit": PAGE_SIZE,
                                                 "offset": page * PAGE_SIZE})
            if not isinstance(batch, list):
                raise FetchError("unexpected listing payload")
            events += [e for e in batch if isinstance(e, dict)]
            if len(batch) < PAGE_SIZE:
                break
        res = store(events, started, mapper)
        out.update(outcomes=res["outcomes"], snapshots=res["snapshots"], mapped=res["mapped"])
        # events that left the open listing: re-read a few for their resolution
        seen = {str(e.get("id")) for e in events}
        pending = [r["event_id"] for r in db.query(
            """SELECT event_id, MAX(last_seen_at) ls FROM polymarket_markets WHERE resolved_yes IS NULL AND is_other = 0
               AND closed = 0 GROUP BY event_id ORDER BY ls""") if r["event_id"] not in seen][:MAX_REFRESH]
        progress(0.6, "Hidden benchmark: checking closed questions")
        refreshed = []
        for eid in pending:
            try:
                ev = fetcher.get_json(f"/events/{eid}")
            except RobotsDisallowed:
                raise
            except FetchError as exc:
                log.info("hidden benchmark: event re-read failed (%s)", exc)
                continue
            if isinstance(ev, dict):
                refreshed.append(ev)
        if refreshed:
            r2 = store(refreshed, started, mapper)
            out["snapshots"] += r2["snapshots"]
        out["refreshed"] = len(refreshed)
    except RobotsDisallowed as exc:
        out.update(status="robots_disallowed", message=str(exc))
    except Exception as exc:        # fail soft: never break the pipeline
        out.update(status="error", message=f"{type(exc).__name__}: {exc}"[:300])
        log.warning("hidden benchmark collector failed: %s", out["message"])
    finally:
        if fetcher is not None:
            out["requests"] = fetcher.requests
            fetcher.close()
    _record_run(out["status"], out["snapshots"], out.get("message"), started)
    return out


# =============================================================================== model snapshots (track step)
def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _todays_markets(kinds: tuple[str, ...], today: str | None = None) -> list[dict]:
    today = today or _today()
    q = ",".join("?" for _ in kinds)
    return db.query(f"""SELECT m.* FROM polymarket_markets m WHERE m.kind IN ({q}) AND m.closed = 0 AND m.is_other = 0
                        AND m.outcome_fighter_id IS NOT NULL
                        AND EXISTS (SELECT 1 FROM polymarket_prices p WHERE p.market_id = m.market_id
                                    AND substr(p.fetched_at, 1, 10) = ?)""", (*kinds, today))


def _write_probs(rows: list[dict]) -> None:
    with db.session() as conn:
        db.upsert_many(conn, "benchmark_model_probs", rows, ["market_id", "made_on", "model"])


def snapshot_matchcast(live: dict[str, Any], today: str | None = None) -> dict[str, int]:
    """MatchCast's probability of every logged "Will X fight Y next?" question with a price today.

    ``live`` is ``matchcast.live_predictions(..., keep_all=True)`` (``p_all`` = every candidate's probability)."""
    today = today or _today()
    version = (live.get("model") or {}).get("label")
    now, rows = db.utcnow_iso(), []
    for m in _todays_markets(("next_fight",), today):
        f, y = m["subject_fighter_id"], m["outcome_fighter_id"]
        if not f:
            continue
        rec = (live.get("fighters") or {}).get(f)
        p, note = None, None
        if rec is None:
            note = "not_on_roster"
        elif rec.get("booked"):
            note = "booked"
        else:
            p_all = rec.get("p_all") or {c["opponent_id"]: c["p"] for c in rec.get("candidates") or []}
            p = p_all.get(y)
            note = None if p is not None else "not_a_candidate"
        rows.append({"market_id": m["market_id"], "made_on": today, "model": "matchcast",
                     "p": None if p is None else float(p), "model_version": version, "note": note, "made_at": now})
    _write_probs(rows)
    return {"questions": len(rows), "with_p": sum(1 for r in rows if r["p"] is not None)}


def snapshot_crowncast(forecast: dict[str, Any] | None = None, today: str | None = None) -> dict[str, int]:
    """CrownCast's 1-year probability for every logged champion question with a price today."""
    if forecast is None:
        from .champions_forecast import load_forecast

        forecast = load_forecast()
    if not forecast:
        return {"questions": 0, "with_p": 0}
    today = today or _today()
    by_id = {f["fighter_id"]: f for f in forecast.get("fighters") or []}
    champs = {c["fighter_id"] for c in forecast.get("current_champions") or []}
    version = forecast.get("generated_at") or forecast.get("as_of")
    now, rows = db.utcnow_iso(), []
    for m in _todays_markets(("division_champion", "title_window"), today):
        fid = m["outcome_fighter_id"]
        p, note = None, None
        if fid in champs:
            note = "current_champion"
        elif fid in by_id:
            p = (by_id[fid].get("p_within") or {}).get("1")
            note = None if p is not None else "no_1y_value"
        else:
            note = "not_in_forecast"
        rows.append({"market_id": m["market_id"], "made_on": today, "model": "crowncast",
                     "p": None if p is None else float(p), "model_version": version, "note": note, "made_at": now})
    _write_probs(rows)
    return {"questions": len(rows), "with_p": sum(1 for r in rows if r["p"] is not None)}


# =============================================================================== evaluation
def _clip(p: float) -> float:
    return min(max(float(p), EPS), 1.0 - EPS)


def _losses(p: float, y: int) -> tuple[float, float]:
    q = _clip(p)
    return (q - y) ** 2, -math.log(q if y == 1 else 1.0 - q)


def _summary(qs: list[dict]) -> dict[str, Any]:
    if not qs:
        return {"n_questions": 0}

    def mean(k: str) -> float:
        return sum(q[k] for q in qs) / len(qs)

    out = {"n_questions": len(qs), "n_events": len({q["event_id"] for q in qs}),
           "n_pairs": sum(q["n_pairs"] for q in qs), "base_rate": mean("y")}
    for scope in ("mean", "last"):
        mk = {"brier": mean(f"market_brier_{scope}"), "log_loss": mean(f"market_ll_{scope}")}
        md = {"brier": mean(f"model_brier_{scope}"), "log_loss": mean(f"model_ll_{scope}")}
        out[scope] = {"market": mk, "model": md,
                      "model_minus_market": {k: md[k] - mk[k] for k in mk}}
    return out


def evaluate(write: bool = True, min_lead_days: int = 1) -> dict[str, Any]:
    """Score MatchCast / CrownCast against the logged prices on the same resolved questions (internal only)."""
    markets = db.query("SELECT * FROM polymarket_markets WHERE resolved_yes IS NOT NULL AND is_other = 0")
    price: dict[str, dict[str, float]] = {}
    for r in db.query("SELECT market_id, fetched_at, price_yes FROM polymarket_prices WHERE price_yes IS NOT NULL "
                      "ORDER BY fetched_at"):
        price.setdefault(r["market_id"], {})[r["fetched_at"][:10]] = r["price_yes"]   # last snapshot of the day
    model: dict[tuple[str, str], dict[str, float]] = {}
    for r in db.query("SELECT market_id, made_on, model, p FROM benchmark_model_probs WHERE p IS NOT NULL"):
        model.setdefault((r["market_id"], r["model"]), {})[r["made_on"]] = r["p"]
    per_model: dict[str, list[dict]] = {"matchcast": [], "crowncast": []}
    one_year: list[dict] = []
    coverage: dict[str, dict[str, int]] = {}
    for m in markets:
        name = MODEL_FOR_KIND.get(m["kind"])
        if name is None:
            continue
        cov = coverage.setdefault(m["kind"], {"resolved": 0, "mapped": 0, "scored": 0})
        cov["resolved"] += 1
        if m["outcome_fighter_id"]:
            cov["mapped"] += 1
        end = (m["resolved_at"] or m["last_seen_at"] or "")[:10]
        try:
            cutoff = date.fromordinal(date.fromisoformat(end).toordinal() - min_lead_days).isoformat()
        except ValueError:
            continue
        mp, pp = model.get((m["market_id"], name), {}), price.get(m["market_id"], {})
        days = sorted(d for d in set(mp) & set(pp) if d <= cutoff)
        if not days:
            continue
        cov["scored"] += 1
        y = int(m["resolved_yes"])
        mk = [_losses(pp[d], y) for d in days]
        md = [_losses(mp[d], y) for d in days]
        q = {"market_id": m["market_id"], "event_id": m["event_id"], "kind": m["kind"], "question": m["question"],
             "y": y, "n_pairs": len(days), "first_day": days[0], "last_day": days[-1],
             "market_brier_mean": sum(a for a, _ in mk) / len(mk), "market_ll_mean": sum(b for _, b in mk) / len(mk),
             "model_brier_mean": sum(a for a, _ in md) / len(md), "model_ll_mean": sum(b for _, b in md) / len(md),
             "market_brier_last": mk[-1][0], "market_ll_last": mk[-1][1],
             "model_brier_last": md[-1][0], "model_ll_last": md[-1][1],
             "market_p_last": pp[days[-1]], "model_p_last": mp[days[-1]]}
        per_model[name].append(q)
        if name == "crowncast" and m["end_date"]:
            try:
                left = (date.fromisoformat(m["end_date"][:10]) - date.fromisoformat(days[-1])).days
            except ValueError:
                left = None
            if left is not None and ONE_YEAR_DAYS[0] <= left <= ONE_YEAR_DAYS[1]:
                one_year.append(q)
    result = {
        "internal_only": True,
        "generated_at": db.utcnow_iso(),
        "min_lead_days": min_lead_days,
        "metric_note": "Brier score and log loss per resolved binary question (lower is better); each question's daily "
                       "pairs are averaged ('mean') and its last pair is scored alone ('last'). Questions without a "
                       "model number are left out for both sides.",
        "matchcast": {**_summary(per_model["matchcast"]), "kinds": ["next_fight"]},
        "crowncast": {**_summary(per_model["crowncast"]), "kinds": ["division_champion", "title_window"],
                      "one_year": _summary(one_year),
                      "caveat": "CrownCast = P(first UFC title, undisputed or interim, within 1 year); the questions "
                                "ask for undisputed champions at a fixed date. 'one_year' keeps pairs whose window "
                                f"ended {ONE_YEAR_DAYS[0]}-{ONE_YEAR_DAYS[1]} days later."},
        "coverage": coverage,
        "questions": per_model["matchcast"] + per_model["crowncast"],
        "logged": db.query("""SELECT kind, COUNT(*) n, SUM(outcome_fighter_id IS NOT NULL) mapped,
                              SUM(resolved_yes IS NOT NULL) resolved FROM polymarket_markets GROUP BY kind"""),
    }
    if write:
        path = get_settings().artifacts_dir / "internal" / ARTIFACT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        result["path"] = str(path)
    return result
