"""Read-side services used by the API (dashboard, fighters, divisions, sources, diagnostics)."""
from __future__ import annotations

import json
import locale
import math
import platform
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from . import db
from .config import get_settings
from .errors import NotTrainedError
from .ingest.normalize import DIVISIONS, normalize_name
from .logging_setup import get_logger, log_file_path

log = get_logger("services")

STALE_AFTER_HOURS = {"ufcstats_mirror": 72, "espn": 48, "wikipedia": 72, "wikimedia_pageviews": 24 * 45,
                     "ufc.com": 24 * 14, "octagon": 24 * 14, "sherdog": 24 * 60, "ufcstats_direct": 72,
                     "odds_history": 24 * 14, "news": 72}


def _clean(o):
    from .backtest import sanitize

    return sanitize(o)


# ===================================================================== sources
def sources() -> list[dict[str, Any]]:
    """Every source for the Data Sources page: the ones with a health status, then the open datasets and headlines."""
    return _status_sources() + _dataset_sources()


# sources without a health row of their own: (id, description, role, credit / terms, query -> n, newest date, last read)
DATASETS = [
    ("odds_history", "UFC Data by Noah Bair (GitHub, nlbair/ufc-data), closing odds collected from BestFightOdds",
     "Who was favoured in UFC fights since 2013: the fight picks learn from it",
     "Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changed for this site: only who was favoured, and how "
     "clearly, is kept. The odds are never shown.",
     "SELECT COUNT(*) AS n, MAX(e.date) AS newest, MAX(c.retrieved_at) AS seen FROM closing_lines c JOIN bouts b USING(bout_id) "
     "JOIN events e ON e.event_id = b.event_id"),
    ("rankings_history", "Official UFC rankings from 2013 to 2017 (Kaggle, martj42/ufc-rankings)",
     "Rankings from before the first stored Wikipedia snapshot, for the next-opponent and title forecasts",
     "Licence: CC0 (public domain). A finished dataset: it does not change any more.",
     "SELECT COUNT(*) AS n, MAX(published_at) AS newest, MAX(retrieved_at) AS seen FROM rankings_snapshots WHERE source = 'kaggle'"),
    ("news", "Booking headlines from MMA News (mmanews.com) and Sherdog (sherdog.com)",
     "Which fighters are named together before a fight is official, for the next-opponent forecasts",
     "Only the article addresses and dates in the public sitemaps are read, never the articles.",
     "SELECT COUNT(*) AS n, MAX(published) AS newest, MAX(first_seen) AS seen FROM news_headlines"),
]


def _dataset_sources() -> list[dict[str, Any]]:
    out = []
    for name, description, role, notes, sql in DATASETS:
        try:
            r = db.query(sql)[0]
        except Exception as exc:      # a database from before the table existed
            log.info("source %s: %s", name, exc)
            continue
        if not r["n"]:
            continue
        max_age, stale = STALE_AFTER_HOURS.get(name), False      # none = a finished dataset
        if max_age and r["seen"]:
            seen = datetime.fromisoformat(r["seen"].replace("Z", "+00:00"))
            stale = (datetime.now(timezone.utc) - seen).total_seconds() / 3600 > max_age
        out.append({"source": name, "description": description, "role": role, "status": "ok", "last_attempt_at": r["seen"],
                    "last_success_at": r["seen"], "last_error": None, "records": r["n"], "data_as_of": (r["newest"] or "")[:10] or None,
                    "notes": notes, "stale": stale})
    return out


def _status_sources() -> list[dict[str, Any]]:
    rows = db.query("SELECT * FROM source_status ORDER BY source")
    now = datetime.now(timezone.utc)
    out = []
    for r in rows:
        stale = r["status"] in ("stale",)
        if r["last_success_at"]:
            age_h = (now - datetime.fromisoformat(r["last_success_at"].replace("Z", "+00:00"))).total_seconds() / 3600
            if age_h > STALE_AFTER_HOURS.get(r["source"], 72):
                stale = True
        elif r["status"] not in ("disabled",):
            stale = True
        r = {k: v for k, v in r.items() if k != "last_error_traceback"}
        r["stale"] = bool(stale)
        out.append(r)
    return out


def source_traceback(source: str) -> str | None:
    rows = db.query("SELECT last_error_traceback FROM source_status WHERE source=?", (source,))
    return rows[0]["last_error_traceback"] if rows else None


HIDDEN_INPUTS = ("fightmatrix", "hidden_")      # never named on the site


def issues(severity: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
    if severity:
        rows = db.query("SELECT * FROM data_issues WHERE severity=? ORDER BY id DESC LIMIT ?", (severity, limit))
    else:
        rows = db.query("SELECT * FROM data_issues ORDER BY CASE severity WHEN 'error' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, id DESC LIMIT ?", (limit,))
    for r in rows:
        try:
            r["details"] = json.loads(r["details"] or "{}")
        except ValueError:
            r["details"] = {}
        if any(h in json.dumps(r, default=str).lower() for h in HIDDEN_INPUTS):       # the list is public: say what, not which
            r.update(component="model input", message="A background model input could not be updated; the stored copy is used.",
                     details={})
    return rows


# ===================================================================== model status
def model_status() -> dict[str, Any]:
    from .backtest import load_report
    from .training import bundle_path, load_bundle

    out: dict[str, Any] = {"trained": False, "model_name": None, "version": None, "trained_at": None, "backtest": None}
    if bundle_path().exists():
        try:
            meta = load_bundle()["meta"]
            out.update(trained=True, model_name=meta["selected_model"], version=meta["version"], trained_at=meta["trained_at"])
        except Exception as exc:
            log.warning("model bundle unreadable: %s", exc)
    rep = load_report()
    if rep:
        sel = out["model_name"] or rep["selected_model"]
        c = next((c for c in rep["comparison"] if c["model"] == sel), None)
        if c:
            out["backtest"] = {"top1": c["top1"], "top3": c["top3"], "top5": c["top5"], "log_loss": c["log_loss"],
                               "n_events": c["n_events"], "horizon_days": rep["primary_horizon"], "model": sel}
    return out


# ===================================================================== dashboard
def upcoming(with_predictions: bool = True) -> list[dict[str, Any]]:
    from .predict import upcoming_events

    evs = upcoming_events()
    cached = {}
    if with_predictions:
        for r in db.query("SELECT event_id, event_name, top_pair, top_prob, created_at FROM predictions ORDER BY id"):
            cached[r["event_id"] or r["event_name"]] = r
    out = []
    for e in evs:
        c = cached.get(e["event_id"])
        top = {"label": c["top_pair"], "probability": c["top_prob"], "predicted_at": c["created_at"]} if c and c["top_pair"] else None
        conf = None
        if top:
            conf = "high" if top["probability"] >= 0.35 else "medium" if top["probability"] >= 0.15 else "low"
        out.append({
            "event_id": e["event_id"], "name": e["name"], "date": e["date"], "days_until": e["days_until"],
            "location": e["location_raw"], "country": e["country"], "event_type": e["event_type"], "sources": e["sources"],
            "announced_main_event": None if not e["announced_main_event"] else {
                k: e["announced_main_event"][k] for k in ("fighter1", "fighter2", "source")},
            "top_prediction": top, "confidence": conf,
        })
    return out


def champions() -> list[dict[str, Any]]:
    from .predict import current_frame, fighter_summary, known_bookings, live_context

    ctx = live_context()
    ff = current_frame()
    bookings = known_bookings(None, ctx)
    snap = ctx.ranks.at((date.today() + timedelta(days=1)).isoformat())
    st = ctx.champs.state_at((date.today() + timedelta(days=1)).isoformat(), snap)
    src = f"{snap.source} rankings {snap.published_date} + title fights since" if snap else "title-fight results"
    out = []
    for d in DIVISIONS:
        u, i = st[d]["undisputed"], st[d]["interim"]
        if d == "Women's Featherweight" and not u and not i:
            continue
        out.append({"division": d, "fighter": fighter_summary(u, ff, ctx, bookings) if u else None, "vacant": u is None,
                    "interim": fighter_summary(i, ff, ctx, bookings) if i else None, "source": src})
    return out


def dashboard() -> dict[str, Any]:
    warnings = []
    last = db.get_meta("last_update")
    last_update = {"finished_at": None, "status": None}
    if last:
        lu = json.loads(last)
        ok = all(s.get("ok") for s in lu.get("steps", {}).values())
        last_update = {"finished_at": lu.get("finished_at"), "status": "ok" if ok else "partial"}
    else:
        warnings.append("No data update has been run yet. Open Data Sources and click 'Update data'.")
    fresh = [{"source": s["source"], "status": s["status"], "data_as_of": s["data_as_of"], "last_success_at": s["last_success_at"],
              "stale": s["stale"], "message": s["notes"] if s["status"] in ("ok",) else (s["last_error"] or s["notes"])}
             for s in _status_sources()]
    try:
        champs = champions()
    except Exception as exc:
        log.warning("champions unavailable: %s", exc, exc_info=True)
        champs = []
        warnings.append(f"Champions could not be computed: {exc}")
    try:
        up = upcoming()
    except Exception as exc:
        log.warning("upcoming events unavailable: %s", exc, exc_info=True)
        up = []
        warnings.append(f"Upcoming events could not be loaded: {exc}")
    ms = model_status()
    if not ms["trained"]:
        warnings.append("The prediction model has not been trained yet (Data Sources -> 'Full refresh').")
    return _clean({"last_update": last_update, "freshness": fresh, "upcoming_events": up, "champions": champs,
                   "model": ms, "warnings": warnings})


# ===================================================================== fighters
def search_fighters(q: str | None, division: str | None, active_only: bool, limit: int) -> list[dict[str, Any]]:
    from .predict import current_frame, fighter_summary, known_bookings, live_context

    ctx = live_context()
    ff = current_frame()
    bookings = known_bookings(None, ctx)
    ids: list[str]
    if active_only:
        from .sources import roster

        gone = {f for f, st in roster.unavailable().items() if st and st["code"] != "suspended"}
        cand = ff[~ff.index.isin(list(gone))]
        if division:
            cand = cand[cand["division"] == division]
        if q:
            key = normalize_name(q)
            cand = cand[[key in normalize_name(n) for n in cand["name"]]]
        cand = cand.assign(_r=cand["rank_eff"].fillna(99)).sort_values(["_r", "elo"], ascending=[True, False])
        ids = list(cand.index[:limit])
    else:
        key = normalize_name(q or "")
        rows = db.query("SELECT fighter_id, name_norm FROM fighters WHERE name_norm LIKE ? LIMIT ?", (f"%{key}%", limit * 3))
        ids = [r["fighter_id"] for r in rows if r["fighter_id"] in ctx.history._code][:limit]
    return _clean([fighter_summary(f, ff, ctx, bookings) for f in ids])


def all_fighters() -> list[dict[str, Any]]:
    """Summary of every fighter with a UFC bout (active, retired, released, inactive), highest Elo first."""
    from .predict import current_frame, fighter_summary, known_bookings, live_context

    ctx = live_context()
    ff = current_frame()
    bookings = known_bookings(None, ctx)
    out = [fighter_summary(f, ff, ctx, bookings) for f in ctx.history._code]
    out.sort(key=lambda f: -(f.get("elo") or 0))
    return _clean(out)


def career_stats(last) -> dict[str, Any]:
    """Career rates from a fighter's latest cumulative history row (None row -> empty stats)."""
    def rate(a, b):
        return None if not b else round(a / b, 3)

    mins = float(last["stat_time_sec"]) / 60 if last is not None and last["stat_time_sec"] else 0.0
    return {
        "slpm": rate(float(last["sig_l"]), mins) if last is not None else None,
        "sapm": rate(float(last["sig_abs"]), mins) if last is not None else None,
        "sig_acc": rate(float(last["sig_l"]), float(last["sig_a"])) if last is not None else None,
        "sig_def": (None if last is None or not last["opp_sig_a"] else round(1 - float(last["sig_abs"]) / float(last["opp_sig_a"]), 3)),
        "td_avg": None if last is None or not mins else round(float(last["td_l"]) / mins * 15, 2),
        "td_acc": rate(float(last["td_l"]), float(last["td_a"])) if last is not None else None,
        "td_def": (None if last is None or not last["opp_td_a"] else round(1 - float(last["opp_td_l"]) / float(last["opp_td_a"]), 3)),
        "sub_avg": None if last is None or not mins else round(float(last["sub_att"]) / mins * 15, 2),
        "kd_per_fight": rate(float(last["kd"]), float(last["n_fights"])) if last is not None else None,
        "finish_rate": rate(float(last["ko_wins"] + last["sub_wins"]), float(last["wins"])) if last is not None else None,
        "ko_wins": int(last["ko_wins"]) if last is not None else 0, "sub_wins": int(last["sub_wins"]) if last is not None else 0,
        "dec_wins": int(last["dec_wins"]) if last is not None else 0,
    }


BENCHMARK_MIN_FIGHTS = 5
_BENCH: dict[int, dict] = {}


def stat_benchmarks(ctx) -> dict[str, Any]:
    """UFC medians of the career stats over fighters with >= BENCHMARK_MIN_FIGHTS UFC bouts (context for a
    profile's numbers). Cached per history object."""
    key = id(ctx.history)
    if key not in _BENCH:
        fb = ctx.history.fb
        last = fb.sort_values("date").groupby("fighter_id").tail(1)
        last = last[last["n_fights"] >= BENCHMARK_MIN_FIGHTS]
        rows = [career_stats(r) for _, r in last.iterrows()]
        med = {}
        for k in ("slpm", "sapm", "sig_acc", "sig_def", "td_avg", "td_acc", "td_def", "sub_avg", "kd_per_fight", "finish_rate"):
            vals = sorted(v[k] for v in rows if v[k] is not None and v[k] == v[k])
            med[k] = round(float(vals[len(vals) // 2]), 3) if vals else None
        _BENCH.clear()
        _BENCH[key] = {"median": med, "n_fighters": len(rows), "min_fights": BENCHMARK_MIN_FIGHTS}
    return _BENCH[key]


def fighter_profile(fid: str) -> dict[str, Any] | None:
    from .predict import current_frame, fighter_summary, known_bookings, live_context

    ctx = live_context()
    rows = db.query("SELECT * FROM fighters WHERE fighter_id=?", (fid,))
    if not rows:
        return None
    f = rows[0]
    ff = current_frame()
    bookings = known_bookings(None, ctx)
    summ = fighter_summary(fid, ff, ctx, bookings)
    fb = ctx.history.fb
    mine = fb[fb["fighter_id"] == fid].sort_values("date")
    fights = []
    for r in mine.itertuples(index=False):
        t = None
        if not pd.isna(r.total_time_sec) and not pd.isna(r.round):
            rem = int(r.total_time_sec) - 300 * (int(r.round) - 1)
            t = f"{max(rem, 0) // 60}:{max(rem, 0) % 60:02d}"
        fights.append({"date": r.date, "event": r.event_name, "event_id": r.event_id, "opponent": r.opp_name,
                       "opponent_id": r.opp_id if isinstance(r.opp_id, str) else None, "result": r.res, "method": r.method,
                       "round": None if pd.isna(r.round) else int(r.round), "time": t, "weight_class": r.weight_class,
                       "is_main_event": bool(r.bout_order == 0), "is_title_bout": bool(r.is_title_bout),
                       "elo_before": round(float(r.pre_elo), 1), "elo_after": round(float(r.post_elo), 1)})
    elo_hist = [{"date": x["date"], "elo": x["elo_after"]} for x in fights]
    trend = [{"date": r.date, "slpm": None if pd.isna(r.slpm_last3) else round(float(r.slpm_last3), 2),
              "sapm": None if pd.isna(r.sapm_last3) else round(float(r.sapm_last3), 2), "elo": round(float(r.post_elo), 1)}
             for r in mine.itertuples(index=False)]
    rank_hist = db.query(
        """SELECT s.published_at AS date, e.division, e.rank FROM ranking_entries e JOIN rankings_snapshots s ON s.snapshot_id=e.snapshot_id
           WHERE e.fighter_id=? AND e.division NOT LIKE 'media:%' AND e.division NOT LIKE '%P4P' AND s.source IN ('wikipedia','kaggle') ORDER BY s.published_at""", (fid,))
    rank_hist = [{"date": r["date"][:10], "division": r["division"], "rank": r["rank"]} for r in rank_hist]
    last = mine.iloc[-1] if len(mine) else None
    stats = career_stats(last)
    # championship reigns from title-bout results (interim reigns end at the next undisputed title fight)
    from .reigns import title_reigns

    cut = (date.today() + timedelta(days=1)).isoformat()
    st_now = ctx.champs.state_at(cut, ctx.ranks.at(cut))
    reigns = title_reigns(ctx.history.bouts, fid,
                          current_divisions={d for d, v in st_now.items() if v["undisputed"] == fid},
                          current_interim_divisions={d for d, v in st_now.items() if v["interim"] == fid})
    head = {"main_events": int(last["main_events"]) if last is not None else 0,
            "numbered_main_events": int(last["numbered_mains"]) if last is not None else 0,
            "title_fights": int(last["title_fights"]) if last is not None else 0,
            "title_fight_wins": int(last["title_wins"]) if last is not None else 0,
            "title_defenses": summ["title_defenses"], "reigns": reigns}
    return _clean({
        "summary": summ,
        "bio": {"dob": f["dob"], "height_in": f["height_in"], "reach_in": f["reach_in"], "stance": f["stance"],
                "nickname": f["nickname"], "nationality_source": f["nationality_source"]},
        "fights": list(reversed(fights)), "elo_history": elo_hist, "rank_history": rank_hist, "stats": stats,
        "trend": trend, "headlining": head, "pageviews": ctx.pop.monthly(fid),
        "stat_benchmarks": stat_benchmarks(ctx),
    })


def divisions() -> list[dict[str, Any]]:
    from .predict import current_frame, fighter_summary, known_bookings, live_context

    ctx = live_context()
    ff = current_frame()
    bookings = known_bookings(None, ctx)
    snap = ctx.ranks.at((date.today() + timedelta(days=1)).isoformat())
    champs = {c["division"]: c for c in champions()}
    out = []
    for d in DIVISIONS:
        g = ff[(ff["division"] == d) & (ff["is_champion"] == 0) & (ff["is_interim"] == 0)]
        if snap is not None:
            g = g[g["rank_official"].notna()].sort_values("rank_official")
            source = f"{snap.source} ({snap.label or snap.published_date})"
        else:
            g = g[g["days_since_last"] <= 730].sort_values("elo", ascending=False).head(15)
            source = "derived from Elo (no official rankings stored)"
        c = champs.get(d, {})
        if not len(g) and not c.get("fighter"):
            continue
        out.append({"division": d, "champion": c.get("fighter"), "interim": c.get("interim"),
                    "ranked": [fighter_summary(x, ff, ctx, bookings) for x in g.index],
                    "source": source, "as_of": snap.published_date if snap else None})
    return _clean(out)


# ===================================================================== diagnostics
DIAG_URLS = [
    "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main/ufc_event_details.csv",
    "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard",
    "https://en.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json",
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/Ultimate_Fighting_Championship/monthly/2024010100/2024020100",
    "https://www.ufc.com/rankings",
    "https://api.octagon-api.com/rankings",
    "https://www.sherdog.com/robots.txt",
    "http://ufcstats.com/statistics/events/upcoming",
]


def diagnostics(network: bool = True) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    from .http import probe

    net = []
    if network:
        with ThreadPoolExecutor(max_workers=8) as ex:
            net = list(ex.map(probe, DIAG_URLS))
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "fastapi", "uvicorn", "httpx", "bs4",
                 "mwparserfromhell", "rapidfuzz"):
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "?")
        except Exception as exc:
            pkgs[name] = f"NOT IMPORTABLE: {exc}"
    s = get_settings()
    recent = db.query("SELECT source, url, started_at, status_code, outcome, error, duration_ms FROM fetch_log ORDER BY id DESC LIMIT 100")
    return _clean({
        "network": net,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pkgs,
                        "data_dir": str(s.data_dir), "debug": s.debug, "offline": s.offline,
                        "log_file": str(log_file_path()), "stdout_encoding": getattr(sys.stdout, "encoding", None),
                        "preferred_encoding": locale.getpreferredencoding(False),
                        "frozen": bool(getattr(sys, "frozen", False))},
        "database": {"path": str(s.db_path), "counts": db.table_counts(),
                     "size_bytes": s.db_path.stat().st_size if s.db_path.exists() else 0},
        "recent_fetches": recent,
    })


def fight_pick_summary() -> dict[str, Any] | None:
    """Backtest accuracy of the fight-pick model (winner / method / round), for the Model Performance page."""
    try:
        from .fight_picks import load, public_evaluation

        b = load()
    except Exception:
        return None
    ev = public_evaluation((b or {}).get("evaluation"))
    if not ev or not ev.get("available"):
        return None
    keys = ("n_bouts", "years", "winner_accuracy", "elo_winner_accuracy", "winner_log_loss", "method_accuracy_given_winner",
            "exact_outcome_accuracy", "round_accuracy_finishes", "debut_bouts", "debut_winner_accuracy", "share_decisions")
    out = {k: ev.get(k) for k in keys}
    # stats only vs with the betting market on the backtest bouts with a line (accuracies only, no odds)
    var = (b or {}).get("variants") or {}
    wl = var.get("with_line") or {}
    if wl.get("stats") and wl.get("market"):
        mk = ("n", "winner_accuracy", "winner_log_loss", "method_accuracy_given_winner", "exact_outcome_accuracy")
        out["variants"] = {"default": (b or {}).get("default_variant"), "first_line": var.get("first_line"),
                           "with_line": {v: {k: (wl.get(v) or {}).get(k) for k in mk} for v in ("stats", "market", "favourite")}}
    return _clean(out)
