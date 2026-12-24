"""Static-site export for hosting on Netlify (or any static host).

Netlify serves static files (no long-running Python, no database), so the scheduled GitHub Action runs the
engine and calls :func:`export_site`, which writes the pre-built frontend plus every API response the site
needs as JSON files under ``<out>/data/``. The frontend detects ``data/manifest.json`` and switches to this
read-only "static mode": predictions for every upcoming event (and the next two numbered events), fighter
profiles, insights, model performance, data-source status and the live accuracy record.

The URL -> file mapping is mirrored in ``frontend/src/api/client.ts`` (``staticPath``).
"""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from . import db, services
from .backtest import load_report, sanitize
from .logging_setup import get_logger

log = get_logger("export")
WEB_DIR = Path(__file__).resolve().parent / "web"
LEADER_CATEGORIES = ["wins", "ko_wins", "sub_wins", "title_fight_wins", "main_events", "fights", "win_streak", "elo_peak",
                     "elo_current", "finish_rate", "sig_strikes_landed", "takedowns_landed", "knockdowns"]


def safe_name(s: str) -> str:
    """File-system/URL-safe key (mirrored in the frontend)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")[:120] or "x"


def filter_suffix(division: str | None, since_year: int | None) -> str:
    """File-name suffix of a filtered insights view (mirrored in the frontend's static loader)."""
    out = ""
    if division:
        out += f"__d-{safe_name(division)}"
    if since_year:
        out += f"__s-{int(since_year)}"
    return out


def since_presets(latest_year: int) -> list[int]:
    """Era presets offered by the online site's "since year" filter: modern era, last ~7 years, last 3 years."""
    return sorted({2015, 2020, latest_year - 2})


def _export_insight_filters(out: Path, progress) -> list[str]:
    """Every insights view for every division x era preset (the desktop app computes any filter on demand)."""
    from . import insights as I
    from . import insights_deep as D
    from .ingest.normalize import DIVISIONS

    latest = db.query("SELECT MAX(date) d FROM events WHERE status='completed'")[0]["d"]
    year = int(latest[:4]) if latest else date.today().year
    sinces = since_presets(year)
    views: dict[str, Callable[..., Any]] = {
        "overview": I.overview, "countries": I.countries, "divisions": I.divisions, "trends": I.trends,
        "methods": I.methods_by_round, "upsets": lambda **kw: I.upsets(limit=30, **kw),
        **{f"leaders_{c}": (lambda c=c, **kw: I.leaders(c, limit=25, **kw)) for c in LEADER_CATEGORIES},
        **{k: f for k, f in D.VIEWS.items() if k != "withdrawals"},
    }
    combos = [(dv, sy) for dv in [None, *DIVISIONS] for sy in [None, *sinces] if dv or sy]
    warnings: list[str] = []
    failed = 0
    for i, (dv, sy) in enumerate(combos):
        for kind, fn in views.items():
            try:
                _write(out / f"{kind}{filter_suffix(dv, sy)}.json", fn(division=dv, since_year=sy))
            except Exception as exc:
                failed += 1
                log.debug("insights %s %s %s failed: %s", kind, dv, sy, exc)
        if i % 10 == 0:
            progress(0.86 + 0.1 * i / len(combos), f"Insights filters {i}/{len(combos)}")
    _write(out / "filters.json", {"divisions": list(DIVISIONS), "since_presets": sinces, "views": sorted(views),
                                  "latest_year": year})
    if failed:
        warnings.append(f"{failed} filtered insights views could not be computed (empty selections).")
    return warnings


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(obj), separators=(",", ":"), default=str), encoding="utf-8")


def fight_day_payload(today: date | None = None) -> dict[str, Any]:
    """``data/fight_day.json``: name, date and start times (UTC) of the cards from yesterday to ten days ahead.

    The workflow fight-day.yml reads it from the live site to refresh the site around each card (fight_day.py). It is
    public: names and times only."""
    from .sources.espn_odds import event_start_times

    t = today or date.today()
    cards = []
    for e in db.query("SELECT event_id, name, date FROM events WHERE status IN ('scheduled', 'completed') AND date BETWEEN ? "
                      "AND ? ORDER BY date, name", ((t - timedelta(days=1)).isoformat(), (t + timedelta(days=10)).isoformat())):
        st = event_start_times(e["event_id"])
        cards.append({"event": e["name"], "date": e["date"], "first_bout_utc": st["first_bout_utc"],
                      "main_card_utc": st["main_card_utc"]})
    return {"generated_at": db.utcnow_iso(), "cards": cards}


SITE_URL = os.environ.get("UFCP_SITE_URL", "https://mmapredictor.net").rstrip("/")
# Cloudflare Web Analytics (cookie-free visitor counts). The token is public by design: it is in every page's source.
CF_BEACON_TOKEN = os.environ.get("UFCP_CF_BEACON_TOKEN", "58eadeffaf8e41f383872abcf94ce74d")
SITE_PAGES = ["/", "/predict", "/simulator", "/champions", "/fighters", "/insights", "/insights?tab=chart", "/model", "/sources",
              "/privacy", "/terms"]


def _write_seo(out: Path, fighter_ids: list[str], event_names: list[str]) -> None:
    """sitemap.xml + robots.txt for search engines (real files, so the single-page-app fallback never answers)."""
    from urllib.parse import quote
    from xml.sax.saxutils import escape

    today = date.today().isoformat()
    urls = [(p, "daily", "1.0" if p == "/" else "0.8") for p in SITE_PAGES]
    urls += [(f"/predict?event={quote(n)}", "daily", "0.7") for n in event_names]
    urls += [(f"/fighters/{quote(f)}", "weekly", "0.5") for f in fighter_ids]
    body = "".join(f"  <url><loc>{escape(SITE_URL + u)}</loc><lastmod>{today}</lastmod>"
                   f"<changefreq>{cf}</changefreq><priority>{pr}</priority></url>\n" for u, cf, pr in urls)
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                                     '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     f"{body}</urlset>\n", encoding="utf-8")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}/sitemap.xml\n", encoding="utf-8")


ROUTE_SHELLS = {
    "predict": ("UFC event predictor - main event & fight picks | MMA Predictor",
                "Who will headline the next UFC events, plus winner, method and round picks for every announced fight."),
    "simulator": ("UFC Fight Simulator - any two fighters, any year | MMA Predictor",
                  "Simulate a fight between any two UFC fighters as they were in any year - at any venue, over 3 or 5 rounds: "
                  "who wins, how, and in which round."),
    "champions": ("Future UFC champions - title chances by year | MMA Predictor",
                  "Each UFC fighter's chance of winning a title in the next 1 to 10 years, division by division."),
    "fighters": ("UFC fighter stats, records & Elo ratings | MMA Predictor",
                 "Search every UFC fighter - active, retired or released - with record, Elo rating and career striking and grappling stats."),
    "insights": ("UFC stats & insights - make your own charts | MMA Predictor",
                 "UFC history in numbers: countries, divisions, knockouts by city, rounds, judging, withdrawals - and a chart builder for any stat."),
    "model": ("Model accuracy & live track record | MMA Predictor",
              "How accurate MMA Predictor's headliner and fight-pick models are, tested on past events and tracked live."),
    "sources": ("Data sources | MMA Predictor", "Where MMA Predictor's UFC data comes from and how fresh it is."),
    "privacy": ("Privacy Policy | MMA Predictor", "What MMA Predictor collects (very little), how it is used and your rights."),
    "terms": ("Terms of Service | MMA Predictor", "Terms of use for MMA Predictor: predictions for information and entertainment only, "
              "not betting advice; no affiliation with the UFC."),
}


def _shell(html: str, path: str, title: str, desc: str, jsonld: dict | None = None) -> str:
    """index.html with page-specific title, description, canonical URL and social tags (the app takes over on load)."""
    import html as H

    url = SITE_URL + path
    t, d = H.escape(title, quote=True), H.escape(desc, quote=True)
    out = re.sub(r"<title>.*?</title>", f"<title>{t}</title>", html, count=1, flags=re.S)
    subs = [(r'(<meta name="description" content=")[^"]*(")', d), (r'(<meta property="og:title" content=")[^"]*(")', t),
            (r'(<meta property="og:description" content=")[^"]*(")', d), (r'(<meta property="og:url" content=")[^"]*(")', url),
            (r'(<meta name="twitter:title" content=")[^"]*(")', t), (r'(<meta name="twitter:description" content=")[^"]*(")', d),
            (r'(<link rel="canonical" href=")[^"]*(")', url)]
    for pat, val in subs:
        out = re.sub(pat, lambda m, v=val: m.group(1) + v + m.group(2), out, count=1)
    if jsonld:
        tag = '<script type="application/ld+json">' + json.dumps({"@context": "https://schema.org", **jsonld}).replace("</", "<\\/") + "</script>"
        out = out.replace("</head>", f"    {tag}\n  </head>", 1)
    return out


def _write_shells(out: Path, profiled: list[tuple[str, str, dict]]) -> None:
    from urllib.parse import quote

    base = (out / "index.html").read_text(encoding="utf-8")
    # "<path>.html" files: Netlify serves /fighters/<id> from fighters/<id>.html without a redirect, whereas a
    # directory index (fighters/<id>/index.html) would 301 to a trailing-slash URL that differs from the canonical one
    for route, (title, desc) in ROUTE_SHELLS.items():
        (out / f"{route}.html").write_text(_shell(base, f"/{route}", title, desc), encoding="utf-8")
    for fid, name, prof in profiled:
        if not name:
            continue
        sm, bio = prof.get("summary") or {}, prof.get("bio") or {}
        rec, div, nat = sm.get("ufc_record"), sm.get("division"), sm.get("nationality")
        desc = (f"{name}: UFC record {rec}" if rec else name) + (f", {div}" if div else "") + (f", {nat}" if nat else "") + \
            ". Career striking and grappling stats, Elo rating history, fight history and headliner chances."
        person = {"@type": "Person", "name": name, "jobTitle": "Mixed martial artist", "description": desc}
        if bio.get("nickname"):
            person["alternateName"] = bio["nickname"]
        if nat:
            person["nationality"] = {"@type": "Country", "name": nat}
        if bio.get("dob"):
            person["birthDate"] = bio["dob"]
        (out / "fighters").mkdir(parents=True, exist_ok=True)
        (out / "fighters" / f"{quote(fid, safe='')}.html").write_text(_shell(base, f"/fighters/{quote(fid, safe='')}",
                                             f"{name} - UFC stats, record & Elo | MMA Predictor", desc,
                                             {"@type": "ProfilePage", "mainEntity": person}), encoding="utf-8")


def export_site(out: Path, progress: Callable[[float, str], None] | None = None, max_fighters: int = 1500) -> dict[str, Any]:
    from . import insights as I
    from .errors import UFCPError
    from .predict import predict_event, upcoming_events
    from .tracking import live_accuracy

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    if not (WEB_DIR / "index.html").exists():
        raise UFCPError("Frontend build not found (ufcpredictor/web). Run `npm ci && npm run build` in frontend/.",
                        component="export")
    shutil.copytree(WEB_DIR, out)
    if CF_BEACON_TOKEN:   # only the published site is counted, not local runs of the app
        idx = out / "index.html"
        html = idx.read_text(encoding="utf-8")
        beacon = ("<!-- Cloudflare Web Analytics --><script type='module' src='https://static.cloudflareinsights.com/beacon.min.js' "
                  f"data-cf-beacon='{{\"token\": \"{CF_BEACON_TOKEN}\"}}'></script><!-- End Cloudflare Web Analytics -->")
        if "cloudflareinsights" not in html:
            # the beacon reports to cloudflareinsights.com: open that connection early (Lighthouse: ~300 ms)
            html = html.replace("</head>", '    <link rel="preconnect" href="https://cloudflareinsights.com" crossorigin />\n  </head>', 1)
            idx.write_text(html.replace("</body>", f"    {beacon}\n  </body>", 1), encoding="utf-8")
    # single-page-app routing on Netlify (deep links like /fighters/<id> must serve index.html)
    (out / "_redirects").write_text("/data/*  /404.html  404\n/*    /index.html   200\n", encoding="utf-8")
    (out / "404.html").write_text("<!doctype html><meta charset=utf-8><title>Not found</title><p>Not found.</p>", encoding="utf-8")
    d = out / "data"
    warnings: list[str] = []
    progress(0.05, "Dashboard, events, sources")
    _write(d / "dashboard.json", services.dashboard())
    _write(d / "sources.json", {"sources": services.sources()})
    _write(d / "issues.json", {"issues": services.issues(limit=300)})
    _write(d / "divisions.json", {"divisions": services.divisions()})
    _write(d / "fight_day.json", fight_day_payload())     # start times for the fight-day refreshes (fight-day.yml)
    rep = load_report()
    perf = dict(rep) if rep else {"available": False, "message": "No backtest has been run yet."}
    for k in ("ablations", "feature_importance", "factor_analysis", "candidate_recall", "comparison", "by_horizon",
              "by_era", "by_event_type", "by_year", "calibration", "fighter_calibration"):
        perf.setdefault(k, [])
    try:
        from .api.app import _importance
        from .training import load_bundle

        perf["feature_importance"] = _importance(load_bundle())
    except Exception as exc:
        log.info("feature importance unavailable for export: %s", exc)
    perf["fight_picks"] = services.fight_pick_summary()
    _write(d / "model_performance.json", perf)
    _write(d / "accuracy.json", live_accuracy())
    from .champions_forecast import load_forecast

    fc = load_forecast()
    _write(d / "forecast_champions.json", {"available": True, **fc} if fc else
           {"available": False, "message": "No champion forecast in this snapshot yet."})
    try:   # live track record: scored fight picks + headliner calls made before announcements
        from .live_record import live_record

        _write(d / "live_record.json", live_record())
    except Exception as exc:
        warnings.append(f"Live record unavailable: {exc}")
    # fight picks (winner / method / round) for every announced bout of the upcoming events
    try:
        from .fight_picks import upcoming_picks
        from .live_record import shown

        picks = shown("picks", upcoming_picks())          # once a card has started: the locked picks
        for pk in picks:
            _write(d / "picks" / f"{safe_name(pk['event']['event_id'])}.json", pk)
        _write(d / "picks" / "index.json", {"events": [{"event_id": pk["event"]["event_id"], "name": pk["event"]["name"],
                                                         "date": pk["event"]["date"], "bouts": len(pk["bouts"])}
                                                        for pk in picks]})
    except Exception as exc:
        warnings.append(f"Fight picks unavailable: {exc}")
    # MatchCast: each active roster fighter's most likely next opponent (contract: docs/CONTRACTS.md, "nextfight")
    try:
        from . import matchcast

        if matchcast.load() is not None:
            idx_nf, files_nf = matchcast.export_payloads(matchcast.live_predictions())
            for fid, payload in files_nf.items():
                _write(d / "nextfight" / f"{safe_name(fid)}.json", payload)
            _write(d / "nextfight" / "index.json", idx_nf)
        else:
            warnings.append("MatchCast is not trained yet: no next-opponent predictions in this snapshot.")
    except Exception as exc:
        log.exception("MatchCast export failed")
        warnings.append(f"Next-opponent predictions unavailable: {exc}")
    # BonusCast: Fight of the Night / Performance of the Night chances per bout (contract: docs/CONTRACTS.md, "bonuses")
    try:
        from . import bonuscast

        if bonuscast.load() is not None:
            from .live_record import shown

            live_b = bonuscast.live_predictions()
            live_b["events"] = shown("bonuses", live_b["events"])
            idx_b, files_b = bonuscast.export_payloads(live_b)
            for eid, payload in files_b.items():
                _write(d / "bonuses" / f"{safe_name(eid)}.json", payload)
            _write(d / "bonuses" / "index.json", idx_b)
        else:
            warnings.append("BonusCast is not trained yet: no bonus predictions in this snapshot.")
    except Exception as exc:
        log.exception("BonusCast export failed")
        warnings.append(f"Bonus predictions unavailable: {exc}")
    # predictions: every upcoming event + the next two not-yet-scheduled numbered events
    progress(0.15, "Predictions")
    preds_index = []
    targets = [(e["event_id"], e["name"]) for e in upcoming_events()]
    nums = [e["event_number"] for e in db.query("SELECT event_number FROM events WHERE event_number IS NOT NULL")]
    if nums:
        nxt = max(nums) + 1
        targets += [(f"UFC {nxt}", f"UFC {nxt}"), (f"UFC {nxt + 1}", f"UFC {nxt + 1}")]
    fighter_ids: set[str] = set()
    for i, (key, name) in enumerate(targets):
        try:
            res = predict_event(key, top_n=15, log_prediction=False)
        except UFCPError as exc:
            warnings.append(f"Prediction for {name} unavailable: {exc}")
            continue
        fname = safe_name(key)
        _write(d / "predictions" / f"{fname}.json", res)
        from .seo import event_slug

        preds_index.append({"key": key, "file": f"predictions/{fname}.json", "name": res["event"]["name"],
                            "slug": event_slug(res["event"]["name"], res["event"]["date"]),
                            "date": res["event"]["date"], "hypothetical": res["event"]["hypothetical"]})
        for m in res["matchups"]:
            fighter_ids |= {m["fighter1"]["fighter_id"], m["fighter2"]["fighter_id"]}
        progress(0.15 + 0.35 * (i + 1) / max(1, len(targets)), f"Predicted {name}")
    _write(d / "predictions" / "index.json", {"events": preds_index})
    # fighters: active list + profiles
    progress(0.5, "Fighters")
    active = services.search_fighters(None, None, True, max_fighters)
    _write(d / "fighters" / "index.json", {"fighters": active})
    fighter_ids |= {f["fighter_id"] for f in active}
    # every fighter with a UFC bout (retired, released, inactive too): searchable list + a profile each
    everyone = services.all_fighters()
    _write(d / "fighters" / "all.json", {"fighters": everyone})
    fighter_ids |= {f["fighter_id"] for f in everyone}
    try:   # every fighter the Future Champions page links to (incl. retired / released ones it lists as left out)
        from .champions_forecast import load_forecast

        fc = load_forecast() or {}
        fighter_ids |= {x["fighter_id"] for key in ("fighters", "excluded") for x in fc.get(key) or [] if x.get("fighter_id")}
    except Exception as exc:
        warnings.append(f"Champion forecast fighters not added to profiles: {exc}")
    profiled: list[tuple[str, str]] = []
    for i, fid in enumerate(sorted(fighter_ids)):
        prof = services.fighter_profile(fid)
        if prof:
            _write(d / "fighters" / f"{safe_name(fid)}.json", prof)
            profiled.append((fid, str((prof.get("summary") or {}).get("name") or ""), prof))
        if i % 200 == 0:
            progress(0.5 + 0.3 * i / max(1, len(fighter_ids)), f"Fighter profiles {i}/{len(fighter_ids)}")
    # insights
    progress(0.82, "Insights")
    _write(d / "insights" / "overview.json", I.overview())
    _write(d / "insights" / "countries.json", I.countries())
    _write(d / "insights" / "divisions.json", I.divisions())
    _write(d / "insights" / "trends.json", I.trends())
    _write(d / "insights" / "methods.json", I.methods_by_round())
    _write(d / "insights" / "upsets.json", I.upsets(limit=30))
    for c in LEADER_CATEGORIES:
        try:
            _write(d / "insights" / f"leaders_{c}.json", I.leaders(c, limit=25))
        except Exception as exc:
            warnings.append(f"Leaders '{c}' unavailable: {exc}")
    from . import insights_deep as D

    for kind, fn in D.VIEWS.items():   # deep-dive sections (fighter_stats, geography, striking, ...)
        try:
            _write(d / "insights" / f"{kind}.json", fn())
        except Exception as exc:
            warnings.append(f"Insights '{kind}' unavailable: {exc}")
    # Fight Simulator: the model in portable form + every fighter's year-by-year snapshots + host cities
    progress(0.84, "Fight Simulator data")
    try:
        from . import simulator

        mj = simulator.export_model()
        if mj:
            _write(d / "sim" / "model.json", mj)
            venue_list = simulator.venues()
            _write(d / "sim" / "venues.json", {"venues": venue_list})
            snaps = simulator.fighter_snapshots()
            try:   # curated "who would win?" match-ups, each with its own page (seo.py)
                _write(d / "sim" / "dream.json", {"fights": simulator.dream_fights(snaps, venue_list)})
            except Exception as exc:
                warnings.append(f"Dream fights unavailable: {exc}")
            for fid, rec in snaps.items():
                _write(d / "sim" / "f" / f"{safe_name(fid)}.json", rec)
            _write(d / "sim" / "index.json", {"fighters": sorted(
                [{"id": f, "name": r["name"], "years": [s["year"] for s in r["snapshots"]],
                  "division": (r["snapshots"][-1].get("weight_class") if r["snapshots"] else None)} for f, r in snaps.items()],
                key=lambda x: x["name"])})
    except Exception as exc:
        warnings.append(f"Fight Simulator data unavailable: {exc}")
    # "Make Your Own Chart" datasets (one row per fighter / fight / event)
    from . import chart_data

    for name in chart_data.DATASETS:
        try:
            _write(d / "chart" / f"{name}.json", chart_data.build(name))
        except Exception as exc:
            warnings.append(f"Chart dataset '{name}' unavailable: {exc}")
    # the online site has no server: pre-compute every division x era-preset filter combination
    progress(0.86, "Insights filter combinations")
    warnings += _export_insight_filters(d / "insights", progress)
    history = db.query("SELECT id, created_at, event_name, event_date, top_pair, top_prob, main_event_announced, "
                       "outcome_pair, outcome_rank, outcome_prob FROM predictions ORDER BY id DESC LIMIT 300")
    for h in history:
        h["main_event_announced"] = bool(h["main_event_announced"])
    scored = [h for h in history if h["outcome_pair"] and not h["main_event_announced"]
              and (h["created_at"] or "")[:10] < (h["event_date"] or "")]
    summary = {"n_scored": len(scored),
               "top1": (sum(1 for h in scored if h["outcome_rank"] == 1) / len(scored)) if scored else None,
               "top3": (sum(1 for h in scored if h["outcome_rank"] and h["outcome_rank"] <= 3) / len(scored)) if scored else None}
    _write(d / "predictions_history.json", {"predictions": history, "summary": summary})
    # dashboard top picks come from this snapshot's precomputed predictions (same rule as services.upcoming)
    dash = json.loads((d / "dashboard.json").read_text(encoding="utf-8"))
    by_key = {p["key"]: p for p in preds_index}
    from .seo import event_slug

    for ev in dash.get("upcoming_events", []):
        ev["slug"] = event_slug(ev.get("name") or "", ev.get("date"))
        p = by_key.get(ev.get("event_id"))
        if not p:
            continue
        res = json.loads((d / p["file"]).read_text(encoding="utf-8"))
        if res.get("matchups"):
            m = res["matchups"][0]
            prob = m["probability"]
            ev["top_prediction"] = {"label": f"{m['fighter1']['name']} vs {m['fighter2']['name']}", "probability": prob,
                                    "predicted_at": res.get("as_of")}
            ev["confidence"] = "high" if prob >= 0.35 else "medium" if prob >= 0.15 else "low"
    _write(d / "dashboard.json", dash)
    manifest = {"mode": "static", "generated_at": db.utcnow_iso(), "predictions": len(preds_index),
                "fighters": len(fighter_ids), "warnings": warnings,
                "note": "Snapshot generated by the daily pipeline."}
    try:   # public model names / versions shown across the site (model_names.py)
        from . import model_names

        _write(d / "models.json", model_names.all_models())
    except Exception as exc:
        warnings.append(f"Model names unavailable: {exc}")
    _write(d / "manifest.json", manifest)
    try:   # track record: trust panel, upsets, predictability, each fighter's model record (track_record.py)
        from . import track_record as T

        _write(d / "track" / "trust.json", T.trust_panel())
        _write(d / "track" / "upsets.json", {"upsets": T.upsets(60)})
        _write(d / "track" / "predictable.json", T.predictability(25))
        recs = T.fighter_records()
        for fid, _, prof in profiled:
            if fid in recs:
                prof["model_record"] = recs[fid]
    except Exception as exc:
        log.exception("track record failed")
        warnings.append(f"Track record unavailable: {exc}")
    try:   # search pages: one URL per event / fight, prerendered text, sitemap, robots, redirects (see seo.py)
        from . import seo

        seo.build(out, profiled)
        for fid, _, prof in profiled:   # fighter profiles gain the summary / next fight shown on their page
            if prof.get("seo") or prof.get("model_record"):
                _write(d / "fighters" / f"{safe_name(fid)}.json", prof)
    except Exception as exc:
        log.exception("SEO pages failed")
        warnings.append(f"Search pages not written: {exc}")
        _write_seo(out, [fid for fid, _, _ in profiled], [p["name"] for p in preds_index if not p.get("hypothetical")])
        _write_shells(out, profiled)
    progress(1.0, f"Static site written to {out}")
    return manifest
