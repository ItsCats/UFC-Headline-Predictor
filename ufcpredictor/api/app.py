"""FastAPI application: JSON API under /api + the prebuilt React frontend.

Errors are returned as ``{"error": {type, component, message, hint, details, traceback?}}``
(traceback only in debug mode) so the UI can say exactly which component failed and why.
"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import db, jobs, services
from ..config import APP_VERSION, get_settings
from ..errors import DataValidationError, EventResolutionError, NotTrainedError, UFCPError, describe_exception
from ..logging_setup import get_logger, setup_logging, tail_log

log = get_logger("api")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class PredictRequest(BaseModel):
    event: str
    date: str | None = None
    country: str | None = None
    event_type: str | None = None
    top_n: int = 10


def _status_for(exc: BaseException) -> int:
    if isinstance(exc, EventResolutionError):
        return 404
    if isinstance(exc, NotTrainedError):
        return 409
    if isinstance(exc, jobs.JobBusyError):
        return 409
    if isinstance(exc, DataValidationError):
        return 422            # bad user input / filters (e.g. insights since_year=1980, an invalid date)
    if isinstance(exc, UFCPError):
        return 422 if exc.component in ("validation",) else 503 if exc.component in ("network", "source") else 500
    return 500


def _register_mime_types() -> None:
    """On Windows, mimetypes reads the registry, where some software maps .js to text/plain - browsers then refuse
    the module scripts and the page stays blank. Pin the types the frontend needs."""
    import mimetypes

    for ext, typ in ((".js", "text/javascript"), (".mjs", "text/javascript"), (".css", "text/css"),
                     (".svg", "image/svg+xml"), (".json", "application/json"), (".woff2", "font/woff2")):
        mimetypes.add_type(typ, ext)


def create_app() -> FastAPI:
    _register_mime_types()
    setup_logging()
    db.init_db()
    jobs.recover_stale_jobs()
    app = FastAPI(title="UFC Headliner Prediction Engine", version=APP_VERSION)

    @app.exception_handler(Exception)
    async def handle_any(request: Request, exc: Exception):  # noqa: ANN001
        debug = get_settings().debug
        info = describe_exception(exc, include_traceback=debug)
        code = _status_for(exc)
        if code >= 500:
            log.error("API error on %s %s: %s", request.method, request.url.path, exc, exc_info=True)
        else:
            log.info("API %s on %s: %s", code, request.url.path, exc)
        return JSONResponse(status_code=code, content={"error": info})

    @app.exception_handler(StarletteHTTPException)
    async def handle_http(request: Request, exc: StarletteHTTPException):  # noqa: ANN001
        # also catches Starlette's own 404 / 405 so every error has the {"error": {...}} shape
        return JSONResponse(status_code=exc.status_code, headers=getattr(exc, "headers", None), content={"error": {
            "type": "HTTPException", "component": "api", "message": str(exc.detail), "hint": "", "details": {}}})

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError):  # noqa: ANN001
        errs = exc.errors()
        parts = [f"{'.'.join(str(x) for x in e.get('loc', ()) if x not in ('body', 'query', 'path'))}: {e.get('msg')}"
                 for e in errs]
        return JSONResponse(status_code=422, content={"error": {
            "type": "RequestValidationError", "component": "api", "message": "Invalid request - " + "; ".join(parts),
            "hint": "Check the request parameters.", "details": {"errors": services._clean(
                [{k: v for k, v in e.items() if k in ("loc", "msg", "type")} for e in errs])}}})

    # ------------------------------------------------------------------ core
    @app.get("/api/health")
    def health():
        from ..training import bundle_path

        s = get_settings()
        return {"status": "ok", "version": APP_VERSION, "debug": s.debug, "time": db.utcnow_iso(),
                "db_path": str(s.db_path), "model_trained": bundle_path().exists()}

    @app.get("/api/dashboard")
    def dashboard():
        return services.dashboard()

    @app.get("/api/events/upcoming")
    def upcoming():
        return {"events": services._clean(services.upcoming()), "warnings": []}

    @app.get("/api/events/resolve")
    def resolve(q: str):
        from ..predict import resolve_event

        try:
            e = resolve_event(q)
            return {"matches": [{"event_id": e.get("event_id"), "name": e["name"], "date": e.get("date"),
                                 "hypothetical": bool(e.get("hypothetical")), "note": " ".join(e.get("notes", []))}]}
        except EventResolutionError as exc:
            return {"matches": [], "message": exc.message}

    @app.post("/api/predict")
    def predict(req: PredictRequest):
        from ..predict import predict_event

        res = predict_event(req.event, date_override=req.date, country=req.country, event_type=req.event_type,
                            top_n=max(1, min(req.top_n, 30)))
        return services._clean(res)

    @app.get("/api/accuracy")
    def accuracy():
        """Live track record + Bayesian accuracy estimate (updates whenever a main event is announced)."""
        from ..tracking import live_accuracy

        return services._clean(live_accuracy())

    @app.post("/api/tracking/run")
    def tracking_run():
        from ..tracking import run_tracking

        return services._clean(run_tracking())

    @app.get("/api/live-record")
    def live_record_view():
        """Scored fight picks and the headliner calls made before announcements."""
        from ..live_record import live_record

        return services._clean(live_record())

    @app.get("/api/picks/{event_id}")
    def fight_picks(event_id: str):
        """Winner / method / round picks for every announced bout of an upcoming event."""
        from .. import db as _db
        from ..fight_picks import predict_card

        rows = _db.query("SELECT * FROM events WHERE event_id=?", (event_id,))
        if not rows:
            raise HTTPException(404, f"Unknown event '{event_id}'")
        return services._clean(predict_card(rows[0]))

    @app.get("/api/forecast/champions")
    def champion_forecast():
        """Who will win a UFC title in the next 1-10 years (and when)."""
        from ..champions_forecast import load_forecast

        f = load_forecast()
        if f is None:
            return {"available": False, "message": "No champion forecast yet - run `python -m ufcpredictor forecast` "
                                                   "(or 'Full refresh')."}
        return services._clean({"available": True, **f})

    @app.get("/api/predictions/history")
    def prediction_history():
        rows = db.query("SELECT id, created_at, event_name, event_date, top_pair, top_prob, main_event_announced, "
                        "outcome_pair, outcome_rank, outcome_prob FROM predictions ORDER BY id DESC LIMIT 500")
        # the track record only counts genuine forecasts: made before the event day and before the main event
        # was announced (a prediction requested for an event that already happened is shown but not counted)
        scored = [r for r in rows if r["outcome_pair"] and not r["main_event_announced"]
                  and r["event_date"] and (r["created_at"] or "")[:10] < r["event_date"]]
        summ = {"n_scored": len(scored),
                "top1": (sum(1 for r in scored if r["outcome_rank"] == 1) / len(scored)) if scored else None,
                "top3": (sum(1 for r in scored if r["outcome_rank"] and r["outcome_rank"] <= 3) / len(scored)) if scored else None}
        for r in rows:
            r["main_event_announced"] = bool(r["main_event_announced"])
        return {"predictions": rows, "summary": summ}

    # ------------------------------------------------------------------ fighters
    @app.get("/api/fighters")
    def fighters(q: str | None = None, division: str | None = None, active_only: bool = True,
                 limit: int = Query(50, ge=1, le=500)):
        return {"fighters": services.search_fighters(q, division, active_only, limit)}

    @app.get("/api/fighters/{fighter_id}")
    def fighter(fighter_id: str):
        prof = services.fighter_profile(fighter_id)
        if prof is None:
            raise HTTPException(404, f"Fighter '{fighter_id}' not found")
        return prof

    @app.get("/api/divisions")
    def divisions():
        return {"divisions": services.divisions()}

    # ------------------------------------------------------------------ model
    @app.get("/api/model/performance")
    def performance():
        from ..backtest import load_report
        from ..training import bundle_path, load_bundle

        rep = load_report()
        if not rep:
            return {"available": False, "message": "No backtest has been run yet. Run 'Backtest' or 'Full refresh' "
                                                     "on the Data Sources page (or `python -m ufcpredictor backtest`)."}
        rep = dict(rep)
        rep["feature_importance"] = []
        if bundle_path().exists():
            try:
                rep["feature_importance"] = _importance(load_bundle())
            except Exception as exc:
                log.warning("feature importance unavailable: %s", exc)
        rep.setdefault("message", None)
        rep["fight_picks"] = services.fight_pick_summary()
        for k in ("ablations", "feature_importance", "factor_analysis", "candidate_recall", "comparison", "by_horizon",
                  "by_era", "by_event_type", "by_year", "calibration", "fighter_calibration"):
            if rep.get(k) is None:
                rep[k] = []
        return services._clean(rep)

    # ------------------------------------------------------------------ data
    @app.get("/api/sources")
    def sources():
        return {"sources": services.sources()}

    @app.get("/api/sources/{source}/traceback")
    def source_tb(source: str):
        return {"source": source, "traceback": services.source_traceback(source)}

    @app.get("/api/data/issues")
    def data_issues(severity: str | None = None):
        return {"issues": services.issues(severity)}

    @app.get("/api/diagnostics")
    def diagnostics(network: bool = True):
        return services.diagnostics(network)

    @app.post("/api/jobs/{kind}")
    def start_job(kind: str):
        if kind not in jobs.KINDS:
            raise HTTPException(404, f"Unknown job type '{kind}' (use one of {', '.join(jobs.KINDS)})")
        return {"job_id": jobs.start(kind)}

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int):
        j = jobs.get(job_id)
        if j is None:
            raise HTTPException(404, f"Job {job_id} not found")
        return j

    @app.get("/api/logs")
    def logs(lines: int = Query(200, ge=1, le=5000)):
        return {"lines": tail_log(lines)}

    # ------------------------------------------------------------------ fight simulator
    _sim_cache: dict[str, Any] = {}

    def _sim_snaps() -> dict:
        from .. import simulator

        if "snaps" not in _sim_cache:
            _sim_cache["snaps"] = simulator.fighter_snapshots()
        return _sim_cache["snaps"]

    @app.get("/api/sim/model")
    def sim_model():
        from .. import simulator

        mj = simulator.export_model()
        if not mj:
            raise HTTPException(404, "The fight-pick model has not been trained yet.")
        return mj

    @app.get("/api/sim/venues")
    def sim_venues():
        from .. import simulator

        return {"venues": simulator.venues()}

    @app.get("/api/sim/index")
    def sim_index():
        snaps = _sim_snaps()
        return {"fighters": sorted([{"id": f, "name": r["name"], "years": [s["year"] for s in r["snapshots"]],
                                     "division": r["snapshots"][-1].get("weight_class") if r["snapshots"] else None}
                                    for f, r in snaps.items()], key=lambda x: x["name"])}

    @app.get("/api/sim/fighter/{fighter_id}")
    def sim_fighter(fighter_id: str):
        rec = _sim_snaps().get(fighter_id)
        if rec is None:
            raise HTTPException(404, f"No simulator data for fighter {fighter_id}")
        return rec

    # ------------------------------------------------------------------ chart builder
    @app.get("/api/chart-data/{dataset}")
    def chart_dataset(dataset: str):
        from .. import chart_data

        if dataset not in chart_data.DATASETS:
            raise HTTPException(404, f"Unknown chart dataset '{dataset}' (choose {', '.join(chart_data.DATASETS)})")
        return services._clean(chart_data.build(dataset))

    # ------------------------------------------------------------------ insights
    @app.get("/api/insights/{kind}")
    def insights(kind: str, since_year: int | None = None, until_year: int | None = None, division: str | None = None,
                 min_fights: int | None = None, min_fighters: int | None = None, category: str | None = None,
                 limit: int = 20):
        from .. import insights as I

        # forward every filter the insights function supports (contract: same query params as insights.py)
        common = {"since_year": since_year, "until_year": until_year, "division": division, "min_fights": min_fights}

        def kw(**extra: Any) -> dict[str, Any]:
            return {k: v for k, v in {**common, **extra}.items() if v is not None}

        if kind == "overview":
            return services._clean(I.overview(**kw()))
        if kind == "countries":
            return services._clean(I.countries(**kw(min_fighters=min_fighters)))
        if kind == "divisions":
            return services._clean(I.divisions(**kw()))
        if kind == "trends":
            return services._clean(I.trends(**kw()))
        if kind == "leaders":
            return services._clean(I.leaders(category or "wins", **kw(limit=limit)))
        if kind == "methods":
            return services._clean(I.methods_by_round(**kw()))
        if kind == "upsets":
            return services._clean(I.upsets(**kw(limit=limit)))
        from .. import insights_deep as D

        if kind == "fighter_stats":
            return services._clean(D.fighter_stats(**kw(limit=min(limit, 100))))
        if kind == "geography":
            return services._clean(D.geography(**kw(min_fighters=min_fighters)))
        if kind in D.VIEWS:
            return services._clean(D.VIEWS[kind](**kw()))
        raise HTTPException(404, f"Unknown insights view '{kind}'")

    # ------------------------------------------------------------------ frontend
    if (WEB_DIR / "index.html").exists():
        if (WEB_DIR / "assets").exists():
            app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404, f"Unknown API route /{path}")
            f = WEB_DIR / path
            if path and f.is_file() and WEB_DIR in f.resolve().parents:
                return FileResponse(f)
            return FileResponse(WEB_DIR / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def no_frontend():
            return JSONResponse({"message": "Frontend build not found (ufcpredictor/web). The API is available under /api.",
                                 "docs": "/docs"})
    return app


def _importance(bundle: dict, top: int = 25) -> list[dict[str, Any]]:
    """One feature ranking for the production model.

    For the ensemble, each member's importances are normalised to sum to 1 and averaged with the ensemble weights
    (members without importances are skipped and the weights renormalised)."""
    from ..backtest import label

    meta = bundle["meta"]
    name = meta["selected_model"]
    models = bundle["models"]
    if name == "ensemble":
        members = list(zip(meta.get("ensemble_members") or [], meta.get("ensemble_weights") or []))
    else:
        members = [(name, 1.0)] if name in models else []
    acc: dict[str, float] = {}
    used: list[str] = []
    wsum = 0.0
    for m, w in members:
        if w < 0.005 or m not in models:
            continue
        try:
            fi = models[m].feature_importance()
        except Exception:
            continue
        if fi is None or len(fi) == 0:
            continue
        tot = float(fi["importance"].abs().sum()) or 1.0
        for r in fi.itertuples(index=False):
            acc[str(r.feature)] = acc.get(str(r.feature), 0.0) + w * abs(float(r.importance)) / tot
        used.append(f"{m} ({w:.0%})")
        wsum += w
    if not acc:
        return []
    method = ("ensemble-weighted: " if name == "ensemble" else "") + ", ".join(used)
    items = sorted(acc.items(), key=lambda kv: -kv[1])[:top]
    return [{"feature": f, "label": label(f), "importance": v / (wsum or 1.0), "method": method} for f, v in items]

app = None


def get_app() -> FastAPI:
    global app
    if app is None:
        app = create_app()
    return app
