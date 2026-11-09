"""Background jobs (data update / training / backtest) with progress, logs and full tracebacks.

One job runs at a time in a daemon thread; state is persisted in the ``jobs`` table so the
UI can poll it. A failed job records the failing component, message and traceback - it
never leaves the previous model or data half-replaced (each step commits atomically).
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from collections import deque
from typing import Any, Callable

from . import db
from .errors import UFCPError, describe_exception
from .logging_setup import get_logger

log = get_logger("jobs")
KINDS = ("update", "train", "backtest", "full", "quick_full")


class JobBusyError(UFCPError):
    component = "jobs"
    default_hint = "Wait for the running job to finish (see Data Sources -> Jobs)."


_lock = threading.Lock()
_running: dict[str, Any] = {}


def _set(job_id: int, **kw) -> None:
    sets = ", ".join(f"{k}=?" for k in kw)
    with db.session() as conn:
        conn.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*kw.values(), job_id))


def _work(kind: str, progress: Callable[[float, str], None]) -> dict[str, Any]:
    from .backtest import run_backtest
    from .ingest.pipeline import update_all
    from .predict import score_logged_predictions
    from .tracking import run_tracking
    from .training import train_production

    if kind == "update":
        res = update_all(progress)
        score_logged_predictions()
        try:   # live accuracy: score newly announced main events, predict newly listed events
            res["tracking"] = run_tracking()
        except Exception as exc:
            res["tracking"] = {"error": str(exc)}
        return res
    if kind == "train":
        return train_production(progress)
    if kind == "backtest":
        return {"selected_model": run_backtest(progress=progress)["selected_model"]}
    if kind in ("full", "quick_full"):
        quick = kind == "quick_full"
        out = {"update": update_all(lambda p, m: progress(0.4 * p, m))}
        score_logged_predictions()
        bt = run_backtest(progress=lambda p, m: progress(0.4 + 0.45 * p, m), quick=quick, ablations=not quick)
        out["backtest"] = {"selected_model": bt["selected_model"]}
        out["train"] = train_production(lambda p, m: progress(0.85 + 0.15 * p, m), quick=quick)
        out["tracking"] = run_tracking()
        try:
            from .champions_forecast import collect_origins, forecast

            collect_origins()
            fc = forecast()
            out["forecast"] = {"fighters": len(fc["fighters"])}
        except Exception as exc:   # the headliner model must not fail because of the long-range forecast
            out["forecast"] = {"error": str(exc)}
        return out
    raise ValueError(f"unknown job kind {kind}")


def start(kind: str) -> int:
    if kind not in KINDS:
        raise UFCPError(f"Unknown job type '{kind}'", component="jobs", hint=f"Use one of {', '.join(KINDS)}.")
    with _lock:
        t = _running.get("thread")
        if t is not None and t.is_alive():
            raise JobBusyError(f"A '{_running.get('kind')}' job (#{_running.get('id')}) is already running.")
        with db.session() as conn:
            cur = conn.execute("INSERT INTO jobs(kind, status, created_at, progress, message) VALUES (?,?,?,?,?)",
                               (kind, "queued", db.utcnow_iso(), 0.0, "queued"))
            job_id = cur.lastrowid
        lines: deque[str] = deque(maxlen=400)

        def progress(p: float, msg: str) -> None:
            stamp = time.strftime("%H:%M:%S")
            lines.append(f"{stamp} [{p * 100:5.1f}%] {msg}")
            log.info("job %s %s: [%3.0f%%] %s", job_id, kind, p * 100, msg)
            now = time.time()
            if now - _running.get("last_flush", 0) > 1.0 or p >= 1.0:
                _running["last_flush"] = now
                _set(job_id, progress=float(p), message=msg[:500], log=json.dumps(list(lines)[-200:]))

        def run() -> None:
            _set(job_id, status="running", started_at=db.utcnow_iso())
            try:
                res = _work(kind, progress)
                _set(job_id, status="succeeded", finished_at=db.utcnow_iso(), progress=1.0,
                     message=_summary(kind, res), log=json.dumps(list(lines)[-200:]))
            except BaseException as exc:  # record everything, including unexpected errors
                info = describe_exception(exc, include_traceback=True)
                log.error("job %s (%s) failed in component '%s': %s", job_id, kind, info["component"], info["message"],
                          exc_info=True)
                lines.append(f"FAILED in component '{info['component']}': {info['message']}")
                if info.get("hint"):
                    lines.append(f"Hint: {info['hint']}")
                _set(job_id, status="failed", finished_at=db.utcnow_iso(),
                     error=f"[{info['component']}] {info['type']}: {info['message']}" + (f" | Hint: {info['hint']}" if info.get("hint") else ""),
                     traceback=traceback.format_exc(), log=json.dumps(list(lines)[-200:]))

        th = threading.Thread(target=run, name=f"job-{job_id}-{kind}", daemon=True)
        _running.update(thread=th, id=job_id, kind=kind)
        th.start()
        return job_id


def _summary(kind: str, res: dict[str, Any]) -> str:
    try:
        if kind == "update":
            steps = res.get("steps", {})
            bad = [k for k, v in steps.items() if not v.get("ok")]
            return f"Update finished; {len(steps) - len(bad)}/{len(steps)} steps OK" + (f" (failed: {', '.join(bad)})" if bad else "")
        if kind == "train":
            return f"Model {res.get('version')} trained ({res.get('selected_model')})"
        if kind == "backtest":
            return f"Backtest finished; best model: {res.get('selected_model')}"
        return "Full refresh finished"
    except Exception:
        return "finished"


def get(job_id: int) -> dict[str, Any] | None:
    rows = db.query("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not rows:
        return None
    return _fmt(rows[0])


def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    return [_fmt(r) for r in db.query("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))]


def _fmt(r: dict) -> dict[str, Any]:
    r = dict(r)
    try:
        r["log"] = json.loads(r.get("log") or "[]")
    except ValueError:
        r["log"] = []
    r["progress"] = float(r.get("progress") or 0.0)
    return r


def recover_stale_jobs() -> None:
    """Jobs left 'running' by a previous process (e.g. the window was closed) are marked failed."""
    with db.session() as conn:
        conn.execute("UPDATE jobs SET status='failed', error='Interrupted: the application was stopped while this job ran.', "
                     "finished_at=? WHERE status IN ('running','queued')", (db.utcnow_iso(),))
