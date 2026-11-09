"""Common machinery for data sources.

A *source* is a module that knows how to fetch + parse one website/API. Sources
never write domain tables themselves; they return plain Python records which the
ingest pipeline (``ufcpredictor.ingest.pipeline``) validates and stores. Each source
reports its health through :func:`record_status`, which feeds the Data Sources page.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any

from .. import db
from ..errors import BlockedError, ParseError, UFCPError
from ..logging_setup import get_logger

log = get_logger("sources")

# Status vocabulary shown in the UI
OK, DEGRADED, STALE, BLOCKED, DOWN, DISABLED, UNKNOWN = "ok", "degraded", "stale", "blocked", "down", "disabled", "unknown"


@dataclass
class SourceInfo:
    name: str               # stable id, e.g. 'wikipedia'
    description: str
    role: str               # what the app uses it for
    homepage: str
    terms_note: str = ""    # robots/ToS considerations
    enabled: bool = True


@dataclass
class HealthResult:
    source: str
    status: str
    message: str
    checked_url: str | None = None
    latency_ms: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source, "status": self.status, "message": self.message,
            "checked_url": self.checked_url, "latency_ms": self.latency_ms, "details": self.details,
        }


def ensure_registered(info: SourceInfo) -> None:
    """Make sure a row exists in source_status for this source (keeps existing status)."""
    with db.session() as conn:
        conn.execute(
            "INSERT INTO source_status(source, description, role, status, notes) VALUES (?,?,?,?,?) "
            "ON CONFLICT(source) DO UPDATE SET description=excluded.description, role=excluded.role",
            (info.name, info.description, info.role, UNKNOWN if info.enabled else DISABLED, info.terms_note),
        )


def record_status(
    source: str,
    status: str,
    *,
    error: BaseException | str | None = None,
    records: int | None = None,
    data_as_of: str | None = None,
    notes: str | None = None,
    success: bool | None = None,
) -> None:
    """Update the source_status row. ``success`` defaults to ``status in (ok, degraded, stale)``."""
    now = db.utcnow_iso()
    if success is None:
        success = status in (OK, DEGRADED, STALE)
    err_text = tb_text = None
    if isinstance(error, BaseException):
        err_text = f"{type(error).__name__}: {error}"
        if isinstance(error, UFCPError) and error.hint:
            err_text += f" | Hint: {error.hint}"
        tb_text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    elif isinstance(error, str):
        err_text = error
    try:
        with db.session() as conn:
            conn.execute(
                "INSERT INTO source_status(source, status) VALUES (?, ?) ON CONFLICT(source) DO NOTHING",
                (source, status),
            )
            sets = ["status=?", "last_attempt_at=?"]
            vals: list[Any] = [status, now]
            if success:
                sets.append("last_success_at=?")
                vals.append(now)
            sets += ["last_error=?", "last_error_traceback=?"]
            vals += [err_text, tb_text]
            if records is not None:
                sets.append("records=?")
                vals.append(records)
            if data_as_of is not None:
                sets.append("data_as_of=?")
                vals.append(data_as_of)
            if notes is not None:
                sets.append("notes=?")
                vals.append(notes)
            vals.append(source)
            conn.execute(f"UPDATE source_status SET {', '.join(sets)} WHERE source=?", vals)
    except Exception:
        log.exception("could not record status for %s", source)


def status_for_exception(exc: BaseException) -> str:
    if isinstance(exc, BlockedError):
        return BLOCKED
    if isinstance(exc, ParseError):
        return DEGRADED
    return DOWN
