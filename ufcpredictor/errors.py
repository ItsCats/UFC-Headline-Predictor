"""Exception hierarchy.

Every error carries the *component* that failed and a human-readable *hint*
so the UI / CLI can explain what went wrong instead of printing a generic
failure. ``to_dict`` is what the API returns (traceback only in debug mode).
"""
from __future__ import annotations

import traceback as _tb
from typing import Any


class UFCPError(Exception):
    component = "general"
    default_hint = ""

    def __init__(
        self,
        message: str,
        *,
        component: str | None = None,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if component:
            self.component = component
        self.hint = hint if hint is not None else self.default_hint
        self.details = details or {}

    def to_dict(self, include_traceback: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": type(self).__name__,
            "component": self.component,
            "message": self.message,
            "hint": self.hint,
            "details": self.details,
        }
        if include_traceback:
            out["traceback"] = "".join(_tb.format_exception(type(self), self, self.__traceback__))
        return out


class ConfigError(UFCPError):
    component = "config"


class NetworkError(UFCPError):
    component = "network"
    default_hint = "Check your internet connection; run `python -m ufcpredictor diagnose` for per-host checks."


class SourceUnavailableError(NetworkError):
    component = "source"


class BlockedError(SourceUnavailableError):
    """The site refused automated access (robots.txt, HTTP 403, or an anti-bot challenge).

    We never try to bypass such blocks; callers must fall back to another source.
    """

    default_hint = "This source blocks automated access from your network; the app falls back to other sources."


class ParseError(UFCPError):
    component = "parser"
    default_hint = "The website's format may have changed. The app keeps the last good data and uses fallbacks."


class DataValidationError(UFCPError):
    component = "validation"


class InsufficientDataError(DataValidationError):
    default_hint = "Run a data update (Data Sources page or `python -m ufcpredictor update`) and check source errors."


class ModelError(UFCPError):
    component = "model"


class NotTrainedError(ModelError):
    default_hint = "Train the model first: Data Sources page -> 'Full refresh' (or 'Train'), or `python -m ufcpredictor refresh`."


class EventResolutionError(UFCPError):
    component = "prediction"
    default_hint = "Pick an event from the upcoming list, or enter a name like 'UFC 337' (optionally with a date)."


def _log_path_hint() -> str:
    """The real log file (it follows ``--data-dir`` / ``UFCP_DATA_DIR``), with the platform's separators."""
    try:
        from .logging_setup import log_file_path

        return str(log_file_path())
    except Exception:  # noqa: BLE001 - never let error reporting itself fail
        return "data/logs/ufcpredictor.log"


def describe_exception(exc: BaseException, include_traceback: bool = False) -> dict[str, Any]:
    """Uniform dict for any exception (UFCPError or not)."""
    if isinstance(exc, UFCPError):
        return exc.to_dict(include_traceback)
    out: dict[str, Any] = {
        "type": type(exc).__name__,
        "component": "internal",
        "message": str(exc) or type(exc).__name__,
        "hint": f"Unexpected internal error. Re-run with --debug and check the log file {_log_path_hint()}.",
        "details": {},
    }
    if include_traceback:
        out["traceback"] = "".join(_tb.format_exception(type(exc), exc, exc.__traceback__))
    return out
