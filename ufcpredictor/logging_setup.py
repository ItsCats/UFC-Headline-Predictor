"""Logging: rotating UTF-8 log file + console. Debug mode = DEBUG level + tracebacks."""
from __future__ import annotations

import logging
import logging.handlers
import sys

from .config import get_settings

_CONFIGURED = False
LOG_FILE_NAME = "ufcpredictor.log"


def setup_logging(debug: bool | None = None, console: bool = True) -> logging.Logger:
    global _CONFIGURED
    settings = get_settings()
    debug = settings.debug if debug is None else debug
    root = logging.getLogger("ufcpredictor")
    level = logging.DEBUG if debug else logging.INFO
    root.setLevel(level)
    if _CONFIGURED:
        for h in root.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setLevel(level)
        return root
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.handlers.RotatingFileHandler(
        settings.log_dir / LOG_FILE_NAME, maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)  # the file always gets everything
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        root.addHandler(ch)
    root.propagate = False
    _CONFIGURED = True
    return root


def get_logger(name: str) -> logging.Logger:
    if not name.startswith("ufcpredictor"):
        name = f"ufcpredictor.{name}"
    return logging.getLogger(name)


def log_file_path():
    return get_settings().log_dir / LOG_FILE_NAME


def tail_log(lines: int = 200) -> list[str]:
    path = log_file_path()
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = f.readlines()
    return [l.rstrip("\n") for l in data[-lines:]]
