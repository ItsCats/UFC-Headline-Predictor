"""Logging: rotating UTF-8 log file + console. Debug mode = DEBUG level + tracebacks."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

from .config import get_settings

_CONFIGURED = False
LOG_FILE_NAME = "ufcpredictor.log"


def make_console_safe() -> None:
    """Never crash on characters the console encoding cannot represent.

    On Windows, when output is redirected or piped (``> out.txt``, ``| Tee-Object``, IDE consoles, legacy
    console mode) Python writes with the ANSI code page (e.g. cp1252) and ``errors='strict'``, so printing a
    name such as 'Jiří Procházka' or a path under ``C:\\Users\\Jiří`` raises ``UnicodeEncodeError``.  This
    keeps the encoding and only substitutes unencodable characters.
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "reconfigure"):   # pythonw.exe: no console streams
            continue
        if name == "stderr" and getattr(stream, "errors", None) == "backslashreplace":
            continue   # already lossless-safe (Python's default for stderr)
        try:
            stream.reconfigure(errors="replace")
        except (ValueError, OSError, AttributeError):   # closed / detached / non-standard stream
            pass


class SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler that survives a rollover failing on Windows.

    Windows cannot rename a file that another process has open (e.g. ``serve`` running while
    ``python -m ufcpredictor update`` runs in a second window).  The stock handler then raises on *every*
    record once the size limit is reached: each record is lost and a "--- Logging error ---" traceback is
    printed.  Here the current file is first moved aside (so nothing is shifted if that fails); on failure
    we keep appending to the current file and retry later.
    """

    retry_after_s = 300.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._retry_at = 0.0

    def shouldRollover(self, record):  # noqa: N802 - logging API
        if time.monotonic() < self._retry_at:
            return False
        return super().shouldRollover(record)

    def doRollover(self):  # noqa: N802 - logging API
        if self.stream:
            self.stream.close()
            self.stream = None
        base = self.baseFilename
        pending = f"{base}.{os.getpid()}.rolling"
        moved = False
        if self.backupCount > 0:
            try:
                os.replace(base, pending)
                moved = True
            except FileNotFoundError:
                pass
            except OSError:   # PermissionError / WinError 32: the file is in use by another process
                self._retry_at = time.monotonic() + self.retry_after_s
                self.stream = self._open()
                return
        if moved:
            try:
                for i in range(self.backupCount - 1, 0, -1):
                    sfn = self.rotation_filename(f"{base}.{i}")
                    dfn = self.rotation_filename(f"{base}.{i + 1}")
                    if os.path.exists(sfn):
                        os.replace(sfn, dfn)
                os.replace(pending, self.rotation_filename(f"{base}.1"))
            except OSError:
                self._retry_at = time.monotonic() + self.retry_after_s
        self.stream = self._open()


def _file_handler(root: logging.Logger) -> logging.FileHandler | None:
    for h in root.handlers:
        if isinstance(h, logging.FileHandler):
            return h
    return None


def _make_file_handler(path: Path, fmt: logging.Formatter) -> logging.FileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = SafeRotatingFileHandler(path, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setLevel(logging.DEBUG)  # the file always gets everything
    fh.setFormatter(fmt)
    return fh


def setup_logging(debug: bool | None = None, console: bool = True) -> logging.Logger:
    global _CONFIGURED
    settings = get_settings()
    debug = settings.debug if debug is None else debug
    root = logging.getLogger("ufcpredictor")
    level = logging.DEBUG if debug else logging.INFO
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    if _CONFIGURED:
        for h in root.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setLevel(level)
        # The data directory may have changed since the first call (configure(data_dir=...)): write to - and
        # let the log viewer read - the current one, and release the old file (Windows cannot delete open files).
        target = log_file_path()
        fh = _file_handler(root)
        if fh is None or os.path.normcase(fh.baseFilename) != os.path.normcase(os.path.abspath(target)):
            if fh is not None:
                root.removeHandler(fh)
                fh.close()
            root.addHandler(_make_file_handler(target, fmt))
        return root
    root.addHandler(_make_file_handler(log_file_path(), fmt))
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


def log_file_path() -> Path:
    return get_settings().log_dir / LOG_FILE_NAME


def tail_log(lines: int = 200) -> list[str]:
    path = log_file_path()
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = f.readlines()
    return [l.rstrip("\n") for l in data[-lines:]]
