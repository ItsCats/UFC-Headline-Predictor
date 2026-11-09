"""Windows 11 compatibility / debuggability regressions (console encoding, log rotation, log location)."""
import io
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_cli_does_not_crash_on_cp1252_redirected_stdout(tmp_path):
    # Windows: redirected/piped output uses the ANSI code page (cp1252) with errors='strict'. A data folder under
    # C:\Users\Jiří\... used to make `python -m ufcpredictor init > out.txt` die with UnicodeEncodeError.
    data_dir = tmp_path / "Jiří Procházka" / "data"
    env = dict(os.environ, PYTHONIOENCODING="cp1252", UFCP_OFFLINE="1")
    env.pop("UFCP_DATA_DIR", None)
    proc = subprocess.run([sys.executable, "-m", "ufcpredictor", "--data-dir", str(data_dir), "--offline", "init"],
                          cwd=str(ROOT), env=env, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode("cp1252", errors="replace")
    out = proc.stdout.decode("cp1252")
    assert "Database ready at" in out and "Proch\u00e1zka" in out   # 'á' exists in cp1252, 'ř' is replaced
    assert (data_dir / "ufc.sqlite3").exists()


def test_make_console_safe_replaces_unencodable_characters(monkeypatch):
    from ufcpredictor.logging_setup import make_console_safe

    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    make_console_safe()
    print("Jiří Procházka — Uroš Medić")
    out.flush()
    assert raw.getvalue().decode("cp1252") == "Ji?í Procházka — Uroš Medi?\n"
    assert err.errors == "replace"


def test_make_console_safe_tolerates_missing_streams(monkeypatch):
    from ufcpredictor.logging_setup import make_console_safe

    monkeypatch.setattr(sys, "stdout", None)   # pythonw.exe
    monkeypatch.setattr(sys, "stderr", object())
    make_console_safe()


def _locked(base: str):
    real = os.replace

    def fake(src, dst, *a, **k):
        if os.path.abspath(src) == os.path.abspath(base):
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        return real(src, dst, *a, **k)

    return fake


def test_rotating_log_survives_file_locked_by_other_process(tmp_path, monkeypatch):
    # Windows cannot rename a log file another process (e.g. `serve` while `update` runs) has open. The stock
    # RotatingFileHandler then lost every further record and printed "--- Logging error ---" for each one.
    from ufcpredictor import logging_setup as L

    base = str(tmp_path / "ufcpredictor.log")
    h = L.SafeRotatingFileHandler(base, maxBytes=200, backupCount=2, encoding="utf-8")
    errors = []
    h.handleError = lambda record: errors.append(record)   # noqa: E731
    lg = logging.getLogger("ufcpredictor.test_review_windows")
    lg.addHandler(h)
    lg.propagate = False
    try:
        monkeypatch.setattr(L.os, "replace", _locked(base))
        for i in range(30):
            lg.warning("record %03d padding padding padding", i)
        assert errors == []
        text = Path(base).read_text(encoding="utf-8")
        assert all(f"record {i:03d}" in text for i in range(30))
        assert not Path(base + ".1").exists()            # nothing was shifted while the file was locked

        monkeypatch.undo()                                # the other process released the file
        h._retry_at = 0.0
        for i in range(30, 40):
            lg.warning("record %03d padding padding padding", i)
        assert errors == []
        assert Path(base + ".1").exists()
        files = [Path(base)] + [Path(f"{base}.{n}") for n in (1, 2)]
        everything = "".join(p.read_text(encoding="utf-8") for p in files if p.exists())
        assert all(f"record {i:03d}" in everything for i in range(30, 40))
        assert not list(tmp_path.glob("*.rolling"))
    finally:
        lg.removeHandler(h)
        h.close()


def test_setup_logging_follows_data_dir_changes(tmp_path, monkeypatch):
    # The log viewer (tail_log) reads the *current* data dir; the file handler must write there too, and must
    # release the old file (an open handle prevents deleting the folder on Windows).
    from ufcpredictor import config
    from ufcpredictor import logging_setup as L

    root = logging.getLogger("ufcpredictor")
    saved_handlers, saved_level, saved_prop = list(root.handlers), root.level, root.propagate
    monkeypatch.setattr(L, "_CONFIGURED", False)
    root.handlers = []
    try:
        config.reset_settings()
        config.configure(data_dir=tmp_path / "a")
        L.setup_logging(console=False)
        old = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
        config.configure(data_dir=tmp_path / "b")
        L.setup_logging(console=False)
        L.get_logger("review").info("hello from b")
        assert any("hello from b" in line for line in L.tail_log(50))
        assert L.log_file_path() == tmp_path / "b" / "logs" / L.LOG_FILE_NAME
        assert len([h for h in root.handlers if isinstance(h, logging.FileHandler)]) == 1
        assert old and old[0].stream is None              # closed
    finally:
        for h in root.handlers:
            h.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        root.propagate = saved_prop
        config.reset_settings()


def test_internal_error_hint_names_the_actual_log_file(tmp_path):
    from ufcpredictor import config
    from ufcpredictor.errors import describe_exception

    config.reset_settings()
    try:
        config.configure(data_dir=tmp_path / "custom")
        hint = describe_exception(RuntimeError("boom"))["hint"]
        assert str(tmp_path / "custom" / "logs" / "ufcpredictor.log") in hint
    finally:
        config.reset_settings()


@pytest.mark.parametrize("path", ["README.md", "run.ps1", "requirements.txt", "pyproject.toml"])
def test_install_files_are_valid_text(path):
    data = (ROOT / path).read_bytes()
    data.decode("utf-8")
    if path == "run.ps1":
        # Windows PowerShell 5.1 reads BOM-less scripts as ANSI: keep the script pure ASCII.
        assert all(b < 128 for b in data)
