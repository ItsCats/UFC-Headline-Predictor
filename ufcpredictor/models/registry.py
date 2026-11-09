"""Model persistence: a joblib payload plus a human-readable JSON sidecar.

``save_model(obj, path, metadata)`` writes ``path`` (joblib) and ``<path>.json`` (metadata enriched with
the format version, save time, object class, library versions and the payload's SHA-256).  Both
files are written to a temporary name first and moved into place atomically, so a crash never
leaves a half-written model behind.  ``load_model(path)`` verifies the format version and checksum
and returns ``(obj, metadata)``.

Only load model files you created yourself: joblib/pickle files can execute code when loaded.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ..errors import ModelError, NotTrainedError
from ..logging_setup import get_logger

log = get_logger(__name__)

FORMAT_VERSION = 1
SIDECAR_SUFFIX = ".json"


def sidecar_path(path: Path | str) -> Path:
    """``model.joblib`` -> ``model.joblib.json``."""
    p = Path(path)
    return p.with_name(p.name + SIDECAR_SUFFIX)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, _dt.date, _dt.datetime)):
        return str(o)
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if hasattr(o, "to_dict"):
        try:
            return o.to_dict()
        except Exception:  # noqa: BLE001 - fall through to repr
            pass
    return repr(o)


def library_versions() -> dict[str, str]:
    """Versions of the numerical libraries a pickled model depends on."""
    out = {"python": platform.python_version(), "platform": sys.platform}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "joblib"):
        m = sys.modules.get(mod)
        if m is None:
            try:
                m = __import__(mod)
            except Exception:  # noqa: BLE001 - optional dependency missing
                continue
        out[mod] = str(getattr(m, "__version__", "unknown"))
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _replace(src: Path, dst: Path) -> None:
    os.replace(src, dst)   # atomic on POSIX and Windows (same volume)


def save_model(obj: Any, path: Path | str, metadata: dict | None = None) -> None:
    """Persist ``obj`` to ``path`` (joblib, compressed) with a JSON sidecar of ``metadata``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp_meta = path.with_name(path.name + ".json.tmp")
    try:
        joblib.dump(obj, tmp, compress=3)
        meta = dict(metadata or {})
        meta["_registry"] = {
            "format_version": FORMAT_VERSION,
            "saved_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
            "class": f"{type(obj).__module__}.{type(obj).__qualname__}",
            "file": path.name,
            "sha256": _sha256(tmp),
            "size_bytes": tmp.stat().st_size,
            "libraries": library_versions(),
        }
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=_json_default, ensure_ascii=False)
        _replace(tmp, path)
        _replace(tmp_meta, sidecar_path(path))
    except OSError as exc:
        raise ModelError(f"could not save model to {path}: {exc}",
                         hint="Check that the data directory is writable and the disk is not full.") from exc
    except Exception as exc:  # noqa: BLE001 - pickling / JSON encoding of the payload or metadata
        raise ModelError(f"could not serialise model {type(obj).__name__} to {path}: {type(exc).__name__}: {exc}",
                         hint="The model or its metadata holds an object that cannot be saved.") from exc
    finally:
        for t in (tmp, tmp_meta):
            if t.exists():
                try:
                    t.unlink()
                except OSError:
                    pass
    log.info("saved model %s (%s) to %s", type(obj).__name__, meta["_registry"]["sha256"][:12], path)


def read_metadata(path: Path | str) -> dict:
    """The sidecar metadata only (no unpickling); ``{}`` if it does not exist."""
    sc = sidecar_path(path)
    if not sc.exists():
        return {}
    try:
        with open(sc, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(f"model metadata {sc} is unreadable: {exc}",
                         hint="Retrain the model to regenerate it.") from exc


def load_model(path: Path | str, *, verify: bool = True) -> tuple[Any, dict]:
    """Load ``(obj, metadata)``; raises :class:`NotTrainedError` if missing, :class:`ModelError` if unusable."""
    path = Path(path)
    if not path.is_file():
        raise NotTrainedError(f"no trained model at {path}")
    meta = read_metadata(path)
    reg = meta.get("_registry", {})
    if not meta:
        log.warning("model %s has no metadata sidecar; loading without checks", path)
    if not isinstance(reg, dict):
        raise ModelError(f"model metadata for {path.name} is malformed", hint="Retrain the model to regenerate it.")
    fv = reg.get("format_version")
    try:
        fv = None if fv is None else int(fv)
    except (TypeError, ValueError):
        raise ModelError(f"model {path.name} has an invalid format version {fv!r}",
                         hint="Retrain the model to regenerate it.") from None
    if fv is not None and fv > FORMAT_VERSION:
        raise ModelError(f"model {path.name} uses format version {fv}, this app supports <= {FORMAT_VERSION}",
                         hint="Update the app or retrain the model.")
    if verify and reg.get("sha256"):
        try:
            actual = _sha256(path)
        except OSError as exc:
            raise ModelError(f"could not read model file {path.name}: {exc}",
                             hint="Check file permissions; retrain the model if it is damaged.") from exc
        if actual != reg["sha256"]:
            raise ModelError(f"model file {path.name} does not match its recorded checksum",
                             hint="The file is corrupted or was replaced; retrain the model.")
    saved_libs = reg.get("libraries", {})
    if saved_libs:
        now = library_versions()
        diff = {k: (v, now.get(k)) for k, v in saved_libs.items()
                if k not in ("python", "platform") and now.get(k) and str(v).split(".")[:2] != now[k].split(".")[:2]}
        if diff:
            log.warning("model %s was saved with different library versions %s; retrain if loading fails",
                        path.name, diff)
    try:
        obj = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - unpickling can fail in many ways
        raise ModelError(f"could not load model {path.name}: {type(exc).__name__}: {exc}",
                         hint="The model was probably saved by an incompatible version; retrain it.") from exc
    return obj, meta
