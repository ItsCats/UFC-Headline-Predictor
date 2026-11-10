"""Central configuration.

Every setting can be overridden with an environment variable (prefix ``UFCP_``)
or programmatically via :func:`configure` (used by the CLI and the tests).
Paths are built with :mod:`pathlib` so they work identically on Windows and POSIX.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "UFCHeadlinerPredictor"
APP_VERSION = "1.0.0"
REPO_URL = "https://github.com/itscats/ufc-headline-predictor"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class ModelConfig:
    """Hyper-parameters of the prediction pipeline (see docs/METHODOLOGY.md)."""

    # Days between the simulated prediction moment and the event date.
    # Main events are typically announced 4-10 weeks before an event, so the
    # backtest simulates predictions made 30/60/90 days out; 120/150 cover the live predictions logged months ahead.
    horizons: tuple[int, ...] = (30, 60, 90, 120, 150)
    # Horizons used to train / calibrate the models (None = all of ``horizons``); the others are evaluated only.
    # Measured 2026-11-10 (2023-26 folds): also training on 120/150 days cost 1.6x the runtime and made the 60-day
    # log loss worse (3.52 -> 3.59), so they are evaluated only.
    train_horizons: tuple[int, ...] | None = (30, 60, 90)
    primary_horizon: int = 60
    # Earliest event used for training (Elo is burned-in from 1993 onwards).
    train_start: str = "2008-01-01"
    # First calendar year evaluated out-of-sample in the rolling backtest.
    backtest_first_year: int = 2014
    # Embargo (days) between the last training label and the first test cutoff.
    embargo_days: int = 90
    # A fighter is "active" if they fought in the UFC within this many days.
    active_days: int = 3 * 365
    # Candidate retrieval: top-K fighters per division + top-G overall.
    per_division_k: int = 8        # "anchors" per division
    per_division_k2: int = 20      # "opponents" per division
    cross_k1: int = 5              # adjacent-division matchups: top cross_k1 x top cross_k2
    cross_k2: int = 8
    max_pairs: int = 1200          # cap on candidate matchups per event (highest prior kept)
    # Negative sampling for training rows (positives always kept).
    train_negatives_per_event: int = 150
    random_seed: int = 7


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    debug: bool = False
    offline: bool = False
    http_timeout: float = 30.0
    http_retries: int = 4
    contact: str = REPO_URL
    model: ModelConfig = field(default_factory=ModelConfig)

    # ---- derived paths -------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "ufc.sqlite3"

    @property
    def cache_db_path(self) -> Path:
        return self.data_dir / "http_cache.sqlite3"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def user_agent(self) -> str:
        # Wikimedia's policy requires a descriptive UA with contact information.
        return f"{APP_NAME}/{APP_VERSION} (+{self.contact}; sports-analytics research)"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.log_dir, self.models_dir, self.artifacts_dir):
            p.mkdir(parents=True, exist_ok=True)


def _from_env() -> Settings:
    data_dir = Path(os.environ.get("UFCP_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve()
    extra = {}
    cand = os.environ.get("UFCP_CANDIDATES")      # "k,k2,cross_k1,cross_k2,max_pairs" - candidate-rule experiments
    if cand:
        k, k2, c1, c2, mp = (int(x) for x in cand.split(","))
        extra["model"] = replace(ModelConfig(), per_division_k=k, per_division_k2=k2, cross_k1=c1, cross_k2=c2,
                                 max_pairs=mp)
    return Settings(
        **extra,
        data_dir=data_dir,
        debug=_env_bool("UFCP_DEBUG"),
        offline=_env_bool("UFCP_OFFLINE"),
        http_timeout=_env_float("UFCP_HTTP_TIMEOUT", 30.0),
        http_retries=int(_env_float("UFCP_HTTP_RETRIES", 4)),
        contact=os.environ.get("UFCP_CONTACT", REPO_URL),
    )


_lock = threading.Lock()
_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    with _lock:
        if _settings is None:
            _settings = _from_env()
            _settings.ensure_dirs()
        return _settings


def configure(**overrides) -> Settings:
    """Replace selected settings (e.g. ``configure(debug=True)``)."""
    global _settings
    with _lock:
        base = _settings or _from_env()
        if "data_dir" in overrides and overrides["data_dir"] is not None:
            overrides["data_dir"] = Path(overrides["data_dir"]).expanduser().resolve()
        _settings = replace(base, **{k: v for k, v in overrides.items() if v is not None})
        _settings.ensure_dirs()
        return _settings


def reset_settings() -> None:
    """Testing helper: forget cached settings."""
    global _settings
    with _lock:
        _settings = None
