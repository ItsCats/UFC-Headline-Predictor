"""Resilient, polite HTTP client shared by every data source.

Features
--------
* timeouts, retries with exponential backoff + jitter, ``Retry-After`` support (429/503)
* per-host minimum request interval (rate limiting shared across threads)
* robots.txt compliance (RFC 9309; cached for 24 h) - disallowed URLs are never fetched
* anti-bot challenge detection (Cloudflare "Just a moment...", JS proof-of-work pages).
  Challenges are reported as :class:`BlockedError`; they are **never** bypassed.
* persistent response cache (separate SQLite file) with conditional requests
  (ETag / Last-Modified -> 304) so identical data is not downloaded twice
* stale-cache fallback when the network fails (flagged ``stale=True``)
* every request is written to the ``fetch_log`` table for the diagnostics page
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
import urllib.robotparser
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlencode, urlsplit

import httpx

from . import db
from .config import get_settings
from .errors import BlockedError, NetworkError, SourceUnavailableError
from .logging_setup import get_logger

log = get_logger("http")

FOREVER = float("inf")

_CHALLENGE_MARKERS = (
    "<title>just a moment...</title>",
    "challenges.cloudflare.com",
    "cf-chl-",
    "checking your browser",
    "/__c\"",  # UFCStats proof-of-work challenge posts to /__c
    "enable javascript and cookies to continue",
    "attention required! | cloudflare",
)


@dataclass
class FetchResult:
    url: str
    status: int
    content: bytes
    headers: dict[str, str] = field(default_factory=dict)
    from_cache: bool = False
    not_modified: bool = False
    stale: bool = False
    fetched_at: str = ""
    elapsed_ms: int = 0

    @property
    def text(self) -> str:
        enc = "utf-8"
        ctype = self.headers.get("content-type", "")
        if "charset=" in ctype:
            enc = ctype.split("charset=")[-1].split(";")[0].strip() or "utf-8"
        try:
            return self.content.decode(enc, errors="replace")
        except LookupError:
            return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8", errors="replace"))


def looks_like_challenge(body: bytes | str) -> bool:
    if isinstance(body, bytes):
        body = body[:20000].decode("utf-8", errors="ignore")
    low = body[:20000].lower()
    return any(m in low for m in _CHALLENGE_MARKERS)


class _ResponseCache:
    """URL-keyed response cache stored in its own SQLite file."""

    _lock = threading.Lock()

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS http_cache (
                    key TEXT PRIMARY KEY, url TEXT, status INTEGER, etag TEXT, last_modified TEXT,
                    fetched_at REAL, headers TEXT, content BLOB)"""
            )

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.path), timeout=30)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    def get(self, key: str) -> dict | None:
        with self._lock, self._conn() as c:
            row = c.execute(
                "SELECT url, status, etag, last_modified, fetched_at, headers, content FROM http_cache WHERE key=?",
                (key,),
            ).fetchone()
        if not row:
            return None
        url, status, etag, lm, fetched_at, headers, content = row
        try:
            body = zlib.decompress(content)
        except zlib.error:
            return None
        return {
            "url": url, "status": status, "etag": etag, "last_modified": lm,
            "fetched_at": fetched_at, "headers": json.loads(headers or "{}"), "content": body,
        }

    def put(self, key: str, url: str, status: int, headers: Mapping[str, str], content: bytes) -> None:
        keep = {k.lower(): v for k, v in headers.items() if k.lower() in ("content-type", "etag", "last-modified", "date")}
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO http_cache(key, url, status, etag, last_modified, fetched_at, headers, content) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (key, url, status, keep.get("etag"), keep.get("last-modified"), time.time(),
                 json.dumps(keep), zlib.compress(content, 6)),
            )

    def touch(self, key: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE http_cache SET fetched_at=? WHERE key=?", (time.time(), key))

    def delete(self, key: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM http_cache WHERE key=?", (key,))


class _HostThrottle:
    _lock = threading.Lock()
    _next_allowed: dict[str, float] = {}

    @classmethod
    def wait(cls, host: str, min_interval: float) -> None:
        while True:
            with cls._lock:
                now = time.monotonic()
                t = cls._next_allowed.get(host, 0.0)
                if now >= t:
                    cls._next_allowed[host] = now + min_interval
                    return
                delay = t - now
            time.sleep(min(delay, 5.0))

    @classmethod
    def penalise(cls, host: str, seconds: float) -> None:
        with cls._lock:
            cls._next_allowed[host] = max(cls._next_allowed.get(host, 0.0), time.monotonic() + seconds)


class _Robots:
    _lock = threading.Lock()
    _cache: dict[str, tuple[float, urllib.robotparser.RobotFileParser | None, str]] = {}
    TTL = 24 * 3600

    @classmethod
    def allowed(cls, client: "HttpClient", url: str) -> tuple[bool, str]:
        parts = urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        with cls._lock:
            hit = cls._cache.get(base)
        if hit and time.time() - hit[0] < (cls.TTL if hit[2] != "unreachable" else 3600):
            rp, note = hit[1], hit[2]
        else:
            rp, note = cls._load(client, base)
            if note == "network_error":
                # host itself unreachable: report a network problem (not a robots decision) and do not cache it
                raise SourceUnavailableError(f"{parts.netloc} is unreachable (robots.txt could not be fetched)",
                                             component=client.source, details={"url": url})
            with cls._lock:
                cls._cache[base] = (time.time(), rp, note)
        if rp is None:
            # 'allow-all' (4xx robots) or 'disallow-all' (unreachable) encoded in note
            return (note != "unreachable", note)
        return rp.can_fetch(client.user_agent, url), note

    @classmethod
    def _load(cls, client: "HttpClient", base: str):
        robots_url = base + "/robots.txt"
        try:
            r = client._raw_get(robots_url, headers={}, timeout=15)
        except Exception as exc:  # network failure: the host itself cannot be reached
            log.warning("robots.txt unreachable for %s (%s)", base, exc)
            return None, "network_error"
        if 400 <= r.status_code < 500:
            return None, f"no robots.txt (HTTP {r.status_code}) - all allowed"
        if r.status_code >= 500:  # RFC 9309: server error -> assume complete disallow
            return None, "unreachable"
        text = r.text
        if looks_like_challenge(text) or "<html" in text[:500].lower():
            # an HTML page instead of robots rules (e.g. edge 404 page) - no rules published
            return None, "robots.txt is not a rules file - all allowed"
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(text.splitlines())
        return rp, "robots.txt parsed"

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._cache.clear()


class HttpClient:
    """One instance per source (sets its default rate limit / log label)."""

    def __init__(
        self,
        source: str = "generic",
        *,
        min_interval: float = 1.0,
        timeout: float | None = None,
        max_retries: int | None = None,
        respect_robots: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        user_agent: str | None = None,
        transport: httpx.BaseTransport | None = None,
        cache_path: Path | None = None,
    ) -> None:
        s = get_settings()
        self.source = source
        self.min_interval = min_interval
        self.timeout = timeout or s.http_timeout
        self.max_retries = s.http_retries if max_retries is None else max_retries
        self.respect_robots = respect_robots
        self.user_agent = user_agent or s.user_agent
        self.extra_headers = dict(extra_headers or {})
        self.offline = s.offline
        self._cache = _ResponseCache(cache_path or s.cache_db_path)
        self._client = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(self.timeout, connect=min(15.0, self.timeout)),
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            transport=transport,
            trust_env=True,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def cache_key(url: str, params: Mapping[str, Any] | None = None) -> str:
        full = url + ("?" + urlencode(sorted((params or {}).items()), doseq=True) if params else "")
        return hashlib.sha1(full.encode("utf-8")).hexdigest()

    @staticmethod
    def full_url(url: str, params: Mapping[str, Any] | None = None) -> str:
        if not params:
            return url
        sep = "&" if "?" in url else "?"
        return url + sep + urlencode(list(params.items()), doseq=True)

    def _raw_get(self, url: str, headers: Mapping[str, str], timeout: float | None = None) -> httpx.Response:
        host = urlsplit(url).netloc
        _HostThrottle.wait(host, self.min_interval)
        h = {**self.extra_headers, **headers}
        return self._client.get(url, headers=h, timeout=timeout or self.timeout)

    def _log(self, url: str, started: float, status: int | None, nbytes: int, outcome: str, error: str | None = None):
        try:
            with db.session() as conn:
                conn.execute(
                    "INSERT INTO fetch_log(source, url, started_at, duration_ms, status_code, bytes, outcome, error) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (self.source, url[:1000], datetime.fromtimestamp(started, timezone.utc).isoformat(),
                     int((time.time() - started) * 1000), status, nbytes, outcome, (error or "")[:2000] or None),
                )
        except Exception:  # logging must never break a fetch
            log.debug("could not write fetch_log", exc_info=True)

    @staticmethod
    def _retry_after_seconds(resp: httpx.Response) -> float | None:
        ra = resp.headers.get("retry-after")
        if not ra:
            return None
        try:
            return max(0.0, float(ra))
        except ValueError:
            try:
                dt = parsedate_to_datetime(ra)
                return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
            except Exception:
                return None

    def _from_cache(self, entry: dict, url: str, *, stale: bool, not_modified: bool = False) -> FetchResult:
        return FetchResult(
            url=url, status=entry["status"], content=entry["content"], headers=entry["headers"],
            from_cache=True, not_modified=not_modified, stale=stale,
            fetched_at=datetime.fromtimestamp(entry["fetched_at"], timezone.utc).isoformat(),
        )

    # ---------------------------------------------------------------- main API
    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        cache_ttl: float | None = 0,
        allow_stale_on_error: bool = True,
        force_refresh: bool = False,
        accept_status: tuple[int, ...] = (200,),
        check_challenge: bool = True,
    ) -> FetchResult:
        """GET ``url``.

        ``cache_ttl``: seconds a cached copy is used without contacting the server
        (``FOREVER`` for immutable resources such as a Wikipedia revision id; ``0``
        means always revalidate with a conditional request; ``None`` disables caching).
        Raises :class:`BlockedError` / :class:`SourceUnavailableError` / :class:`NetworkError`.
        """
        full = self.full_url(url, params)
        key = self.cache_key(url, params)
        entry = self._cache.get(key) if cache_ttl is not None else None
        started = time.time()

        if entry and not force_refresh and cache_ttl and (time.time() - entry["fetched_at"]) < cache_ttl:
            self._log(full, started, entry["status"], len(entry["content"]), "cache")
            return self._from_cache(entry, full, stale=False)

        if self.offline:
            if entry:
                self._log(full, started, entry["status"], len(entry["content"]), "stale_cache", "offline mode")
                return self._from_cache(entry, full, stale=True)
            raise SourceUnavailableError(f"Offline mode and no cached copy of {full}", component=self.source)

        if self.respect_robots:
            try:
                ok, note = _Robots.allowed(self, full)
            except SourceUnavailableError as exc:
                # host unreachable (robots.txt could not even be fetched): same as any network failure -> the
                # cached copy is served (flagged stale) instead of failing, e.g. after a restart while offline
                self._log(full, started, None, 0, "conn_error", str(exc))
                return self._stale_or_raise(entry, full, exc, allow_stale_on_error)
            if not ok:
                self._log(full, started, None, 0, "robots_disallowed", note)
                exc = BlockedError(f"robots.txt disallows {full} ({note})", component=self.source,
                                   details={"url": full})
                if note == "unreachable":
                    # robots.txt answered 5xx (RFC 9309: assume disallow for now): no request is made, but the
                    # copy fetched earlier is still served (flagged stale) rather than failing the source
                    return self._stale_or_raise(entry, full, exc, allow_stale_on_error)
                raise exc

        req_headers = dict(headers or {})
        if entry and not force_refresh:
            if entry.get("etag"):
                req_headers["If-None-Match"] = entry["etag"]
            if entry.get("last_modified"):
                req_headers["If-Modified-Since"] = entry["last_modified"]

        last_exc: Exception | None = None
        attempts = self.max_retries + 1
        host = urlsplit(full).netloc
        for attempt in range(attempts):
            try:
                resp = self._raw_get(full, req_headers)
            except (httpx.TimeoutException,) as exc:
                last_exc = NetworkError(f"Timeout fetching {full}: {exc}", component=self.source)
                outcome = "timeout"
            except (httpx.RequestError, OSError) as exc:   # transport errors, bad gzip, redirect loops, ...
                last_exc = NetworkError(f"Connection error fetching {full}: {exc}", component=self.source)
                outcome = "conn_error"
            else:
                status = resp.status_code
                if status == 304 and entry:
                    self._cache.touch(key)
                    self._log(full, started, 304, 0, "not_modified")
                    return self._from_cache(entry, full, stale=False, not_modified=True)
                body = resp.content
                if check_challenge and status in (200, 403, 429, 503) and looks_like_challenge(body):
                    self._log(full, started, status, len(body), "challenge", "anti-bot challenge page")
                    exc = BlockedError(
                        f"{host} answered with an anti-bot challenge page (HTTP {status}); not bypassed",
                        component=self.source, details={"url": full, "status": status},
                    )
                    return self._stale_or_raise(entry, full, exc, allow_stale_on_error)
                if status in accept_status:
                    if cache_ttl is not None:
                        self._cache.put(key, full, status, resp.headers, body)
                    self._log(full, started, status, len(body), "ok")
                    return FetchResult(
                        url=full, status=status, content=body, headers={k.lower(): v for k, v in resp.headers.items()},
                        fetched_at=db.utcnow_iso(), elapsed_ms=int((time.time() - started) * 1000),
                    )
                if status in (429, 500, 502, 503, 504):
                    ra = self._retry_after_seconds(resp)
                    wait = min(ra if ra is not None else (2 ** attempt) * 1.5 + random.uniform(0, 1), 120.0)
                    _HostThrottle.penalise(host, wait)
                    last_exc = NetworkError(f"HTTP {status} from {full}", component=self.source,
                                            details={"status": status, "retry_after": ra})
                    self._log(full, started, status, len(body), "http_error", f"HTTP {status}; retry in {wait:.0f}s")
                    log.info("%s: HTTP %s for %s (attempt %d/%d), waiting %.1fs", self.source, status, full,
                             attempt + 1, attempts, wait)
                    if attempt + 1 < attempts:
                        time.sleep(wait)
                    continue
                if status in (401, 403, 451):
                    self._log(full, started, status, len(body), "http_error", f"HTTP {status} (access refused)")
                    exc = BlockedError(f"{host} refused access (HTTP {status})", component=self.source,
                                       details={"url": full, "status": status})
                    return self._stale_or_raise(entry, full, exc, allow_stale_on_error)
                # other 4xx: not retryable
                self._log(full, started, status, len(body), "http_error", f"HTTP {status}")
                raise SourceUnavailableError(f"HTTP {status} from {full}", component=self.source,
                                             details={"url": full, "status": status})
            # network-level failure -> backoff and retry
            self._log(full, started, None, 0, outcome, str(last_exc))
            if attempt + 1 < attempts:
                wait = min((2 ** attempt) * 1.5 + random.uniform(0, 1), 60.0)
                log.info("%s: %s (attempt %d/%d), retrying in %.1fs", self.source, last_exc, attempt + 1, attempts, wait)
                time.sleep(wait)
        assert last_exc is not None
        return self._stale_or_raise(entry, full, last_exc, allow_stale_on_error)

    def _stale_or_raise(self, entry, full, exc: Exception, allow_stale: bool) -> FetchResult:
        if entry and allow_stale:
            log.warning("%s: using STALE cached copy of %s because: %s", self.source, full, exc)
            self._log(full, time.time(), entry["status"], len(entry["content"]), "stale_cache", str(exc))
            return self._from_cache(entry, full, stale=True)
        raise exc

    def get_json(self, url: str, **kw) -> Any:
        res = self.get(url, **kw)
        try:
            return res.json()
        except ValueError as exc:
            from .errors import ParseError

            raise ParseError(f"Invalid JSON from {res.url}: {exc}", component=self.source) from exc

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def probe(url: str, timeout: float = 15.0) -> dict[str, Any]:
    """Network diagnostic for one URL: DNS, connect, HTTP status, latency, challenge detection.

    Does not use the cache and does not retry; used by the Diagnostics page.
    """
    import socket

    parts = urlsplit(url)
    out: dict[str, Any] = {"url": url, "host": parts.hostname}
    t0 = time.time()
    try:
        socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
        out["dns"] = "ok"
    except OSError as exc:
        out["dns"] = f"failed: {exc}"
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, trust_env=True,
                          headers={"User-Agent": get_settings().user_agent}) as c:
            r = c.get(url)
        out["status"] = r.status_code
        out["bytes"] = len(r.content)
        out["challenge"] = looks_like_challenge(r.content)
        out["ok"] = r.status_code == 200 and not out["challenge"]
    except Exception as exc:  # report, never raise
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["latency_ms"] = int((time.time() - t0) * 1000)
    return out
