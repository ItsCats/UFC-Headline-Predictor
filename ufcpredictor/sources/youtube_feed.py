"""Daily view counts of the official UFC YouTube channel's latest videos (a future BonusCast / CardCast input).

Nothing reads this yet: the collector only *logs* from now on, so a model can later learn from a history that was
recorded at the time (never reconstructed afterwards).

Source
------
The channel's public Atom feed, ``https://www.youtube.com/feeds/videos.xml?channel_id=UCvgfXK4nTYKudb0rFR6noLA``
(no API key). It lists the latest ~15 uploads; each ``<entry>`` carries ``yt:videoId``, ``title``, ``published``
and, under ``media:group/media:community``, ``media:statistics views`` and ``media:starRating count`` (the like
count; absent on some videos).

robots.txt (checked 2026-11-19): ``https://www.youtube.com/robots.txt`` has ``Disallow: /feeds/videos.xml`` for
``User-agent: *``. The shared HTTP client (:mod:`ufcpredictor.http`) checks robots.txt before every request and never
fetches a disallowed URL, so while that rule stands each run records ``robots_disallowed`` in ``collector_runs`` and
logs no snapshot. The collector starts logging by itself if the rule is lifted.

Storage (``db.SCHEMA``)
-----------------------
* ``youtube_video_stats``: one row per video per run (append-only), ``fetched_at`` = the run's UTC timestamp.
* ``youtube_video_links``: the fighters / bout / event a title clearly names, via the shared entity resolution.
  Redone offline every run for recent videos (a bout announced later gets linked later). Unsure -> NULL.
* ``collector_runs``: outcome of every run (ok / robots_disallowed / offline / error).

Fail-soft: one request per run (plus robots.txt), a 20 s timeout, one retry; any error is recorded and the step
returns normally, so the pipeline is never interrupted. A stale cached copy is never logged as a new snapshot.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from .. import db
from ..errors import BlockedError
from ..ingest.normalize import normalize_name
from ..logging_setup import get_logger

log = get_logger("sources.youtube_feed")

COLLECTOR = "youtube_views"
CHANNEL_ID = "UCvgfXK4nTYKudb0rFR6noLA"        # "UFC" (youtube.com/@ufc); the feed's <author><name> is "UFC"
FEED_URL = "https://www.youtube.com/feeds/videos.xml"
TIMEOUT = 20.0
RELINK_DAYS = 120            # titles of videos seen this recently are re-linked every run
BOUT_WINDOW_DAYS = 200       # a "A vs B" title is first matched against bouts within this many days of upload

_NS = {"atom": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015",
       "media": "http://search.yahoo.com/mrss/"}


class FeedParseError(ValueError):
    pass


# =============================================================================== parsing (pure)
def _int(v: str | None) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except ValueError:
        return None


def parse_feed(xml_text: str | bytes) -> list[dict[str, Any]]:
    """Feed XML -> ``[{video_id, title, published, views, likes}]`` (feed order). Raises :class:`FeedParseError`."""
    if isinstance(xml_text, bytes):
        xml_text = xml_text.decode("utf-8", errors="replace")
    if "<!DOCTYPE" in xml_text[:2000].upper() or "<!ENTITY" in xml_text.upper():
        raise FeedParseError("feed declares a DOCTYPE / entities - refused")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise FeedParseError(f"feed is not valid XML: {exc}") from exc
    if root.tag != f"{{{_NS['atom']}}}feed":
        raise FeedParseError(f"not an Atom feed (root <{root.tag}>)")
    out = []
    for e in root.findall("atom:entry", _NS):
        vid = (e.findtext("yt:videoId", default="", namespaces=_NS) or "").strip()
        if not vid:
            continue
        title = (e.findtext("atom:title", default="", namespaces=_NS) or "").strip()
        stats = e.find("media:group/media:community/media:statistics", _NS)
        star = e.find("media:group/media:community/media:starRating", _NS)
        out.append({"video_id": vid, "title": title or None,
                    "published": (e.findtext("atom:published", default="", namespaces=_NS) or "").strip() or None,
                    "views": _int(stats.get("views")) if stats is not None else None,
                    "likes": _int(star.get("count")) if star is not None else None})
    return out


# =============================================================================== linking (offline)
_SEG_SPLIT = re.compile(r"\s*(?:\||:|\s-\s|–|—|\(|\)|\[|\]|\bft\.)\s*", re.I)
_EVENT_NUM = re.compile(r"\bUFC\s*(\d{3})\b", re.I)
_TAIL_WORDS = {"full", "fight", "fights", "highlights", "highlight", "rematch", "preview", "recap", "free", "ufc",
               "official", "weigh", "ins", "in", "faceoff", "faceoffs", "face", "off", "press", "conference",
               "interview", "live", "trilogy", "breakdown", "media", "day", "embedded", "countdown", "main", "event",
               "title", "fighter", "the", "and", "at", "on", "of", "a"}


class TitleLinker:
    """Find fighters / a bout / an event a video title names unambiguously, from the database (no network)."""

    def __init__(self, index=None):
        from ..ingest.pipeline import load_index

        self.index = index or load_index()
        evs = db.query("SELECT event_id, name, date, event_number FROM events WHERE status != 'cancelled'")
        self.ev_date = {e["event_id"]: e["date"] for e in evs}
        self.by_number: dict[int, list[str]] = {}
        for e in evs:
            if e["event_number"] is not None:
                self.by_number.setdefault(int(e["event_number"]), []).append(e["event_id"])
        names = {fid: normalize_name(n) for fid, n in self.index.names.items()}
        self.tokens = {fid: n.split() for fid, n in names.items() if n}
        bouts = db.query("SELECT bout_id, event_id, fighter1_id f1, fighter2_id f2 FROM bouts "
                         "WHERE fighter1_id IS NOT NULL AND fighter2_id IS NOT NULL")
        sched = db.query("SELECT DISTINCT event_id, fighter1_id f1, fighter2_id f2 FROM scheduled_bouts "
                         "WHERE fighter1_id IS NOT NULL AND fighter2_id IS NOT NULL")
        done = {(b["event_id"], frozenset((b["f1"], b["f2"]))) for b in bouts}
        self.bouts = [{"bout_id": b["bout_id"], "event_id": b["event_id"], "pair": (b["f1"], b["f2"])} for b in bouts]
        self.bouts += [{"bout_id": None, "event_id": s["event_id"], "pair": (s["f1"], s["f2"])} for s in sched
                       if (s["event_id"], frozenset((s["f1"], s["f2"]))) not in done]

    # ------------------------------------------------------------------ helpers
    def _exact(self, text: str) -> str | None:
        """Fighter id of an exact (normalised) full name owned by exactly one fighter."""
        cands = self.index.by_key.get(text) or []
        return cands[0] if len(cands) == 1 else None

    def _side_matches(self, fid: str, strings: list[str]) -> bool:
        """``fid``'s full name, two-word surname or surname equals one of the side's candidate strings."""
        t = self.tokens.get(fid)
        if not t:
            return False
        forms = {" ".join(t), t[-1]}
        if len(t) == 2:
            forms.add(f"{t[1]} {t[0]}")           # surname-first order ("Zhang Weili")
        if len(t) >= 3:
            forms.add(" ".join(t[-2:]))
        if len(t) == 2 and len(t[0]) <= 3:        # "du plessis", "de ridder": the surname is both words
            forms.add(" ".join(t))
        return any(s in forms for s in strings)

    @staticmethod
    def _side_strings(tokens: list[str], from_end: bool) -> list[str]:
        toks = [t for t in tokens if not t.isdigit()]
        if from_end:
            while toks and toks[-1] in _TAIL_WORDS:
                toks.pop()
            toks = toks[-3:]
            return [" ".join(toks[i:]) for i in range(len(toks)) if toks[i:] and len(" ".join(toks[i:])) >= 3]
        while toks and toks[0] in _TAIL_WORDS:
            toks.pop(0)
        stop = next((i for i, t in enumerate(toks) if t in _TAIL_WORDS), len(toks))
        toks = toks[:min(stop, 3)]
        return [" ".join(toks[:i]) for i in range(len(toks), 0, -1) if len(" ".join(toks[:i])) >= 3]

    def _names_in(self, norm: str) -> list[str]:
        """Fighters named in full (2-3 word exact names), in title order, without overlaps."""
        toks = norm.split()
        out, i = [], 0
        while i < len(toks):
            hit = None
            for n in (3, 2):
                if i + n <= len(toks):
                    fid = self._exact(" ".join(toks[i:i + n]))
                    if fid:
                        hit = (fid, n)
                        break
            if hit:
                if hit[0] not in out:
                    out.append(hit[0])
                i += hit[1]
            else:
                i += 1
        return out

    # ------------------------------------------------------------------ main
    def link(self, title: str | None, published: str | None) -> dict[str, Any]:
        out: dict[str, Any] = {"event_id": None, "bout_id": None, "fighter_ids": None, "method": None}
        if not title:
            return out
        methods = []
        nums = {int(m) for m in _EVENT_NUM.findall(title)}
        event_id = None
        if len(nums) == 1:
            evs = self.by_number.get(nums.pop()) or []
            if len(evs) == 1:
                event_id = evs[0]
                methods.append("event_number")
        try:
            pub = date.fromisoformat((published or "")[:10])
        except ValueError:
            pub = None
        bout = None
        fighters: list[str] = []
        for seg in _SEG_SPLIT.split(title):
            norm = normalize_name(seg)
            parts = norm.split(" vs ")
            if len(parts) != 2:
                continue
            left = self._side_strings(parts[0].split(), from_end=True)
            right = self._side_strings(parts[1].split(), from_end=False)
            if not left or not right:
                continue
            cands = [b for b in self.bouts
                     if (self._side_matches(b["pair"][0], left) and self._side_matches(b["pair"][1], right))
                     or (self._side_matches(b["pair"][1], left) and self._side_matches(b["pair"][0], right))]
            if event_id:
                cands = [b for b in cands if b["event_id"] == event_id]
            elif pub is not None:
                near = [b for b in cands if self.ev_date.get(b["event_id"]) and
                        abs((date.fromisoformat(self.ev_date[b["event_id"]]) - pub).days) <= BOUT_WINDOW_DAYS]
                if near:
                    cands = near
            pairs = {frozenset(b["pair"]) for b in cands}
            if len(pairs) != 1:
                continue                    # no bout, or several different pairs: unsure -> no link
            b0 = cands[0]
            lf = b0["pair"][0] if self._side_matches(b0["pair"][0], left) else b0["pair"][1]
            fighters = [lf, b0["pair"][1] if lf == b0["pair"][0] else b0["pair"][0]]
            if len(cands) == 1:
                bout = b0
                methods.append("bout")
            else:
                methods.append("pair")       # a rematch: the fighters are certain, the bout is not
            break
        if bout is not None:
            out["bout_id"] = bout["bout_id"]
            if event_id is None:
                event_id = bout["event_id"]
                methods.append("event_from_bout")
        if not fighters:
            fighters = self._names_in(normalize_name(title))
            if fighters:
                methods.append("full_names")
        out["event_id"] = event_id
        out["fighter_ids"] = fighters or None
        out["method"] = "+".join(methods) or None
        return out


def relink(days: int = RELINK_DAYS, linker: TitleLinker | None = None) -> int:
    """Re-link every video seen in the last ``days`` days (offline). Returns the number of videos with a link."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
    vids = db.query("""SELECT s.video_id, s.title, s.published FROM youtube_video_stats s
                       JOIN (SELECT video_id, MAX(fetched_at) m FROM youtube_video_stats WHERE fetched_at >= ?
                             GROUP BY video_id) t ON t.video_id = s.video_id AND t.m = s.fetched_at""", (since,))
    if not vids:
        return 0
    linker = linker or TitleLinker()
    now = db.utcnow_iso()
    rows = []
    for v in vids:
        lk = linker.link(v["title"], v["published"])
        rows.append({"video_id": v["video_id"], "event_id": lk["event_id"], "bout_id": lk["bout_id"],
                     "fighter_ids": json.dumps(lk["fighter_ids"]) if lk["fighter_ids"] else None,
                     "method": lk["method"], "linked_at": now})
    with db.session() as conn:
        db.upsert_many(conn, "youtube_video_links", rows, ["video_id"])
    return sum(1 for r in rows if r["event_id"] or r["bout_id"] or r["fighter_ids"])


# =============================================================================== collector
def record_run(collector: str, status: str, n_rows: int | None = None, message: str | None = None,
               started_at: str | None = None) -> None:
    try:
        with db.session() as conn:
            conn.execute("INSERT INTO collector_runs(collector, started_at, status, n_rows, message) VALUES (?,?,?,?,?)",
                         (collector, started_at or db.utcnow_iso(), status, n_rows, (message or "")[:500] or None))
    except Exception:       # bookkeeping must never break the caller
        log.debug("could not write collector_runs", exc_info=True)


def update(progress: Callable[[float, str], None] | None = None, client=None) -> dict[str, Any]:
    """Fetch the feed once, append one snapshot row per video, re-link titles. Never raises."""
    from ..config import get_settings
    from ..http import HttpClient

    progress = progress or (lambda p, m: None)
    started = db.utcnow_iso()
    out: dict[str, Any] = {"status": "ok", "videos": 0}
    try:
        if get_settings().offline and client is None:
            out.update(status="offline", message="offline mode: nothing fetched")
        else:
            progress(0.1, "Reading the UFC channel feed")
            own = client is None
            client = client or HttpClient(COLLECTOR, min_interval=1.0, timeout=TIMEOUT, max_retries=1)
            try:
                res = client.get(FEED_URL, params={"channel_id": CHANNEL_ID}, cache_ttl=None,
                                 allow_stale_on_error=False)
            finally:
                if own:
                    client.close()
            videos = parse_feed(res.content)
            rows = [{**v, "fetched_at": started} for v in videos]
            with db.session() as conn:
                db.upsert_many(conn, "youtube_video_stats", rows, ["video_id", "fetched_at"])
            out["videos"] = len(rows)
    except BlockedError as exc:
        status = "robots_disallowed" if "robots.txt" in str(exc) else "error"
        out.update(status=status, message=str(exc)[:300])
        log.info("YouTube feed not fetched: %s", exc)
    except Exception as exc:       # fail soft: a feed problem must never break the pipeline
        out.update(status="error", message=f"{type(exc).__name__}: {exc}"[:300])
        log.warning("YouTube feed collector failed: %s", exc)
    try:
        progress(0.7, "Linking video titles to fighters / bouts / events")
        out["linked"] = relink()
    except Exception as exc:
        out["link_error"] = f"{type(exc).__name__}: {exc}"[:300]
        log.warning("YouTube title linking failed: %s", exc)
    record_run(COLLECTOR, out["status"], out["videos"], out.get("message"), started)
    return out
