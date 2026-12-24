"""Booking headlines: which fighters MMA news sites name together before a fight is official (MatchCast 2.0).

Only the public article sitemaps are read - the address of each article (its slug usually is the headline) and its day,
never an article. Checked 2026-12-24: ``robots.txt`` of both sites allows every crawler, AI agents included. Sites that
refuse them (MMA Fighting, MMA Junkie, BJPenn, Cageside Press, LowKick MMA) or block automated requests (MMAWeekly) are
not used.

Storage: ``news_headlines`` (site, slug, day). A sitemap's ``lastmod`` can be years later than the story (MMA News touched
dozens of old ones up in one day), but a story cannot be newer than the ones published after it, so its day is the
earliest ``lastmod`` among itself and everything newer (``dated``). That never puts a story before its publication.

Use: ``Headlines.partners(f, when, since)`` lists the fighters a headline puts *against* f - the two names around "vs" /
"faces" / "meets", or the only two names next to a booking word ("targeted", "set for" ...) - after f's last bout and at
most ``MAX_AGE_DAYS`` before ``when``. Stories about somebody dropping out, odds, predictions, results, wishes and call-outs
are skipped (a shared headline that is not about a booking says almost nothing: such pairs met 5% of the time). Measured in docs/METHODOLOGY.md section 14.
"""
from __future__ import annotations

import bisect
import re
import unicodedata
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import unquote

from .. import db
from ..errors import UFCPError
from ..http import HttpClient
from ..logging_setup import get_logger

log = get_logger("sources.news")

SOURCE = "news"
SITES = {
    "mmanews": {"name": "MMA News", "index": "https://www.mmanews.com/sitemap.xml",
                "page": re.compile(r"https://www\.mmanews\.com/sitemap/posts/\d+\.xml"),
                "article": re.compile(r"^https://www\.mmanews\.com/article/([^/?#]+)/?$")},
    "sherdog": {"name": "Sherdog", "index": "https://www.sherdog.com/sitemap-articles.xml", "page": None,
                "article": re.compile(r"^https://www\.sherdog\.com/news/articles/(?:\d+/)?(.+?)-(\d+)/?$")},
}
NEW_TTL = 6 * 3600.0             # the index and the page with the newest stories
OLD_TTL = 60 * 24 * 3600.0       # earlier pages (already stored)
MAX_AGE_DAYS = 180
AFTER_BOUT_DAYS = 2              # stories up to two days after a fighter's bout are about that bout
_URL_RE = re.compile(r"<url>\s*<loc>([^<]+)</loc>(?:\s*<lastmod>([^<]*)</lastmod>)?", re.S)
_SKIP_RE = re.compile(r"-out-|withdr|pulls-out|cancel|scrapped|-odds|favou?rite|underdog|wager|predict|results?-|highlight|recap|"
                      r"matches-to-make|fights-to-make|how-to-watch|-watch-|bonus|payout|payday|scorecard|react|"
                      r"-wants?-|-says-|-doubt|-calls?-|-should-|-could-|-would-|-if-|-hopes?-|-eyes-|-dream-|campaign|shuts-down|-no-")
_BOOKING_RE = re.compile(r"-target|-booked-|-rebook|-set-for-|-set-to-|-in-the-works-|-agree(?:d|s)?-|-verbal|-added-to-|-matchup-|"
                         r"-to-fight-|-headlin(?:e|es|er|ed)-")
_VERSUS = {"vs", "versus", "v", "faces", "face", "meets", "meet", "fights"}
_GAP = 2                         # words allowed between a name and the "vs" (a middle name, "to face")
_SUFFIX = {"jr", "sr", "ii", "iii"}

ProgressFn = Callable[[float, str], None]


def dated(site: str, pages: list[str]) -> list[tuple[str, str]]:
    """(slug, day) of every article address on the sitemap pages (newest page first), each with the earliest ``lastmod``
    of itself and all newer stories. MMA News lists the newest first; Sherdog's list is not in order, its article numbers
    are."""
    rows = []
    for text in pages:
        for loc, mod in _URL_RE.findall(text):
            m = SITES[site]["article"].match(loc.strip())
            if m and re.match(r"\d{4}-\d{2}-\d{2}", mod or ""):
                rows.append((unquote(m.group(1)).lower(), mod[:10], int(m.group(2)) if m.lastindex == 2 else 0))
    rows.sort(key=lambda r: -r[2])           # stable: a site without numbers keeps its order
    out, day = [], "9999-12-31"
    for slug, mod, _ in rows:
        day = min(day, mod)
        out.append((slug, day))
    return out


def is_booking(slug: str) -> bool:
    """Whether the headline can book a fight at all (before looking at who is named)."""
    s = f"-{slug}-"
    return not _SKIP_RE.search(s) and bool(_BOOKING_RE.search(s) or _VERSUS & set(slug.split("-")))


def store(site: str, rows: list[tuple[str, str]]) -> int:
    """Add the stories not seen before (a known one keeps the earlier day); returns how many were new."""
    n0 = db.query("SELECT COUNT(*) AS n FROM news_headlines")[0]["n"]
    now = db.utcnow_iso()
    with db.session() as conn:
        conn.executemany("INSERT INTO news_headlines(source, slug, published, first_seen) VALUES (?,?,?,?) ON CONFLICT(source, slug) "
                         "DO UPDATE SET published = MIN(published, excluded.published)", [(site, s, d, now) for s, d in rows])
    return db.query("SELECT COUNT(*) AS n FROM news_headlines")[0]["n"] - n0


def update(progress: ProgressFn | None = None, http: HttpClient | None = None) -> dict[str, Any]:
    """Pipeline step: read the sitemaps (all pages the first time, afterwards the newest page)."""
    http = http or HttpClient(SOURCE, min_interval=2.0)
    out: dict[str, Any] = {"new": 0, "errors": {}}
    for site, cfg in SITES.items():
        try:
            text = http.get(cfg["index"], cache_ttl=NEW_TTL).text
            pages = [text]
            if cfg["page"] is not None:
                urls = sorted(set(cfg["page"].findall(text)), key=lambda u: int(re.search(r"(\d+)\.xml", u).group(1)))
                have = db.query("SELECT COUNT(*) AS n FROM news_headlines WHERE source=?", (site,))[0]["n"]
                pages = [http.get(u, cache_ttl=NEW_TTL if i == 0 else OLD_TTL).text
                         for i, u in enumerate(urls if not have else urls[:1])]
            out["new"] += store(site, dated(site, pages))
        except UFCPError as exc:
            log.warning("%s headlines unavailable: %s", cfg["name"], exc)
            out["errors"][site] = str(exc)
    out["headlines"] = db.query("SELECT COUNT(*) AS n FROM news_headlines")[0]["n"]
    return out


def _mentions(words: list[str], day: str, people: dict) -> list[tuple[int, int, str]]:
    """(first word, last word, fighter) of everyone named, in order. Full names first; a surname alone counts only when
    nobody has it as a first name, so that "christian-mbilli" is not taken for a fighter called Christian."""
    out, used = [], set()
    for i, w in enumerate(words):
        here = [p for p in people.get(w, ()) if p[2] <= day <= p[3] and len(p[1]) > 1]
        full = [(i - len(p[1]) + 1, p[0]) for p in here if i + 1 >= len(p[1]) and words[i - len(p[1]) + 1:i + 1] == p[1]]
        full = full or [(i - 1, p[0]) for p in here if i and words[i - 1] == p[1][0]]
        if len(full) == 1:
            out.append((full[0][0], i, full[0][1]))
            used |= set(range(full[0][0], i + 1))
    for i, w in enumerate(words):
        here = [p for p in people.get(w, ()) if p[2] <= day <= p[3]] if i not in used and w not in people["first names"] else []
        if len(here) == 1:
            out.append((i, i, here[0][0]))
    return sorted(out)


def _pairs(words: list[str], day: str, people: dict) -> set[tuple[str, str]]:
    """Who the headline puts against whom: the names on both sides of a "vs" word, else the only two names."""
    ms = _mentions(words, day, people)
    out = set()
    for c in (i for i, w in enumerate(words) if w in _VERSUS):
        left = [m for m in ms if m[1] < c and c - m[1] <= _GAP]
        right = [m for m in ms if m[0] > c and m[0] - c <= _GAP]
        if left and right and left[-1][2] != right[0][2]:
            out.add((left[-1][2], right[0][2]))
    who = list(dict.fromkeys(m[2] for m in ms))
    if not out and len(who) == 2 and _BOOKING_RE.search(f"-{'-'.join(words)}-"):
        out.add((who[0], who[1]))
    return out


def _tokens(name: str | None) -> list[str]:
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower().replace("-", " ")
    return [w for w in re.sub(r"[^a-z0-9 ]", "", s).split() if w not in _SUFFIX]


class Headlines:
    """The stored booking headlines with the pairs each one puts against each other. A fighter is recognised by the full
    name, or by the surname when nobody else of that time shares it."""

    def __init__(self) -> None:
        self._by_fighter: dict[str, tuple[list[str], list[set[str]]]] = {}
        rows = [r for r in db.query("SELECT slug, published FROM news_headlines ORDER BY published") if is_booking(r["slug"])]
        if not rows:
            return
        people: dict[str, list[tuple[str, list[str], str, str]]] = {}        # surname -> (fighter, name, from, until)
        for r in db.query("SELECT f.fighter_id, f.name, MIN(e.date) AS a, MAX(e.date) AS b FROM fighters f JOIN bouts x ON "
                          "f.fighter_id IN (x.fighter1_id, x.fighter2_id) JOIN events e USING(event_id) GROUP BY f.fighter_id"):
            t = _tokens(r["name"])
            if t:
                lo = (date.fromisoformat(r["a"][:10]) - timedelta(days=365)).isoformat()
                hi = (date.fromisoformat(r["b"][:10]) + timedelta(days=3 * 365)).isoformat()
                people.setdefault(t[-1], []).append((r["fighter_id"], t, lo, hi))
        people["first names"] = {p[1][0] for ps in people.values() for p in ps if len(p[1]) > 1}
        for r in rows:
            for a, b in _pairs(r["slug"].split("-"), r["published"], people):
                for f, x in ((a, b), (b, a)):
                    days, who = self._by_fighter.setdefault(f, ([], []))
                    days.append(r["published"])
                    who.append({x})

    def partners(self, f: str, when: str, since: str | None) -> dict[str, str]:
        """{other fighter: day of the latest booking headline naming both} before ``when`` and after f's bout ``since``."""
        h = self._by_fighter.get(f)
        if not h:
            return {}
        lo = (date.fromisoformat(when[:10]) - timedelta(days=MAX_AGE_DAYS)).isoformat()
        if since:
            lo = max(lo, (date.fromisoformat(since[:10]) + timedelta(days=AFTER_BOUT_DAYS)).isoformat())
        out: dict[str, str] = {}
        for i in range(bisect.bisect_left(h[0], lo), bisect.bisect_left(h[0], when[:10])):
            for x in h[1][i]:
                out[x] = h[0][i]
        return out

    def booked_pair(self, f: str, x: str, when: str, since: str | None) -> str | None:
        return self.partners(f, when, since).get(x)
