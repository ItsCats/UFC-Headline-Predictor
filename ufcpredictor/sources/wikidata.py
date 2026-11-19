"""Wikidata fighter profiles (birthplace, residence, citizenship, other-language articles) and the multi-language
Wikimedia pageviews of every fighter.

What this source provides
-------------------------
* ``wikidata_fighters`` - one row per fighter matched to a Wikidata item: the item id, birthplace (P19) and its
  country, residence (P551) countries, citizenship (P27) and "country for sport" (P1532), and how many Wikipedia
  articles the item has. Fighters are matched through their English Wikipedia article (``wiki_titles``, the title
  the English pageviews already use). Fighters without one are looked up by their exact name as an English article
  title and kept only when the item says it is a mixed martial artist (P106 = Q11607585 or P641 = Q114466).
  Everything else is skipped and counted, never guessed.
* ``wiki_sitelinks`` - the fighter's article title in each language edition (Wikidata sitelinks).
* ``wikidata_places`` - place item -> country, so birthplaces / residences can be compared with event countries.
* ``wiki_pageviews`` - monthly user pageviews of the non-English articles (``PV_LANGS``), from July 2015. English
  views stay in ``pageviews`` (``ingest.pipeline.step_wikipedia_pageviews``); the ``fighter_pageviews`` view unions
  both per fighter and language for every model.

Access policy
-------------
Wikidata is read through its Action API (``wbgetentities``: up to 50 items per request, only the fields needed), the
same programmatic interface and etiquette as :mod:`ufcpredictor.sources.wikipedia` (descriptive User-Agent, serial
requests, ``maxlag``, ``Retry-After`` honoured). The SPARQL query service is NOT used (its robots.txt asks automated
clients to stay off it). Derived rows are stored in the database instead of caching the large item JSON, and items
are re-read at most every ``ENTITY_RECHECK_DAYS`` days.

Pageviews come from the Wikimedia REST API (robots.txt allows it). One request returns a title's whole monthly series,
so a title costs one request per month of updates. The shared-IP rate limit (HTTP 429 with ``Retry-After``) is handled
by :class:`PoliteFetcher`: it waits as told, widens its spacing after every 429 and narrows it slowly after successes,
never counts a 429 as a failed title, and stops cleanly at its time budget so the next daily run resumes where it
stopped.
"""
from __future__ import annotations

import json
import math
import time
from datetime import date, timedelta
from typing import Any, Callable, Iterable
from urllib.parse import quote

from .. import db
from ..errors import NetworkError, ParseError, SourceUnavailableError, UFCPError
from ..http import FOREVER, HttpClient
from ..ingest import normalize as N
from ..logging_setup import get_logger
from .base import SourceInfo

log = get_logger("sources.wikidata")

INFO = SourceInfo(
    "wikidata", "Wikidata (Action API, wbgetentities)",
    "Fighter birthplace / residence / citizenship and Wikipedia articles in other languages (sitelinks)",
    "https://www.wikidata.org/w/api.php")
PV_INFO = SourceInfo(
    "wikimedia_pageviews_intl", "Wikimedia REST API monthly pageviews (non-English Wikipedias)",
    "Popularity outside the English-speaking world (views before each prediction date only)",
    "https://wikimedia.org/api/rest_v1/")

API_URL = "https://www.wikidata.org/w/api.php"
PAGEVIEWS_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{project}/all-access/user/"
                 "{title}/monthly/{start}/{end}")
FIRST_MONTH = "2015-07"
MMA_OCCUPATION = "Q11607585"      # P106 mixed martial artist
MMA_SPORT = "Q114466"             # P641 mixed martial arts
# Language editions read for pageviews: the languages of the UFC's host markets outside the English-speaking world
# (Brazil, Mexico / Latin America / Spain, Russia and the CIS / Gulf audiences, France / Quebec, Germany, Poland,
# Japan, Georgia, Kazakhstan, China, Korea, Azerbaijan, Czechia). Each title costs one request per month of updates;
# Arabic (mostly bot-made stubs: ~1,000 articles), Italian and Ukrainian were left out to keep the backfill small.
PV_LANGS = ("pt", "es", "ru", "fr", "de", "pl", "ja", "ka", "kk", "zh", "ko", "az", "cs")
REFRESH_ACTIVE_DAYS = 3 * 365    # monthly refresh only for fighters with a UFC bout this recent (or on a scheduled card)
ENTITY_RECHECK_DAYS = 90
BATCH = 50
PLACE_BATCH = 25


# --------------------------------------------------------------------------- parsing (pure)
def _claim_ids(claims: dict, prop: str) -> list[str]:
    """Item ids of a property's statements: preferred first, deprecated and ended (P582) statements last/dropped."""
    out: list[tuple[int, str]] = []
    for s in claims.get(prop) or []:
        if s.get("rank") == "deprecated":
            continue
        v = ((s.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        if not isinstance(v, dict) or not v.get("id"):
            continue
        ended = bool((s.get("qualifiers") or {}).get("P582"))
        out.append((0 if s.get("rank") == "preferred" else (2 if ended else 1), v["id"]))
    out.sort(key=lambda t: t[0])
    return list(dict.fromkeys(i for _, i in out))


def parse_entity(e: dict | None) -> dict[str, Any] | None:
    """Fields of one ``wbgetentities`` item: {qid, label, is_mma, birth_place, residences, citizenships,
    sport_country, sitelinks {lang: title}} (Wikipedias only; None for a missing item)."""
    if not isinstance(e, dict) or "missing" in e or not e.get("id"):
        return None
    claims = e.get("claims") or {}
    sl = {}
    for site, v in (e.get("sitelinks") or {}).items():
        if site.endswith("wiki") and site not in ("commonswiki", "specieswiki", "metawiki", "wikidatawiki",
                                                   "simplewiki") and isinstance(v, dict) and v.get("title"):
            sl[site[:-4].replace("_", "-")] = v["title"]
    return {
        "qid": e["id"],
        "label": ((e.get("labels") or {}).get("en") or {}).get("value"),
        "is_mma": MMA_OCCUPATION in _claim_ids(claims, "P106") or MMA_SPORT in _claim_ids(claims, "P641"),
        "birth_place": (_claim_ids(claims, "P19") or [None])[0],
        "residences": _claim_ids(claims, "P551"),
        "citizenships": _claim_ids(claims, "P27"),
        "sport_country": (_claim_ids(claims, "P1532") or [None])[0],
        "sitelinks": sl,
        "followers": parse_followers(e),
    }


# P8687 "social media followers": the qualifier that names the account says which platform the count is for
FOLLOWER_PLATFORMS = {"P6552": "x", "P2002": "x", "P2003": "instagram", "P2397": "youtube", "P7085": "tiktok",
                      "P2013": "facebook", "P4033": "mastodon", "P11892": "threads", "P12361": "bluesky"}


def _time_end(v: dict | None) -> str | None:
    """Last day a Wikidata time value can refer to (day precision: that day; month: its last day; year: 31 Dec), so a
    value is never used before the moment it could have been measured. Coarser than a year: None."""
    if not isinstance(v, dict) or not isinstance(v.get("time"), str):
        return None
    t, prec = v["time"], int(v.get("precision") or 0)
    try:
        y, m, d = int(t[1:5]) if t[0] in "+-" else int(t[:4]), int(t[6:8]), int(t[9:11])
    except ValueError:
        return None
    if t.startswith("-") or y < 1990:
        return None
    try:
        if prec >= 11 and m and d:
            return date(y, m, d).isoformat()
        if prec == 10 and m:
            nxt = date(y + (m == 12), m % 12 + 1, 1)
            return (nxt - timedelta(days=1)).isoformat()
        if prec == 9:
            return date(y, 12, 31).isoformat()
    except ValueError:
        return None
    return None


def parse_followers(e: dict | None) -> list[dict[str, Any]]:
    """Dated follower counts of one item: ``[{"platform", "account", "point_in_time", "followers"}]`` from P8687
    statements with a P585 point-in-time qualifier (deprecated statements and undated counts are skipped)."""
    if not isinstance(e, dict) or "missing" in e:
        return []
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for s in (e.get("claims") or {}).get("P8687") or []:
        if s.get("rank") == "deprecated":
            continue
        v = ((s.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        try:
            n = int(round(float(str((v or {}).get("amount", "")).lstrip("+"))))
        except (TypeError, ValueError):
            continue
        if n < 0:
            continue
        q = s.get("qualifiers") or {}
        when = None
        for qs in q.get("P585") or []:
            when = _time_end((qs.get("datavalue") or {}).get("value"))
            if when:
                break
        if not when:
            continue
        platform, account = "other", None
        for p, name in FOLLOWER_PLATFORMS.items():
            if q.get(p):
                platform = name
                account = str(((q[p][0].get("datavalue") or {}).get("value")) or "") or None
                break
        out[(platform, when)] = {"platform": platform, "account": account, "point_in_time": when, "followers": n}
    return sorted(out.values(), key=lambda r: (r["platform"], r["point_in_time"]))


def place_country(e: dict | None) -> str | None:
    """Country item (P17) of a place item; a country item is its own country (P31 = country / sovereign state)."""
    if not isinstance(e, dict) or "missing" in e:
        return None
    claims = e.get("claims") or {}
    c = _claim_ids(claims, "P17")
    if c:
        return c[0]
    if {"Q6256", "Q3624078", "Q3024240"} & set(_claim_ids(claims, "P31")):      # country / sovereign / historical
        return e.get("id")
    return None


def month_range(last_complete: str) -> tuple[str, str]:
    return FIRST_MONTH, last_complete


def last_complete_month(today: date | None = None) -> str:
    today = today or date.today()
    return (today.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")


# --------------------------------------------------------------------------- polite pageviews fetcher
class BudgetExceeded(Exception):
    """The fetcher's time budget ran out (not an error: the next run resumes)."""


class PoliteFetcher:
    """Wikimedia pageviews client for a shared, rate-limited IP.

    * a minimum spacing between requests (``base_interval``; 0.75 s with an access token, 7.5 s without - the
      documented ~5,000 / ~500 requests per hour);
    * HTTP 429: wait ``Retry-After`` (or the current spacing x 4), widen the spacing x 1.25 (at most 4 x the base),
      retry the same title - a 429 is never recorded as a failed title;
    * after each success the spacing shrinks back towards ``base_interval`` (x 0.9);
    * ``deadline`` (monotonic seconds): :class:`BudgetExceeded` instead of waiting past it."""

    def __init__(self, http: HttpClient | None = None, auth: dict[str, str] | None = None,
                 base_interval: float | None = None, max_interval: float | None = None, deadline: float | None = None):
        from .wikipedia import _auth_headers

        self.auth = _auth_headers() if auth is None else auth
        if http is None:
            self.base = base_interval if base_interval is not None else (0.75 if self.auth else 7.5)
            http = HttpClient("wikimedia_pageviews", min_interval=self.base, max_retries=0)
        else:
            self.base = http.min_interval if base_interval is None else base_interval
            http.min_interval = self.base
        self.http = http
        self.max_interval = max_interval if max_interval is not None else 4 * self.base
        self.deadline = deadline
        self.n_requests = 0
        self.n_429 = 0
        self.waited = 0.0

    def _sleep(self, s: float) -> None:
        if self.deadline is not None and time.monotonic() + s > self.deadline:
            raise BudgetExceeded()
        self.waited += s
        time.sleep(s)

    def monthly(self, project: str, title: str, start_month: str, end_month: str) -> list[dict[str, Any]] | None:
        """``[{"month", "views"}]`` of ``project`` (e.g. "pt.wikipedia") / ``title``; None when the API has no data."""
        from . import wiki_parsers as P

        if not (title or "").strip():
            return None
        sm, em = max(start_month, FIRST_MONTH), end_month
        if em < sm:
            return []
        url = PAGEVIEWS_URL.format(project=project, title=quote(title.strip().replace(" ", "_"), safe=""),
                                   start=sm.replace("-", "") + "0100", end=em.replace("-", "") + "0100")
        ttl = FOREVER if em < last_complete_month() else 24 * 3600
        res = self.get(url, cache_ttl=ttl, accept_status=(200, 404))
        if res.status == 404:
            return None
        try:
            return P.parse_pageviews_json(res.json())
        except ValueError as exc:
            raise ParseError(f"Invalid pageviews JSON for {project}/{title}: {exc}", component=PV_INFO.name) from exc

    def get(self, url: str, params: dict[str, Any] | None = None, cache_ttl: float | None = None,
            accept_status: tuple[int, ...] = (200,)):
        """One GET with the polite 429 handling (any Wikimedia endpoint; the access token is sent when set)."""
        for _ in range(50):
            if self.deadline is not None and time.monotonic() > self.deadline:
                raise BudgetExceeded()
            try:
                self.n_requests += 1
                res = self.http.get(url, params=params, headers=self.auth or None, cache_ttl=cache_ttl,
                                    accept_status=accept_status, allow_stale_on_error=False)
            except NetworkError as exc:
                det = getattr(exc, "details", None) or {}
                if det.get("status") == 429:
                    self.n_429 += 1
                    ra = det.get("retry_after")
                    self.http.min_interval = min(self.max_interval, self.http.min_interval * 1.25)
                    self._sleep(float(ra) + 1.0 if ra is not None else self.http.min_interval * 4)
                    continue
                raise
            self.http.min_interval = max(self.base, self.http.min_interval * 0.9)
            return res
        raise NetworkError(f"{url}: still rate-limited after 50 attempts", component=PV_INFO.name)

    def close(self) -> None:
        self.http.close()


# --------------------------------------------------------------------------- Wikidata client
class WikidataClient:
    def __init__(self, http: HttpClient | None = None):
        from .wikipedia import _auth_headers

        self.auth = _auth_headers()
        self.http = http or HttpClient(INFO.name, min_interval=1.0, respect_robots=False, max_retries=6)

    def _api(self, params: dict[str, Any]) -> dict[str, Any]:
        full = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        for attempt in range(6):
            res = self.http.get(API_URL, params=full, headers=self.auth or None, cache_ttl=None)
            try:
                data = res.json()
            except ValueError as exc:
                raise ParseError(f"Wikidata API returned invalid JSON: {exc}", component=INFO.name) from exc
            err = data.get("error") if isinstance(data, dict) else {"code": "not-an-object"}
            if not err:
                return data
            code = err.get("code", "") if isinstance(err, dict) else str(err)
            if code in ("maxlag", "ratelimited") and attempt < 5:
                time.sleep(min(float(err.get("lag", 5) or 5), 30.0) + 2.0 if code == "maxlag" else 30.0)
                continue
            raise SourceUnavailableError(f"Wikidata API error '{code}'", component=INFO.name, details={"error": err})
        raise NetworkError("Wikidata API kept reporting replication lag", component=INFO.name)

    def by_titles(self, titles: list[str], site: str = "enwiki") -> dict[str, dict[str, Any] | None]:
        """{title: parse_entity(item) | None} for English article titles (redirects followed by Wikidata)."""
        out: dict[str, dict[str, Any] | None] = {}
        titles = list(dict.fromkeys(t for t in titles if t and not any(c in t for c in "|[]{}<>#")))
        for i in range(0, len(titles), BATCH):
            chunk = titles[i:i + BATCH]
            data = self._api({"action": "wbgetentities", "sites": site, "titles": "|".join(chunk),
                              "props": "sitelinks|claims|labels", "languages": "en"})
            by_title: dict[str, dict] = {}
            for e in (data.get("entities") or {}).values():
                p = parse_entity(e)
                if p is None:
                    continue
                t = (((e.get("sitelinks") or {}).get(site) or {}).get("title"))
                if t:
                    by_title[t] = p
            for t in chunk:
                hit = by_title.get(t)
                if hit is None:            # sitelink title differs only in underscores / first-letter case
                    tt = t.replace("_", " ")
                    hit = by_title.get(tt[:1].upper() + tt[1:])
                out[t] = hit
        return out

    def entities(self, qids: list[str]) -> dict[str, dict[str, Any] | None]:
        """{qid: parse_entity(item) | None} for item ids (BATCH per request)."""
        out: dict[str, dict[str, Any] | None] = {}
        qids = list(dict.fromkeys(q for q in qids if q))
        for i in range(0, len(qids), BATCH):
            chunk = qids[i:i + BATCH]
            data = self._api({"action": "wbgetentities", "ids": "|".join(chunk), "props": "claims|labels",
                              "languages": "en"})
            ents = data.get("entities") or {}
            for q in chunk:
                out[q] = parse_entity(ents.get(q))
        return out

    def places(self, qids: list[str]) -> dict[str, dict[str, Any]]:
        """{qid: {"label", "country_qid"}} of place items (claims are large: PLACE_BATCH items per request)."""
        out: dict[str, dict[str, Any]] = {}
        qids = list(dict.fromkeys(q for q in qids if q))
        for i in range(0, len(qids), PLACE_BATCH):
            chunk = qids[i:i + PLACE_BATCH]
            data = self._api({"action": "wbgetentities", "ids": "|".join(chunk), "props": "claims|labels",
                              "languages": "en"})
            for q, e in (data.get("entities") or {}).items():
                if "missing" in e:
                    continue
                out[q] = {"label": ((e.get("labels") or {}).get("en") or {}).get("value"), "country_qid": place_country(e)}
        return out

    def labels(self, qids: list[str]) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        qids = list(dict.fromkeys(q for q in qids if q))
        for i in range(0, len(qids), BATCH):
            data = self._api({"action": "wbgetentities", "ids": "|".join(qids[i:i + BATCH]), "props": "labels",
                              "languages": "en"})
            for q, e in (data.get("entities") or {}).items():
                out[q] = ((e.get("labels") or {}).get("en") or {}).get("value")
        return out

    def close(self) -> None:
        self.http.close()


# --------------------------------------------------------------------------- country names
_LABEL_FIX = {"People's Republic of China": "China", "Kingdom of the Netherlands": "Netherlands",
              "Republic of Ireland": "Ireland", "State of Palestine": "Palestine", "Czechia": "Czech Republic",
              "Democratic Republic of the Congo": "DR Congo", "Soviet Union": "Russia", "Russian Empire": "Russia",
              "Georgian Soviet Socialist Republic": "Georgia", "Republic of China": "Taiwan", "Türkiye": "Turkey",
              "Kingdom of Denmark": "Denmark"}


def country_name(label: str | None) -> str | None:
    """Project country name (``normalize.canonical_country``) of a Wikidata country label."""
    if not label:
        return None
    label = _LABEL_FIX.get(label, label)
    return N.canonical_country(label) or label


# --------------------------------------------------------------------------- update (pipeline step)
def _fighters_to_match(since: str) -> list[dict]:
    """Fighters with a UFC bout since ``since``: id, name, English title (wiki_titles) if known."""
    return db.query(
        """SELECT f.fighter_id, f.name, w.wiki_title FROM fighters f LEFT JOIN wiki_titles w ON w.fighter_id = f.fighter_id
           WHERE f.fighter_id NOT LIKE 'prov:%' AND f.fighter_id IN (
                 SELECT fighter1_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?
                 UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?)
           ORDER BY f.fighter_id""", (since, since))


def update_profiles(client: WikidataClient | None = None, progress: Callable[[float, str], None] | None = None,
                    since: str = "2005-01-01", max_minutes: float = 15.0, full: bool = False) -> dict[str, Any]:
    """Match fighters to Wikidata items and store profiles, sitelinks and place countries (incremental)."""
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    client = client or WikidataClient()
    t0 = time.monotonic()
    rows = _fighters_to_match(since)
    known = {r["fighter_id"]: r for r in db.query("SELECT fighter_id, checked_at, qid FROM wikidata_fighters")}
    stale = (date.today() - timedelta(days=ENTITY_RECHECK_DAYS)).isoformat()
    todo = [r for r in rows if full or r["fighter_id"] not in known or (known[r["fighter_id"]]["checked_at"] or "") < stale]
    # one English title per fighter: the stored article (already verified as the fighter's own), else the exact name
    # (accepted only when the item says mixed martial artist)
    by_title: dict[str, list[dict]] = {}
    for r in todo:
        t = r["wiki_title"] or r["name"]
        if t:
            by_title.setdefault(t, []).append(r)
    titles = list(by_title)
    progress(0.02, f"Wikidata: {len(todo)} fighters to look up ({len(titles)} titles)")
    stored = matched = not_mma = missing = ambiguous = 0
    stopped = False
    for i in range(0, len(titles), BATCH):
        if (time.monotonic() - t0) / 60 > max_minutes:
            stopped = True
            break
        chunk = titles[i:i + BATCH]
        try:
            res = client.by_titles(chunk)
        except UFCPError as exc:
            log.warning("wikidata batch failed: %s", exc)
            continue
        out_rows, links, foll = [], [], {}
        for t in chunk:
            hit = res.get(t)
            for r in by_title[t]:
                via = "enwiki article" if r["wiki_title"] else "exact name"
                if len(by_title[t]) > 1 and not r["wiki_title"]:
                    ambiguous += 1                    # two fighters share the name: never guessed
                    hit_r = None
                elif hit is not None and not r["wiki_title"] and not hit["is_mma"]:
                    not_mma += 1                      # a namesake's article
                    hit_r = None
                else:
                    hit_r = hit
                if hit_r is None:
                    missing += hit is None
                    out_rows.append({"fighter_id": r["fighter_id"], "qid": None, "enwiki_title": None, "matched_via": "not matched",
                                     "birth_place_qid": None, "residence_qids": "[]", "citizenship_qids": "[]",
                                     "sport_country_qid": None, "n_wikipedias": 0, "checked_at": date.today().isoformat()})
                    continue
                matched += 1
                out_rows.append({"fighter_id": r["fighter_id"], "qid": hit_r["qid"], "enwiki_title": t, "matched_via": via,
                                 "birth_place_qid": hit_r["birth_place"], "residence_qids": json.dumps(hit_r["residences"]),
                                 "citizenship_qids": json.dumps(hit_r["citizenships"]),
                                 "sport_country_qid": hit_r["sport_country"], "n_wikipedias": len(hit_r["sitelinks"]),
                                 "checked_at": date.today().isoformat()})
                links += [{"fighter_id": r["fighter_id"], "lang": lang, "title": title, "qid": hit_r["qid"]}
                          for lang, title in hit_r["sitelinks"].items()]
                foll[r["fighter_id"]] = (hit_r["qid"], hit_r.get("followers") or [])
        with db.session() as conn:
            conn.executemany("DELETE FROM wiki_sitelinks WHERE fighter_id=?", [(r["fighter_id"],) for r in out_rows])
            db.upsert_many(conn, "wikidata_fighters", out_rows, ["fighter_id"])
            if links:
                db.upsert_many(conn, "wiki_sitelinks", links, ["fighter_id", "lang"])
            _store_followers(conn, foll)
        stored += len(out_rows)
        progress(0.05 + 0.6 * (i + len(chunk)) / max(1, len(titles)), f"Wikidata: {stored}/{len(todo)} fighters")
    # places (birthplaces, residences) -> countries; citizenships are countries already
    need: set[str] = set()
    for r in db.query("SELECT birth_place_qid, residence_qids FROM wikidata_fighters WHERE qid IS NOT NULL"):
        if r["birth_place_qid"]:
            need.add(r["birth_place_qid"])
        need.update(json.loads(r["residence_qids"] or "[]"))
    have = {r["qid"] for r in db.query("SELECT qid FROM wikidata_places")}
    todo_p = sorted(need - have)
    n_places = 0
    for i in range(0, len(todo_p), PLACE_BATCH * 4):
        if (time.monotonic() - t0) / 60 > max_minutes:
            stopped = True
            break
        try:
            pl = client.places(todo_p[i:i + PLACE_BATCH * 4])
        except UFCPError as exc:
            log.warning("wikidata places failed: %s", exc)
            continue
        with db.session() as conn:
            db.upsert_many(conn, "wikidata_places", [{"qid": q, "label": v["label"], "country_qid": v["country_qid"],
                                                       "country": None} for q, v in pl.items()], ["qid"])
        n_places += len(pl)
        progress(0.65 + 0.25 * (i + PLACE_BATCH * 4) / max(1, len(todo_p)), f"Wikidata places {n_places}/{len(todo_p)}")
    # country labels (place countries + citizenships + sport country)
    cq: set[str] = {r["country_qid"] for r in db.query("SELECT country_qid FROM wikidata_places WHERE country_qid IS NOT NULL")}
    for r in db.query("SELECT citizenship_qids, sport_country_qid FROM wikidata_fighters WHERE qid IS NOT NULL"):
        cq.update(json.loads(r["citizenship_qids"] or "[]"))
        if r["sport_country_qid"]:
            cq.add(r["sport_country_qid"])
    have_c = {r["qid"]: r["name"] for r in db.query("SELECT qid, name FROM wikidata_countries")}
    todo_c = sorted(cq - set(have_c))
    if todo_c and (time.monotonic() - t0) / 60 <= max_minutes + 2:
        try:
            lab = client.labels(todo_c)
            with db.session() as conn:
                db.upsert_many(conn, "wikidata_countries", [{"qid": q, "label": v, "name": country_name(v)}
                                                            for q, v in lab.items()], ["qid"])
        except UFCPError as exc:
            log.warning("wikidata country labels failed: %s", exc)
    with db.session() as conn:
        conn.execute("UPDATE wikidata_places SET country = (SELECT name FROM wikidata_countries c "
                     "WHERE c.qid = wikidata_places.country_qid) WHERE country_qid IS NOT NULL")
    cov = coverage()
    note = (f"{cov['matched']} of {cov['fighters']} fighters matched to Wikidata; birthplace country known for "
            f"{cov['birth_country']}; {cov['sitelinks']} other-language articles; this run: {matched} matched, "
            f"{missing} without an item, {not_mma} namesakes rejected, {ambiguous} ambiguous names skipped")
    from . import base as S

    S.ensure_registered(INFO)
    S.record_status(INFO.name, S.OK if not stopped else S.DEGRADED, records=cov["matched"], notes=note)
    progress(1.0, note)
    return {"looked_up": stored, "matched": matched, "missing": missing, "rejected_namesakes": not_mma,
            "ambiguous": ambiguous, "places": n_places, "stopped_early": stopped, **cov}


def _store_followers(conn, foll: dict[str, tuple[str, list[dict[str, Any]]]]) -> None:
    """Replace the stored follower counts of the given fighters ({fighter_id: (qid, parse_followers rows)})."""
    if not foll:
        return
    conn.executemany("DELETE FROM wikidata_followers WHERE fighter_id=?", [(f,) for f in foll])
    rows = [{"fighter_id": f, "qid": q, **v} for f, (q, vals) in foll.items() for v in vals]
    if rows:
        db.upsert_many(conn, "wikidata_followers", rows, ["fighter_id", "platform", "point_in_time"])
    db.upsert_many(conn, "wikidata_followers_state",
                   [{"fighter_id": f, "qid": q, "checked_at": date.today().isoformat(), "n_values": len(vals)}
                    for f, (q, vals) in foll.items()], ["fighter_id"])


def update_followers(client: WikidataClient | None = None, progress: Callable[[float, str], None] | None = None,
                     max_minutes: float = 5.0) -> dict[str, Any]:
    """Dated social-media follower counts (P8687) of every matched fighter whose item was never read for them (the
    90-day profile re-check keeps them current afterwards: ``update_profiles`` stores them from the same request).
    About 35 requests the first time (50 items each), none afterwards."""
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    client = client or WikidataClient()
    t0 = time.monotonic()
    todo = db.query("""SELECT w.fighter_id, w.qid FROM wikidata_fighters w
                       LEFT JOIN wikidata_followers_state s ON s.fighter_id = w.fighter_id
                       WHERE w.qid IS NOT NULL AND s.fighter_id IS NULL ORDER BY w.fighter_id""")
    by_q: dict[str, list[str]] = {}
    for r in todo:
        by_q.setdefault(r["qid"], []).append(r["fighter_id"])
    qids = list(by_q)
    done = values = 0
    stopped = False
    for i in range(0, len(qids), BATCH):
        if (time.monotonic() - t0) / 60 > max_minutes:
            stopped = True
            break
        chunk = qids[i:i + BATCH]
        try:
            ents = client.entities(chunk)
        except UFCPError as exc:
            log.warning("wikidata followers batch failed: %s", exc)
            continue
        foll = {f: (q, (ents.get(q) or {}).get("followers") or []) for q in chunk if ents.get(q) is not None
                for f in by_q[q]}
        with db.session() as conn:
            _store_followers(conn, foll)
        done += len(foll)
        values += sum(len(v) for _, v in foll.values())
        progress((i + len(chunk)) / max(1, len(qids)), f"Wikidata followers: {done}/{len(todo)} fighters")
    cov = followers_coverage()
    note = (f"follower counts: {cov['fighters_with_counts']} of {cov['checked']} matched fighters have a dated count "
            f"({cov['values']} values, first {cov['first']}); this run read {done}")
    progress(1.0, note)
    return {"read": done, "values": values, "stopped_early": stopped, **cov}


def followers_coverage() -> dict[str, Any]:
    r = db.query("""SELECT (SELECT COUNT(*) FROM wikidata_followers_state) checked,
                           (SELECT COUNT(DISTINCT fighter_id) FROM wikidata_followers) fighters_with_counts,
                           (SELECT COUNT(*) FROM wikidata_followers) n_values,
                           (SELECT MIN(point_in_time) FROM wikidata_followers) first""")[0]
    return {"checked": int(r["checked"] or 0), "fighters_with_counts": int(r["fighters_with_counts"] or 0),
            "values": int(r["n_values"] or 0), "first": r["first"]}


def coverage() -> dict[str, int]:
    r = db.query("""SELECT COUNT(*) fighters, COUNT(qid) matched,
                           (SELECT COUNT(*) FROM wikidata_fighters w JOIN wikidata_places p ON p.qid = w.birth_place_qid
                            WHERE p.country IS NOT NULL) birth_country,
                           (SELECT COUNT(*) FROM wiki_sitelinks WHERE lang != 'en') sitelinks
                    FROM wikidata_fighters""")[0]
    return {k: int(r[k] or 0) for k in ("fighters", "matched", "birth_country", "sitelinks")}


def pageview_titles(langs: Iterable[str] = PV_LANGS, since: str = "2014-01-01") -> list[dict]:
    """Non-English articles to fetch: fighters with a UFC bout since ``since`` (the English step's rule)."""
    langs = tuple(langs)
    q = ",".join("?" * len(langs))
    return db.query(
        f"""SELECT DISTINCT s.lang, s.title, p.fetched_through FROM wiki_sitelinks s
            LEFT JOIN wiki_pageviews_fetch p ON p.project = s.lang || '.wikipedia' AND p.title = s.title
            WHERE s.lang IN ({q}) AND s.fighter_id IN (
                 SELECT fighter1_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?
                 UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?)
            ORDER BY s.lang, s.title""", (*langs, since, since))


def update_pageviews(fetcher: PoliteFetcher | None = None, progress: Callable[[float, str], None] | None = None,
                     max_minutes: float = 25.0, langs: Iterable[str] = PV_LANGS, seed: int = 0) -> dict[str, Any]:
    """Fetch the monthly series of every non-English article not yet fetched through the last complete month
    (titles in a fixed random order, never by importance; resumes on the next run when the budget runs out)."""
    import random

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    from . import base as S

    S.ensure_registered(PV_INFO)
    last = last_complete_month()
    deadline = time.monotonic() + max_minutes * 60
    fetcher = fetcher or PoliteFetcher()
    fetcher.deadline = deadline
    rows = pageview_titles(langs)
    # history once for every article; afterwards the new month only for fighters who can still be on a card (the
    # older series are complete for every past prediction date)
    since = (date.today() - timedelta(days=REFRESH_ACTIVE_DAYS)).isoformat()
    try:
        active = {r["f"] for r in db.query(
            """SELECT fighter1_id f FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?
               UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?
               UNION SELECT fighter1_id FROM scheduled_bouts UNION SELECT fighter2_id FROM scheduled_bouts""", (since, since))}
        owner = {(r["lang"], r["title"]): r["fighter_id"] for r in db.query("SELECT fighter_id, lang, title FROM wiki_sitelinks")}
    except Exception:
        active, owner = None, {}
    todo = [r for r in rows if not r["fetched_through"] or (
        r["fetched_through"] < last and (active is None or owner.get((r["lang"], r["title"])) in active))]
    random.Random(seed).shuffle(todo)
    done = errors = 0
    stopped = False
    for i, r in enumerate(todo):
        if i % 25 == 0:
            progress(i / max(1, len(todo)), f"Pageviews (other languages) {i}/{len(todo)}")
        project = f"{r['lang']}.wikipedia"
        start = r["fetched_through"] or FIRST_MONTH
        try:
            pv = fetcher.monthly(project, r["title"], start, last)
        except BudgetExceeded:
            stopped = True
            break
        except UFCPError as exc:
            errors += 1
            log.debug("pageviews %s/%s failed: %s", project, r["title"], exc)
            with db.session() as conn:
                conn.execute("INSERT OR REPLACE INTO wiki_pageviews_fetch(project, title, fetched_through, fetched_at, status) "
                             "VALUES (?,?,?,?,?)", (project, r["title"], r["fetched_through"], db.utcnow_iso(), "error"))
            continue
        with db.session() as conn:
            if pv:
                db.upsert_many(conn, "wiki_pageviews", [{"project": project, "title": r["title"], "month": x["month"],
                                                         "views": int(x["views"])} for x in pv], ["project", "title", "month"])
            conn.execute("INSERT OR REPLACE INTO wiki_pageviews_fetch(project, title, fetched_through, fetched_at, status) "
                         "VALUES (?,?,?,?,?)", (project, r["title"], last, db.utcnow_iso(), "ok" if pv else "missing"))
        done += 1
        if (time.monotonic() > deadline):
            stopped = True
            break
    n_all = len(rows)
    n_ok = db.query("SELECT COUNT(*) n FROM wiki_pageviews_fetch WHERE status IN ('ok','missing')")[0]["n"]
    cov = n_ok / n_all if n_all else 0.0
    note = (f"{n_all} non-English articles ({len(tuple(langs))} languages); history downloaded for {cov:.0%}; "
            f"{done} series updated this run, {errors} errors, {fetcher.n_429} rate-limit waits"
            + (" (time budget reached; resumes next update)" if stopped else ""))
    S.record_status(PV_INFO.name, S.OK if cov >= 0.95 and errors <= max(5, 0.05 * max(1, len(todo))) else S.DEGRADED,
                    records=n_all, data_as_of=last, notes=note)
    progress(1.0, note)
    return {"titles": n_all, "fetched": done, "errors": errors, "coverage": cov, "stopped_early": stopped,
            "rate_limited": fetcher.n_429, "requests": fetcher.n_requests}


__all__ = ["INFO", "PV_INFO", "PV_LANGS", "WikidataClient", "PoliteFetcher", "BudgetExceeded", "parse_entity",
           "parse_followers", "update_followers", "followers_coverage",
           "place_country", "country_name", "update_profiles", "update_pageviews", "coverage", "pageview_titles"]
