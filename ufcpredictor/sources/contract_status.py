"""UFC contract status from the fighters' English Wikipedia articles (research item #9).

Fighter articles sometimes say where a fighter stands with the UFC: "the bout was the last fight of his contract",
"he re-signed with the UFC / signed a new four-fight contract", "he became a free agent". ``parse_contract_notes``
finds such sentences (prose only; references, templates and tables removed) and keeps those about the UFC: the
sentence names the UFC, or stands in a UFC section of the article. Sentences about other promotions (Bellator,
PFL, ONE ...), other sports ("undrafted free agent") and rumours ("reportedly", "rumoured") are skipped.

Point in time
-------------
A sentence may only be used from the moment it was on Wikipedia, never from today's text. The collector therefore
works in two stages, both within a per-run budget (``update(max_minutes=...)``) and resumable:

1. **scan**: the current article of every fighter with a UFC bout since 2014 (20 articles per request; re-read
   monthly for fighters with a bout in the last 3 years) - finds the candidate sentences. Today's text is used only
   to know *which* sentences to date, never as a feature.
2. **date**: for every sentence found, the first revision that contains it, by a 20-ary search over the article's
   revision history from ``INDEX_FLOOR`` (one revision-list request per 500 revisions, shared by the article's
   sentences, then one request per 20 revisions read: about three requests per sentence; revisions are cached
   forever). ``visible_from`` is that revision's timestamp; the feature uses a sentence only when
   ``visible_from`` < cutoff. A sentence present at some cutoff but deleted from today's article is missed (a lost
   signal, not a leak); a sentence added, removed and re-added is dated by the search's boundary revision, which
   really contained it; one that is not found at all is dated to the day it was read.

Cost (measured 2026-11-19): the first scan of the 1,300 articles was 65 requests and dating 224 sentences about 720
(~3.2 per sentence). With the Wikimedia access token (~5,000 requests per hour) that is two daily runs of the
8-minute budget; anonymously the shared development IP was answered at 2-7 requests per minute (HTTP 429 with
``Retry-After``), so the step stops at its budget and resumes the next day. Wikipedia text is CC BY-SA 4.0; only the
matched sentences (for review) and their dates are stored.
"""
from __future__ import annotations

import bisect
import math
import re
import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..logging_setup import get_logger
from . import wiki_parsers as W

log = get_logger("sources.contract_status")

PARSER_VERSION = "2"     # 2: "not re-signed" = contract ended; a re-signing beats a "last fight" in one sentence
SCAN_SINCE = "2014-01-01"       # scan every fighter with a UFC bout since then (the backtest era) once
ACTIVE_DAYS = 3 * 365           # ... and re-read the articles of fighters with a bout this recent
RESCAN_DAYS = 30                # ... after this many days
SCAN_BATCH = 20
INDEX_FLOOR = "2016-01-01"      # ContractStatus.START minus its one-year window
KINDS = ("last_fight", "resigned", "free_agent")

_UFC = re.compile(r"\bUFC\b|Ultimate Fighting Championship|\bZuffa\b|Dana White", re.I)
_OTHER = re.compile(r"\b(Bellator|PFL|Professional Fighters League|ONE Championship|ONE FC|Strikeforce|WEC|"
                    r"World Extreme Cagefighting|WSOF|World Series of Fighting|KSW|Cage Warriors|Rizin|Pride|"
                    r"ACA|Absolute Championship|M-1|LFA|Legacy Fighting|Invicta|Glory|BKFC|Bare Knuckle|"
                    r"Brave CF|UAE Warriors|Jungle Fight|Shooto|Pancrase|DREAM|Titan FC|RFA|EliteXC|IFL|Affliction|"
                    r"Combate|Eagle FC|Hexagone|Oktagon|NFL|CFL|practice squad|Jets|49ers|draft)\b")
_RUMOUR = re.compile(r"\b(reportedly|rumou?red|speculat\w+|allegedly|could become|would become|may become|"
                     r"might become|if he|if she|unless)\b", re.I)
_PATTERNS = {
    "last_fight": re.compile(
        r"\b(last|final)\s+(fight|bout|match)\s+(of|on|in|under)\s+(his|her|the|a)\s+([\w-]+\s+){0,3}(contract|deal)\b|"
        r"\bfought\s+out\s+(his|her)\s+([\w-]+\s+){0,2}(contract|deal)\b|"
        r"\b(contract|deal)\s+(with\s+the\s+UFC\s+)?(had\s+)?(expired|ran\s+out|came\s+to\s+an\s+end)\b", re.I),
    "resigned": re.compile(
        r"\bre-sign(?:ed|s|ing)?\b|\bresigned\s+with\b|"
        r"\b(signed|inked|agreed(\s+to|\s+on)?)\s+(a\s+|an\s+)?(new|fresh)\s+([\w-]+\s+){0,4}(contract|deal|agreement)\b|"
        r"\bcontract\s+extension\b|\bextended\s+(his|her)\s+([\w-]+\s+){0,2}(contract|deal)\b|"
        r"\bsigned\s+an?\s+([\w-]+\s+){0,3}extension\b", re.I),
    "free_agent": re.compile(r"\b(became|become|becoming|is|was|now)\s+(an?\s+)?(unrestricted\s+)?free\s+agent\b|"
                             r"\bentered\s+free\s+agency\b|\bhis\s+free\s+agency\b|\bher\s+free\s+agency\b", re.I),
}
_MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE_PATTERNS = (
    (re.compile(_MONTH + r"\s+(\d{1,2}),?\s+(\d{4})"), "mdy"),
    (re.compile(r"(\d{1,2})\s+" + _MONTH + r",?\s+(\d{4})"), "dmy"),
    (re.compile(r"(?:early|mid|late|mid-)?\s*" + _MONTH + r"\s+(\d{4})"), "my"),
    (re.compile(r"\b(?:in|during|of)\s+(?:early\s+|mid-?|late\s+)?((?:19|20)\d{2})\b", re.I), "y"),
)
_MONTHS = {m.lower(): i for i, m in enumerate(_MONTH.strip("()").split("|"), start=1)}


def sentence_date(s: str) -> str | None:
    """First date the sentence gives (YYYY-MM-DD; a month or year alone -> its first day), else None."""
    best: tuple[int, str] | None = None
    for rx, kind in _DATE_PATTERNS:
        m = rx.search(s)
        if not m:
            continue
        try:
            if kind == "mdy":
                d = date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
            elif kind == "dmy":
                d = date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
            elif kind == "my":
                d = date(int(m.group(2)), _MONTHS[m.group(1).lower()], 1)
            else:
                d = date(int(m.group(1)), 1, 1)
        except (ValueError, KeyError):
            continue
        if best is None or m.start() < best[0]:
            best = (m.start(), d.isoformat())
    return best[1] if best else None


def sentence_key(s: str) -> str:
    """Normalised sentence (lower-case letters and digits) - identifies a sentence across copy-edits of spacing."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()[:300]


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])|\n+", text) if len(x.strip()) > 15]


def parse_contract_notes(wikitext: str) -> list[dict[str, Any]]:
    """UFC contract-status sentences of one article revision: ``[{kind, event_date, sentence, key}]``."""
    if not wikitext:
        return []
    text = W.strip_refs_and_comments(wikitext)
    out: dict[str, dict[str, Any]] = {}
    for sec in W.split_sections(text):
        path = " / ".join(sec.path)
        if re.search(r"record|references|external links|see also|filmography|personal life|bibliography", path, re.I):
            continue
        ufc_section = bool(_UFC.search(path))
        body = "\n".join(line for line in sec.body.split("\n")
                         if not line.lstrip().startswith(("{|", "|", "!", "{{", "}}", "*", "#", ":", "[[File", "[[Image")))
        try:
            prose = W.render_text(body.replace("\n", " \u00b6 "))
        except Exception:          # pragma: no cover - malformed markup
            continue
        for s in (x.strip(" \u00b6") for x in _sentences(prose.replace("\u00b6", "\n"))):
            if _OTHER.search(s) or _RUMOUR.search(s):
                continue
            if not (ufc_section or _UFC.search(s)):
                continue
            kind = classify(s)
            if kind:
                k = sentence_key(s)
                out.setdefault(k, {"kind": kind, "event_date": sentence_date(s), "sentence": s[:400], "key": k})
    return list(out.values())


_NOT_RESIGNED = re.compile(r"\b(not|never|n't)\s+(been\s+)?(re-?signed|renewed)\b|\bnot\s+to\s+re-?sign\b|"
                           r"\b(declined|refused)\s+to\s+re-?sign\b|\bwas\s+not\s+renewed\b|\bparted\s+ways\b", re.I)


def classify(s: str) -> str | None:
    """Kind of a contract sentence: a contract that ended without a new one ("fought out his contract and was not
    re-signed") is ``last_fight``; a real re-signing wins over a "last fight of his contract" in the same sentence
    ("... the last bout of his contract, and he re-signed with the UFC")."""
    hits = {k for k, rx in _PATTERNS.items() if rx.search(s)}
    if _NOT_RESIGNED.search(s):
        return "last_fight" if hits or re.search(r"contract|deal", s, re.I) else None
    for k in ("resigned", "free_agent", "last_fight"):
        if k in hits:
            return k
    return None


def _contains(notes: list[dict[str, Any]], target: dict[str, Any]) -> bool:
    """Does a revision's note list contain ``target`` (same sentence, or the same kind and date with mostly the
    same words - copy-edits do not move the date)?"""
    tw = set(target["key"].split())
    for n in notes:
        if n["key"] == target["key"]:
            return True
        if n["kind"] == target["kind"] and n["event_date"] == target["event_date"] and tw:
            if len(tw & set(n["key"].split())) / len(tw) >= 0.7:
                return True
    return False


# --------------------------------------------------------------------------- collector
def _active_fighters(since: str) -> list[dict]:
    return db.query(
        """SELECT w.fighter_id, w.wiki_title FROM wiki_titles w WHERE w.wiki_title IS NOT NULL AND w.fighter_id IN (
               SELECT fighter1_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?
               UNION SELECT fighter2_id FROM bouts b JOIN events e ON e.event_id=b.event_id WHERE e.date >= ?)
           ORDER BY w.fighter_id""", (since, since))


class _Budget(Exception):
    pass


PROBES = 20          # revisions read per request in the search (the API returns up to 50 revisions' text at once)


def first_revision_with(client, title: str, target: dict[str, Any], deadline: float,
                        not_before: str | None = None, index: list[tuple[str, int]] | None = None,
                        probes: int = PROBES) -> tuple[str, int] | None:
    """(timestamp, revid) of the first revision of ``title`` whose notes contain ``target``, or None when the newest
    listed revision does not contain it. A ``probes``-ary search over the revision history from ``not_before``: each
    request reads ``probes`` evenly spaced revisions and narrows the range by that factor, so ~400 revisions cost
    two requests (plus the revision list, which ``index`` can supply)."""
    if time.monotonic() > deadline:
        raise _Budget()
    idx = index if index is not None else client.revision_index(title, start_iso=not_before)
    if not idx:
        return None
    seen: dict[int, bool] = {}

    def read(positions: list[int]) -> None:
        need = [p for p in dict.fromkeys(positions) if p not in seen]
        if not need:
            return
        if time.monotonic() > deadline:
            raise _Budget()
        if hasattr(client, "revisions_by_ids"):
            revs = client.revisions_by_ids([idx[p][1] for p in need], batch=probes)
        else:
            revs = {idx[p][1]: client.revision_by_id(idx[p][1]) for p in need}
        for p in need:
            r = revs.get(idx[p][1])
            seen[p] = bool(r) and _contains(parse_contract_notes(r.get("wikitext") or ""), target)

    lo, hi = 0, len(idx) - 1          # invariant: idx[hi] contains the sentence; everything before lo does not

    def positions(lo: int, hi: int, k: int) -> list[int]:
        n = hi - lo
        return list(range(lo, hi)) if n < k else sorted({lo + (n * j) // k for j in range(k)})

    first_round = positions(lo, hi, probes - 1)
    read(first_round + [hi])          # the newest revision rides along with the first probes (one request)
    if not seen[hi]:
        return None
    while lo < hi:
        pos = first_round if first_round is not None else positions(lo, hi, probes)
        first_round = None
        read(pos)
        first = next((p for p in pos if seen[p]), None)
        if first is None:
            lo = pos[-1] + 1
        else:
            prev = [p for p in pos if p < first]
            hi, lo = first, (prev[-1] + 1 if prev else lo)
    return idx[lo]


def update(client=None, progress: Callable[[float, str], None] | None = None, max_minutes: float = 10.0,
           full: bool = False) -> dict[str, Any]:
    """Scan today's articles (stage 1), then date the sentences found (stage 2), within ``max_minutes``."""
    from .wikipedia import WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    client = client or WikipediaClient()
    deadline = time.monotonic() + max_minutes * 60
    fighters = _active_fighters(SCAN_SINCE)
    active = {r["fighter_id"] for r in _active_fighters((date.today() - timedelta(days=ACTIVE_DAYS)).isoformat())}
    state = {r["fighter_id"]: r for r in db.query("SELECT * FROM contract_state")}
    stale = (date.today() - timedelta(days=RESCAN_DAYS)).isoformat()
    todo = [r for r in fighters if full or r["fighter_id"] not in state
            or state[r["fighter_id"]]["parser_version"] != PARSER_VERSION
            or (r["fighter_id"] in active and (state[r["fighter_id"]]["checked_at"] or "") < stale)]
    # never-read articles first, then the re-reads (fixed order: resumable across runs)
    todo.sort(key=lambda r: (r["fighter_id"] in state, r["fighter_id"]))
    # stage 1: scan
    scanned = found = 0
    stopped = False
    by_title = defaultdict(list)
    for r in todo:
        by_title[r["wiki_title"]].append(r["fighter_id"])
    titles = list(by_title)
    from ..fight_week import _fetch

    for i in range(0, len(titles), SCAN_BATCH):
        if time.monotonic() > deadline:
            stopped = True
            break
        chunk = titles[i:i + SCAN_BATCH]
        try:
            texts = _fetch(client, chunk, 24 * 3600)
        except UFCPError as exc:
            log.warning("contract scan batch failed: %s", exc)
            continue
        with db.session() as conn:
            for t in chunk:
                r = texts.get(t)
                for f in by_title[t]:
                    notes = parse_contract_notes(r["wikitext"]) if r else []
                    old = {x["sentence_key"]: x for x in conn.execute(
                        "SELECT sentence_key, visible_from, revid FROM contract_notes WHERE fighter_id=?", (f,)).fetchall()}
                    conn.execute("DELETE FROM contract_notes WHERE fighter_id=?", (f,))
                    for n in notes:
                        o = old.get(n["key"])
                        conn.execute("INSERT INTO contract_notes(fighter_id, kind, event_date, sentence_key, sentence, "
                                     "visible_from, revid) VALUES (?,?,?,?,?,?,?)",
                                     (f, n["kind"], n["event_date"], n["key"], n["sentence"],
                                      o["visible_from"] if o else None, o["revid"] if o else None))
                    conn.execute("INSERT OR REPLACE INTO contract_state VALUES (?,?,?,?,?,?,?)",
                                 (f, t, (r or {}).get("revid"), PARSER_VERSION, date.today().isoformat(), len(notes),
                                  sum(1 for n in notes if old.get(n["key"]) and old[n["key"]]["visible_from"])))
                    scanned += 1
                    found += len(notes)
        progress(0.6 * (i + len(chunk)) / max(1, len(titles)), f"Contract status: scanned {scanned}/{len(todo)} articles")
    # stage 2: date the undated sentences (oldest event first: they matter for the most cutoffs)
    dated = missing = 0
    if not stopped:
        und = db.query("""SELECT n.fighter_id, n.kind, n.event_date, n.sentence_key, n.sentence, s.wiki_title
                          FROM contract_notes n JOIN contract_state s ON s.fighter_id = n.fighter_id
                          WHERE n.visible_from IS NULL ORDER BY n.fighter_id, COALESCE(n.event_date, '0000')""")
        # one revision list per article, from the earliest date any of its sentences needs (shared by its sentences)
        # Revisions before INDEX_FLOOR are never listed: the features start in 2017 and look back one year, so a
        # sentence already there earlier is dated to the first listed revision (later than the truth: safe) and
        # behaves the same for every cutoff the features use. This keeps old, long article histories cheap.
        def not_before(n: dict) -> str:
            nb = (date.fromisoformat(n["event_date"]) - timedelta(days=31)).isoformat() if n["event_date"] else INDEX_FLOOR
            return max(nb, INDEX_FLOOR)

        start_of: dict[str, str | None] = {}
        for n in und:
            nb = not_before(n)
            t = n["wiki_title"]
            start_of[t] = min(nb, start_of.get(t, nb))
        indexes: dict[str, list] = {}
        for j, n in enumerate(und):
            target = {"kind": n["kind"], "event_date": n["event_date"], "key": n["sentence_key"]}
            nb = not_before(n)
            try:
                t = n["wiki_title"]
                if t not in indexes:
                    if time.monotonic() > deadline:
                        raise _Budget()
                    indexes[t] = client.revision_index(t, start_iso=start_of[t])
                idx = [x for x in indexes[t] if nb is None or x[0][:10] >= nb]
                hit = first_revision_with(client, t, target, deadline, not_before=nb, index=idx)
            except _Budget:
                stopped = True
                break
            except UFCPError as exc:
                log.warning("contract dating failed for %s: %s", n["wiki_title"], exc)
                continue
            with db.session() as conn:
                if hit:
                    conn.execute("UPDATE contract_notes SET visible_from=?, revid=? WHERE fighter_id=? AND sentence_key=?",
                                 (hit[0], hit[1], n["fighter_id"], n["sentence_key"]))
                    dated += 1
                else:
                    # not found in the listed history (rewritten since): use today's revision as a safe upper bound
                    conn.execute("UPDATE contract_notes SET visible_from=?, revid=NULL WHERE fighter_id=? AND sentence_key=?",
                                 (db.utcnow_iso(), n["fighter_id"], n["sentence_key"]))
                    missing += 1
            progress(0.6 + 0.4 * (j + 1) / max(1, len(und)), f"Contract status: dated {dated + missing}/{len(und)} sentences")
    cov = coverage()
    from . import base as S
    from .wikipedia import INFO

    note = (f"contract status: {cov['scanned']} articles scanned, {cov['fighters_with_notes']} with a UFC contract "
            f"sentence ({cov['notes']} sentences, {cov['dated']} dated); this run scanned {scanned}, dated {dated}"
            + (" (time budget reached; resumes next update)" if stopped else ""))
    progress(1.0, note)
    S.ensure_registered(INFO)
    return {"scanned": scanned, "found": found, "dated": dated, "undatable": missing, "stopped_early": stopped,
            "to_scan": len(todo), "coverage": cov}


def coverage() -> dict[str, int]:
    try:
        r = db.query("""SELECT (SELECT COUNT(*) FROM contract_state) scanned,
                               (SELECT COUNT(DISTINCT fighter_id) FROM contract_notes) fighters_with_notes,
                               (SELECT COUNT(*) FROM contract_notes) notes,
                               (SELECT COUNT(*) FROM contract_notes WHERE visible_from IS NOT NULL) dated""")[0]
    except Exception:
        return {"scanned": 0, "fighters_with_notes": 0, "notes": 0, "dated": 0}
    return {k: int(r[k] or 0) for k in ("scanned", "fighters_with_notes", "notes", "dated")}


# --------------------------------------------------------------------------- point-in-time lookups
class ContractStatus:
    """``at(f, cutoff, last_bout_date)`` -> (last_fight_on_contract, re_signed_last_year, free_agent) as 0/1.

    Only sentences whose first revision predates the cutoff count. A "last fight" or "free agent" sentence counts
    when its date (or, undated, its first revision) is no earlier than 30 days before the fighter's last bout and
    no later re-signing is visible; "re-signed" when its date is within the 365 days before the cutoff. Fighters
    without a stored sentence get 0 (never NaN: which fighters have an article depends on later fame).

    NaN before ``START`` and when no article was ever scanned: the scan covers fighters with a UFC bout since
    ``SCAN_SINCE``, so for earlier cutoffs whether a fighter was scanned would depend on whether he fought again
    (future information); from ``START`` on, every fighter of a 3-year candidate pool is in the scanned set."""

    WINDOW_DAYS = 365
    START = "2017-01-01"            # SCAN_SINCE + 3 years

    def __init__(self) -> None:
        self.notes: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        try:
            rows = db.query("SELECT fighter_id, kind, event_date, visible_from FROM contract_notes "
                            "WHERE visible_from IS NOT NULL")
            self.scanned = db.query("SELECT COUNT(*) n FROM contract_state")[0]["n"] > 0
        except Exception:
            rows, self.scanned = [], False
        for r in rows:
            vis = r["visible_from"][:10]
            when = min(r["event_date"] or vis, vis)
            self.notes[r["fighter_id"]].append((r["visible_from"], when, r["kind"]))
        for v in self.notes.values():
            v.sort()
        self.n = sum(len(v) for v in self.notes.values())

    def known(self, cutoff: str) -> bool:
        return self.scanned and cutoff >= self.START

    def at(self, f: str, cutoff: str, last_bout_date: str | None) -> tuple[float, float, float]:
        if not self.known(cutoff):
            return math.nan, math.nan, math.nan
        ns = self.notes.get(f)
        if not ns:
            return 0.0, 0.0, 0.0
        vis = [x for x in ns[:bisect.bisect_left(ns, (cutoff,))] if x[0][:10] < cutoff]
        if not vis:
            return 0.0, 0.0, 0.0
        last_res = max((w for _, w, k in vis if k == "resigned"), default="")
        lb = (date.fromisoformat(last_bout_date[:10]) - timedelta(days=30)).isoformat() if last_bout_date else ""
        lo = (date.fromisoformat(cutoff) - timedelta(days=self.WINDOW_DAYS)).isoformat()
        last_fight = any(k == "last_fight" and w >= lb and w > last_res and w >= lo for _, w, k in vis)
        free = any(k == "free_agent" and w >= lb and w > last_res and w >= lo for _, w, k in vis)
        res = any(k == "resigned" and w >= lo for _, w, k in vis)
        return float(last_fight), float(res and not (last_fight or free)), float(free)


__all__ = ["parse_contract_notes", "sentence_date", "update", "coverage", "ContractStatus", "first_revision_with"]
