"""Point-in-time state of numbered-event Wikipedia articles ("UFC 300" ...) - the rumour/report signal.

Before a main event is officially confirmed, media reports ("X vs Y targeted for UFC 300", "X is expected to
defend against Y") are usually recorded in the event's Wikipedia article. Its *revision history* tells exactly
what was public on any past date, so the signal can be backtested without look-ahead:

* for every numbered event and every horizon h, take the latest revision published before (event date - h);
* parse it: the main event if the article already states one (official card or "expected to headline" prose),
  the other announced bouts (those fighters are booked on this card, so they will not headline), and every
  fighter linked in the article (reported / rumoured participants).

Rows are stored in ``event_article_state`` keyed by (event_id, horizon). Live predictions use horizon 0 = the
current article.

Fight Nights are covered too: their articles are renamed once the headliners are known ("UFC Fight Night 250" ->
"UFC Fight Night: X vs. Y"), but a page move keeps the full revision history under the final title, so the
history of the final title still shows exactly what the article said before each cutoff. Titles are resolved
from the event name (redirects followed) and remembered in ``event_wiki_titles``.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .. import db
from ..errors import UFCPError
from ..ingest import normalize as N
from ..logging_setup import get_logger
from . import wiki_parsers as P

log = get_logger("sources.wiki_event_history")

# bump when parse_state / _state_columns change: stored rows are then re-parsed from their cached revisions
PARSER_VERSION = "3"


def ensure_table() -> None:
    """The ``event_article_state`` table is part of db.SCHEMA (created by db.init_db)."""
    db.init_db()


_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
# word-bounded, so fighters such as "Mickaël Lebout" (bout), "Brandon Foxworth" (fox) or "Tristan Arenal" (arena)
# are not dropped as if they were venues / broadcasters
_SKIP = re.compile(r"^(file|image|category|template|wikipedia|help|wikt|wiktionary):|^list of |\bufc\b|ultimate fighting|"
                   r"championship|weight\b|\(mma\)|\barena\b|\bcent(?:er|re)\b|\bstadium\b|\bgarden\b|las vegas|nevada|"
                   r"\bespn|\bfox\b|paramount|pay-per-view|\btitle\b|\bbouts?\b|\bevents?\b|\bseason\b|\bseries\b|\d{4}", re.I)


def linked_names(wikitext: str) -> list[str]:
    """Display names of person-like wikilinks (venues, divisions, events, broadcasters filtered out)."""
    text = P.strip_refs_and_comments(wikitext or "")
    out = []
    for m in _LINK.finditer(text):
        target = m.group(1).strip()
        shown = (m.group(2) or target).strip()
        if _SKIP.search(target) or len(shown.split()) > 4 or not re.search(r"[A-Za-z]", shown):
            continue
        out.append(shown)
    return out


# --------------------------------------------------------------------------- which bout does the article call the main?
# A card listed in an article is NOT evidence of the main event by itself: before the headliner is booked the
# first {{MMAevent bout}} is simply whichever bout an editor put first (UFC 300, Jan/Feb 2024: Zhang-Yan was listed
# first for weeks; Pereira-Hill was added as main event later). The main event counts as *stated* only when
# (a) the article name carries it ("UFC 299: O'Malley vs. Vera 2", infobox or bold lead), or
# (b) a present-tense sentence says the bout will headline / be the main event (not "co-main", not cancelled).
_INFOBOX_NAME = re.compile(r"^\s*\|\s*name\s*=\s*(?P<v>[^\n|]+)", re.I | re.M)
_BOLD_TITLE = re.compile(r"'''+\s*(?P<v>UFC[^'\n]*?\bvs\.?[^'\n]*?)\s*'''")
_TITLE_VS = re.compile(r":\s*(?P<a>.+?)\s+vs\.?\s+(?P<b>.+?)\s*$", re.I)
_HEADLINE_WORD = re.compile(r"(?<![\w-])(?:headline[rs]?|headlining|main[- ]event)\b", re.I)
_CO_MAIN = re.compile(r"\bco[- ]?(?:main|headlin)", re.I)
_NOT_CURRENT = re.compile(
    r"\b(?:was|were|had\s+(?:\w+\s+)?been)\s+(?:\w+\s+)?(?:expected|scheduled|set|slated|planned|targeted|booked|linked)\b|"
    r"\b(?:cancel\w*|scrapped|withdr[ae]w\w*|pulled out|replac\w+|postpon\w+|reschedul\w+|originally|initially|"
    r"instead)\b", re.I)


def _title_pair(text: str) -> tuple[str, str] | None:
    """Surnames from the event name of this revision ("UFC 299: O'Malley vs. Vera 2" -> ("O'Malley", "Vera"))."""
    vals = []
    box = re.search(r"\{\{\s*Infobox", text, re.I)
    if box:
        m = _INFOBOX_NAME.search(text, box.end())
        if m:
            vals.append(m.group("v"))
    m = _BOLD_TITLE.search(text)
    if m:
        vals.append(m.group("v"))
    for v in vals:
        mm = _TITLE_VS.search(P.render_text(v))
        if mm:
            b = re.sub(r"\s+(?:\d+|ii|iii|iv)$", "", mm.group("b").strip(), flags=re.I)
            if mm.group("a").strip() and b:
                return mm.group("a").strip(), b
    return None


def _contains(name: str, side: str) -> bool:
    """``side`` (a surname as written in an event name) is a contiguous token run of ``name``."""
    nt, st = N.normalize_name(name).split(), N.normalize_name(side).split()
    return bool(st) and any(nt[i:i + len(st)] == st for i in range(len(nt) - len(st) + 1))


def _matches_title(b: dict, pair: tuple[str, str]) -> bool:
    f1, f2 = b["fighter1_name"], b["fighter2_name"]
    return (_contains(f1, pair[0]) and _contains(f2, pair[1])) or (_contains(f1, pair[1]) and _contains(f2, pair[0]))


def _headline_sentences(text: str) -> list[str]:
    """Normalised plain text of current-tense sentences that call a bout the headliner / main event."""
    out = []
    for line in text.split("\n"):
        if not _HEADLINE_WORD.search(line):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z\['])", line):
            plain = P.render_text(sent)
            if not _HEADLINE_WORD.search(plain) or _CO_MAIN.search(plain) or _NOT_CURRENT.search(plain):
                continue
            out.append(f" {N.normalize_name(plain)} ")
    return out


def _in_sentence(name: str, sent: str) -> bool:
    key = N.normalize_name(name)
    if not key:
        return False
    last = key.split()[-1]
    return f" {key} " in sent or (len(last) >= 3 and f" {last} " in sent)


def _stated_main(bouts: list[dict], text: str) -> tuple[dict | None, str | None]:
    live = [b for b in bouts if not b.get("is_tba")]
    pair = _title_pair(text)
    if pair:
        hit = next((b for b in live if _matches_title(b, pair)), None)
        if hit is not None:
            return hit, "title"
    sents = _headline_sentences(text)
    for b in live:
        if any(_in_sentence(b["fighter1_name"], s) and _in_sentence(b["fighter2_name"], s) for s in sents):
            return b, "prose"
    return None, None


def parse_state(wikitext: str) -> dict[str, Any]:
    """{main: (name1, name2) | None, main_source: 'title' | 'prose' | None, card: [names], mentioned: [names],
    implicit_main: (name1, name2) | None}

    ``main`` is set only when the revision *states* the main event (see ``_stated_main``). Otherwise the first
    listed card bout is reported as ``implicit_main`` and is kept out of ``card`` (it may well become the main
    event, so its fighters must not be excluded from headlining); all other announced bouts are ``card``.
    """
    text = P.strip_refs_and_comments(wikitext or "")
    try:
        bouts = P.parse_event_card(wikitext)
    except Exception as exc:     # a broken historical revision must not stop the backfill
        log.debug("card parse failed: %s", exc)
        bouts = []
    main, source = _stated_main(bouts, text)
    implicit = None
    if main is None:
        first = next((b for b in bouts if b.get("is_main_event")), None)
        if first is not None and first.get("section") not in ("background", "announced") and not first.get("is_tba"):
            implicit = first
    skip = {id(main), id(implicit)}
    # a bout the card parser built from a Background "headline" sentence that is not a current statement
    # ("was expected to headline", "co-main event") is not a booking of this card either
    skip |= {id(b) for b in bouts if b.get("section") == "background" and b is not main}
    card = [n for b in bouts if id(b) not in skip and not b.get("is_tba")
            for n in (b["fighter1_name"], b["fighter2_name"])]
    return {"main": (main["fighter1_name"], main["fighter2_name"]) if main else None,
            "main_source": source, "card": card, "mentioned": linked_names(wikitext),
            "implicit_main": (implicit["fighter1_name"], implicit["fighter2_name"]) if implicit else None}


def _resolve(index, names, on_date):
    ids = []
    for n in names:
        r = index.resolve(n, on_date=on_date)
        if r.fighter_id and r.fighter_id not in ids:
            ids.append(r.fighter_id)
    return ids


def _state_columns(index, wikitext: str, cutoff: str) -> dict[str, Any]:
    """Parsed + resolved columns of one revision. An unconfirmed first-listed bout is stored with
    ``main_source='implicit'`` (kept for analysis; ``load_states`` does not treat it as the main event)."""
    st = parse_state(wikitext)
    out: dict[str, Any] = {"main_f1": None, "main_f2": None, "main_source": None}
    pair, source = (st["main"], st["main_source"]) if st["main"] else (st["implicit_main"], "implicit")
    if pair:
        m = _resolve(index, list(pair), cutoff)
        if len(m) == 2:
            out.update(main_f1=m[0], main_f2=m[1], main_source=source)
    out["card_ids"] = json.dumps(_resolve(index, st["card"], cutoff))
    out["mentioned_ids"] = json.dumps(_resolve(index, st["mentioned"], cutoff))
    return out


def _revision_before(client, title: str, cutoff: str) -> dict | None:
    """Revision (with content) live just before ``cutoff`` (YYYY-MM-DD, exclusive)."""
    as_of = (datetime.fromisoformat(cutoff) - timedelta(days=1)).date().isoformat() + "T23:59:59Z"
    return client.revision_as_of(title, as_of)


def _fight_night_titles(client, events: list[dict]) -> dict[str, str]:
    """{event_id: Wikipedia title} for Fight Nights without a stored title (resolved by name; cached)."""
    with db.session() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS event_wiki_titles (event_id TEXT PRIMARY KEY, title TEXT, checked_at TEXT)")
    known = {r["event_id"]: r["title"] for r in db.query("SELECT event_id, title FROM event_wiki_titles")}
    todo = [e for e in events if e["event_id"] not in known and e["name"]]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        try:
            res = client.resolve_titles([e["name"] for e in chunk])
        except UFCPError as exc:
            log.warning("Fight Night title resolution failed: %s", exc)
            break
        rows = []
        for e in chunk:
            hit = res.get(e["name"])
            title = hit["title"] if hit else None
            # only the event's own article (not "List of UFC events" or a fighter page a name redirected to)
            if title and not re.search(r"\b(UFC|Fight Night)\b", title):
                title = None
            rows.append((e["event_id"], title, db.utcnow_iso()))
            known[e["event_id"]] = title
        with db.session() as conn:
            conn.executemany("INSERT OR REPLACE INTO event_wiki_titles(event_id, title, checked_at) VALUES (?,?,?)", rows)
    return {k: v for k, v in known.items() if v}


def backfill(horizons: tuple[int, ...], client=None, progress: Callable[[float, str], None] | None = None,
             since: str = "2008-01-01", include_live: bool = True, max_events: int | None = None,
             max_minutes: float = 45.0) -> dict[str, Any]:
    """Fetch the article state of every numbered event and Fight Night (completed since ``since`` + scheduled)
    for each horizon. Fight Night history is new and large, so each run stops after ``max_minutes``."""
    import time as _time
    from ..ingest.pipeline import load_index
    from .wikipedia import WikipediaClient

    ensure_table()
    client = client or WikipediaClient()
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    if db.get_meta("article_parser_version") != PARSER_VERSION:
        res = reparse()
        if res["missing_revids"]:   # revisions no longer cached: drop those rows so they are fetched again below
            with db.session() as conn:
                conn.executemany("DELETE FROM event_article_state WHERE revid=?",
                                 [(r,) for r in res["missing_revids"]])
        db.set_meta("article_parser_version", PARSER_VERSION)
        log.info("event article states re-parsed with parser v%s: %s", PARSER_VERSION, res)
    index = load_index()
    events = db.query("SELECT event_id, name, date, event_number, event_type, status, wiki_title FROM events "
                      "WHERE (event_number IS NOT NULL OR event_type IN ('fight_night', 'tuf_finale')) AND date >= ? "
                      "AND status IN ('completed','scheduled') ORDER BY date", (since,))
    fn = [e for e in events if e["event_number"] is None and not e["wiki_title"]]
    fn_titles = _fight_night_titles(client, fn) if fn else {}
    events = [e for e in events if e["event_number"] is not None or e["wiki_title"] or e["event_id"] in fn_titles]
    done = {(r["event_id"], r["horizon"]) for r in db.query("SELECT event_id, horizon FROM event_article_state")}
    todo = []
    today = datetime.now(timezone.utc).date()
    for e in events:
        hs = [h for h in horizons if e["status"] == "completed"]
        if include_live and e["status"] == "scheduled":
            hs = [0]
        for h in hs:
            cutoff = (datetime.fromisoformat(e["date"]).date() - timedelta(days=h)) if h else today + timedelta(days=1)
            if (e["event_id"], h) in done and h != 0:
                continue
            todo.append((e, h, cutoff.isoformat()))
    if max_events:
        todo = todo[:max_events * len(horizons)]
    # 1) revision ids (one revision-index walk per title covers all horizons)
    by_title: dict[str, list] = {}
    for e, h, cutoff in todo:
        title = e["wiki_title"] or fn_titles.get(e["event_id"]) or f"UFC {e['event_number']}"
        by_title.setdefault(title, []).append((e, h, cutoff))
    picks: list[tuple[dict, int, str, str, int | None, str | None]] = []
    direct: dict[int, dict] = {}       # contents already fetched by _revision_before
    failures = 0
    titles = list(by_title.items())
    t0 = _time.monotonic()
    for i, (title, items) in enumerate(titles):
        if _time.monotonic() - t0 > max_minutes * 60:
            log.warning("event article history: time budget reached after %d/%d titles; the rest next run", i, len(titles))
            break
        if i % 10 == 0:
            progress(0.6 * i / max(1, len(titles)), f"Event article history {i}/{len(titles)}: {title}")
        last_cut = max(c for _, _, c in items)
        first_cut = min(c for _, _, c in items)
        start = (datetime.fromisoformat(first_cut) - timedelta(days=400)).date().isoformat()
        try:
            revs = client.revision_index(title, start_iso=start, end_iso=last_cut, max_requests=6)
        except UFCPError as exc:
            failures += 1
            log.warning("revision index for %s failed: %s", title, exc)
            continue
        truncated = bool(getattr(client, "last_index_truncated", False))
        for e, h, cutoff in items:
            if truncated and revs and cutoff > revs[-1][0]:
                # the index stopped early: revisions between its last entry and the cutoff are unknown, so the
                # last listed one may be months stale - ask for the revision live at the cutoff directly
                try:
                    rev = _revision_before(client, title, cutoff)
                except UFCPError as exc:
                    failures += 1
                    log.warning("revision of %s before %s failed: %s", title, cutoff, exc)
                    continue
                if rev is None:
                    continue
                direct[int(rev["revid"])] = rev
                picks.append((e, h, cutoff, title, int(rev["revid"]), rev.get("timestamp")))
                continue
            before = [r for r in revs if r[0] < cutoff]
            if before:
                picks.append((e, h, cutoff, title, before[-1][1], before[-1][0]))
            else:
                picks.append((e, h, cutoff, title, None, None))
    # 2) contents in batches
    ids = sorted({p[4] for p in picks if p[4] and int(p[4]) not in direct})
    contents: dict[int, dict] = dict(direct)
    for j in range(0, len(ids), 10):
        progress(0.6 + 0.35 * j / max(1, len(ids)), f"Article revisions {j}/{len(ids)}")
        try:
            contents.update(client.revisions_by_ids(ids[j:j + 10], batch=10))
        except UFCPError as exc:
            failures += 1
            log.warning("revision batch failed: %s", exc)
    # 3) parse + store
    rows = []
    for e, h, cutoff, title, revid, ts in picks:
        base = {"event_id": e["event_id"], "horizon": h, "cutoff": cutoff, "title": title, "revid": revid,
                "rev_timestamp": ts, "main_f1": None, "main_f2": None, "main_source": None, "card_ids": "[]",
                "mentioned_ids": "[]", "retrieved_at": db.utcnow_iso()}
        if revid is None:
            rows.append(base)
            continue
        rev = contents.get(int(revid))
        if rev is None:
            continue          # fetch failed: retry next time
        base.update(_state_columns(index, rev.get("wikitext") or "", cutoff))
        rows.append(base)
    with db.session() as conn:
        db.upsert_many(conn, "event_article_state", rows, ["event_id", "horizon"])
    n = db.query("SELECT COUNT(*) n, SUM(revid IS NOT NULL) art, "
                 "SUM(main_f1 IS NOT NULL AND COALESCE(main_source, '') != 'implicit') main FROM event_article_state")[0]
    progress(1.0, f"Event article states: {n}")
    return {"stored": len(rows), "failures": failures, **n}


def load_states() -> dict[tuple[str, int], dict[str, Any]]:
    ensure_table()
    out = {}
    for r in db.query("SELECT * FROM event_article_state"):
        pair = (r["main_f1"], r["main_f2"]) if r["main_f1"] and r["main_f2"] else None
        implicit = r["main_source"] == "implicit"
        out[(r["event_id"], r["horizon"])] = {
            "article": r["revid"] is not None,
            "main": None if implicit else pair,
            "implicit_main": pair if implicit else None,
            "main_source": r["main_source"],
            "card": set(json.loads(r["card_ids"] or "[]")),
            "mentioned": set(json.loads(r["mentioned_ids"] or "[]")),
        }
    return out


# --------------------------------------------------------------------------- maintenance / audit
def cached_revision_texts(revids: set[int] | None = None) -> dict[int, str]:
    """Wikitext of revisions already in the HTTP cache (``revids=`` batch responses), without any request."""
    import sqlite3
    import zlib

    from ..config import get_settings

    path = get_settings().cache_db_path
    out: dict[int, str] = {}
    if not path.exists():
        return out
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT content FROM http_cache WHERE url LIKE '%prop=revisions%' "
                           "AND url LIKE '%rvprop=ids%7Ctimestamp%7Ccontent%'").fetchall()
    finally:
        con.close()
    for (blob,) in rows:
        try:
            data = json.loads(zlib.decompress(blob))
        except (zlib.error, ValueError, TypeError):
            continue
        for page in (data.get("query") or {}).get("pages") or []:
            for rev in page.get("revisions") or []:
                rid = rev.get("revid")
                slots = rev.get("slots") or {}
                text = slots["main"].get("content") if "main" in slots else rev.get("content")
                if rid is not None and text is not None and (revids is None or int(rid) in revids):
                    out[int(rid)] = text
    return out


def reparse(texts: dict[int, str] | None = None) -> dict[str, int]:
    """Re-parse the stored rows from their (immutable, cached) revisions with the current parser + resolver.

    No network: texts come from the HTTP cache unless given. Rows whose revision is not cached are left as they
    are and counted in ``missing`` (delete those rows and run ``backfill`` again to refetch them)."""
    from ..ingest.pipeline import load_index

    ensure_table()
    rows = db.query("SELECT event_id, horizon, cutoff, revid FROM event_article_state WHERE revid IS NOT NULL")
    texts = texts if texts is not None else cached_revision_texts({int(r["revid"]) for r in rows})
    index = load_index()
    updates, missing, missing_ids = [], 0, set()
    for r in rows:
        text = texts.get(int(r["revid"]))
        if text is None:
            missing += 1
            missing_ids.add(int(r["revid"]))
            continue
        updates.append({"event_id": r["event_id"], "horizon": r["horizon"],
                        **_state_columns(index, text, r["cutoff"])})
    with db.session() as conn:
        conn.executemany("UPDATE event_article_state SET main_f1=:main_f1, main_f2=:main_f2, main_source=:main_source, "
                         "card_ids=:card_ids, mentioned_ids=:mentioned_ids WHERE event_id=:event_id AND horizon=:horizon",
                         updates)
    return {"rows": len(rows), "reparsed": len(updates), "missing": missing, "missing_revids": sorted(missing_ids)}


def audit() -> dict[str, Any]:
    """Quality of the stored article states against the actual results (completed events, bout_order 0 = main).

    Per horizon: share of numbered events with an article / a stated main event; accuracy of the stated (and of
    the implicit first-listed) main event; actual headliners wrongly placed in ``card`` (they would be excluded
    from headlining); and, when no main is stated, how often an actual headliner is mentioned."""
    ensure_table()
    rows = db.query(
        """SELECT s.event_id, s.horizon, s.revid, s.main_f1, s.main_f2, s.main_source, s.card_ids, s.mentioned_ids,
                  e.name, b.fighter1_id a1, b.fighter2_id a2
           FROM event_article_state s JOIN events e ON e.event_id = s.event_id
           JOIN bouts b ON b.event_id = s.event_id AND b.bout_order = 0
           WHERE e.status = 'completed' AND s.horizon > 0""")
    per: dict[int, dict[str, Any]] = {}
    for r in rows:
        d = per.setdefault(r["horizon"], {"events": 0, "article": 0, "stated": 0, "stated_correct": 0,
                                         "implicit": 0, "implicit_correct": 0, "headliner_in_card": 0,
                                         "no_main_with_article": 0, "no_main_headliner_mentioned": 0,
                                         "by_source": {}, "mismatches": [], "card_conflicts": []})
        d["events"] += 1
        if r["revid"] is None:
            continue
        d["article"] += 1
        actual = {r["a1"], r["a2"]}
        pair = {r["main_f1"], r["main_f2"]} if r["main_f1"] and r["main_f2"] else None
        card = set(json.loads(r["card_ids"] or "[]"))
        mentioned = set(json.loads(r["mentioned_ids"] or "[]"))
        if actual & card:
            d["headliner_in_card"] += 1
            d["card_conflicts"].append(r["name"])
        if pair and r["main_source"] == "implicit":
            d["implicit"] += 1
            d["implicit_correct"] += pair == actual
        elif pair:
            src = d["by_source"].setdefault(r["main_source"] or "?", [0, 0])
            src[0] += 1
            src[1] += pair == actual
            d["stated"] += 1
            d["stated_correct"] += pair == actual
            if pair != actual:
                d["mismatches"].append((r["name"], r["main_source"]))
        if not pair or r["main_source"] == "implicit":
            d["no_main_with_article"] += 1
            d["no_main_headliner_mentioned"] += bool(actual & mentioned)
    return dict(sorted(per.items()))
