"""Fight-night bonus awards from Wikipedia's UFC event articles (Fight of the Night, Performance of the Night).

Every UFC event article ends with a "Bonus awards" section:

    ==Bonus awards==
    The following fighters received $50,000 bonuses.<ref>...</ref>
    *'''Fight of the Night: Max Holloway vs. Calvin Kattar'''
    *'''Performance of the Night: Li Jingliang''' and '''Alessio Di Chirico'''

Until February 2014 the UFC gave Knockout of the Night and Submission of the Night instead of Performance of the
Night; both are stored as ``potn`` (``label`` keeps the original wording). ``parse_bonuses`` turns the section into
awards matched to the event's bouts: names are looked up among the fighters of that card only (full name, a surname
unique on the card, the linked article of the fighter, or a close spelling of a card name), so a fighter mentioned
in passing is never credited. A name that matches nobody on the card is skipped and counted, never guessed.

``build`` keeps two tables up to date (db.SCHEMA):

* ``bonus_awards(event_id, bout_id, fighter_id, award, label, event_date, source)`` - one row per Fight of the Night
  bout (``fighter_id`` NULL) and per Performance of the Night fighter;
* ``bonus_state(title, event_id, event_date, revid, parser_version, checked_at, has_section, fotn, potn, unmatched,
  unmatched_names)`` - what each article gave, so re-runs only read the articles that can still change.

It reuses the fight-week machinery (``fight_week._match_events`` / ``_fetch`` / ``_event_cards`` / ``Card``) and the
cached, rate-limited Wikipedia client: 20 articles per request, completed events only, re-read while they ended in
the last ``RECHECK_DAYS`` days (bonuses are announced on fight night; the article can be corrected later) or when
the parser changes. A first build reads ~40 requests; a daily run one or two.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable

from . import db
from .ingest import normalize as N
from .logging_setup import get_logger

log = get_logger("bonuses")

PARSER_VERSION = "1"
RECHECK_DAYS = 21
AWARDS = ("fotn", "potn")

_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
_LABEL = re.compile(r"\b(fight|performance|knockout|submission|ko|sub)s?\s+of\s+the\s+night(?:\s+(?:bonus(?:es)?|awards?|honou?rs))?"
                    r"\s*(?:\(\s*[^)]*\))?\s*[:\-–—]\s*", re.I)
_AWARD_OF = {"fight": "fotn", "performance": "potn", "knockout": "potn", "ko": "potn", "submission": "potn",
             "sub": "potn"}
_LABEL_TEXT = {"fight": "Fight of the Night", "performance": "Performance of the Night",
               "knockout": "Knockout of the Night", "ko": "Knockout of the Night",
               "submission": "Submission of the Night", "sub": "Submission of the Night"}
_SPLIT = re.compile(r"\s+vs?\.?\s+|\s*,\s*|\s+and\s+|\s*&\s*|\s*;\s*|\s+/\s+|\s+with\s+", re.I)
_NOISE = re.compile(r"\([^)]*\)|\[[^\]]*\]|\$\s?[\d,.]+(?:\s*(?:each|bonus(?:es)?|apiece))?|\bx\s?\d\b|"
                    r"\b(?:each|apiece|both|bonus(?:es)?|received|earned|awarded)\b", re.I)
_NONE = re.compile(r"^(?:none\b|n/?a\b|not\b|no\b|tba\b|tbd\b|-|–|withheld|vacant)", re.I)
_PARTICLES = {"de", "da", "das", "do", "dos", "du", "van", "der", "den", "von", "le", "la", "del", "della", "di", "bin",
              "al", "el", "e", "y", "st", "jr", "sr", "ii", "iii"}


def _looks_like_name(chunk: str) -> bool:
    """1-6 words, each capitalised (or a name particle): a fighter's name rather than a remark."""
    words = [w for w in re.split(r"[\s\-]+", chunk.strip()) if w]
    if not 1 <= len(words) <= 6:
        return False
    return all(w[:1].isupper() or w[:1].isdigit() or w.lower().strip(".'") in _PARTICLES for w in words)


def ensure_tables() -> None:
    """``bonus_awards`` and ``bonus_state`` are part of db.SCHEMA."""
    db.init_db()


# --------------------------------------------------------------------------- parsing
def bonus_section(wikitext: str) -> str | None:
    """Raw wikitext of the article's bonus section ("Bonus awards", "Bonuses", ...), None when it has none."""
    lines = (wikitext or "").split("\n")
    out: list[str] | None = None
    level = 0
    for line in lines:
        m = _HEADING.match(line.strip()) if line.strip().startswith("=") else None
        if m:
            if out is not None and len(m.group(1)) <= level:
                break
            if out is None and re.search(r"\bbonus", m.group(2), re.I):
                out, level = [], len(m.group(1))
                continue
        if out is not None:
            out.append(line)
    return None if out is None else "\n".join(out)


def _lines(section: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """(plain text, [(link target, link text)]) per line of the section (references and comments removed)."""
    import mwparserfromhell

    from .sources import wiki_parsers as P

    text = P.strip_refs_and_comments(section)
    out = []
    for raw in text.split("\n"):
        if not raw.strip() or raw.strip().startswith(("{|", "|", "!")):
            continue
        code = mwparserfromhell.parse(raw)
        links = [(str(l.title).strip(), P.render_text(l.text) if l.text is not None else str(l.title).strip())
                 for l in code.filter_wikilinks()]
        out.append((P.render_text(code), links))
    return out


def _segments(text: str) -> list[tuple[str, str, str]]:
    """(award, label as written, names text) for every award label in a line ("Fight of the Night: A vs. B")."""
    ms = list(_LABEL.finditer(text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        key = m.group(1).lower()
        seg = text[m.end():end]
        out.append((_AWARD_OF[key], _LABEL_TEXT[key], seg))
    return out


class _Matcher:
    """Fighters of one card, found by name in a short text (fight_week.Card), else by linked article or a close
    spelling of a card name."""

    def __init__(self, card: dict[str, Any], wiki_titles: dict[str, str] | None = None):
        from .fight_week import Card

        self.card = Card(card["fighters"])
        self.names = [(f, N.normalize_name(n)) for f, n in card["fighters"] if f and n]
        on_card = {f for f, _ in self.names}
        self.by_title = {N.normalize_name(_strip_disambig(t)): f for f, t in (wiki_titles or {}).items()
                         if f in on_card and t}

    def find(self, chunk: str, links: list[tuple[str, str]]) -> list[str]:
        hits = [h[2] for h in self.card.find(chunk)]
        if hits:
            return list(dict.fromkeys(hits))
        key = N.normalize_name(chunk)
        if not key:
            return []
        for target, txt in links:        # the article the name links to
            if N.normalize_name(txt) == key:
                f = self.by_title.get(N.normalize_name(_strip_disambig(target)))
                if f:
                    return [f]
                k2 = N.normalize_name(_strip_disambig(target))
                same = [f for f, n in self.names if n == k2]
                if len(set(same)) == 1:
                    return same[:1]
        from rapidfuzz import fuzz

        toks = key.split()

        def unique(fs: list[str]) -> list[str]:
            return fs[:1] if len(set(fs)) == 1 else []

        # "Su Mudaerji" / "Sumudaerji": the same letters
        hit = unique([f for f, n in self.names if n.replace(" ", "") == key.replace(" ", "")])
        if hit:
            return hit
        # "Michelle Waterson" / "Michelle Waterson-Gomez": every word of the text is in one card name
        if len(toks) >= 2:
            hit = unique([f for f, n in self.names if set(toks) <= set(n.split())])
            if hit:
                return hit
        # close spelling of the whole name, or the same first initial and a close surname ("Oleynik" / "Oleinik")
        best = sorted(((fuzz.token_sort_ratio(key, n), f) for f, n in self.names), reverse=True)
        if best and best[0][0] >= 88 and len(key) >= 5 and (len(best) == 1 or best[1][0] < best[0][0] or best[1][1] == best[0][1]):
            return [best[0][1]]
        if len(toks) >= 2:
            hit = unique([f for f, n in self.names if len(n.split()) >= 2 and n[0] == key[0]
                          and fuzz.ratio(n.split()[-1], toks[-1]) >= 80])
            if hit:
                return hit
        return []


def _strip_disambig(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", title or "")


def parse_bonuses(wikitext: str, card: dict[str, Any], wiki_titles: dict[str, str] | None = None) -> dict[str, Any]:
    """Bonus awards of one event article matched to its card.

    ``card``: ``{"fighters": [(fighter_id, name)], "bouts": {fighter_id: (bout_id, ...)}}`` as built by
    ``fight_week._event_cards``. Returns ``{"has_section", "awards": [{award, label, bout_id, fighter_id}],
    "unmatched": [names]}``; ``fighter_id`` is None for Fight of the Night (the award goes to the bout)."""
    sec = bonus_section(wikitext)
    if sec is None:
        return {"has_section": False, "awards": [], "unmatched": []}
    m = _Matcher(card, wiki_titles)
    bouts = card.get("bouts") or {}
    awards: list[dict[str, Any]] = []
    unmatched: list[str] = []
    seen: set[tuple] = set()
    for text, links in _lines(sec):
        for award, label, seg in _segments(text):
            clean = _NOISE.sub(" ", seg).strip(" .:'\"*")
            if not clean or _NONE.match(clean):
                continue
            found: list[str] = []
            for chunk in _SPLIT.split(clean):
                chunk = re.sub(r"^(?:and|&)\s+", "", chunk.strip(" .:'\"*")).strip(" .:'\"*")
                if len(re.sub(r"[^A-Za-z]", "", N.strip_accents(chunk))) < 3 or _NONE.match(chunk):
                    continue
                fs = [f for f in m.find(chunk, links) if f in bouts]
                if fs:
                    found.extend(fs)
                elif _looks_like_name(chunk):
                    unmatched.append(chunk)      # a name nobody on this card has: skipped, counted

            if award == "fotn":
                for bid in dict.fromkeys(bouts[f][0] for f in found):
                    k = ("fotn", bid, None)
                    if k not in seen:
                        seen.add(k)
                        awards.append({"award": "fotn", "label": label, "bout_id": bid, "fighter_id": None})
            else:
                for f in dict.fromkeys(found):
                    k = ("potn", bouts[f][0], f)
                    if k not in seen:
                        seen.add(k)
                        awards.append({"award": "potn", "label": label, "bout_id": bouts[f][0], "fighter_id": f})
    return {"has_section": True, "awards": awards, "unmatched": unmatched}


# --------------------------------------------------------------------------- build
def build(client=None, progress: Callable[[float, str], None] | None = None, full: bool = False) -> dict[str, Any]:
    """Read the completed-event articles that need it (never read, parser changed, or ended in the last
    RECHECK_DAYS days; all with ``full``) and store their bonus awards."""
    from . import fight_week as FW
    from .sources import wiki_parsers as P
    from .sources.wikipedia import EVENTS_TITLE, WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    ensure_tables()
    client = client or WikipediaClient()
    rev = client.current_wikitext(EVENTS_TITLE)
    lst = P.parse_events_list(rev["wikitext"])
    today = date.today().isoformat()
    events = db.query("""SELECT e.event_id, e.name, e.date, e.status FROM events e
                         WHERE e.status = 'completed' AND e.date <= ?
                           AND EXISTS (SELECT 1 FROM bouts b WHERE b.event_id = e.event_id)""", (today,))
    matched = FW._match_events(lst["past"], events)
    wiki_dates = {p.get("wiki_title"): p.get("date") for p in lst["past"]}
    state = {r["title"]: r for r in db.query("SELECT * FROM bonus_state")}
    recent = (date.today() - timedelta(days=RECHECK_DAYS)).isoformat()
    todo = sorted(t for t, e in matched.items()
                  if full or t not in state or state[t]["parser_version"] != PARSER_VERSION or e["date"] >= recent)
    progress(0.1, f"Bonus awards: {len(todo)} of {len(matched)} event articles to read")
    texts: dict[str, dict[str, Any]] = {}
    for i in range(0, len(todo), FW.BATCH * 5):
        chunk = todo[i:i + FW.BATCH * 5]
        old = [t for t in chunk if matched[t]["date"] < recent]
        new = [t for t in chunk if matched[t]["date"] >= recent]
        texts.update(FW._fetch(client, old, 30 * 24 * 3600))
        texts.update(FW._fetch(client, new, 3 * 3600))
        progress(0.1 + 0.8 * (i + len(chunk)) / max(1, len(todo)), f"Bonus awards: read {len(texts)} articles")
    cards = FW._event_cards(sorted({matched[t]["event_id"] for t in texts}))
    titles = {r["fighter_id"]: r["wiki_title"] for r in db.query("SELECT fighter_id, wiki_title FROM wiki_titles")
              if r["wiki_title"]}
    empty = {"has_section": False, "awards": [], "unmatched": []}
    results: dict[str, tuple[dict, dict, dict]] = {}
    for t, r in texts.items():
        ev = matched[t]
        card = cards.get(ev["event_id"])
        res = parse_bonuses(r["wikitext"], card, titles) if card else empty
        if not res["awards"] and res["unmatched"]:
            # nobody on the card: the article may belong to another card held the same weekend (two events on one
            # date, or local vs. UTC dates) - try those before giving up
            for alt in _neighbours(ev, events, wiki_dates.get(t)):
                alt_card = FW._event_cards([alt["event_id"]]).get(alt["event_id"])
                alt_res = parse_bonuses(r["wikitext"], alt_card, titles) if alt_card else None
                if alt_res and len(alt_res["awards"]) > len(res["awards"]) and len(alt_res["unmatched"]) < len(res["unmatched"]):
                    ev, res = alt, alt_res
        results[t] = (ev, res, r)
    # one article per event: the one with the most matched awards (also against articles stored by earlier runs)
    owner: dict[str, str] = {}
    for t, (ev, res, _) in results.items():
        o = owner.get(ev["event_id"])
        if o is None or len(res["awards"]) > len(results[o][1]["awards"]):
            owner[ev["event_id"]] = t
    stored = {r["event_id"]: (r["title"], (r["fotn"] or 0) + (r["potn"] or 0))
              for r in db.query("SELECT title, event_id, fotn, potn FROM bonus_state")}
    tot = {"fotn": 0, "potn": 0, "unmatched": 0, "no_section": 0}
    with db.session() as conn:
        for t, (ev, res, r) in results.items():
            prev = stored.get(ev["event_id"])
            keep = owner[ev["event_id"]] == t and not (prev and prev[0] not in results and prev[1] > len(res["awards"]))
            if not keep:
                res = {**res, "awards": []}       # another article holds this event's awards
            else:
                conn.execute("DELETE FROM bonus_awards WHERE event_id=?", (ev["event_id"],))
            src = f"wikipedia:{r['title']}"
            for a in res["awards"]:
                conn.execute("INSERT INTO bonus_awards(event_id, bout_id, fighter_id, award, label, event_date, source) "
                             "VALUES (?,?,?,?,?,?,?)", (ev["event_id"], a["bout_id"], a["fighter_id"], a["award"],
                                                        a["label"], ev["date"], src))
            nf = sum(a["award"] == "fotn" for a in res["awards"])
            npot = sum(a["award"] == "potn" for a in res["awards"])
            conn.execute("INSERT OR REPLACE INTO bonus_state VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (t, ev["event_id"], ev["date"], r["revid"], PARSER_VERSION, db.utcnow_iso(),
                          int(res["has_section"]), nf, npot, len(res["unmatched"]),
                          "; ".join(res["unmatched"])[:500] or None))
            tot["fotn"] += nf
            tot["potn"] += npot
            tot["unmatched"] += len(res["unmatched"])
            tot["no_section"] += int(not res["has_section"])
    out = {"articles": len(matched), "read": len(texts), **tot}
    progress(1.0, f"Bonus awards: {out}")
    return out


def _neighbours(ev: dict, events: list[dict], wiki_date: str | None) -> list[dict]:
    """Other stored events within a day of the article's date (or of the matched event's)."""
    d = date.fromisoformat(wiki_date or ev["date"])
    days = {(d + timedelta(days=k)).isoformat() for k in (-1, 0, 1)}
    return [e for e in events if e["date"] in days and e["event_id"] != ev["event_id"]]


# --------------------------------------------------------------------------- lookups
def coverage() -> dict[str, Any]:
    """Totals of the stored awards: events read / with a bonus section, awards, unmatched names."""
    try:
        s = db.query("""SELECT COUNT(*) n, SUM(has_section) sec, SUM(fotn) fotn, SUM(potn) potn, SUM(unmatched) un,
                               SUM(CASE WHEN fotn + potn > 0 THEN 1 ELSE 0 END) with_awards,
                               MIN(CASE WHEN fotn + potn > 0 THEN event_date END) first
                        FROM bonus_state""")[0]
    except Exception:
        return {"events_read": 0}
    return {"events_read": s["n"] or 0, "with_section": s["sec"] or 0, "events_with_awards": s["with_awards"] or 0,
            "fotn": s["fotn"] or 0, "potn": s["potn"] or 0, "unmatched_names": s["un"] or 0, "first_event": s["first"]}


def awards_by_event() -> dict[str, dict[str, Any]]:
    """{event_id: {"date", "fotn": {bout_id}, "potn": {bout_id: {fighter_id}}}} of the events whose article had at
    least one matched award."""
    out: dict[str, dict[str, Any]] = {}
    try:
        rows = db.query("SELECT event_id, bout_id, fighter_id, award, event_date FROM bonus_awards")
    except Exception:
        return out
    for r in rows:
        e = out.setdefault(r["event_id"], {"date": r["event_date"], "fotn": set(), "potn": {}})
        if r["award"] == "fotn":
            e["fotn"].add(r["bout_id"])
        else:
            e["potn"].setdefault(r["bout_id"], set()).add(r["fighter_id"])
    return out
