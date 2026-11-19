"""Booking notes from every UFC event's Wikipedia article: bouts that fell through and "title eliminator" billing.

The articles are the ones ``fight_week`` already downloads for the weigh-in / replacement notes (read back from the
HTTP cache, so this costs no request at all). Because that is the *current* article, only facts that were public
before the event are used, dated by the sources the sentence cites:

* **Cancelled bouts** (``bout_cancellations``): pairings that were booked for the event and did not happen there
  ("X was expected to face Y at the event. However, X withdrew ...", "A lightweight bout between X and Y was
  scheduled for this event ..."). A pairing counts only when both fighters are named and each name matches exactly
  one fighter of the database who was active around the event, and the two did not meet at this event; rumours
  ("linked", "rumored") do not count. ``visible_from`` is the latest dated source cited for the sentence (or the next
  sentence, which usually reports the change) up to the event date; undated sentences are visible from the event
  date - a booking that fell through for an event was public by that event at the latest. Pairings that fall through
  are often rebooked ("booked before, fell through, not fought since" is a MatchCast / CardCast feature).
* **Title-eliminator billing** (``bout_billing``): a bout of the event billed as a title eliminator / "No. 1
  contender" bout, or "the winner will receive a title shot", from the card's notes column ("UFC Welterweight title
  eliminator.") or from a prose sentence that cites only sources dated before the event and has no after-the-fight
  wording ("subsequently", "after the win" ...), so post-fight announcements ("X was then granted a title shot") are
  never used. Assigned to the bout of the event whose two fighters are named in the sentence or the one before it.
  Title fights ("champion vs. No. 1 contender") are excluded. Its winner is the natural next challenger.

Only names, dates and the matched sentence (shortened) are stored. Unmatched names, pronouns and ambiguous names are
skipped and counted, never guessed. Articles are re-parsed when their revision or ``PARSER_VERSION`` changes.
"""
from __future__ import annotations

import bisect
import re
import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Callable

from . import db
from .ingest import normalize as N
from .logging_setup import get_logger

log = get_logger("booking_notes")

PARSER_VERSION = "1"

# ----------------------------------------------------------------------------------------------- patterns
_BOOK = r"(?:expected|scheduled|set|slated|booked|planned|targeted|rescheduled|due|supposed)"
# "X was (originally) expected to face Y", "X was scheduled to make his return against Y"
_SUBJ_OBJ = re.compile(r"\b(?:was|were|had\s+been|is|are)\s+(?:(?:originally|initially|previously|first|also|now|then|"
                       r"tentatively|once)\s+)?" + _BOOK + r"\s+to\s+(?:[a-z']+\s+){0,6}?"
                       r"(?:face|fight|meet|take\s+on|rematch|against|battle|square\s+off\s+(?:against|with)|"
                       r"compete\s+against|defend\s+(?:[a-z']+\s+){0,4}?against)\b")
# "A (lightweight) bout between X and Y was expected to take place at the event"
_BETWEEN = re.compile(r"\b(?:bout|fight|match|matchup|rematch|pairing|contest|clash|showdown|title\s+fight|"
                      r"championship\s+bout)\s+between\b")
_BOOKED_WORD = re.compile(r"\b" + _BOOK + r"\b|\b(?:linked|rumou?red)\b")
_RUMOUR = re.compile(r"\b(?:linked|rumou?red|in talks|negotiat|was offered|were offered|called out|targeted)\b")
# "X and Y were expected to meet"
_PAIR_SUBJ = re.compile(r"\b(?:were|had\s+been)\s+(?:(?:originally|initially|previously|first|also|tentatively)\s+)?" + _BOOK +
                        r"\s+to\s+(?:meet|face\s+(?:each\s+other|off)|fight|square\s+off|compete|collide|rematch)\b")
_HEADLINE = re.compile(r"(?<![\w-])(?:headline[rs]?|headlining|main[- ]event)\b")
_CO_MAIN = re.compile(r"\bco[- ]?(?:main|headlin)")
_ELIMINATOR = re.compile(
    r"title\s+eliminator|(?:number|no\.?|#)\s*(?:one|1)\s+contender|\bno\.\s*1\s+contender|top\s+contender(?:ship)?\s+bout|"
    r"(?:winner|victor)\s+(?:of\s+the\s+(?:bout|fight|pairing)\s+)?(?:will|would|is\s+expected\s+to|could|was\s+expected\s+to|"
    r"is\s+set\s+to|was\s+promised|is\s+promised|was\s+to|is\s+to)\s+(?:likely\s+)?(?:receive|get|earn|be\s+granted|be\s+given|"
    r"challenge|face|fight)\s+(?:[a-z']+\s+){0,5}?(?:title|championship|belt|champion)|"
    r"(?:earn|earned|secure|secured|receive|be\s+granted)\s+(?:a|the)\s+(?:future\s+|next\s+)?title\s+shot|"
    r"title\s+shot\s+(?:on\s+the\s+line|at\s+stake)|contender\s+for\s+the\s+(?:[a-z']+\s+){0,3}?(?:title|championship)")
_POST_EVENT = re.compile(r"\b(?:subsequently|afterwards|after the (?:fight|bout|win|victory|event|loss)|following (?:the|his|her) "
                         r"(?:win|victory|bout|fight|performance)|with the (?:win|victory)|went on to|was (?:then |later )?"
                         r"(?:granted|awarded|given)|later (?:announced|received|faced|fought)|post-fight)\b")
_NEGATED = re.compile(r"\b(?:not|never|no longer|denied|dismissed)\b[^.]{0,40}(?:eliminator|contender|title shot)")


# ----------------------------------------------------------------------------------------------- names
def _fold(s: str) -> str:
    from .fight_week import _fold as f

    return f(s)


class NameIndex:
    """Exact (normalised) full names and aliases -> fighter ids, with the dates of each fighter's UFC bouts so a name
    shared by several fighters resolves only when exactly one of them was active around the event."""

    MAX_TOKENS = 5

    def __init__(self, names: list[tuple[str, str]], bout_dates: dict[str, list[str]]):
        self.by: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for fid, name in names:
            toks = tuple(N.normalize_name(name).split())
            if 2 <= len(toks) <= self.MAX_TOKENS or (len(toks) == 1 and len(toks[0]) >= 6):
                self.by[toks].add(fid)
        self.dates = {f: sorted(d) for f, d in bout_dates.items()}
        self.ambiguous = 0

    @classmethod
    def from_db(cls) -> "NameIndex":
        names = [(r["fighter_id"], r["name"]) for r in db.query("SELECT fighter_id, name FROM fighters WHERE name IS NOT NULL")]
        try:
            names += [(r["fighter_id"], r["alias"]) for r in db.query("SELECT fighter_id, alias FROM fighter_aliases")]
        except Exception:
            pass
        bd: dict[str, list[str]] = defaultdict(list)
        for r in db.query("SELECT b.fighter1_id f1, b.fighter2_id f2, e.date FROM bouts b JOIN events e ON e.event_id=b.event_id"):
            for f in (r["f1"], r["f2"]):
                if f:
                    bd[f].append(r["date"])
        return cls(names, bd)

    def _active(self, f: str, on: str, years: int = 5) -> bool:
        ds = self.dates.get(f)
        if not ds:
            return False
        lo = f"{int(on[:4]) - years}{on[4:]}"
        hi = f"{int(on[:4]) + 3}{on[4:]}"
        i = bisect.bisect_left(ds, lo)
        return i < len(ds) and ds[i] <= hi

    def find(self, sentence: str, on: str, prefer: set[str] | None = None) -> list[tuple[int, int, str | None]]:
        """(start, end, fighter id or None when ambiguous) of every full name in ``_fold(sentence)``, in order."""
        folded = _fold(sentence)
        toks = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[a-z0-9]+", folded)]
        out = []
        i = 0
        while i < len(toks):
            hit = None
            for n in range(min(self.MAX_TOKENS, len(toks) - i), 0, -1):
                key = tuple(t[2] for t in toks[i:i + n])
                ids = self.by.get(key)
                if not ids:
                    continue
                cand = [f for f in ids if prefer and f in prefer] or [f for f in ids if self._active(f, on)]
                if len(cand) > 1:
                    self.ambiguous += 1
                hit = (toks[i][0], toks[i + n - 1][1], cand[0] if len(cand) == 1 else None, n)
                break
            if hit:
                out.append(hit[:3])
                i += hit[3]
            else:
                i += 1
        return out


# ----------------------------------------------------------------------------------------------- parsing
def template_notes(wikitext: str) -> list[tuple[str, str, str]]:
    """(fighter 1, fighter 2, notes) of every ``{{MMAevent bout|weight|F1|rel|F2|method|round|time|notes}}`` row
    with notes ("UFC Lightweight title eliminator.")."""
    import mwparserfromhell

    from .sources import wiki_parsers as P

    out = []
    try:
        code = mwparserfromhell.parse(P.strip_refs_and_comments(wikitext or ""))
    except Exception:             # a broken revision must not stop the backfill
        return out
    for t in code.filter_templates(recursive=True):
        if P._tname(t) != "mmaevent bout":
            continue
        pos = [str(x.value) for x in t.params if not x.showkey]
        if len(pos) < 8 or not pos[7].strip():
            continue
        n1, _, _ = P._bout_fighter(pos[1])
        n2, _, _ = P._bout_fighter(pos[3])
        if n1 and n2:
            out.append((n1, n2, P.render_text(pos[7]).strip()))
    return out


def parse_article(sents: list[tuple[str, list[str]]], names: NameIndex, event_date: str,
                  card_pairs: set[frozenset], card_ids: set[str], title_pairs: set[frozenset] | None = None,
                  card=None, wikitext: str | None = None) -> dict[str, Any]:
    """Cancelled pairings and eliminator-billed bouts of one eve-of-event revision.

    ``sents``: ``fight_week.sentences`` output (sentence, dates of cited sources); ``card_pairs``: the bouts that took
    place at the event (frozensets of fighter ids); ``card_ids``: their fighters; ``title_pairs``: the title bouts
    among them ("champion vs No. 1 contender" is a title fight, not an eliminator); ``wikitext``: the revision, for
    the notes column of its card templates; ``card``: a ``fight_week.Card``
    of the event's fighters, so surnames unique on the card are found too ("the winner of Fitch vs. Alves")."""

    def find(sentence: str) -> list[tuple[int, int, str | None]]:
        hits = names.find(sentence, event_date, prefer=card_ids)
        if card is not None:
            taken = [(a, b) for a, b, _ in hits]
            for a, b, f in card.find(sentence):
                if not any(a < y and x < b for x, y in taken):
                    hits.append((a, b, f))
            hits.sort()
        return hits

    cancelled: dict[frozenset, dict[str, Any]] = {}
    billing: dict[frozenset, dict[str, Any]] = {}
    stats = defaultdict(int)
    unresolved: list[str] = []
    prev_sent = ""
    for k, (sent, dates) in enumerate(sents):
        if sent.lstrip().startswith(("|", "{{")):
            prev_sent = sent
            continue                  # template rows / parameters: read by template_notes below
        fs = _fold(sent)
        has_book = bool(_SUBJ_OBJ.search(fs) or _BETWEEN.search(fs) or _PAIR_SUBJ.search(fs))
        has_elim = bool(_ELIMINATOR.search(fs)) and not _NEGATED.search(fs)
        if has_elim and (not dates or max(dates) >= event_date or _POST_EVENT.search(fs)):
            stats["eliminator_wording_not_dated_before_event"] += 1
            has_elim = False
        if not has_book and not has_elim:
            prev_sent = sent
            continue
        hits = find(sent)
        if has_book:
            pairs: list[tuple[str | None, str | None]] = []
            for m in _SUBJ_OBJ.finditer(fs):
                before = [h for h in hits if h[1] <= m.start() and m.start() - h[1] <= 90]
                after = [h for h in hits if h[0] >= m.end() and h[0] - m.end() <= 90]
                if before and after:
                    pairs.append((before[-1][2], after[0][2]))
                else:
                    stats["booking_without_two_names"] += 1
            for m in _BETWEEN.finditer(fs):
                after = [h for h in hits if h[0] >= m.end() and h[0] - m.end() <= 120]
                if len(after) >= 2 and " and " in fs[after[0][1]:after[1][0] + 1] and _BOOKED_WORD.search(fs):
                    pairs.append((after[0][2], after[1][2]))
            for m in _PAIR_SUBJ.finditer(fs):
                before = [h for h in hits if h[1] <= m.start() and m.start() - h[1] <= 150]
                if len(before) >= 2 and " and " in fs[before[-2][1]:before[-1][0] + 1]:
                    pairs.append((before[-2][2], before[-1][2]))
            rumour = bool(_RUMOUR.search(fs)) and not re.search(r"\b(?:expected|scheduled|booked|slated|set)\b", fs)
            nxt = sents[k + 1][1] if k + 1 < len(sents) else []
            ok_dates = sorted(d for d in list(dates) + list(nxt) if d and d <= event_date)
            for a, b in pairs:
                if a is None or b is None:
                    stats["unmatched_or_ambiguous_name"] += 1
                    continue
                if a == b:
                    continue
                key = frozenset((a, b))
                if key in card_pairs:
                    stats["booked_and_fought_here"] += 1
                    continue
                if rumour:
                    stats["rumour_only"] += 1
                    continue
                row = cancelled.setdefault(key, {"pair": tuple(sorted(key)), "report_date": None, "was_main": 0,
                                                 "sentence": sent[:300]})
                if ok_dates:
                    row["report_date"] = max(row["report_date"] or "", ok_dates[-1])
                if _HEADLINE.search(fs) and not _CO_MAIN.search(fs):
                    row["was_main"] = 1
        if has_elim:
            named = {h[2] for h in hits if h[2]}
            bout = [p for p in card_pairs if p <= named]
            if not bout:                  # "the bout" / "the winner": the bout named in the sentence before
                named |= {h[2] for h in find(prev_sent) if h[2]}
                bout = [p for p in card_pairs if p <= named]
            if not bout:                  # exactly one fighter of the card named ("Loiseau earned a title shot")
                on_card = [f for f in named if f in card_ids]
                if len(on_card) == 1:
                    bout = [p for p in card_pairs if on_card[0] in p]
            if len(bout) == 1 and bout[0] in (title_pairs or set()):
                stats["contender_wording_in_title_bout"] += 1
            elif len(bout) == 1:
                key = bout[0]
                billing.setdefault(key, {"pair": tuple(sorted(key)), "sentence": sent[:300]})
            else:
                stats["eliminator_bout_not_identified"] += 1
                unresolved.append(sent[:300])
        prev_sent = sent
    # card rows whose notes bill the bout ("UFC Welterweight title eliminator.")
    for n1, n2, note in template_notes(wikitext or ""):
        fs = _fold(note)
        if not _ELIMINATOR.search(fs) or _NEGATED.search(fs):
            continue
        ids = {h[2] for h in find(f"{n1} and {n2}") if h[2]}
        bout = [p for p in card_pairs if p <= ids]
        if len(bout) == 1 and bout[0] not in (title_pairs or set()):
            billing.setdefault(bout[0], {"pair": tuple(sorted(bout[0])), "sentence": f"{n1} vs. {n2}: {note}"[:300]})
        elif len(bout) != 1:
            stats["eliminator_row_not_matched"] += 1
    return {"cancelled": list(cancelled.values()), "billing": list(billing.values()), "stats": dict(stats),
            "unresolved_billing": unresolved}


# ----------------------------------------------------------------------------------------------- article texts
def cached_article_texts(titles: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """{requested title: {"title", "revid", "wikitext"}} of the event articles ``fight_week`` already downloaded
    (read from the HTTP cache: no request is made; the newest copy of each title wins)."""
    import json
    import sqlite3
    import zlib

    from .config import get_settings

    path = get_settings().cache_db_path
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT fetched_at, content FROM http_cache WHERE url LIKE '%en.wikipedia.org%prop=revisions%' "
                           "AND url LIKE '%titles=%' AND url LIKE '%rvslots=main%' AND url NOT LIKE '%rvstart=%' "
                           "ORDER BY fetched_at").fetchall()
    finally:
        con.close()
    for _, blob in rows:
        try:
            data = json.loads(zlib.decompress(blob))
        except (zlib.error, ValueError, TypeError):
            continue
        q = (data or {}).get("query") or {}
        back: dict[str, list[str]] = defaultdict(list)          # final title -> requested titles
        hop = {m["from"]: m["to"] for k in ("normalized", "redirects") for m in q.get(k) or [] if m.get("from")}
        for src in hop:
            t, seen = src, set()
            while t in hop and t not in seen:
                seen.add(t)
                t = hop[t]
            back[t].append(src)
        for page in q.get("pages") or []:
            revs = page.get("revisions") or []
            if not revs:
                continue
            text = (revs[0].get("slots") or {}).get("main", {}).get("content")
            if text is None:
                continue
            rec = {"title": page.get("title"), "revid": revs[0].get("revid"), "wikitext": text}
            for t in [page.get("title")] + back.get(page.get("title"), []):
                if t and (titles is None or t in titles):
                    out[t] = rec
    return out


def _cards(event_ids: list[str]) -> dict[str, list[tuple[str, str, str, int]]]:
    """{event_id: [(bout_id, fighter1, fighter2, is_title_bout)]} of the completed bouts."""
    out: dict[str, list[tuple[str, str, str, int]]] = defaultdict(list)
    for r in db.query("SELECT event_id, bout_id, fighter1_id, fighter2_id, is_title_bout FROM bouts "
                      "WHERE fighter1_id IS NOT NULL AND fighter2_id IS NOT NULL"):
        out[r["event_id"]].append((r["bout_id"], r["fighter1_id"], r["fighter2_id"], int(r["is_title_bout"] or 0)))
    return out


def build(progress: Callable[[float, str], None] | None = None, full: bool = False,
          texts: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Parse the event articles ``fight_week`` read (HTTP cache, no requests) for every completed event whose article
    changed since it was last parsed (or ``full``) and store its cancelled pairings and eliminator billing."""
    from .fight_week import Card, _event_cards, sentences

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    db.init_db()
    events = db.query("""SELECT s.title, s.event_id, e.date FROM fight_week_state s JOIN events e ON e.event_id = s.event_id
                         WHERE e.status = 'completed' AND e.date < ? ORDER BY e.date""", (date.today().isoformat(),))
    texts = texts if texts is not None else cached_article_texts({e["title"] for e in events})
    state = {r["event_id"]: r for r in db.query("SELECT event_id, parser_version, revid FROM booking_notes_state")}
    todo = [e for e in events if e["title"] in texts and (
        full or e["event_id"] not in state or state[e["event_id"]]["parser_version"] != PARSER_VERSION
        or state[e["event_id"]]["revid"] != texts[e["title"]]["revid"])]
    stats: dict[str, int] = defaultdict(int)
    stats["no_cached_article"] = sum(1 for e in events if e["title"] not in texts)
    n_cancel = n_bill = 0
    if todo:
        names = NameIndex.from_db()
        cards = _cards([e["event_id"] for e in todo])
        fw_cards = _event_cards([e["event_id"] for e in todo])
    for i, e in enumerate(todo):
        if i % 50 == 0:
            progress(i / max(1, len(todo)), f"Booking notes {i}/{len(todo)}")
        rev = texts[e["title"]]
        bouts = cards.get(e["event_id"], [])
        pairs = {frozenset((a, b)) for _, a, b, _ in bouts}
        titles = {frozenset((a, b)) for _, a, b, t in bouts if t}
        bout_of = {frozenset((a, b)): bid for bid, a, b, _ in bouts}
        card = Card(fw_cards.get(e["event_id"], {}).get("fighters", []))
        res = parse_article(sentences(rev["wikitext"]), names, e["date"], pairs, {f for p in pairs for f in p},
                            titles, card, rev["wikitext"])
        for k, v in res["stats"].items():
            stats[k] += v
        with db.session() as conn:
            conn.execute("DELETE FROM bout_cancellations WHERE event_id=?", (e["event_id"],))
            conn.execute("DELETE FROM bout_billing WHERE event_id=?", (e["event_id"],))
            for c in res["cancelled"]:
                conn.execute("INSERT OR REPLACE INTO bout_cancellations VALUES (?,?,?,?,?,?,?,?)",
                             (e["event_id"], e["date"], c["pair"][0], c["pair"][1], c["report_date"] or e["date"],
                              c["report_date"], c["was_main"], c["sentence"]))
            for b in res["billing"]:
                conn.execute("INSERT OR REPLACE INTO bout_billing VALUES (?,?,?,?,?,?,?)",
                             (e["event_id"], e["date"], bout_of.get(frozenset(b["pair"])), b["pair"][0], b["pair"][1],
                              "eliminator", b["sentence"]))
            conn.execute("INSERT OR REPLACE INTO booking_notes_state VALUES (?,?,?,?,?,?,?)",
                         (e["event_id"], e["title"], rev.get("revid"), PARSER_VERSION, db.utcnow_iso(),
                          len(res["cancelled"]), len(res["billing"])))
        n_cancel += len(res["cancelled"])
        n_bill += len(res["billing"])
    tot = db.query("SELECT (SELECT COUNT(*) FROM booking_notes_state) events, (SELECT COUNT(*) FROM bout_cancellations) "
                   "cancelled, (SELECT COUNT(*) FROM bout_billing) billing")[0]
    out = {"parsed": len(todo), "cancelled_found": n_cancel, "billing_found": n_bill, "skipped": dict(stats), **tot}
    progress(1.0, f"Booking notes: {out}")
    return out


# ----------------------------------------------------------------------------------------------- lookups (features)
class BookingNotes:
    """Point-in-time lookups for the models.

    * ``cancelled(f, x, cutoff, since)``: (days since the latest cancelled booking of f vs x visible before the cutoff
      and on/after ``since`` - their last meeting, NaN if none, was it a main event 0/1);
    * ``won_eliminator(f, cutoff)``: 1 if f's last bout before the cutoff was billed as a title eliminator and f won
      it, else 0; NaN before the first article on record."""

    def __init__(self):
        import math

        self._nan = math.nan
        self.pair: dict[frozenset, list[tuple[str, int]]] = defaultdict(list)
        self.by_fighter: dict[str, set[str]] = defaultdict(set)
        try:
            rows = db.query("SELECT fighter1_id, fighter2_id, visible_from, was_main FROM bout_cancellations")
            bill = db.query("""SELECT b.bout_id, b.event_date, x.winner_id FROM bout_billing b
                               JOIN bouts x ON x.bout_id = b.bout_id WHERE b.bout_id IS NOT NULL""")
            first = db.query("SELECT MIN(e.date) d FROM booking_notes_state s JOIN events e ON e.event_id = s.event_id")
        except Exception:
            rows, bill, first = [], [], [{"d": None}]
        for r in rows:
            self.pair[frozenset((r["fighter1_id"], r["fighter2_id"]))].append((r["visible_from"], int(r["was_main"] or 0)))
            self.by_fighter[r["fighter1_id"]].add(r["fighter2_id"])
            self.by_fighter[r["fighter2_id"]].add(r["fighter1_id"])
        for v in self.pair.values():
            v.sort()
        self.elim_bouts = {r["bout_id"]: r["winner_id"] for r in bill}
        self.start = first[0]["d"] if first else None

    def known(self, cutoff: str) -> bool:
        return self.start is not None and cutoff > self.start

    def cancelled(self, f: str, x: str, cutoff: str, since: str | None = None) -> tuple[float, float]:
        if not self.known(cutoff):
            return self._nan, self._nan
        ds = self.pair.get(frozenset((f, x)))
        if not ds:
            return self._nan, 0.0
        ok = [(d, m) for d, m in ds if d < cutoff and (since is None or d >= since)]
        if not ok:
            return self._nan, 0.0
        d, _ = ok[-1]
        return float((date.fromisoformat(cutoff) - date.fromisoformat(d[:10])).days), float(max(m for _, m in ok))

    def won_eliminator(self, f: str, last_bout_id: str | None, cutoff: str) -> float:
        if not self.known(cutoff):
            return self._nan
        if not last_bout_id:
            return 0.0
        return 1.0 if self.elim_bouts.get(last_bout_id) == f else 0.0


def coverage() -> dict[str, Any]:
    try:
        return db.query("""SELECT (SELECT COUNT(*) FROM booking_notes_state) events_read,
                                  (SELECT COUNT(*) FROM bout_cancellations) cancelled_pairings,
                                  (SELECT COUNT(*) FROM bout_cancellations WHERE report_date IS NOT NULL) dated,
                                  (SELECT COUNT(*) FROM bout_billing) eliminator_bouts""")[0]
    except Exception:
        return {}
