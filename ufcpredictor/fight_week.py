"""Fight-week notes from Wikipedia's UFC event articles: missed weight and late replacements.

Every UFC event article has a background section that records the bout changes and the weigh-ins:

    "At the weigh-ins, Emily Whitmire weighed in at 117.5 pounds, 1.5 pounds over the strawweight non-title fight
    limit of 116 pounds. The bout proceeded at catchweight and Whitmire was fined 20% of her purse ..."

    "Jimmy Flick was expected to face Charles Johnson at the event. However, Flick withdrew due to injury and was
    replaced by promotional newcomer Alessandro Costa.<ref>... |date=December 6, 2022 ...</ref>"

``parse_article`` turns an article into weight misses (fighter, pounds over the limit) and replacements (the fighter
who stepped in, and the date of the latest report cited for that sentence, i.e. roughly when the change became
public). Names are matched against the fighters of the event's bouts only (full name, or the surname when it is
unique on the card), so a fighter mentioned in passing is never credited.

``build`` keeps two tables up to date:

* ``weight_misses(event_id, fighter_id, event_date, bout_id, pounds_over, source, sentence)`` - one row per fighter
  who missed weight; ``bout_id`` is NULL for an upcoming bout. Live, the upcoming event's article is re-read on every
  daily update and fight-night refresh, so the Friday weigh-ins reach the Saturday picks.
* ``bout_changes(event_id, fighter_id, event_date, bout_id, report_date, days_before, source, sentence)`` - the
  replacement fighter of a bout and how many days before the event the change was reported (NULL when the sentence
  cites no dated source).

Only articles of events that are upcoming, ended in the last ``RECHECK_DAYS`` days or were never read are fetched
(20 per request), so a daily run costs one or two requests after the first build (~45 requests).

The fight-pick model (v6) uses the replacements (``fight_picks.Replacements`` and the short-notice shift); weight
misses were tested and did not help (docs/METHODOLOGY.md section 11, "Fight week"), so only the data are kept.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable

from . import db
from .fight_day import page_ttl
from .ingest import normalize as N
from .logging_setup import get_logger

log = get_logger("fight_week")

PARSER_VERSION = "1"
RECHECK_DAYS = 21           # completed events are re-read for this long (weigh-in / bout-change notes get added late)
BATCH = 20
DIV_LIMIT = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
             "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205, "Heavyweight": 265}


def ensure_tables() -> None:
    """``weight_misses``, ``bout_changes`` and ``fight_week_state`` are part of db.SCHEMA."""
    db.init_db()


# --------------------------------------------------------------------------- text
_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.S)
_REF_PAIR = re.compile(r"<ref\b([^>]*?)(?<!/)>(.*?)</ref\s*>", re.I | re.S)     # not <ref name=x/>
_REF_SELF = re.compile(r"<ref\b([^>]*?)/\s*>", re.I)
_REF_NAME = re.compile(r"name\s*=\s*\"?([^\"/>]+?)\"?\s*(?:/|$|group)", re.I)
_REF_DATE = re.compile(r"\|\s*date\s*=\s*([^|}\n]+)", re.I)
_NOTE_TPL = re.compile(r"\{\{\s*(?:efn|refn|notetag|efn-ua|efn-la)\s*\|(?:\s*name\s*=[^|}]*\|)?", re.I)
_MARK = re.compile(r"\s*⟦(\d+)⟧")


def _ref_date(body: str) -> str | None:
    from .sources import wiki_parsers as P

    m = _REF_DATE.search(body or "")
    if not m:
        return None
    v = m.group(1).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return v
    return P.strict_date(v)


def sentences(wikitext: str) -> list[tuple[str, list[str]]]:
    """(plain sentence, dates of the sources it cites) in article order. Footnote templates ({{efn|...}}) are kept
    as text, tables and headings are dropped."""
    from .sources import wiki_parsers as P

    text = _COMMENT.sub("", wikitext or "")
    named: dict[str, str | None] = {}
    dates: list[str | None] = []

    def pair(m):
        d = _ref_date(m.group(2))
        nm = _REF_NAME.search(m.group(1) or "")
        if nm:
            named[nm.group(1).strip()] = d
        dates.append(d)
        return f" ⟦{len(dates) - 1}⟧"

    text = _REF_PAIR.sub(pair, text)

    def self_ref(m):
        nm = _REF_NAME.search(m.group(1) or "")
        dates.append(named.get(nm.group(1).strip()) if nm else None)
        return f" ⟦{len(dates) - 1}⟧"

    text = _REF_SELF.sub(self_ref, text)
    text = re.sub(r"<ref\b[^>]*>[^\n]*", "", text, flags=re.I)
    text = _NOTE_TPL.sub(" {{nowrap|", text)     # footnote text stays readable
    # drop tables (results, bonus, payouts) and headings: only prose and notes remain
    out_lines, depth = [], 0
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("{|"):
            depth += 1
        if depth == 0 and not re.match(r"^=+.*=+$", s):
            out_lines.append(line)
        if s.startswith("|}") and depth:
            depth -= 1
    out: list[tuple[str, list[str]]] = []
    for para in "\n".join(out_lines).split("\n"):
        if not para.strip():
            continue
        plain = P.render_text(para)
        parts = re.split(r"(?<=[.!?])(?<!(?:\s|\.)[A-Z]\.)(?<!vs\.)(?<!St\.)(?<!Jr\.)(?<!Sr\.)(?<!Dr\.)((?:\s*⟦\d+⟧)*)\s+(?=[A-Z0-9\"'(])",
                         plain + " ")
        # re.split with a group: [sent, refs, sent, refs, ..., last]
        for i in range(0, len(parts), 2):
            s = parts[i]
            refs = parts[i + 1] if i + 1 < len(parts) else ""
            ids = [int(x) for x in _MARK.findall(s + " " + refs)]
            clean = _MARK.sub("", s).strip()
            if clean:
                out.append((clean, sorted({dates[j] for j in ids if j < len(dates) and dates[j]})))
    return out


def _fold(s: str, lower: bool = True) -> str:
    """Accents stripped, apostrophes inside names dropped, hyphens between letters as spaces (and lower case): the
    form names are matched in. The same length with and without ``lower``."""
    s = N.strip_accents(s or "").replace("’", "'")
    s = re.sub(r"(?<=[A-Za-z])'(?=[A-Za-z])", "", s)
    s = re.sub(r"(?<=[A-Za-z])[\-‐–](?=[A-Za-z])", " ", s)
    return s.lower() if lower else s


class Card:
    """Name finder for the fighters of one event: full names, and surnames that are unique on the card (capitalised
    in the text, so "Xavier One" is not found in "one pound over")."""

    def __init__(self, fighters: list[tuple[str, str]]):
        self.fighters = [(f, n) for f, n in fighters if f and n]
        last: dict[str, set[str]] = {}
        for f, n in self.fighters:
            toks = N.normalize_name(n).split()
            if len(toks) >= 2:
                last.setdefault(toks[-1], set()).add(f)
        self.pats: list[tuple[str, re.Pattern, bool]] = []
        for f, n in self.fighters:
            toks = N.normalize_name(n).split()
            if not toks:
                continue
            self.pats.append((f, re.compile(r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, toks)) + r"(?![a-z0-9])"), False))
            if len(toks) >= 2 and len(last.get(toks[-1], ())) == 1 and len(toks[-1]) >= 3:
                self.pats.append((f, re.compile(r"(?<![a-z0-9])" + re.escape(toks[-1]) + r"(?![a-z0-9])"), True))

    def find(self, sentence: str) -> list[tuple[int, int, str]]:
        """(start, end, fighter_id) of every name occurrence in ``_fold(sentence)``, longest match first."""
        folded, cased = _fold(sentence), _fold(sentence, lower=False)
        same = len(folded) == len(cased)
        hits = []
        for f, p, surname in self.pats:
            for m in p.finditer(folded):
                if surname and same and not cased[m.start()].isupper():
                    continue
                hits.append((m.start(), m.end(), f))
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        out, end = [], -1
        for h in hits:
            if h[0] >= end:
                out.append(h)
                end = h[1]
        return out


# --------------------------------------------------------------------------- weight misses
_MISS = re.compile(r"miss(?:ed|ing) weight|miss(?:ed|ing) the [^.;]{0,60}?(?:limit|mark)|failed to make (?:the )?weight|"
                   r"(?:pounds?|lbs?|lb)\.? over|over the [^.;]{0,60}?limit|overweight|came in heavy|"
                   r"did not make weight|fail(?:ed|ing) to make the [^.;]{0,40}?limit")
_WEIGH = re.compile(r"weigh|pounds?\b|lbs?\b")
_NOT_MISS = re.compile(r"made weight|\bexactly\b|on (?:his|her|the) second attempt|successfully")
_OPPONENT_BEFORE = re.compile(r"(?:against|opponent|opposite|facing|face|faced|versus|vs\.?|to fight|with)\s+"
                              r"(?:[a-z.]+\s+){0,3}$")
_WEIGHED = re.compile(r"(?:weighed(?: in)? at|weighing(?: in)? at|coming in at|came in at|tipped the scales at|"
                      r"weighed)\s+(\d{2,3}(?:\.\d+)?)|^\s*at\s+(\d{2,3}(?:\.\d+)?)\s*(?:pounds|lbs?|lb)")
_LIMIT_OF = re.compile(r"limit of (\d{2,3}(?:\.\d+)?)")
_NUMW = {"half": 0.5, "a half": 0.5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_OVER_BY = re.compile(r"(\d+(?:\.\d+)?|half|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
                      r"(?:\s+and\s+(?:a\s+)?(half|quarter|three quarters))?\s*(?:pounds?|lbs?|lb)\.?\s+(?:over|overweight)"
                      r"|by (\d+(?:\.\d+)?|half a|one|two|three|four|five|six|seven|eight|nine|ten)"
                      r"(?:\s+and\s+(?:a\s+)?(half|quarter))?\s*(?:pounds?|lbs?|lb)")


def _num(word: str | None, frac: str | None) -> float | None:
    if not word:
        return None
    w = word.strip()
    try:
        v = float(w)
    except ValueError:
        v = _NUMW.get(w.replace("half a", "half"))
        if v is None:
            return None
    if frac:
        v += {"half": 0.5, "quarter": 0.25, "three quarters": 0.75}.get(frac, 0.0)
    return float(v)


def parse_weight_misses(sents: list[tuple[str, list[str]]], card: Card, limits: dict[str, float | None]
                        ) -> list[dict[str, Any]]:
    """Fighters of ``card`` who missed weight: [{fighter_id, pounds_over, sentence}].

    ``limits``: fighter_id -> the bout's weight limit with the 1-pound non-title allowance (None when unknown, e.g.
    a catchweight)."""
    found: dict[str, dict[str, Any]] = {}
    prev_names: list[str] = []
    for sent, _ in sents:
        fs = _fold(sent)
        names = card.find(sent)
        trig = [m for m in _MISS.finditer(fs)]
        history = bool(re.search(r"\bprevious|\bin (?:his|her) last\b|\bearlier in\b|\bcareer\b", fs)) and \
            not re.search(r"at the weigh", fs)      # "X, who missed weight in his previous bout, ..."
        if not trig or not _WEIGH.search(fs) or history:
            prev_names = [n[2] for n in names]
            continue
        last_trig = trig[-1].start()
        credited: list[tuple[int, int, str]] = []
        for st, en, f in names:
            if st > last_trig:
                continue
            if _OPPONENT_BEFORE.search(fs[max(0, st - 40):st]):
                continue
            credited.append((st, en, f))
        if not credited and re.search(r"\bboth (?:fighters|competitors|athletes)\b", fs):
            # "At the weigh-ins, both fighters missed weight." - the bout named in the sentence before
            uniq = list(dict.fromkeys(prev_names))
            if len(uniq) == 2:
                credited = [(0, 0, uniq[0]), (0, 0, uniq[1])]
        ends = [h[0] for h in names] + [len(fs)]
        for st, en, f in credited:
            nxt = min([e for e in ends if e > st] or [len(fs)])
            seg = fs[en:nxt] if en else fs
            if _NOT_MISS.search(seg) and not re.search(r"miss(?:ed|ing) weight", seg):
                continue
            over = None
            w = _WEIGHED.search(seg)
            lim = limits.get(f)
            lm = _LIMIT_OF.search(seg)
            if lm:
                lim = float(lm.group(1)) + (0.0 if "title" in seg and "non-title" not in seg else 0.0)
            if w and lim:
                val = float(w.group(1) or w.group(2))
                if 0 < val - lim <= 25:
                    over = round(val - lim, 2)
            if over is None:
                ob = _OVER_BY.search(seg)
                if ob:
                    over = _num(ob.group(1) or ob.group(3), ob.group(2) or ob.group(4))
            row = found.setdefault(f, {"fighter_id": f, "pounds_over": over, "sentence": sent[:400]})
            if row["pounds_over"] is None and over is not None:
                row["pounds_over"] = over
        prev_names = [n[2] for n in names]
    return list(found.values())


# --------------------------------------------------------------------------- replacements
_REPLACED_BY = re.compile(r"replaced by|in favor of|in favour of")
_STEPPED_IN = re.compile(r"stepped in|step in|steps in|stepping in|took the (?:bout|fight)|agreed to (?:face|fight)|"
                         r"was (?:tabbed|brought in|named as)|stepped up|as (?:a|the|his|her) (?:short[- ]notice |late )?"
                         r"replacement|as (?:a|an) (?:injury )?replacement")
_REPLACED_ACTIVE = re.compile(r"(?<!was )(?<!were )(?<!be )(?<!been )replac(?:ed|es|ing)\b(?! by)")


def parse_replacements(sents: list[tuple[str, list[str]]], card: Card, event_date: str | None = None
                       ) -> list[dict[str, Any]]:
    """Fighters of ``card`` who came in as replacements: [{fighter_id, report_date, sentence}]; ``report_date`` is
    the latest source cited for the sentence up to ``event_date`` (sources written after the event are ignored)."""
    found: dict[str, dict[str, Any]] = {}
    for sent, dates in sents:
        fs = _fold(sent)
        if not re.search(r"replac|stepped in|step in|steps in|stepping in|stepped up|short notice|in favou?r of", fs):
            continue
        names = card.find(sent)
        if not names:
            continue
        who: list[str] = []
        for m in _REPLACED_BY.finditer(fs):
            after = [h for h in names if h[0] >= m.end() and h[0] - m.end() <= 60]
            if after:
                who.append(after[0][2])
        for m in list(_STEPPED_IN.finditer(fs)) + list(_REPLACED_ACTIVE.finditer(fs)):
            before = [h for h in names if h[1] <= m.start() and m.start() - h[1] <= 60]
            if before:
                who.append(before[-1][2])
        for f in who:
            row = found.get(f)
            ok = [x for x in dates if event_date is None or x <= event_date]
            d = max(ok) if ok else None
            if row is None:
                found[f] = {"fighter_id": f, "report_date": d, "sentence": sent[:400]}
            elif d and (row["report_date"] is None or d > row["report_date"]):
                row["report_date"] = d
    return list(found.values())


# --------------------------------------------------------------------------- events
def _limit(weight_class: str | None, title: bool) -> float | None:
    base = DIV_LIMIT.get((weight_class or "").replace("Women's ", ""))
    return None if base is None else float(base + (0 if title else 1))


def _event_cards(event_ids: list[str]) -> dict[str, dict[str, Any]]:
    """{event_id: {"fighters": [(id, name)], "bouts": {fighter_id: (bout_id or None, limit)}}} from completed bouts,
    and for upcoming events from the announced card."""
    out: dict[str, dict[str, Any]] = {}
    if not event_ids:
        return out
    q = ",".join("?" * len(event_ids))
    for r in db.query(f"""SELECT b.event_id, b.bout_id, b.fighter1_id, b.fighter2_id, b.fighter1_name, b.fighter2_name,
                                 b.weight_class, b.is_title_bout FROM bouts b WHERE b.event_id IN ({q})""", tuple(event_ids)):
        e = out.setdefault(r["event_id"], {"fighters": [], "bouts": {}})
        lim = _limit(r["weight_class"], bool(r["is_title_bout"]))
        for f, n in ((r["fighter1_id"], r["fighter1_name"]), (r["fighter2_id"], r["fighter2_name"])):
            if f:
                e["fighters"].append((f, n))
                e["bouts"][f] = (r["bout_id"], lim)
    try:
        sched = db.query(f"""SELECT event_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name, weight_class,
                                    is_main_event FROM scheduled_bouts WHERE event_id IN ({q})""", tuple(event_ids))
    except Exception:
        sched = []
    completed = {k for k, v in out.items() if v["bouts"]}
    for r in sched:
        if r["event_id"] in completed:
            continue    # completed: the results are the card
        e = out.setdefault(r["event_id"], {"fighters": [], "bouts": {}, "scheduled": True})
        lim = _limit(r["weight_class"], False)
        for f, n in ((r["fighter1_id"], r["fighter1_name"]), (r["fighter2_id"], r["fighter2_name"])):
            if f and f not in e["bouts"]:
                e["fighters"].append((f, n))
                e["bouts"][f] = (None, lim)
    # names as the fighters table spells them too (the article may use the other spelling)
    ids = sorted({f for e in out.values() for f, _ in e["fighters"]})
    if ids:
        names: dict[str, str] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            for r in db.query("SELECT fighter_id, name FROM fighters WHERE fighter_id IN (%s)" % ",".join("?" * len(chunk)),
                              tuple(chunk)):
                names[r["fighter_id"]] = r["name"]
        for e in out.values():
            extra = [(f, names[f]) for f, n in e["fighters"] if f in names and N.normalize_name(names[f]) != N.normalize_name(n)]
            e["fighters"] = list(dict.fromkeys(e["fighters"] + extra))
    return out


def parse_article(wikitext: str, card: dict[str, Any], event_date: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Weight misses and replacements of one event article (``card`` as built by ``_event_cards``)."""
    sents = sentences(wikitext)
    c = Card(card["fighters"])
    limits = {f: v[1] for f, v in card["bouts"].items()}
    return {"misses": parse_weight_misses(sents, c, limits), "changes": parse_replacements(sents, c, event_date)}


def _match_events(past: list[dict], events: list[dict]) -> dict[str, dict]:
    """{wiki_title: stored event} by date (same day, else one day apart) and name when several share the date."""
    from rapidfuzz import fuzz

    by_date: dict[str, list[dict]] = {}
    for e in events:
        by_date.setdefault(e["date"], []).append(e)
    out = {}
    for p in past:
        t, d = p.get("wiki_title"), p.get("date")
        if not t or not d:
            continue
        cands = by_date.get(d, [])
        if not cands:
            dd = date.fromisoformat(d)
            cands = by_date.get((dd - timedelta(days=1)).isoformat(), []) + by_date.get((dd + timedelta(days=1)).isoformat(), [])
        if len(cands) > 1:
            key = N.normalize_name(p.get("name") or t)
            cands = sorted(cands, key=lambda e: -fuzz.token_set_ratio(key, N.normalize_name(e["name"])))[:1]
        if cands:
            out[t] = cands[0]
    return out


def _fetch(client, titles: list[str], ttl: float) -> dict[str, dict[str, Any]]:
    """Current text of several articles (BATCH per request, redirects followed): {title: {title, revid, wikitext}}.

    A refresh run on fight day reads the current articles (short ``ttl``) again; old cards' copies (30 days) are kept."""
    ttl = page_ttl(ttl) if ttl < 24 * 3600 else ttl
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(titles), BATCH):
        chunk = titles[i:i + BATCH]
        data = client._api({"prop": "revisions", "titles": "|".join(chunk), "redirects": "1",
                            "rvprop": "ids|timestamp|content", "rvslots": "main"}, cache_ttl=ttl)
        q = data.get("query") or {}
        hop = {m["from"]: m["to"] for k in ("normalized", "redirects") for m in q.get(k) or [] if m.get("from")}
        pages = {p.get("title"): p for p in q.get("pages") or []}
        for t in chunk:
            tt, seen = t, set()
            while tt in hop and tt not in seen:
                seen.add(tt)
                tt = hop[tt]
            p = pages.get(tt)
            revs = (p or {}).get("revisions") or []
            if revs:
                content = (revs[0].get("slots") or {}).get("main", {}).get("content")
                if content is not None:
                    out[t] = {"title": tt, "revid": revs[0].get("revid"), "wikitext": content}
    return out


def build(client=None, progress: Callable[[float, str], None] | None = None, full: bool = False) -> dict[str, Any]:
    """Read the event articles that need it (never read, upcoming, or ended in the last RECHECK_DAYS days; all with
    ``full``) and store their weight misses and replacements."""
    from .sources import wiki_parsers as P
    from .sources.wikipedia import EVENTS_TITLE, WikipediaClient

    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    ensure_tables()
    client = client or WikipediaClient()
    rev = client.current_wikitext(EVENTS_TITLE)
    lst = P.parse_events_list(rev["wikitext"])
    events = db.query("SELECT event_id, name, date, status FROM events WHERE status IN ('completed', 'scheduled')")
    matched = _match_events(lst["past"] + lst["scheduled"], events)
    state = {r["title"]: r for r in db.query("SELECT * FROM fight_week_state")}
    today = date.today()
    recent = (today - timedelta(days=RECHECK_DAYS)).isoformat()
    todo = sorted(t for t, e in matched.items()
                  if full or t not in state or state[t]["parser_version"] != PARSER_VERSION or e["date"] >= recent)
    progress(0.1, f"Fight week: {len(todo)} of {len(matched)} event articles to read")
    texts: dict[str, dict[str, Any]] = {}
    for i in range(0, len(todo), BATCH * 5):
        chunk = todo[i:i + BATCH * 5]
        old = [t for t in chunk if matched[t]["date"] < recent]
        new = [t for t in chunk if matched[t]["date"] >= recent]
        texts.update(_fetch(client, old, 30 * 24 * 3600))
        texts.update(_fetch(client, new, 3 * 3600))
        progress(0.1 + 0.8 * (i + len(chunk)) / max(1, len(todo)), f"Fight week: read {len(texts)} articles")
    cards = _event_cards(sorted({matched[t]["event_id"] for t in texts}))
    n_miss = n_chg = 0
    with db.session() as conn:
        for t, r in texts.items():
            ev = matched[t]
            card = cards.get(ev["event_id"])
            res = parse_article(r["wikitext"], card, ev["date"]) if card else {"misses": [], "changes": []}
            conn.execute("DELETE FROM weight_misses WHERE event_id=?", (ev["event_id"],))
            conn.execute("DELETE FROM bout_changes WHERE event_id=?", (ev["event_id"],))
            src = f"wikipedia:{r['title']}"
            for m in res["misses"]:
                conn.execute("INSERT OR REPLACE INTO weight_misses VALUES (?,?,?,?,?,?,?)",
                             (ev["event_id"], m["fighter_id"], ev["date"], card["bouts"][m["fighter_id"]][0],
                              m["pounds_over"], src, m["sentence"]))
            for c in res["changes"]:
                days = None
                if c["report_date"] and c["report_date"] <= ev["date"]:
                    days = (date.fromisoformat(ev["date"]) - date.fromisoformat(c["report_date"])).days
                conn.execute("INSERT OR REPLACE INTO bout_changes VALUES (?,?,?,?,?,?,?,?)",
                             (ev["event_id"], c["fighter_id"], ev["date"], card["bouts"][c["fighter_id"]][0],
                              c["report_date"], days, src, c["sentence"]))
            conn.execute("INSERT OR REPLACE INTO fight_week_state VALUES (?,?,?,?,?,?,?,?)",
                         (t, ev["event_id"], ev["date"], r["revid"], PARSER_VERSION, db.utcnow_iso(),
                          len(res["misses"]), len(res["changes"])))
            n_miss += len(res["misses"])
            n_chg += len(res["changes"])
    out = {"articles": len(matched), "read": len(texts), "misses": n_miss, "changes": n_chg}
    progress(1.0, f"Fight week: {out}")
    return out


# --------------------------------------------------------------------------- lookups (features)
def coverage() -> list[dict[str, Any]]:
    """Per year: events read, bouts, weight misses and replacements found."""
    try:
        return db.query("""SELECT substr(e.date, 1, 4) year, COUNT(DISTINCT s.event_id) events_read,
                                  (SELECT COUNT(*) FROM bouts b JOIN events e2 USING(event_id) WHERE substr(e2.date,1,4) = substr(e.date,1,4)) bouts,
                                  (SELECT COUNT(*) FROM weight_misses w WHERE substr(w.event_date,1,4) = substr(e.date,1,4)) misses,
                                  (SELECT COUNT(*) FROM bout_changes c WHERE substr(c.event_date,1,4) = substr(e.date,1,4)) replacements
                           FROM fight_week_state s JOIN events e ON e.event_id = s.event_id GROUP BY 1 ORDER BY 1""")
    except Exception:
        return []


class FightWeek:
    """Point-in-time weigh-in and bout-change facts for the fight-pick features.

    * ``missed(f, when)``: (missed weight at this event 0/1, pounds over) - known from the Friday weigh-ins on.
    * ``misses_before(f, when, years=3)``: weight misses in the ``years`` before ``when`` (earlier events only).
    * ``replacement(f, when)``: (came in as a replacement 0/1, days of notice or NaN).
    Before the first article on record everything is unknown (NaN)."""

    def __init__(self):
        import bisect
        import math

        self._bisect, self._nan = bisect, math.nan
        try:
            self.miss = {(r["fighter_id"], r["event_date"]): r["pounds_over"]
                         for r in db.query("SELECT fighter_id, event_date, pounds_over FROM weight_misses")}
            self.change = {(r["fighter_id"], r["event_date"]): r["days_before"]
                           for r in db.query("SELECT fighter_id, event_date, days_before FROM bout_changes")}
            first = db.query("SELECT MIN(event_date) d FROM fight_week_state")
            self.start = first[0]["d"] if first else None
        except Exception:
            self.miss, self.change, self.start = {}, {}, None
        self.hist: dict[str, list[str]] = {}
        for f, d in self.miss:
            self.hist.setdefault(f, []).append(d)
        for v in self.hist.values():
            v.sort()

    def known(self, when: str) -> bool:
        return self.start is not None and when >= self.start

    def missed(self, f, when) -> tuple[float, float]:
        if not f or not self.known(when):
            return self._nan, self._nan
        k = (f, when)
        if k in self.miss:
            v = self.miss[k]
            return 1.0, float(v) if v is not None else self._nan
        return 0.0, 0.0

    def misses_before(self, f, when, years: int = 3) -> float:
        if not f or not self.known(when):
            return self._nan
        ds = self.hist.get(f, [])
        lo = f"{int(when[:4]) - years}{when[4:]}"
        return float(self._bisect.bisect_left(ds, when) - self._bisect.bisect_left(ds, lo))

    def replacement(self, f, when) -> tuple[float, float]:
        if not f or not self.known(when):
            return self._nan, self._nan
        k = (f, when)
        if k in self.change:
            v = self.change[k]
            return 1.0, float(v) if v is not None else self._nan
        return 0.0, self._nan
