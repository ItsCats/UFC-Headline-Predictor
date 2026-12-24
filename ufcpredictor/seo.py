"""Search-engine pages for the static site.

Search engines (and AI search crawlers, which mostly do not run JavaScript) should find a real page with real
text for every query the site can answer. ``build`` runs at the end of the static export and, from the JSON the
export just wrote, produces:

* one stable URL per event - ``/predictions/ufc-335`` (numbered) or ``/predictions/ufc-fight-night-2027-01-16`` -
  that lives from the first forecast (who will headline?) through fight week (picks for every bout) to a
  "predictions vs results" scorecard after the event;
* one page per announced bout - ``/fights/charles-oliveira-vs-diego-lopes-ufc-335`` - with win %, method and round;
* page data (``data/pages/...``) so the React pages show exactly the same headline, intro and FAQ text;
* an HTML shell for every route with the page's title, description, canonical URL, JSON-LD and a prerendered body
  (headings, text, tables and plain links) inside ``#root`` - React replaces it when the app starts;
* ``sitemap.xml`` with ``lastmod`` dates that change only when a page's content changes (kept in ``seo_pages``),
  ``robots.txt``, Netlify ``_redirects`` (unknown URLs are real 404s) and the IndexNow key file.
"""
from __future__ import annotations

import hashlib
import html as H
import json
import os
import re
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import db
from .logging_setup import get_logger

log = get_logger("seo")

SITE = "MMA Predictor"
DISCLAIMER = ("Predictions are statistical estimates from past UFC data - often wrong, not inside information and not "
              "betting advice. MMA Predictor is an independent project, not affiliated with the UFC.")
# IndexNow (Bing, Yandex, Seznam, Naver...) - the key is public by design: it is served as /<key>.txt
INDEXNOW_KEY = "4f6c2b9a8e1d47c3b5a09d7e6f1c2a38"

TABLE = """CREATE TABLE IF NOT EXISTS seo_pages (path TEXT PRIMARY KEY, hash TEXT NOT NULL, lastmod TEXT NOT NULL)"""


# --------------------------------------------------------------------------- slugs & formatting
def slugify(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


def event_slug(name: str, when: str | None) -> str:
    """Stable per event: 'ufc-335' for numbered events, 'ufc-fight-night-<date>' otherwise (Fight Night names change
    when the main event is announced, the date almost never does)."""
    m = re.match(r"\s*UFC\s+(\d{3,4})\b", name or "")
    if m:
        return f"ufc-{m.group(1)}"
    return f"ufc-fight-night-{when}" if when else slugify(name)


_FIGHTER_SLUGS: dict[str, str] = {}   # fighter_id -> slug, set by build()


def fighter_slugs(fighters: list[tuple[str, str]]) -> dict[str, str]:
    """fighter_id -> URL slug from the name ('diego-lopes'); fighters sharing a name get '-<first 6 of id>'."""
    from collections import Counter

    base = {fid: slugify(name) for fid, name in fighters if name}
    n = Counter(base.values())
    return {fid: (b if n[b] == 1 else f"{b}-{slugify(fid)[:6]}") for fid, b in base.items()}


def fighter_path(fid: str | None) -> str:
    if not fid or fid.startswith("name:"):   # "name:<slug>": a logged fighter without a UFCStats page (live_record)
        return "/fighters"
    return f"/fighters/{_FIGHTER_SLUGS.get(fid) or quote(fid, safe='')}"


def _real_id(fid: str | None) -> str | None:
    """A fighter id the site has a page for (None for live_record's "name:<slug>" stand-ins)."""
    return None if not fid or fid.startswith("name:") else fid


# fight pages of events that are over: /fights/<slug> (and /es, /pt) -> that event's results page (301), so the old
# fight URLs search engines know do not turn into 404s (filled by past_event_pages, written by write())
_PAST_FIGHTS: dict[str, str] = {}
_PAST_COMPARE: dict[str, str] = {}   # /compare/<a>-vs-<b> of finished events -> the event's results


def fight_slug(a: str, b: str, ev_slug: str) -> str:
    return f"{slugify(a)}-vs-{slugify(b)}-{ev_slug}"


def short_name(event_name: str) -> str:
    """'UFC 335: Oliveira vs. Lopes' -> 'UFC 335'; 'UFC Fight Night: Dallas' -> 'UFC Fight Night'."""
    return (event_name or "").split(":")[0].strip()


def nice_date(d: str | None, weekday: bool = True) -> str:
    if not d:
        return "date to be announced"
    try:
        x = date.fromisoformat(d[:10])
    except ValueError:
        return d
    return x.strftime("%A, %B %-d, %Y" if weekday else "%B %-d, %Y")


def pct(p: float | None, digits: int = 0) -> str:
    return "-" if p is None else f"{100 * p:.{digits}f}%"


def method_phrase(method: str | None) -> str:
    return {"KO/TKO": "by KO/TKO", "Submission": "by submission", "Decision": "by decision"}.get(method or "", "")


def round_phrase(pick: dict) -> str:
    r = pick.get("round") or {}
    if pick.get("method") in ("KO/TKO", "Submission") and r.get("round"):
        return f" in round {r['round']}"
    return ""


def tidy(s: str) -> str:
    return re.sub(r"\.\.(?=\s|$)", ".", re.sub(r"\s{2,}", " ", s)).strip()


def e(s: Any) -> str:
    return H.escape("" if s is None else str(s), quote=True)


def _load(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), default=str), encoding="utf-8")


# --------------------------------------------------------------------------- page model
class Page:
    def __init__(self, path: str, title: str, desc: str, body: str, jsonld: list[dict] | None = None,
                 sitemap: bool = True, index: bool = True):
        self.path, self.title, self.desc, self.body = path, title, desc, body
        self.jsonld = jsonld or []
        self.sitemap, self.index = sitemap, index
        self.image: str | None = None   # link-preview image (og_images.py); None = the site default

    def file(self) -> str:
        return "index.html" if self.path == "/" else self.path.lstrip("/") + ".html"


def breadcrumbs(*items: tuple[str, str]) -> dict:
    return {"@type": "BreadcrumbList", "itemListElement": [
        {"@type": "ListItem", "position": i + 1, "name": n, "item": SITE_URL() + p} for i, (n, p) in enumerate(items)]}


def SITE_URL() -> str:
    return os.environ.get("UFCP_SITE_URL", "https://mmapredictor.net").rstrip("/")


def safe_name(s: str) -> str:
    """Same as export.safe_name (data file names)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")[:120] or "x"


def nav_html() -> str:
    links = [("/", "Dashboard"), ("/predictions", "UFC Predictions"), ("/simulator", "Fight Simulator"), ("/dream-fights", "Dream Fights"),
             ("/champions", "Future Champions"), ("/fighters", "Fighters"), ("/insights", "Insights"),
             ("/ufc-schedule", "Schedule"), ("/rankings", "Rankings"), ("/next-fight", "Next Fights"), ("/model", "Model Accuracy"),
             ("/upsets", "Upsets"), ("/about", "About")]
    return ('<nav class="pre-nav" aria-label="Site">' + " · ".join(f'<a href="{p}">{e(t)}</a>' for p, t in links) +
            "</nav>")


def wrap(inner: str) -> str:
    return (f'<div class="prerender">{nav_html()}<main class="pre-main">{inner}</main>'
            f'<footer class="pre-foot"><p>{e(DISCLAIMER)}</p><p><a href="/privacy">Privacy</a> · <a href="/terms">Terms</a> · '
            f'<a href="/model">How accurate is the model?</a></p></footer></div>')


def faq_html(faq: list[dict]) -> str:
    if not faq:
        return ""
    return "<section><h2>Frequently asked questions</h2>" + "".join(
        f"<h3>{e(q['q'])}</h3><p>{e(q['a'])}</p>" for q in faq) + "</section>"


# --------------------------------------------------------------------------- accuracy facts used in the text
def fight_model() -> str:
    try:
        from .model_names import label

        return label("fight")
    except Exception:
        return "the model"


def accuracy_facts(data: Path) -> dict[str, Any]:
    perf = _load(data / "model_performance.json") or {}
    acc = _load(data / "accuracy.json") or {}
    fp = perf.get("fight_picks") or {}
    bo = acc.get("backtest_overall") or {}
    return {"winner": fp.get("winner_accuracy"), "method": fp.get("method_accuracy_given_winner"),
            "exact": fp.get("exact_outcome_accuracy"), "round": fp.get("round_accuracy_finishes"), "n_bouts": fp.get("n_bouts"),
            "years": fp.get("years"), "hl_top1": (bo.get("all_events") or {}).get("top1"),
            "hl_top5": (bo.get("all_events") or {}).get("top5"), "hl_num_top1": (bo.get("numbered") or {}).get("top1"),
            "hl_horizon": bo.get("horizon_days")}


def accuracy_sentence(f: dict) -> str:
    if not f.get("winner"):
        return "The model's accuracy is tested on past events and tracked live on the Model Accuracy page."
    yrs = f.get("years") or []
    span = f" ({yrs[0]}-{yrs[1]})" if len(yrs) == 2 else ""
    return (f"Tested on {f['n_bouts']:,} past UFC fights{span} it was not trained on, the model picked the winner "
            f"{pct(f['winner'])} of the time and the winner plus the method (KO/TKO, submission or decision) "
            f"{pct(f['exact'])} of the time. MMA is unpredictable, so even its most confident picks lose regularly.")


# --------------------------------------------------------------------------- bouts
def bout_line(b: dict) -> str:
    pk = b["pick"]
    loser = b["fighter2"]["name"] if pk["winner"] == b["fighter1"]["name"] else b["fighter1"]["name"]
    return (f"{pk['winner']} to beat {loser} ({pct(pk['p_win'])} to win), most likely "
            f"{method_phrase(pk['method'])}{round_phrase(pk)}")


def fight_page_data(b: dict, ev: dict, f: dict) -> dict:
    a, c = b["fighter1"]["name"], b["fighter2"]["name"]
    pk = b["pick"]
    loser = c if pk["winner"] == a else a
    sev = short_name(ev["name"])
    title = f"{a} vs. {c} Prediction: Win %, Method & Round | {sev} | {SITE}"
    h1 = f"{a} vs. {c} prediction"
    rounds = b.get("scheduled_rounds") or 3
    kind = "title fight" if b.get("title_fight") else ("main event" if b.get("is_main_event") else "bout")
    intro = (f"{a} and {c} meet in a {rounds}-round {b.get('weight_class') or ''} {kind} at {ev['name']} on "
             f"{nice_date(ev['date'])}{' in ' + ev['location'] if ev.get('location') else ''}. "
             f"The model picks {pk['winner']} ({pct(pk['p_win'])} to win), most likely {method_phrase(pk['method'])}"
             f"{round_phrase(pk)}. Chance the fight ends by decision: {pct(b.get('p_decision'))}, by KO/TKO: "
             f"{pct(b.get('p_ko'))}, by submission: {pct(b.get('p_sub'))}.").replace("  ", " ")
    why = (b.get("why") or {}).get("summary")
    faq = [
        {"q": f"Who will win {a} vs. {c}?",
         "a": f"The model gives {pk['winner']} a {pct(pk['p_win'])} chance to beat {loser}." + (f" {why}" if why else "")},
        {"q": f"How will {a} vs. {c} end?",
         "a": f"Most likely result: {pk['winner']} {method_phrase(pk['method'])}{round_phrase(pk)} "
              f"({pct(pk.get('p_method'))}). Overall: decision {pct(b.get('p_decision'))}, KO/TKO {pct(b.get('p_ko'))}, "
              f"submission {pct(b.get('p_sub'))}."},
        {"q": f"When is {a} vs. {c}?",
         "a": f"At {ev['name']} on {nice_date(ev['date'])}" + (f" in {ev['location']}." if ev.get("location") else ".")},
        {"q": "How accurate are these predictions?", "a": accuracy_sentence(f)},
    ]
    intro = tidy(intro)
    faq = [{"q": q["q"], "a": tidy(q["a"])} for q in faq]
    return {"title": title, "h1": h1, "intro": intro, "faq": faq,
            "description": f"{a} vs. {c} prediction for {sev}: {pk['winner']} {pct(pk['p_win'])} to win, most likely "
                           f"{method_phrase(pk['method'])}{round_phrase(pk)}. Method and round probabilities and the "
                           f"reasons behind the pick."}


def conf_tier(p: float | None) -> str:
    from .track_record import tier

    return tier(p) or "-"


def factor_points(impact: float, p_win: float) -> int:
    """A factor's log-odds contribution as approximate percentage points of win chance (d p = p (1 - p) d logit)."""
    return int(round(100 * impact * p_win * (1 - p_win)))


def changes_html(changes: list[dict]) -> str:
    if not changes:
        return ""
    return ("<h2>Pick changes</h2><p>Picks are recomputed every day; these changed since they were first published:</p><ul>"
            + "".join(f"<li>{e(c['fight'])}: first {e(c['first_pick'])} ({pct(c['first_p'])}, {e((c['first_at'] or '')[:10])}), "
                      f"now {e(c['last_pick'])} ({pct(c['last_p'])})</li>" for c in changes) + "</ul>")


def bout_table(bouts: list[dict], slugs: dict[int, str]) -> str:
    rows = []
    for i, b in enumerate(bouts):
        pk = b["pick"]
        label = f"{b['fighter1']['name']} vs. {b['fighter2']['name']}"
        link = f'<a href="/fights/{slugs[i]}">{e(label)}</a>' if i in slugs else e(label)
        tag = " (main event)" if b.get("is_main_event") else ""
        rows.append(f"<tr><td>{link}{tag}</td><td>{e(pk['winner'])}</td><td>{pct(pk['p_win'])}</td><td>{e(conf_tier(pk['p_win']))}</td>"
                    f"<td>{e(pk['method'])}</td><td>{e((pk.get('round') or {}).get('round') or '-') if pk['method'] != 'Decision' else '-'}</td></tr>")
    return ("<table><thead><tr><th>Fight</th><th>Pick</th><th>Win %</th><th>Confidence</th><th>Method</th><th>Round</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


# --------------------------------------------------------------------------- finish history by round
def round_history(fighter_ids: list[str | None], before: str | None) -> dict[str, dict]:
    """Each fighter's UFC finishes by round from the bouts before ``before`` (an ISO date; None = all):
    {fighter_id: {"won": {"KO/TKO": {round: n}, "SUB": {...}}, "lost": {...}, "dec_won": n, "dec_lost": n, "fights": n}}.
    Context for the fight page only - the round pick itself comes from the round model."""
    ids = sorted({x for x in fighter_ids if x})
    if not ids:
        return {}
    q = ",".join("?" * len(ids))
    try:
        rows = db.query(f"""SELECT b.fighter1_id, b.fighter2_id, b.winner_id, b.result, b.method, b.round
                            FROM bouts b JOIN events e USING(event_id)
                            WHERE (b.fighter1_id IN ({q}) OR b.fighter2_id IN ({q})) AND (? IS NULL OR e.date < ?)""",
                        ids + ids + [before, before])
    except Exception as exc:   # no database (tests of the page builder without one)
        log.info("round history unavailable: %s", exc)
        return {}
    out = {fid: {"won": {"KO/TKO": {}, "SUB": {}}, "lost": {"KO/TKO": {}, "SUB": {}}, "dec_won": 0, "dec_lost": 0,
                 "fights": 0} for fid in ids}
    for r in rows:
        for fid in (r["fighter1_id"], r["fighter2_id"]):
            if fid not in out:
                continue
            h = out[fid]
            h["fights"] += 1
            if r["result"] != "win" or not r["winner_id"]:
                continue
            side = "won" if r["winner_id"] == fid else "lost"
            m = r["method"] or ""
            if m in ("KO/TKO", "SUB") and r["round"]:
                d = h[side][m]
                d[int(r["round"])] = d.get(int(r["round"]), 0) + 1
            elif m.startswith("DEC"):
                h["dec_" + side] += 1
    return out


def _rounds_text(d: dict[int, int], word: str = "round") -> str:
    return ", ".join(f"{word} {k}: {d[k]}" for k in sorted(d))


def round_history_rows(b: dict, hist: dict[str, dict]) -> list[dict]:
    """Page data for the fight page: one entry per fighter with the counts (the React page and the localized pages
    format these themselves) and an English line."""
    rows = []
    for f_ in (b["fighter1"], b["fighter2"]):
        h = hist.get(f_.get("fighter_id") or "")
        if not h or not h["fights"]:
            continue
        won, lost = h["won"], h["lost"]
        parts = []
        for m, lbl in (("KO/TKO", "KO/TKO"), ("SUB", "submission")):
            n = sum(won[m].values())
            parts.append(f"{n} by {lbl}" + (f" ({_rounds_text(won[m])})" if n else ""))
        parts.append(f"{h['dec_won']} by decision")
        lp = [f"{sum(lost[m].values())} by {lbl} ({_rounds_text(lost[m])})"
              for m, lbl in (("KO/TKO", "KO/TKO"), ("SUB", "submission")) if lost[m]]
        line = (f"{f_['name']} - UFC wins: " + "; ".join(parts) + ". Stopped: "
                + ("; ".join(lp) if lp else "never") + f" (in {h['fights']} UFC fights).")
        rows.append({"name": f_["name"], "fighter_id": f_.get("fighter_id"), "fights": h["fights"],
                     "won": {m: {str(k): v for k, v in won[m].items()} for m in won},
                     "lost": {m: {str(k): v for k, v in lost[m].items()} for m in lost},
                     "dec_won": h["dec_won"], "dec_lost": h["dec_lost"], "line": line})
    return rows


def round_history_html(rows: list[dict]) -> str:
    if not rows:
        return ""
    return ("<h2>Finish history by round</h2><p>How each fighter's UFC fights have ended, by round. Context only: "
            "about half of all UFC finishes come in round 1, and the model's round pick uses this history along with "
            "that base rate.</p><ul>" + "".join(f"<li>{e(r['line'])}</li>" for r in rows) + "</ul>")


# --------------------------------------------------------------------------- bonus picks (BonusCast)
def bonus_section(bp: dict | None) -> dict | None:
    """The event page's "Bonus picks" text from data/bonuses/<event>.json. The React page shows these strings
    verbatim (after the model name), so the prerendered page and the app read the same."""
    if not bp or not bp.get("bouts"):
        return None
    ex = bp.get("expected") or {}
    rest = ("estimates each fight's chance of earning a fight-night bonus. Expected on a card like this: about "
            f"{max(1, round(ex.get('fotn') or 1))} Fight of the Night and {max(1, round(ex.get('potn') or 2))} "
            "Performance of the Night awards. Predictions only, not betting advice.")
    fotn = [{"fight": x["fight"], "p": x["p"], "line": tidy(f"{x['fight']} - {pct(x['p'])}: {x.get('reason') or ''}").rstrip(": ")}
            for x in bp.get("top_fotn") or []]
    potn = [{"fight": x["fight"], "p": x["p"],
             "line": tidy(f"{x['fight']} - {pct(x['p'])}, most likely for {x.get('lean')}: {x.get('reason') or ''}").rstrip(": ")}
            for x in bp.get("top_potn") or []]
    return {"model": (bp.get("model") or {}).get("label") or "BonusCast", "intro": rest, "fotn": fotn, "potn": potn}


def bonus_html(sec: dict | None) -> str:
    if not sec:
        return ""
    return (f"<h2>Bonus picks</h2><p>{e(sec['model'])} {e(sec['intro'])}</p>"
            + "<h3>Fight of the Night</h3><ul>" + "".join(f"<li>{e(x['line'])}</li>" for x in sec["fotn"]) + "</ul>"
            + "<h3>Performance of the Night</h3><ul>" + "".join(f"<li>{e(x['line'])}</li>" for x in sec["potn"]) + "</ul>")


def find_bonus_bout(bp: dict | None, a: dict, c: dict) -> dict | None:
    """The bonus file's entry for one fight: matched by the two fighter ids, else by the two names."""
    if not bp:
        return None
    want = {x for x in (a.get("fighter_id"), c.get("fighter_id")) if x}
    names = {a.get("name"), c.get("name")}
    for b in bp.get("bouts") or []:
        ids = {x for x in (b["fighter1"].get("fighter_id"), b["fighter2"].get("fighter_id")) if x}
        if (len(want) == 2 and ids == want) or {b["fighter1"]["name"], b["fighter2"]["name"]} == names:
            return b
    return None


def bonus_bout(bp: dict | None, a: dict, c: dict) -> dict | None:
    """One fight's bonus chances (fight page)."""
    b = find_bonus_bout(bp, a, c)
    if not b:
        return None
    n = len(bp.get("bouts") or [])
    line = (f"Fight of the Night: {pct(b['p_fotn'])} (#{b['rank_fotn']} of {n} fights on the card). "
            f"Performance of the Night: {pct(b['p_potn'])} (#{b['rank_potn']} of {n}), most likely for "
            f"{b['potn_lean']['name']}.")
    return {"model": (bp.get("model") or {}).get("label") or "BonusCast", "p_fotn": b["p_fotn"],
            "p_potn": b["p_potn"], "line": tidy(line),
            "reasons": [tidy(r) for r in (b.get("fotn_reason"), b.get("potn_reason")) if r]}


def bonus_bout_html(bb: dict | None) -> str:
    if not bb:
        return ""
    return (f"<h2>Bonus chances</h2><p>{e(bb['model'])} - {e(bb['line'])}</p>"
            + ("<ul>" + "".join(f"<li>{e(r)}</li>" for r in bb["reasons"]) + "</ul>" if bb["reasons"] else ""))


# --------------------------------------------------------------------------- events
def upcoming_event_pages(data: Path, f: dict) -> tuple[list[Page], list[dict], dict[str, dict]]:
    """Pages for every upcoming/hypothetical event and every announced bout. Returns (pages, events, next_fight)."""
    pidx = (_load(data / "predictions" / "index.json") or {}).get("events", [])
    picks_idx = (_load(data / "picks" / "index.json") or {}).get("events", [])
    picks_by_id = {p["event_id"]: p for p in picks_idx}
    events: list[dict] = []
    seen: set[str] = set()
    for p in pidx:
        res = _load(data / p["file"]) or {}
        ev = res.get("event") or {}
        eid = ev.get("event_id") or p.get("key")
        slug = event_slug(p["name"], p.get("date"))
        if slug in seen:
            slug = f"{slug}-{p.get('date')}"
        seen.add(slug)
        pk = None
        if eid in picks_by_id:
            pk = _load(data / "picks" / f"{safe_name(eid)}.json")
        events.append({"slug": slug, "key": p["key"], "name": p["name"], "date": p.get("date"),
                       "hypothetical": bool(p.get("hypothetical")), "location": ev.get("location"),
                       "event_type": ev.get("event_type"), "res": res, "picks": pk})
        events[-1]["bonus"] = _load(data / "bonuses" / f"{safe_name(eid)}.json") if eid else None   # BonusCast
    pages: list[Page] = []
    next_fight: dict[str, dict] = {}
    for ev in events:
        pgs, info = _event_pages(ev, events, f)
        pages += pgs
        for fid, nf in info.items():
            next_fight.setdefault(fid, nf)
    return pages, events, next_fight


def _event_pages(ev: dict, events: list[dict], f: dict) -> tuple[list[Page], dict[str, dict]]:
    res, pk = ev["res"], ev["picks"]
    name, sev, slug = ev["name"], short_name(ev["name"]), ev["slug"]
    bouts = [b for b in (pk or {}).get("bouts", []) if b.get("pick")]
    main = next((b for b in bouts if b.get("is_main_event")), None)
    ann = res.get("announced_main_event")
    matchups = res.get("matchups") or []
    where = f" in {ev['location']}" if ev.get("location") else ""
    when = nice_date(ev["date"])
    path = f"/predictions/{slug}"
    fight_slugs = {i: fight_slug(b["fighter1"]["name"], b["fighter2"]["name"], slug) for i, b in enumerate(bouts)}
    # ---- text
    vs = f"{ann['fighter1']} vs. {ann['fighter2']}" if ann else None
    if ev["hypothetical"]:
        title = f"{sev} Predictions: Who Will Headline {sev}? | {SITE}"
        h1 = f"{sev} predictions: who will headline?"
        intro = (f"{sev} is not on the official UFC schedule yet; the model expects it around {nice_date(ev['date'], False)}. "
                 f"Below are the pairings most likely to headline it, from current rankings, activity and booking patterns.")
    elif main and vs:
        title = f"{sev} Predictions & Picks: {vs} + Every Fight | {SITE}"
        h1 = f"{name} predictions & picks"
        intro = (f"{name} takes place on {when}{where}. In the main event {fight_model()} picks {bout_line(main)}. "
                 f"Below: winner, method and round predictions for all {len(bouts)} announced fights.")
    elif vs:
        title = f"{sev} Predictions: {vs} | {SITE}"
        h1 = f"{name} predictions"
        intro = f"{name} takes place on {when}{where}, headlined by {vs}. Fight picks appear here as bouts are confirmed."
    else:
        label = f"{sev} ({nice_date(ev['date'], False)})" if not re.match(r"UFC \d", sev) else sev
        title = f"{label} Predictions: Who Will Headline? | {SITE}"
        h1 = f"{name} predictions: who will headline?"
        intro = (f"{name} takes place on {when}{where}. The main event has not been announced yet; "
                 + (f"the model's most likely headliner is {matchups[0]['fighter1']['name']} vs. "
                    f"{matchups[0]['fighter2']['name']} ({pct(matchups[0]['probability'], 1)})." if matchups else "")
                 + (f" Picks for the {len(bouts)} fights announced so far are below." if bouts else ""))
    faq = []
    if not ev["hypothetical"]:
        faq.append({"q": f"When is {sev}?", "a": f"{name} takes place on {when}{where}."})
    if vs:
        faq.append({"q": f"Who is fighting in the {sev} main event?", "a": f"{vs} headlines {name}."})
    elif matchups:
        top = "; ".join(f"{m['fighter1']['name']} vs. {m['fighter2']['name']} ({pct(m['probability'], 1)})" for m in matchups[:3])
        faq.append({"q": f"Who will headline {sev}?",
                    "a": f"Not announced yet. The model's most likely main events: {top}. Even the top pick is far from "
                         f"certain - many pairings are possible."})
    if main:
        faq.append({"q": f"Who will win {main['fighter1']['name']} vs. {main['fighter2']['name']}?",
                    "a": f"The model picks {bout_line(main)}."})
    faq.append({"q": "How accurate are these predictions?", "a": accuracy_sentence(f)})
    intro = tidy(intro)
    faq = [{"q": q["q"], "a": tidy(q["a"])} for q in faq]
    desc = (intro[:155].rsplit(" ", 1)[0] + "...") if len(intro) > 158 else intro
    # ---- body
    parts = [f"<h1>{e(h1)}</h1>", f"<p>{e(intro)}</p>"]
    if bouts:
        parts.append(f"<h2>{e(sev)} fight picks: winner, method and round</h2>" + bout_table(bouts, fight_slugs))
        for i, b in enumerate(bouts):
            w = (b.get("why") or {}).get("summary")
            if w:
                parts.append(f'<p><a href="/fights/{fight_slugs[i]}">{e(b["fighter1"]["name"])} vs. {e(b["fighter2"]["name"])}</a>: {e(w)}</p>')
    bsec = bonus_section(ev.get("bonus"))
    parts.append(bonus_html(bsec))
    if matchups and not (main and vs):
        rows = "".join(f"<tr><td>{m['rank']}</td><td>{e(m['fighter1']['name'])} vs. {e(m['fighter2']['name'])}</td>"
                       f"<td>{e(m.get('division') or '')}</td><td>{pct(m['probability'], 1)}</td></tr>" for m in matchups[:10])
        parts.append(f"<h2>Most likely {e(sev)} main events</h2><table><thead><tr><th>#</th><th>Pairing</th><th>Division</th>"
                     f"<th>Chance to headline</th></tr></thead><tbody>{rows}</tbody></table>")
    from . import track_record as T

    extras = T.event_extras(ev["key"], name, ev["date"] or "", past=False, bouts=bouts)
    st = extras.get("start") or {}
    if st.get("first_bout_utc"):
        parts.insert(2, f"<p>Start times (UTC): first fight {e(st['first_bout_utc'].replace('T', ' ').replace('Z', ''))}, main card "
                        f"{e((st.get('main_card_utc') or '').replace('T', ' ').replace('Z', ''))}.</p>")
    if extras.get("disagreements"):
        parts.append("<h2>Where the model disagrees with the betting favourite</h2><p>The model has historically been right "
                     "less than half the time when it disagrees with the favourite - these are its boldest calls:</p><ul>"
                     + "".join(f"<li>{e(x['fight'])}: model picks {e(x['model_pick'])} ({pct(x['p_win'])}); favourite "
                               f"{e(x['favourite'])}</li>" for x in extras["disagreements"]) + "</ul>")
    parts.append(changes_html(extras.get("pick_changes") or []))
    parts.append(faq_html(faq))
    others = [x for x in events if x["slug"] != slug][:8]
    if others:
        parts.append("<h2>Other upcoming UFC predictions</h2><ul>" + "".join(
            f'<li><a href="/predictions/{x["slug"]}">{e(x["name"])}</a> - {e(nice_date(x["date"], False))}</li>' for x in others) + "</ul>")
    parts.append('<p><a href="/simulator">Simulate any fight in the Fight Simulator</a> · <a href="/predictions">All UFC predictions</a></p>')
    jsonld = [breadcrumbs(("UFC Predictions", "/predictions"), (sev, path))]
    if not ev["hypothetical"] and ev.get("date"):
        se = {"@type": "SportsEvent", "name": name, "startDate": ev["date"], "sport": "Mixed martial arts",
              "eventStatus": "https://schema.org/EventScheduled", "url": SITE_URL() + path,
              "organizer": {"@type": "Organization", "name": "UFC", "url": "https://www.ufc.com"}}
        if ev.get("location"):
            se["location"] = {"@type": "Place", "name": ev["location"], "address": ev["location"]}
        if vs:
            se["competitor"] = [{"@type": "Person", "name": ann["fighter1"]}, {"@type": "Person", "name": ann["fighter2"]}]
        jsonld.append(se)
    pages = [Page(path, title, desc, wrap("".join(parts)), jsonld)]
    page_data = {"slug": slug, "path": path, "status": "hypothetical" if ev["hypothetical"] else "upcoming",
                 "name": name, "short_name": sev, "date": ev["date"], "location": ev.get("location"), "event_id": ev["key"],
                 "title": title, "h1": h1, "intro": intro, "faq": faq,
                 "fights": [{"slug": fight_slugs[i], "label": f"{b['fighter1']['name']} vs. {b['fighter2']['name']}",
                             "fighter1_id": b["fighter1"]["fighter_id"], "fighter2_id": b["fighter2"]["fighter_id"],
                             "main": bool(b.get("is_main_event"))} for i, b in enumerate(bouts)],
                 "others": [{"slug": x["slug"], "name": x["name"], "date": x["date"]} for x in others], **extras}
    if bsec:
        page_data["bonuses"] = bsec
    ev["page_data"] = page_data
    next_fight: dict[str, dict] = {}
    evinfo = {"slug": slug, "name": name, "date": ev["date"], "location": ev.get("location")}
    hist = round_history([x.get("fighter_id") for b in bouts for x in (b["fighter1"], b["fighter2"])], ev.get("date"))
    for i, b in enumerate(bouts):
        fd = fight_page_data(b, evinfo, f)
        fs = fight_slugs[i]
        a, c = b["fighter1"], b["fighter2"]
        body = [f"<h1>{e(fd['h1'])}</h1>", f"<p>{e(fd['intro'])}</p>"]
        pkk = b["pick"]
        body.append("<h2>Fight prediction</h2><table><tbody>"
                    f"<tr><th>Pick</th><td>{e(pkk['winner'])} ({pct(pkk['p_win'])})</td></tr>"
                    f"<tr><th>Most likely method</th><td>{e(pkk['method'])} ({pct(pkk.get('p_method'))})</td></tr>"
                    + "".join(f"<tr><th>{e(lbl)}</th><td>{pct(b['outcomes'].get(k))}</td></tr>" for k, lbl in
                              (("A_KO", f"{a['name']} by KO/TKO"), ("A_SUB", f"{a['name']} by submission"),
                               ("A_DEC", f"{a['name']} by decision"), ("B_KO", f"{c['name']} by KO/TKO"),
                               ("B_SUB", f"{c['name']} by submission"), ("B_DEC", f"{c['name']} by decision"))
                              if b.get("outcomes"))
                    + "</tbody></table>")
        why = b.get("why") or {}
        if why.get("factors_for") or why.get("factors_against"):
            body.append(f"<h2>Why this pick</h2><p>Confidence: {e(conf_tier(pkk['p_win']))}. Points are the approximate "
                        f"change in {e(pkk['winner'])}'s win chance from each factor.</p><ul>" + "".join(
                f"<li><strong>{e(x['label'])}</strong> ({factor_points(x['impact'], pkk['p_win']):+d} pts): {e(x['detail'])}</li>"
                for x in (why.get("factors_for") or []) + (why.get("factors_against") or [])) + "</ul>")
        rh = round_history_rows(b, hist)
        body.append(round_history_html(rh))
        bb = bonus_bout(ev.get("bonus"), a, c)
        body.append(bonus_bout_html(bb))
        body.append(faq_html(fd["faq"]))
        body.append(f'<p><a href="{fighter_path(a.get("fighter_id"))}">{e(a["name"])} stats &amp; record</a> · '
                    f'<a href="{fighter_path(c.get("fighter_id"))}">{e(c["name"])} stats &amp; record</a> · '
                    f'<a href="{path}">All {e(sev)} predictions</a></p>')
        jl = [breadcrumbs(("UFC Predictions", "/predictions"), (sev, path), (f"{a['name']} vs. {c['name']}", f"/fights/{fs}"))]
        if ev.get("date"):
            jl.append({"@type": "SportsEvent", "name": f"{a['name']} vs. {c['name']}", "startDate": ev["date"],
                       "sport": "Mixed martial arts", "eventStatus": "https://schema.org/EventScheduled",
                       "url": SITE_URL() + f"/fights/{fs}", "superEvent": {"@type": "SportsEvent", "name": name},
                       "competitor": [{"@type": "Person", "name": a["name"]}, {"@type": "Person", "name": c["name"]}],
                       **({"location": {"@type": "Place", "name": ev["location"], "address": ev["location"]}}
                          if ev.get("location") else {})})
        pages.append(Page(f"/fights/{fs}", fd["title"], fd["description"], wrap("".join(body)), jl))
        ev.setdefault("fight_data", []).append({**fd, "slug": fs, "event": {**evinfo, "short_name": sev, "path": path}, "bout": b,
                                                **({"bonus": bb} if bb else {}), **({"round_history": rh} if rh else {})})
        for side, opp in ((a, c), (c, a)):
            if side.get("fighter_id"):
                next_fight[side["fighter_id"]] = {"opponent": opp["name"], "opponent_id": opp.get("fighter_id"),
                                                  "method": pkk.get("method"),
                                                  "event": name, "event_path": path, "date": ev["date"],
                                                  "fight_path": f"/fights/{fs}", "pick": pkk["winner"], "p_win": pkk["p_win"]}
    return pages, next_fight


METHOD_NAMES = {"DEC_U": "Unanimous decision", "DEC_S": "Split decision", "DEC_M": "Majority decision", "SUB": "Submission",
                "KO/TKO": "KO/TKO", "Decision": "Decision", "Submission": "Submission"}


def _result_bout(r: dict) -> dict | None:
    """The bouts-table row (with its event's location) behind a logged pick, once UFCStats has the result."""
    d = date.fromisoformat(r["event_date"])
    rows = db.query("""SELECT b.*, e.location_raw FROM bouts b JOIN events e USING(event_id) WHERE e.date BETWEEN ? AND ?
                       AND ((b.fighter1_id=? AND b.fighter2_id=?) OR (b.fighter1_id=? AND b.fighter2_id=?))""",
                    ((d - timedelta(days=2)).isoformat(), (d + timedelta(days=2)).isoformat(),
                     r["fighter1_id"], r["fighter2_id"], r["fighter2_id"], r["fighter1_id"]))
    return rows[0] if rows else None


_STRIKE = re.compile(r"^(Punch|Kick|Knee|Elbow)e?s? to (Head|Body|Leg) (?:At|From|On|In) (Distance|Clinch|Ground)\s*(.*)$", re.I)


def strike_detail(d: str) -> str:
    """UFCStats' 'Kick to Head At DistanceWheel Kick' / 'Punch to Head On Ground' -> 'wheel kick' / 'punch to the
    head on the ground'; other details (submission names) pass through."""
    m = _STRIKE.match(d)
    if not m:
        return d
    kind, target, pos, tech = m.groups()
    if tech.strip():
        return tech.strip()
    return f"{kind.lower()} to the {target.lower()}" + (" on the ground" if pos.lower() == "ground" else "")


def finish_phrase(method: str | None, detail: str | None, rnd: int | None, time_sec: int | None) -> str:
    """'by KO/TKO (punches) in round 2 (3:14)' / 'by unanimous decision'."""
    m = METHOD_NAMES.get(method or "", method or "")
    if not m:
        return ""
    det = strike_detail((detail or "").strip().rstrip("."))
    det = det if det and len(det) <= 40 and not re.search(r"\d", det) and "decision" not in m.lower() else ""
    out = f"by {m.lower() if m != 'KO/TKO' else m}" + (f" ({det.lower()})" if det else "")
    if rnd and "decision" not in m.lower():
        out += f" in round {rnd}" + (f" ({time_sec // 60}:{time_sec % 60:02d})" if time_sec else "")
    return out


def next_fight_link(fid: str | None, data: Path) -> str | None:
    """The fighter's MatchCast page, when one is exported."""
    if fid and (data / "nextfight" / f"{safe_name(fid)}.json").exists():
        return "/next-fight/" + fighter_path(fid).rsplit("/", 1)[-1]
    return None


def version_items(r: dict, names: dict) -> dict[str, Any]:
    """Both KnockoutCast versions' picks behind a logged pick, scored, for the results pages (``versions.both_picks``):
    ``{"published": "stats" | "market", "line": bool | None, "stats_only": pick, "with_odds": pick | None}`` with pick =
    ``{"pick", "p_win", "method", "outcome", "method_hit"}``. Only who was picked, the model's chance and the method -
    no odds. ``with_odds`` is None for picks from before the odds version existed (Nov 17, 2026)."""
    from . import versions as V

    bp = V.both_picks(r)

    def item(pk: dict | None) -> dict | None:
        if pk is None:
            return None
        h = V.hit(pk, r)
        return {"pick": names.get(pk["winner_id"]) or pk["winner"] or r["winner_name"], "p_win": pk["p_win"], "method": pk["method"],
                "outcome": None if h is None else "correct" if h[0] else "wrong", "method_hit": None if h is None else h[1]}

    return {"published": bp["published"], "line": bp["line"], "stats_only": item(bp["stats"]), "with_odds": item(bp["market"])}


def _tally(rows: list[dict], key: str) -> dict[str, int]:
    """Scored fights, winners right and winner-and-method calls of one version over result rows."""
    xs = [r[key] for r in rows if r.get(key) and r[key]["outcome"]]
    return {"scored": len(xs), "winner_hits": sum(x["outcome"] == "correct" for x in xs), "method_hits": sum(bool(x["method_hit"]) for x in xs)}


def past_event_pages(data: Path, f: dict, upcoming_slugs: set[str]) -> tuple[list[Page], list[dict]]:
    """Results recaps for events that have happened: every winner (method, round, time), the main-event result up
    front, the model's picks against the results (from the pick log), upsets and who the winners may fight next."""
    rows = db.query("""SELECT * FROM pick_log WHERE kind='last' AND event_date < ? ORDER BY event_date DESC, is_main_event DESC""",
                    (date.today().isoformat(),))
    by_ev: dict[str, list[dict]] = {}
    for r in rows:
        by_ev.setdefault(r["event_id"], []).append(r)
    pages, out = [], []
    for eid, rs in by_ev.items():
        name, d = rs[0]["event_name"], rs[0]["event_date"]
        slug = event_slug(name, d)
        if slug in upcoming_slugs:
            continue
        sev = short_name(name)
        path = f"/predictions/{slug}"
        scored = [r for r in rs if r["status"] == "scored"]
        hits = sum(1 for r in scored if r["winner_hit"])
        mhits = sum(1 for r in scored if r["winner_hit"] and r["method_hit"])
        from . import track_record as T

        extras = T.event_extras(eid, name, d, past=True)
        vf = extras.get("vs_favourites") or {}
        if scored:
            record = (f"The model's last picks before fight night got {hits} of {len(scored)} winners right "
                      f"({pct(hits / len(scored))}) and {mhits} winner-and-method calls"
                      + (f"; betting favourites won {vf['favourites']} of the {vf['n']} fights that had one (model "
                         f"{vf['model']} of {vf['n']})" if vf.get("n") else "")
                      + ". Draws, no contests and cancelled bouts are left out.")
        else:
            record = ("Results are scored automatically once they are published - below are the model's final picks "
                      "made before fight night.")
        res_rows, table = [], []
        id_names = {x["fighter_id"]: x["name"] for x in db.query(
            "SELECT fighter_id, name FROM fighters WHERE fighter_id IN (%s)" % ",".join("?" * (2 * len(rs))),
            tuple(v for r in rs for v in (r["fighter1_id"], r["fighter2_id"])))}
        for r in rs:   # the fight-page slugs this event's bouts had (logged and current spellings, both orders)
            nm = [(r["fighter1_name"], r["fighter2_name"])]
            nm += [(id_names.get(r["fighter1_id"]) or r["fighter1_name"], id_names.get(r["fighter2_id"]) or r["fighter2_name"])]
            for x, y in nm:
                if x and y:
                    _PAST_FIGHTS.setdefault(fight_slug(x, y, slug), path)
                    _PAST_FIGHTS.setdefault(fight_slug(y, x, slug), path)
                    _PAST_COMPARE[f"{slugify(x)}-vs-{slugify(y)}"] = path
                    _PAST_COMPARE[f"{slugify(y)}-vs-{slugify(x)}"] = path
        for r in rs:
            # names from the ids (the logged text can be crossed for late replacements; scoring uses the ids)
            r = dict(r)
            for k in ("1", "2"):
                r[f"fighter{k}_name"] = id_names.get(r[f"fighter{k}_id"]) or r[f"fighter{k}_name"]
            r["winner_name"] = id_names.get(r["winner_id"]) or r["winner_name"]
            names = {r["fighter1_id"]: r["fighter1_name"], r["fighter2_id"]: r["fighter2_name"]}
            actual = names.get(r["actual_winner_id"]) if r["actual_winner_id"] else None
            outcome = (("draw / no contest" if r["actual_method"] else "cancelled or changed")
                       if r["status"] == "no_contest_or_cancelled" else
                       "pending" if r["status"] != "scored" else
                       ("correct" if r["winner_hit"] else "wrong"))
            bt = _result_bout(r) if r["status"] == "scored" or r["actual_method"] else None
            loser_id = (r["fighter2_id"] if r["actual_winner_id"] == r["fighter1_id"] else r["fighter1_id"]) if actual else None
            item = {"fight": f"{r['fighter1_name']} vs. {r['fighter2_name']}", "main": bool(r["is_main_event"]),
                    "pick": r["winner_name"], "p_win": r["p_win"], "method": r["method"], "round": r["round"],
                    "actual_winner": actual, "actual_method": r["actual_method"], "actual_round": r["actual_round"],
                    "outcome": outcome, "method_hit": bool(r["method_hit"]) if r["status"] == "scored" else None,
                    "fighter1_id": _real_id(r["fighter1_id"]), "fighter2_id": _real_id(r["fighter2_id"]),
                    "winner_id": _real_id(r["actual_winner_id"]) if actual else None, "loser": names.get(loser_id) if loser_id else None,
                    "result_text": (f"{actual} def. {names.get(loser_id)} "
                                    + finish_phrase(bt["method"] if bt else r["actual_method"], bt["details"] if bt else None,
                                                    r["actual_round"], bt["time_sec"] if bt else None)).strip() if actual else
                                   (f"{r['fighter1_name']} vs. {r['fighter2_name']} ended in a "
                                    + {"DEC_M": "majority draw", "DEC_S": "split draw", "DEC_U": "unanimous draw"}.get(
                                        bt["method"], "no contest" if bt["result"] == "nc" else "draw")
                                    if bt and bt["result"] in ("draw", "nc") else None),
                    "weight_class": bt["weight_class"] if bt else None, "title": bool(bt["is_title_bout"]) if bt else False,
                    "order": bt["bout_order"] if bt else (0 if r["is_main_event"] else 99),
                    "location": bt["location_raw"] if bt else None}
            item.update(version_items(r, {**names, r["winner_id"]: r["winner_name"]}))
            res_rows.append(item)
            shown = actual or ("Draw" if item["actual_method"] else "-")
            table.append(f"<tr><td>{e(item['fight'])}{' (main event)' if item['main'] else ''}</td><td>{e(item['pick'])} "
                         f"({pct(item['p_win'])}, {e(item['method'])})</td><td>{e(shown)}"
                         f"{' - ' + e(METHOD_NAMES.get(item['actual_method'] or '', item['actual_method'])) if item['actual_method'] else ''}"
                         f"</td><td>{e(outcome)}</td>")
        order = sorted(range(len(res_rows)), key=lambda i: (res_rows[i]["order"], not res_rows[i]["main"]))
        res_rows = [res_rows[i] for i in order]
        table = [table[i] for i in order]
        # both versions exist from Nov 17, 2026 on: which one was published on this card, and how the other one did
        odds_era = any(x["with_odds"] for x in res_rows)
        published = "market" if any(x["published"] == "market" for x in res_rows) else "stats"
        other = {"market": "stats_only", "stats": "with_odds"}[published]
        tally = {"stats_only": _tally(res_rows, "stats_only"), "with_odds": _tally(res_rows, "with_odds") if odds_era else None}
        o_name = {"stats_only": "Stats only", "with_odds": "With betting odds"}[other]
        if odds_era:
            for i, x in enumerate(res_rows):
                o = x[other]
                table[i] += (f"<td>{e(o['pick'])} ({pct(o['p_win'])}, {e(o['method'])}){' - ' + e(o['outcome']) if o['outcome'] else ''}</td>"
                             if o else "<td>-</td>")
        table = [t + "</tr>" for t in table]
        main_r = next((x for x in res_rows if x["main"] and x["result_text"]), None)
        loc = next((x["location"] for x in res_rows if x.get("location")), None)
        headline = main_sentence = None
        if main_r:
            ttl = f" in a {main_r['weight_class'].lower()} title fight" if main_r["title"] and main_r.get("weight_class") else ""
            main_sentence = f"{main_r['result_text'].replace(' def. ', ' beat ', 1)}{ttl}."
            headline = f"In the main event, {main_sentence}"
        intro = (f"{name} took place on {nice_date(d)}{' in ' + loc if loc else ''}. " + (headline + " " if headline else "")
                 + record)
        upsets = sorted((x for x in res_rows if x["outcome"] == "wrong" and x["p_win"] >= 0.6),
                        key=lambda x: -x["p_win"])[:3]
        upset_items = [{"text": f"{x['actual_winner']} beat {x['pick']} - the model gave {x['actual_winner']} "
                                f"{pct(1 - x['p_win'])}", "fight": x["fight"]} for x in upsets]
        nexts = []
        for x in res_rows[:3]:
            lk = next_fight_link(x.get("winner_id"), data)
            if lk and x.get("actual_winner"):
                nexts.append({"name": x["actual_winner"], "path": lk})
        title = f"{sev} Results: Full Card Winners & How the Predictions Did | {SITE}"
        h1 = f"{name} results"
        faq = [{"q": f"Who won the {sev} main event?", "a": main_sentence}] if main_sentence else []
        faq += [{"q": f"How did the {sev} predictions do?", "a": record},
                {"q": "How accurate is the model over many events?", "a": accuracy_sentence(f)}]
        winners = "".join(f"<li>{e(x['result_text'])}{' (main event)' if x['main'] else ''}</li>"
                          for x in res_rows if x.get("result_text"))
        body = (f"<h1>{e(h1)}</h1><p>{e(intro)}</p>"
                + (f"<h2>{e(sev)} results: every winner</h2><ul>{winners}</ul>" if winners else "")
                + (f"<h2>Biggest upsets of the night (by the model's numbers)</h2><ul>"
                   + "".join(f"<li>{e(u['text'])}</li>" for u in upset_items) + "</ul>" if upset_items else "")
                + (f"<h2>What's next for the winners</h2><ul>"
                   + "".join(f'<li><a href="{n["path"]}">Who will {e(n["name"])} fight next?</a></li>' for n in nexts)
                   + "</ul>" if nexts else "")
                + f"<h2>{e(sev)} predictions vs results</h2><table><thead><tr><th>Fight</th><th>Model pick</th><th>Result</th>"
                f"<th>Pick</th>{f'<th>{o_name}</th>' if odds_era else ''}</tr></thead><tbody>{''.join(table)}</tbody></table>"
                + (f"<p>The published picks on this card came from the {'version with betting odds' if published == 'market' else 'stats-only version'}. "
                   f"{o_name}: {tally[other]['winner_hits']} of {tally[other]['scored']} winners and {tally[other]['method_hits']} "
                   "winner-and-method calls. The odds version also uses who the betting market favours when a fight has a "
                   "line. The stats-only version never sees the odds of the fight it picks; since KnockoutCast 5.0, one of its "
                   "ratings looks at who was favoured in each fighter's earlier fights.</p>"
                   if odds_era and tally[other]["scored"] else "")
                + ("<h2>By the numbers</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in extras.get("facts") or []) + "</ul>"
                   if extras.get("facts") else "")
                + changes_html(extras.get("pick_changes") or [])
                + (f"<p>Final picks frozen {e(extras['lock']['locked_at'])} (UTC) · SHA-256 fingerprint of the {extras['lock']['n']} "
                   f"picks: <code>{e(extras['lock']['sha256'])}</code></p>" if extras.get("lock") else "")
                + f"{faq_html(faq)}"
                f'<p><a href="/predictions">Upcoming UFC predictions</a> · <a href="/model">Model accuracy &amp; live record</a> · '
                f'<a href="/upsets">Biggest upsets by the numbers</a> · <a href="/ufc-results">All UFC results</a></p>')
        se = {"@type": "SportsEvent", "name": name, "startDate": d, "endDate": d, "sport": "Mixed martial arts",
              "eventStatus": "https://schema.org/EventScheduled", "url": SITE_URL() + path,
              "organizer": {"@type": "Organization", "name": "UFC", "url": "https://www.ufc.com"}}
        if loc:
            se["location"] = {"@type": "Place", "name": loc, "address": loc}
        jl = [breadcrumbs(("UFC Predictions", "/predictions"), (sev, path)), se]
        pages.append(Page(path, title, intro[:158], wrap(body), jl))
        out.append({"slug": slug, "path": path, "status": "past", "name": name, "short_name": sev, "date": d,
                    "title": title, "h1": h1, "intro": intro, "faq": faq, "results": res_rows, "location": loc,
                    "headline": headline, "upsets": upset_items, "next": nexts,
                    "summary": {"scored": len(scored), "winner_hits": hits, "method_hits": mhits},
                    # both versions on this card, and which one was published (the summary above); before the odds
                    # version existed the stats-only model was the only one (odds_version False)
                    "summary_stats_only": tally["stats_only"], "summary_with_odds": tally["with_odds"],
                    "odds_version": odds_era, "published_version": published, **extras})
    return pages, out


# --------------------------------------------------------------------------- dream fights (simulator)
def sim_link(f: dict) -> str:
    return (f"/simulator?a={quote(f['a']['id'])}&ay={f['a']['year']}&b={quote(f['b']['id'])}&by={f['b']['year']}"
            f"&r={f['rounds']}&div={quote(f['division'])}")


def dream_summary(f: dict) -> dict:
    p = f["p"]
    a, b = f["a"], f["b"]
    pa = sum(p[:3])
    lab = ["KO/TKO", "Submission", "Decision"]
    top = max(range(6), key=lambda i: p[i])
    who = a if top < 3 else b
    meth = lab[top % 3]
    rnd = None
    if meth != "Decision":
        rs = f["r_ko"] if meth == "KO/TKO" else f["r_sub"]
        rnd = max(range(len(rs)), key=lambda i: rs[i]) + 1 if rs else None
    winner = a if pa >= 0.5 else b
    wp = p[:3] if pa >= 0.5 else p[3:]
    wm = max(range(3), key=lambda i: wp[i])
    w_round = None
    if lab[wm] != "Decision":
        rs = f["r_ko"] if lab[wm] == "KO/TKO" else f["r_sub"]
        w_round = max(range(len(rs)), key=lambda i: rs[i]) + 1 if rs else None
    return {"winner": winner["name"], "winner_year": winner["year"], "p_win": max(pa, 1 - pa), "p_a": pa,
            "winner_method": lab[wm], "winner_round": w_round,
            "top": {"name": who["name"], "method": meth, "round": rnd, "p": p[top]},
            "p_decision": p[2] + p[5], "p_ko": p[0] + p[3], "p_sub": p[1] + p[4]}


def dream_pages(data: Path) -> tuple[list[Page], list[dict]]:
    fights = (_load(data / "sim" / "dream.json") or {}).get("fights") or []
    pages, items = [], []
    for f in fights:
        a, b = f["a"], f["b"]
        slug = f"{slugify(a['name'])}-{a['year']}-vs-{slugify(b['name'])}-{b['year']}"
        sm = dream_summary(f)
        top = sm["top"]
        rnd = f" in round {top['round']}" if top["round"] else ""
        label = f"{a['year']} {a['name']} vs. {b['year']} {b['name']}"
        intro = tidy(
            f"Simulated as a {f['rounds']}-round {f['division']} fight at the {f['venue']}, with each fighter as they were at "
            f"the end of that year: {a['name']} ({a['year']}, UFC record {a.get('record') or '-'}) against {b['name']} "
            f"({b['year']}, UFC record {b.get('record') or '-'}). The model gives {sm['winner']} a {pct(sm['p_win'])} chance "
            f"to win. Single most likely result: {top['name']} by {top['method']}{rnd} ({pct(top['p'])}). Overall: decision "
            f"{pct(sm['p_decision'])}, KO/TKO {pct(sm['p_ko'])}, submission {pct(sm['p_sub'])}. These versions of the two "
            f"fighters never met - this is for fun, not a forecast of a real fight.")
        faq = [{"q": f"Who would win, {a['year']} {a['name']} or {b['year']} {b['name']}?",
                "a": f"In the simulation, {sm['winner']} ({sm['winner_year']}) wins {pct(sm['p_win'])} of the time; the most "
                     f"likely single result is {top['name']} by {top['method']}{rnd}."},
               {"q": "How is this fight simulated?",
                "a": "With the statistical model behind MMA Predictor's fight picks, but without any betting data. Each "
                     "fighter is described by their UFC statistics as they stood at the end of the chosen year - record, striking and grappling "
                     "rates, Elo rating, age, reach and more - and the model estimates the winner, method and round."},
               {"q": "Can I change the years, venue or number of rounds?",
                "a": "Yes - open this match-up in the Fight Simulator and pick any year of each fighter's career, any host "
                     "city and 3 or 5 rounds, or choose any two UFC fighters."}]
        title = f"{a['name']} ({a['year']}) vs. {b['name']} ({b['year']}): Who Would Win? | {SITE}"
        h1 = f"{label}: who would win?"
        body = (f"<h1>{e(h1)}</h1><p>{e(intro)}</p><table><tbody>"
                f"<tr><th>{e(a['name'])} ({a['year']}) wins</th><td>{pct(sm['p_a'])}</td></tr>"
                f"<tr><th>{e(b['name'])} ({b['year']}) wins</th><td>{pct(1 - sm['p_a'])}</td></tr>"
                f"<tr><th>Decision / KO-TKO / submission</th><td>{pct(sm['p_decision'])} / {pct(sm['p_ko'])} / {pct(sm['p_sub'])}</td></tr>"
                f"</tbody></table><p><a href=\"{e(sim_link(f))}\">Open this fight in the Fight Simulator</a> · "
                f'<a href="{fighter_path(a["id"])}">{e(a["name"])} stats</a> · <a href="{fighter_path(b["id"])}">{e(b["name"])} stats</a> · '
                f'<a href="/dream-fights">More dream fights</a></p>{faq_html(faq)}')
        path = f"/dream-fights/{slug}"
        pages.append(Page(path, title, intro[:155].rsplit(" ", 1)[0] + "...", wrap(body),
                          [breadcrumbs(("Dream fights", "/dream-fights"), (label, path))]))
        items.append({"slug": slug, "path": path, "label": label, "title": title, "h1": h1, "intro": intro, "faq": faq,
                      "simulator": sim_link(f), "summary": sm, **f})
    if items:
        lis = "".join(f'<li><a href="{x["path"]}">{e(x["label"])}</a> - {e(x["summary"]["winner"])} '
                      f'{pct(x["summary"]["p_win"])}</li>' for x in items)
        pages.append(Page("/dream-fights", f"UFC Dream Fights: Who Would Win? Simulated Superfights | {SITE}",
                          "Prime McGregor vs Holloway, Khabib vs Makhachev, Jones vs Pereira and more - famous UFC dream "
                          "fights simulated with each fighter as they were in their best years.",
                          wrap("<h1>UFC dream fights: who would win?</h1><p>Famous match-ups that never happened, simulated "
                               "by the Fight Simulator with each fighter as they were at the end of a chosen year. Just for "
                               f"fun - try any two fighters in the <a href=\"/simulator\">Fight Simulator</a>.</p><ul>{lis}</ul>"),
                          [breadcrumbs(("Dream fights", "/dream-fights"))]))
    return pages, items


# --------------------------------------------------------------------------- track-record pages
def track_pages(data: Path) -> list[Page]:
    """/upsets, /predictable-fighters and /rankings/all-time-elo - evergreen lists from the site's own numbers."""
    pages = []
    ups = (_load(data / "track" / "upsets.json") or {}).get("upsets") or []
    if ups:
        rows = "".join(
            f"<tr><td>{e(x['date'])}</td><td><a href=\"{fighter_path(x['winner_id'])}\">{e(x['winner'])}</a> beat "
            f"<a href=\"{fighter_path(x['loser_id'])}\">{e(x['loser'])}</a></td><td>{pct(x['p_winner'], 1)}</td>"
            f"<td>{e(METHOD_NAMES.get(x['method'] or '', x['method'] or ''))}</td><td>{e(x['event'])}</td></tr>" for x in ups[:60])
        pages.append(Page(
            "/upsets", f"Biggest UFC Upsets Since 2015, by the Numbers | {SITE}",
            "The biggest UFC upsets since 2015 measured by a statistical model's pre-fight win chance for the eventual winner - "
            "who beat the longest odds by the stats.",
            wrap("<h1>Biggest UFC upsets since 2015, by the numbers</h1><p>Every UFC fight since 2015 was predicted by a model "
                 "trained only on earlier fights, so these are honest pre-fight numbers. The list ranks the wins the model "
                 "least expected: the lower the winner's chance, the bigger the upset. (These are statistical probabilities, "
                 f"not betting odds.)</p><table><thead><tr><th>Date</th><th>Fight</th><th>Winner's chance</th><th>Method</th>"
                 f"<th>Event</th></tr></thead><tbody>{rows}</tbody></table>"),
            [breadcrumbs(("Biggest upsets", "/upsets"))]))
    pr = _load(data / "track" / "predictable.json") or {}
    if pr.get("most"):
        def tbl(xs):
            return ("<table><thead><tr><th>Fighter</th><th>Fights</th><th>Model right</th></tr></thead><tbody>" + "".join(
                f"<tr><td><a href=\"{fighter_path(x['fighter_id'])}\">{e(x['name'])}</a></td><td>{x['n']}</td>"
                f"<td>{x['hits']} ({pct(x['rate'])})</td></tr>" for x in xs) + "</tbody></table>")
        pages.append(Page(
            "/predictable-fighters", f"Most and Least Predictable UFC Fighters | {SITE}",
            "Which UFC fighters are easiest and hardest to predict? How often a statistical model picked the winner of each "
            "fighter's UFC fights since 2015.",
            wrap(f"<h1>Most and least predictable UFC fighters</h1><p>How often the model picked the winner of each fighter's "
                 f"UFC fights since 2015 (tested on past results, at least {pr.get('min_fights', 6)} fights). Unpredictable "
                 f"fighters win when the numbers say they should lose - or lose when they should win.</p>"
                 f"<h2>Most predictable</h2>{tbl(pr['most'])}<h2>Least predictable</h2>{tbl(pr['least'])}"),
            [breadcrumbs(("Predictable fighters", "/predictable-fighters"))]))
    elo = (_load(data / "insights" / "leaders_elo_peak.json") or {}).get("leaders") or []
    if elo:
        rows = "".join(f"<tr><td>{x['rank']}</td><td><a href=\"{fighter_path(x['fighter_id'])}\">{e(x['name'])}</a></td>"
                       f"<td>{x['value']:.0f}</td><td>{e((x.get('info') or {}).get('peak_date') or '')}</td>"
                       f"<td>{e(x.get('record') or '')}</td><td>{e(x.get('division') or '')}</td></tr>" for x in elo[:25])
        pages.append(Page(
            "/rankings/all-time-elo", f"Greatest UFC Fighters of All Time by Elo Rating | {SITE}",
            "The highest Elo ratings ever reached in the UFC - an all-time ranking from every UFC fight result.",
            wrap("<h1>Greatest UFC fighters of all time by Elo rating</h1><p>Elo rates every fighter from the results of every "
                 "UFC fight: beating strong opponents raises a rating more than beating weak ones. This is each fighter's peak "
                 "rating. Ratings from different eras are not perfectly comparable.</p><table><thead><tr><th>#</th>"
                 f"<th>Fighter</th><th>Peak Elo</th><th>Peak date</th><th>UFC record</th><th>Division</th></tr></thead><tbody>{rows}"
                 "</tbody></table><p>More rankings and leaders on the <a href=\"/insights\">Insights</a> page.</p>"),
            [breadcrumbs(("All-time Elo", "/rankings/all-time-elo"))]))
    return pages


EMBED_CSS = ("body{margin:0;font:14px/1.4 'Helvetica Neue',Helvetica,Arial,sans-serif;background:#fff;color:#111}"
             ".c{border:1px solid #e2e2e2;border-left:4px solid #d20a0a;padding:12px 14px}"
             ".e{color:#d20a0a;font-weight:700;font-size:11px;letter-spacing:.06em;text-transform:uppercase}"
             ".t{font-weight:800;font-size:17px;margin:4px 0}.bar{display:flex;height:10px;margin:8px 0 4px}"
             ".a{background:#d20a0a}.b{background:#c6c6c6}.r{display:flex;justify-content:space-between;font-weight:700}"
             ".m{color:#464646;font-size:12px;margin-top:6px}a{color:#d20a0a}"
             "@media (prefers-color-scheme:dark){body{background:#111110;color:#f3f2ea}.c{border-color:#33332f}.m{color:#c3c2b7}}")


def embed_page(fd: dict) -> str:
    """A tiny standalone pick card for /embed/fights/<slug> (iframes on blogs, forums, Discord previews)."""
    b = fd["bout"]
    a, c = b["fighter1"]["name"], b["fighter2"]["name"]
    pa = float(b.get("p_fighter1_wins") or 0.5)
    pk = b["pick"]
    rnd = round_phrase(pk)
    url = f"{SITE_URL()}/fights/{fd['slug']}"
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
            f'initial-scale=1"><meta name="robots" content="noindex"><link rel="canonical" href="{e(url)}"><title>{e(a)} vs. '
            f'{e(c)} prediction</title><style>{EMBED_CSS}</style></head><body><div class="c"><div class="e">'
            f'{e(fd["event"]["short_name"])} · {e(nice_date(fd["event"]["date"], False))}</div><div class="t">{e(a)} vs. {e(c)}</div>'
            f'<div class="bar"><span class="{"a" if pa >= 0.5 else "b"}" style="width:{100 * pa:.1f}%"></span><span class="'
            f'{"a" if pa < 0.5 else "b"}" style="width:{100 * (1 - pa):.1f}%"></span></div><div class="r"><span>{pct(pa)}</span>'
            f'<span>{pct(1 - pa)}</span></div><div class="m">Pick: <strong>{e(pk["winner"])} {e(method_phrase(pk["method"]))}{e(rnd)}'
            f'</strong> · just a prediction, not betting advice</div><div class="m"><a href="{e(url)}" target="_blank" '
            f'rel="noopener">Forecast by MMA Predictor</a></div></div></body></html>')


# --------------------------------------------------------------------------- other pages
def hub_page(events: list[dict], past: list[dict], f: dict) -> Page:
    items = []
    for ev in events:
        pd = ev.get("page_data") or {}
        items.append(f'<li><a href="/predictions/{ev["slug"]}">{e(ev["name"])}</a> - {e(nice_date(ev["date"], False))}. '
                     f'{e(pd.get("intro", ""))}</li>')
    body = ("<h1>UFC predictions &amp; picks for upcoming events</h1>"
            "<p>Data-driven predictions for every upcoming UFC event: who will headline (even before the main event is "
            "announced) and the winner, method and round for every announced fight, from a model trained on every UFC "
            f"fight since 1994. {e(accuracy_sentence(f))}</p><h2>Upcoming events</h2><ul>{''.join(items)}</ul>")
    if past:
        body += "<h2>Past results &amp; predictions vs results</h2><p><a href=\"/ufc-results\">All UFC results</a></p><ul>" + "".join(
            f'<li><a href="{p["path"]}">{e(p["name"])}</a> - {e(p["intro"])}</li>' for p in past[:20]) + "</ul>"
    return Page("/predictions", f"UFC Predictions & Picks for Every Upcoming Event | {SITE}",
                "UFC predictions for every upcoming card: who will headline, plus winner, method and round picks for every "
                "fight, from a statistical model with a public accuracy record.", wrap(body),
                [breadcrumbs(("UFC Predictions", "/predictions"))])


def results_hub(past: list[dict], data: Path) -> Page | None:
    """/ufc-results: the latest UFC results (main-event result and the model's record per event), newest first."""
    if not past:
        return None
    items = [{"slug": p["slug"], "path": p["path"], "name": p["name"], "date": p["date"], "location": p.get("location"),
              "headline": p.get("headline"), "summary": p["summary"],
              "summary_stats_only": p.get("summary_stats_only"), "summary_with_odds": p.get("summary_with_odds"),
              "odds_version": p.get("odds_version", False), "published_version": p.get("published_version", "stats"),
              # every fight's pick and result, for the right / wrong grid on /ufc-results
              "fights": [{"fight": r["fight"], "main": r["main"], "actual_winner": r["actual_winner"],
                          "actual_method": r["actual_method"], "outcome": r["outcome"], "pick": r["pick"],
                          "method": r["method"], "method_hit": r["method_hit"], "line": r.get("line"),
                          "stats_only": r.get("stats_only"), "with_odds": r.get("with_odds")}
                         for r in p.get("results") or []]} for p in past]
    from . import versions as V

    _write(data / "pages" / "results.json", {"events": items, "version": V.public_state()})

    def other_version(p: dict) -> str:
        key, nm = (("summary_stats_only", "stats only") if p.get("published_version") == "market" else
                   ("summary_with_odds", "with betting odds"))
        o = p.get(key) or {}
        return f' ({nm}: {o["winner_hits"]} of {o["scored"]})' if p.get("odds_version") and o.get("scored") else ""
    yrs = sorted({p["date"][:4] for p in past})
    yr = yrs[-1] if yrs else ""
    lis = "".join(f'<li><a href="{p["path"]}">{e(p["name"])} results</a> - {e(nice_date(p["date"], False))}. '
                  f'{e(p.get("headline") or "")}'
                  + (f' Model: {p["summary"]["winner_hits"]} of {p["summary"]["scored"]} winners'
                     + other_version(p) + "."
                     if p["summary"]["scored"] else "")
                  + "</li>" for p in past[:40])
    intro = (f"The latest UFC results: every winner, method and round from each event, with how the model's pre-fight "
             f"picks did. Newest first. Upcoming cards are on the UFC schedule.")
    body = (f"<h1>UFC results {e(yr)}: latest event results</h1><p>{e(intro)}</p><ul>{lis}</ul>"
            '<p><a href="/ufc-schedule">UFC schedule</a> · <a href="/predictions">Upcoming UFC predictions</a></p>')
    return Page("/ufc-results", f"UFC Results {yr}: Latest Event Results & Winners | {SITE}",
                f"UFC results {yr}: winners, methods and rounds from every recent UFC event, plus how the predictions did.",
                wrap(body), [breadcrumbs(("UFC results", "/ufc-results"))])


def fights_html(events: list[dict], max_events: int = 4) -> str:
    """Direct links to the fight pages of the next cards (one click from the homepage)."""
    blocks = []
    for ev in [x for x in events if x.get("fight_data")][:max_events]:
        lis = "".join(f'<li><a href="/fights/{fd["slug"]}">{e(fd["bout"]["fighter1"]["name"])} vs. '
                      f'{e(fd["bout"]["fighter2"]["name"])} prediction</a></li>' for fd in ev["fight_data"])
        blocks.append(f"<h3>{e(ev['name'])}</h3><ul>{lis}</ul>")
    return ("<h2>Fight predictions</h2>" + "".join(blocks)) if blocks else ""


def fighters_hub(data: Path) -> str:
    """Links to every fighter on the current roster, by division (the hub of the fighter pages)."""
    active = (_load(data / "fighters" / "index.json") or {}).get("fighters") or []
    by_div: dict[str, list[dict]] = {}
    for x in active:
        by_div.setdefault(x.get("division") or "Other", []).append(x)
    out = []
    for div in sorted(by_div):
        xs = sorted(by_div[div], key=lambda x: (x.get("rank") is None, x.get("rank") or 99, x.get("name") or ""))
        out.append(f"<h2>{e(div)}</h2><ul>" + "".join(
            f'<li><a href="{fighter_path(x["fighter_id"])}">{e(x["name"])}</a>'
            f'{" (" + e(x["ufc_record"]) + ")" if x.get("ufc_record") else ""}</li>' for x in xs if x.get("name")) + "</ul>")
    return "".join(out)


def home_page(events: list[dict], f: dict) -> Page:
    items = "".join(f'<li><a href="/predictions/{ev["slug"]}">{e(ev["name"])}</a> ({e(nice_date(ev["date"], False))}): '
                    f'{e((ev.get("page_data") or {}).get("intro", ""))}</li>' for ev in events)
    body = (f"<h1>{SITE}: UFC predictions, fight picks &amp; headliner forecasts</h1>"
            "<p>MMA Predictor is a free, independent site that forecasts UFC events with statistical models: who will "
            "headline upcoming cards before the main event is announced, winner / method / round picks for every fight, "
            "each fighter's chances of becoming a UFC champion, and a fight simulator for any two fighters from any year. "
            f"{e(accuracy_sentence(f))}</p><h2>Upcoming UFC events</h2><ul>{items}</ul>"
            + fights_html(events) +
            '<h2>Explore</h2><ul><li><a href="/ufc-schedule">UFC schedule</a></li>'
            '<li><a href="/next-fight">Who will they fight next? Next-fight predictions</a></li>'
            '<li><a href="/rankings">UFC rankings by the numbers</a></li>'
            '<li><a href="/simulator">UFC fight simulator - any two fighters, any year</a></li>'
            '<li><a href="/champions">Next UFC champions - title chances by division</a></li>'
            '<li><a href="/fighters">UFC fighter stats and records</a></li><li><a href="/insights">UFC statistics and charts</a></li>'
            '<li><a href="/model">How accurate are the predictions?</a></li></ul>')
    return Page("/", f"{SITE} - UFC Predictions, Fight Picks & Headliner Forecasts",
                "Free data-driven UFC predictions: who will headline upcoming events, winner / method / round picks for every "
                "fight, future champions and a fight simulator. Not affiliated with the UFC.", wrap(body),
                [{"@type": "WebSite", "name": SITE, "alternateName": "mmapredictor.net", "url": SITE_URL() + "/",
                  "description": "Data-driven UFC predictions and fight picks. Independent project, not affiliated with the UFC.",
                  "inLanguage": "en"},
                 {"@type": "Organization", "name": SITE, "url": SITE_URL() + "/", "logo": SITE_URL() + "/icon-512.png",
                  "founder": {"@type": "Person", "name": "Jack Anderson"},
                  "description": "Independent hobby project publishing statistical UFC forecasts. Not affiliated with the UFC."}])


def champions_page(data: Path) -> Page | None:
    fc = _load(data / "forecast_champions.json") or {}
    if not fc.get("available"):
        return None
    by_div: dict[str, list[dict]] = {}
    for x in fc.get("fighters") or []:
        by_div.setdefault(x.get("division") or "Other", []).append(x)
    secs = []
    for div, xs in sorted(by_div.items()):
        xs = sorted(xs, key=lambda x: -(x.get("p_within") or {}).get("3", 0))[:5]
        secs.append(f"<h3>{e(div)}</h3><ol>" + "".join(
            f'<li><a href="{fighter_path(x["fighter_id"])}">{e(x["name"])}</a> - {pct((x.get("p_within") or {}).get("1"))} '
            f'within a year, {pct((x.get("p_within") or {}).get("3"))} within 3 years</li>' for x in xs) + "</ol>")
    body = ("<h1>Next UFC champions: title chances by division</h1><p>Each fighter's chance of winning a UFC title "
            "within 1, 3, 5 and 10 years, from a model of how fighters have actually reached title shots and won belts, "
            "including booked title fights. Forecasts this far ahead are very uncertain.</p>" + "".join(secs))
    return Page("/champions", f"Next UFC Champions: Title Chances by Division | {SITE}",
                "Who will be the next UFC champion? Every contender's chance of winning a title in the next 1 to 10 years, "
                "division by division.", wrap(body))


def fighter_summary(prof: dict, nf: dict | None) -> str:
    sm, bio, st = prof.get("summary") or {}, prof.get("bio") or {}, prof.get("stats") or {}
    name = sm.get("name") or "This fighter"
    nick = f' "{bio["nickname"]}"' if bio.get("nickname") else ""
    div = sm.get("division")
    who = f"{name}{nick} is a{'n' if (div or 'x')[0].lower() in 'aeiou' else ''} {div} fighter" if div else f"{name}{nick} is a mixed martial artist"
    s = who + (f" from {sm['nationality']}" if sm.get("nationality") else "")
    if sm.get("ufc_record"):
        s += f" with a UFC record of {sm['ufc_record']}"
    s += "."
    if sm.get("is_champion"):
        s += f" Current UFC {div} champion."
    elif sm.get("rank"):
        s += f" Ranked #{sm['rank']} at {div}."
    lf = sm.get("last_fight") or {}
    if lf.get("opponent"):
        res = {"W": "beat", "L": "lost to", "D": "drew with"}.get(lf.get("result") or "", "fought")
        how = f" by {lf['method']}" if lf.get("method") else ""
        rnd = f" in round {lf['round']}" if lf.get("round") and lf.get("method") not in (None, "Decision") else ""
        s += f" Last fight: {res} {lf['opponent']}{how}{rnd} at {lf.get('event')} ({nice_date(lf.get('date'), False)})."
    if nf:
        s += (f" Next fight: vs. {nf['opponent']} at {nf['event']} on {nice_date(nf['date'], False)} - the model picks "
              f"{nf['pick']} ({pct(nf['p_win'])}).")
    mr = (prof.get("model_record") or {}).get("tested") or {}
    if mr.get("n", 0) >= 3:
        s += f" Tested on past results, the model picked the winner in {mr['hits']} of {name}'s {mr['n']} UFC fights since 2015."
    if st.get("slpm") is not None:
        s += (f" Career: {st['slpm']:.2f} significant strikes landed per minute"
              + (f" at {pct(st.get('sig_acc'))} accuracy" if st.get("sig_acc") is not None else "")
              + (f", {st['td_avg']:.2f} takedowns per 15 minutes" if st.get("td_avg") is not None else "") + ".")
    return tidy(s)


def fighter_page(fid: str, prof: dict, nf: dict | None) -> Page | None:
    sm, bio = prof.get("summary") or {}, prof.get("bio") or {}
    name = sm.get("name")
    if not name:
        return None
    summary = fighter_summary(prof, nf)
    facts = [("UFC record", sm.get("ufc_record")), ("Division", sm.get("division")), ("Nationality", sm.get("nationality")),
             ("Born", nice_date(bio.get("dob"), False) if bio.get("dob") else None),
             ("Height", f"{int(bio['height_in'] // 12)}' {int(bio['height_in'] % 12)}\"" if bio.get("height_in") else None),
             ("Reach", f"{bio['reach_in']:.0f} in" if bio.get("reach_in") else None), ("Stance", bio.get("stance")),
             ("Elo rating", f"{sm['elo']:.0f}" if sm.get("elo") else None)]
    body = [f"<h1>{e(name)}: UFC record, stats &amp; next fight</h1>", f"<p>{e(summary)}</p>",
            "<table><tbody>" + "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in facts if v) + "</tbody></table>"]
    if nf:
        body.append(f'<h2>Next fight</h2><p><a href="{nf["fight_path"]}">{e(name)} vs. {e(nf["opponent"])} prediction</a> - '
                    f'<a href="{nf["event_path"]}">{e(nf["event"])}</a>, {e(nice_date(nf["date"], False))}.</p>')
    fights = (prof.get("fights") or [])[:15]
    if fights:
        rows = "".join(
            f"<tr><td>{e(x.get('date'))}</td><td>{e(x.get('result'))}</td><td>"
            + (f'<a href="{fighter_path(x["opponent_id"])}">{e(x.get("opponent"))}</a>' if x.get("opponent_id") else e(x.get("opponent")))
            + f"</td><td>{e(x.get('method') or '')}{' R' + str(x['round']) if x.get('round') else ''}</td><td>{e(x.get('event'))}</td></tr>"
            for x in fights)
        body.append(f"<h2>UFC fight history</h2><table><thead><tr><th>Date</th><th>Result</th><th>Opponent</th><th>Method</th>"
                    f"<th>Event</th></tr></thead><tbody>{rows}</tbody></table>")
    body.append(f'<p><a href="/simulator">Simulate {e(name)} against any fighter</a> · <a href="/fighters">All UFC fighters</a></p>')
    desc = (summary[:155].rsplit(" ", 1)[0] + "...") if len(summary) > 158 else summary
    person = {"@type": "Person", "name": name, "jobTitle": "Mixed martial artist", "description": desc}
    if bio.get("nickname"):
        person["alternateName"] = bio["nickname"]
    if sm.get("nationality"):
        person["nationality"] = {"@type": "Country", "name": sm["nationality"]}
    if bio.get("dob"):
        person["birthDate"] = bio["dob"]
    path = fighter_path(fid)
    # index fighters people search for: booked, on the roster, or with a real UFC career; the long tail of
    # long-gone one- or two-fight fighters stays reachable but out of the index (set in the HTML, never by JavaScript)
    roster = (sm.get("roster_status") or {}).get("code")
    n_fights = len(prof.get("fights") or [])
    index = bool(nf) or roster not in ("not_on_roster",) or n_fights >= 5
    return Page(path, f"{name}: UFC Record, Stats & Next Fight | {SITE}", desc, wrap("".join(body)),
                [{"@type": "WebPage", "name": f"{name}: UFC record, stats & next fight", "about": person},
                 breadcrumbs(("Fighters", "/fighters"), (name, path))], index=index)


# what the models read, next to their one-line descriptions (the React About page says the same)
MODEL_INPUTS = {
    "headliner": "Also uses MatchCast's chance that two fighters meet next.",
    "champions": "Uses record, age, official rankings since 2013 and a rating that counts all of MMA.",
    "simulator": "Uses no betting data.",
    "matchcast": ("Uses how close two fighters are in ratings that count all of MMA, official rankings since 2013, and booking "
                  "headlines (only the address and date of each article)."),
}
VERSIONS_NOTE = ("Fight picks come in two versions. The stats-only version never sees the odds of the fight it picks. One of its "
                 "ratings does look at each fighter's earlier fights: who won, how one-sided they were and who was favoured "
                 "going into them. The version with betting odds uses the same rating, plus who is favoured in the fight "
                 "itself. The site never shows odds.")


def _models_html() -> str:
    try:
        from .model_names import all_models

        ms = all_models()
    except Exception:
        return ""
    return ("<h2>The models</h2><ul>"
            + "".join(f"<li><strong>{e(m['label'])}</strong> - {e(m['what'])}{'. ' + e(MODEL_INPUTS[k]) if k in MODEL_INPUTS else ''}</li>"
                      for k, m in ms.items())
            + f"</ul><p>{e(VERSIONS_NOTE)}</p><p>Version numbers go up by 0.5 each time a model gets a real upgrade.</p>")


MODELS_HTML = _models_html()

STATIC_PAGES = {
    "/simulator": ("UFC Fight Simulator: Any Two Fighters, Any Year | " + SITE,
                   "Who would win? Simulate a fight between any two UFC fighters as they were in any year - prime vs prime, "
                   "at any venue, over 3 or 5 rounds: winner, method and round.",
                   "<h1>UFC fight simulator: any two fighters, any year</h1><p>Who would win a dream fight? Pick any two UFC "
                   "fighters, each as they were at the end of any year they fought (for example 2018 Conor McGregor vs 2026 Max "
                   "Holloway), choose the venue, weight class and 3 or 5 rounds, and the model behind the site's fight picks "
                   "estimates the winner, the method and the round - with a tale of the tape. The simulator uses no betting "
                   "data. Simulations are entertainment: fighters from different years never met.</p>"),
    "/fighters": ("UFC Fighter Stats, Records & Elo Ratings | " + SITE,
                  "Search every UFC fighter - active, retired or released - with UFC record, Elo rating, career striking and "
                  "grappling stats and next fight.",
                  "<h1>UFC fighter stats, records &amp; Elo ratings</h1><p>Every fighter who has fought in the UFC, with UFC "
                  "record, Elo rating history, career striking and grappling statistics, rankings and fight history.</p>"),
    "/insights": ("UFC Statistics & Insights - Make Your Own Charts | " + SITE,
                  "UFC history in numbers: knockouts by city, countries, divisions, rounds, judging, withdrawals - and a chart "
                  "builder for any stat.",
                  "<h1>UFC statistics &amp; insights</h1><p>UFC history in numbers - fighters by country, finishes by division "
                  "and round, knockouts by host city, judging, upsets and withdrawals - plus a chart builder to plot almost any "
                  "stat on the site.</p>"),
    "/about": ("About MMA Predictor: How the UFC Predictions Are Made | " + SITE,
               "MMA Predictor is run by Jack Anderson: how its UFC models work, where the data comes from, and how every pick is logged "
               "before fight night and scored afterwards.",
               "<h1>About MMA Predictor</h1><p>MMA Predictor is a free, independent hobby project by Jack Anderson that "
               "forecasts UFC events with statistical models. It is rebuilt automatically every day from public data and is "
               "not affiliated with the UFC.</p><h2>How the predictions are made</h2><p>Fight picks come from a gradient-boosted model "
               "blended with a logistic regression, trained on every UFC fight with point-in-time data only (career "
               "stats, Elo ratings, age, reach, activity, pre-UFC record, home crowd and more) and tested on thousands "
               "of past fights it never saw. Headliner forecasts rank every plausible pairing for an event using "
               "rankings, recent results, booking patterns, media coverage and how likely the two fighters are to meet next.</p>"
               + MODELS_HTML + "<h2>Honest track record</h2><p>Every "
               "pick is logged before fight night and scored automatically afterwards; misses stay on the record. See "
               "<a href=\"/model\">model accuracy</a>.</p><h2>Data</h2><p>UFCStats, ESPN, Wikipedia, the World Bank, "
               "open datasets of past closing odds (Noah Bair) and official rankings (Kaggle), and headlines from MMA News and "
               "Sherdog - credits and licences are on <a href=\"/sources\">data sources</a>.</p>"),
    "/sources": ("Data Sources | " + SITE, "Where MMA Predictor's UFC data comes from and how fresh it is.",
                 "<h1>Data sources</h1><p>MMA Predictor is built automatically every day from public sources such as UFCStats, "
                 "ESPN, Wikipedia and the World Bank.</p><h2>Credits and licences</h2><ul>"
                 "<li>Wikipedia text: <a href=\"https://creativecommons.org/licenses/by-sa/4.0/\">CC BY-SA 4.0</a></li>"
                 "<li>World Bank country populations: <a href=\"https://creativecommons.org/licenses/by/4.0/\">CC BY 4.0</a></li>"
                 "<li>Closing odds since 2013: <a href=\"https://github.com/nlbair/ufc-data\">UFC Data: scorecards, round "
                 "statistics, and betting odds, 2013 to 2026</a> by Noah Bair, collected from BestFightOdds, licensed under "
                 "<a href=\"https://creativecommons.org/licenses/by/4.0/\">CC BY 4.0</a>. Changed for this site: only who was "
                 "favoured, and how clearly, is kept. The fight picks learn from it; the odds are never shown.</li>"
                 "<li>Official UFC rankings, 2013 to 2017: Kaggle dataset <a href=\"https://www.kaggle.com/datasets/martj42/"
                 "ufc-rankings\">martj42/ufc-rankings</a>, public domain (CC0)</li>"
                 "<li>Booking headlines: <a href=\"https://www.mmanews.com\">MMA News</a> and <a href=\"https://www.sherdog.com\">"
                 "Sherdog</a>. Only the article addresses and dates in their public sitemaps are read, never the articles.</li>"
                 "</ul>"),
    "/privacy": ("Privacy Policy | " + SITE, "What MMA Predictor collects (very little), how it is used and your rights.",
                 "<h1>Privacy Policy</h1><p>No accounts, no cookies, no ads. Cookie-free visitor statistics only.</p>"),
    "/terms": ("Terms of Service | " + SITE, "Terms of use for MMA Predictor: predictions for information and entertainment "
               "only, not betting advice; no affiliation with the UFC.",
               "<h1>Terms of Service</h1><p>Predictions are for information and entertainment only and are not betting advice.</p>"),
}


def trust_html(data: Path) -> str:
    t = _load(data / "track" / "trust.json") or {}
    tested = t.get("tested") or {}
    if not tested.get("n"):
        return ""
    rows = "".join(f"<tr><td>{e(x['tier'])}</td><td>{pct(x['from'])}-{pct(x['to'])}</td><td>{x['n']:,}</td><td>{pct(x['rate'])}</td></tr>"
                   for x in tested.get("tiers") or [])
    base = "".join(f"<li>{e(b['label'])}: {pct(b['rate'])} on the same {b['n']:,} fights (model {pct(b['model_rate'])})</li>"
                   for b in t.get("baselines") or [])
    live = t.get("live") or {}
    lv = (f"<p>Live record (picks frozen before fight night): {live['hits']} of {live['n']} winners ({pct(live['rate'])}) "
          f"over {live.get('events', 0)} events.</p>" if live.get("n") else "")
    return (f"<h2>Confidence labels</h2><p>Every pick is labelled by its win probability. Tested on {tested['n']:,} fights:</p>"
            f"<table><thead><tr><th>Label</th><th>Win probability</th><th>Fights</th><th>Winner right</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            + (f"<p>Brier score {tested['brier']:.3f} (lower is better; always saying 50% scores 0.250).</p>" if tested.get("brier") else "")
            + (f"<h2>Compared with simple rules</h2><ul>{base}</ul>" if base else "") + lv + f"<p>{e(t.get('note', ''))}</p>")


def model_page(f: dict, data: Path | None = None) -> Page:
    hl = ""
    if f.get("hl_top1") is not None:
        hl = (f" For headliners, predictions made {f.get('hl_horizon') or 60} days before an event ranked the real main event "
              f"#1 {pct(f['hl_top1'])} of the time and in the top 5 {pct(f['hl_top5'])} of the time "
              f"({pct(f.get('hl_num_top1'))} #1 for numbered events) - most hits come from bookings already reported in the media.")
    body = (f"<h1>How accurate are MMA Predictor's UFC predictions?</h1>{MODELS_HTML}<p>{e(accuracy_sentence(f))}"
            f"{' When the method was right, the round of a finish was right ' + pct(f['round']) + ' of the time.' if f.get('round') else ''}"
            f"{e(hl)}</p><p>Every pick is also logged before fight night and scored afterwards in the live track record.</p>"
            + (trust_html(data) if data else "")
            + '<p><a href="/upsets">Biggest upsets by the numbers</a> · <a href="/predictable-fighters">Most and least '
              'predictable fighters</a></p>')
    return Page("/model", f"UFC Prediction Accuracy & Live Track Record | {SITE}",
                "How accurate are MMA Predictor's UFC picks? Winner, method and round accuracy on thousands of past fights, "
                "and a live record scored after every event.", wrap(body))


# --------------------------------------------------------------------------- shells, sitemap, redirects
def shell(base: str, pg: Page) -> str:
    url = SITE_URL() + ("/" if pg.path == "/" else pg.path)
    t, d = e(pg.title), e(pg.desc)
    out = re.sub(r"<title>.*?</title>", f"<title>{t}</title>", base, count=1, flags=re.S)
    subs = [(r'(<meta name="description" content=")[^"]*(")', d), (r'(<meta property="og:title" content=")[^"]*(")', t),
            (r'(<meta property="og:description" content=")[^"]*(")', d), (r'(<meta property="og:url" content=")[^"]*(")', url),
            (r'(<meta name="twitter:title" content=")[^"]*(")', t), (r'(<meta name="twitter:description" content=")[^"]*(")', d),
            (r'(<link rel="canonical" href=")[^"]*(")', url)]
    if pg.image:
        img = SITE_URL() + pg.image
        subs += [(r'(<meta property="og:image" content=")[^"]*(")', img), (r'(<meta name="twitter:image" content=")[^"]*(")', img),
                 (r'(<meta property="og:image:alt" content=")[^"]*(")', t)]
    for pat, val in subs:
        out = re.sub(pat, lambda m, v=val: m.group(1) + v + m.group(2), out, count=1)
    # the base page's own WebSite JSON-LD is replaced by this page's
    out = re.sub(r'\s*<script type="application/ld\+json">.*?</script>', "", out, count=1, flags=re.S)
    tags = "".join('\n    <script type="application/ld+json">' +
                   json.dumps({"@context": "https://schema.org", **j}, ensure_ascii=False).replace("</", "<\\/") + "</script>"
                   for j in pg.jsonld)
    if not pg.index:
        tags += '\n    <meta name="robots" content="noindex" />'
    out = out.replace("</head>", f"{tags}\n  </head>", 1)
    out = out.replace('<div id="root"></div>', f'<div id="root">{pg.body}</div>', 1)
    return out


def _lastmods(pages: list[Page]) -> dict[str, str]:
    """lastmod = the date a page's visible content last changed (not the build date)."""
    db.init_db()
    today = date.today().isoformat()
    with db.session() as conn:
        conn.execute(TABLE)
        old = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT path, hash, lastmod FROM seo_pages")}
        out = {}
        for pg in pages:
            h = hashlib.sha1((pg.title + pg.desc + pg.body).encode()).hexdigest()
            prev = old.get(pg.path)
            lm = prev[1] if prev and prev[0] == h else today
            out[pg.path] = lm
            if not prev or prev[0] != h:
                conn.execute("INSERT OR REPLACE INTO seo_pages(path, hash, lastmod) VALUES (?, ?, ?)", (pg.path, h, lm))
    return out


def write_feed(out: Path, pages: list[Page], lm: dict[str, str]) -> None:
    """/feed.xml (RSS 2.0): every event page, newest change first - for feed readers and repeat visitors."""
    from email.utils import format_datetime
    from xml.sax.saxutils import escape

    def rfc822(d: str) -> str:
        return format_datetime(datetime.fromisoformat(d + "T12:00:00+00:00"))

    items = sorted(pages, key=lambda pg: lm[pg.path], reverse=True)[:50]
    body = "".join(f"<item><title>{escape(re.sub(r' [|] ' + SITE + '$', '', pg.title))}</title>"
                   f"<link>{escape(SITE_URL() + pg.path)}</link><guid isPermaLink=\"false\">{escape(pg.path)}@{lm[pg.path]}</guid>"
                   f"<pubDate>{rfc822(lm[pg.path])}</pubDate><description>{escape(pg.desc)}</description></item>\n"
                   for pg in items)
    newest = lm[items[0].path] if items else date.today().isoformat()
    (out / "feed.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel>'
        f"<title>{SITE} - UFC predictions</title><link>{SITE_URL()}/predictions</link>"
        "<description>New UFC event forecasts, fight picks and predictions-vs-results scorecards.</description>"
        f"<language>en</language><lastBuildDate>{rfc822(newest)}</lastBuildDate>\n{body}</channel></rss>\n",
        encoding="utf-8")


def write(out: Path, pages: list[Page]) -> list[str]:
    """Shells + sitemap + robots + redirects + IndexNow key. Returns the URLs whose content changed today."""
    from xml.sax.saxutils import escape

    base = (out / "index.html").read_text(encoding="utf-8")
    # a template that was already turned into a page (a second build into the same folder): back to the bare app shell
    base = re.sub(r'<div id="root">.*</div>(\s*<noscript)', r'<div id="root"></div>\1', base, count=1, flags=re.S)
    base = re.sub(r'\s*<script type="application/ld\+json">.*?</script>', "", base, flags=re.S)
    base = re.sub(r'\s*<meta name="robots" content="noindex" />', "", base)
    for pg in pages:
        p = out / pg.file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(shell(base, pg), encoding="utf-8")
    lm = _lastmods(pages)
    today = date.today().isoformat()
    urls = [pg for pg in pages if pg.sitemap and pg.index]
    # a sitemap index with two parts, so Search Console reports indexing for each group separately
    groups = {"sitemap-main.xml": [pg for pg in urls if not pg.path.startswith("/fighters/")],
              "sitemap-fighters.xml": [pg for pg in urls if pg.path.startswith("/fighters/")]}
    for fname, grp in groups.items():
        body = "".join(f"  <url><loc>{escape(SITE_URL() + ('/' if pg.path == '/' else pg.path))}</loc>"
                       f"<lastmod>{lm[pg.path]}</lastmod></url>\n" for pg in grp)
        (out / fname).write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                                 '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                 f"{body}</urlset>\n", encoding="utf-8")
    idx = "".join(f"  <sitemap><loc>{SITE_URL()}/{fname}</loc><lastmod>{max((lm[pg.path] for pg in grp), default=today)}"
                  f"</lastmod></sitemap>\n" for fname, grp in groups.items() if grp)
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                                     '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     f"{idx}</sitemapindex>\n", encoding="utf-8")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL()}/sitemap.xml\n",
                                    encoding="utf-8")
    (out / f"{INDEXNOW_KEY}.txt").write_text(INDEXNOW_KEY, encoding="utf-8")
    write_feed(out, [pg for pg in urls if pg.path.startswith("/predictions/")], lm)
    # Netlify: known app routes without their own file still get the app; anything else is a real 404 (the app's
    # "not found" page with status 404) instead of a soft-404 200
    (out / "_redirects").write_text(
        "/data/*  /404.html  404\n"
        "/predict  /predictions  301\n"
        "/data  /sources  301\n"
        # fighter pages moved from /fighters/<id> to /fighters/<name>
        + "".join(f"/fighters/{quote(fid, safe='')}  /fighters/{slug}  301\n" for fid, slug in sorted(_FIGHTER_SLUGS.items()))
        # fight pages of finished events -> the event's results (existing files still win over these rules)
        + "".join(f"{pre}/{fs}  {to}  301\n" for fs, to in sorted(_PAST_FIGHTS.items())
                  for pre in ("/fights", "/es/peleas", "/pt/lutas")
                  if not (out / pre.lstrip("/") / f"{fs}.html").exists() and not (out / pre.lstrip("/") / fs / "index.html").exists())
        + "".join(f"/compare/{cs}  {to}  301\n" for cs, to in sorted(_PAST_COMPARE.items())
                  if not (out / "compare" / f"{cs}.html").exists() and not (out / "compare" / cs / "index.html").exists())
        + "/*  /index.html  404\n", encoding="utf-8")
    return [SITE_URL() + ("/" if pg.path == "/" else pg.path) for pg in urls if lm[pg.path] == today]


def _preview_images(out: Path, events: list[dict], pages: list[Page], dreams: list[dict] | None = None) -> None:
    """A pick-card image per event and fight page, used as its og:image / twitter:image."""
    from . import og_images

    if not og_images.available():
        log.info("Pillow not installed: event and fight pages keep the default preview image")
        return
    img: dict[str, str | None] = {}
    for ev in events:
        pd = ev.get("page_data")
        if not pd:
            continue
        when = "not yet scheduled" if ev.get("hypothetical") else nice_date(ev["date"], False) if ev.get("date") else "date TBD"
        bouts = [fd["bout"] for fd in ev.get("fight_data", [])]
        main = next((b for b in bouts if b.get("is_main_event")), None)
        img[pd["path"]] = og_images.make(out, "predictions", ev["slug"], eyebrow=f"{pd['short_name']} · {when} · predictions",
                                         title=f"{pd['short_name']} predictions", main=main,
                                         matchups=(ev.get("res") or {}).get("matchups"))
        for fd in ev.get("fight_data", []):
            img[f"/fights/{fd['slug']}"] = og_images.make(out, "fights", fd["slug"], bout=fd["bout"],
                                                          eyebrow=f"{pd['short_name']} · {when} · fight prediction")
    for x in dreams or []:
        sm, a, b = x["summary"], x["a"], x["b"]
        bout = {"fighter1": {"name": f"{a['name']} ({a['year']})"}, "fighter2": {"name": f"{b['name']} ({b['year']})"},
                "p_fighter1_wins": sm["p_a"], "p_decision": sm["p_decision"], "p_ko": sm["p_ko"], "p_sub": sm["p_sub"],
                "pick": {"winner": sm["winner"], "method": sm["winner_method"],
                         "round": {"round": sm["winner_round"]} if sm["winner_round"] else None}}
        img[x["path"]] = og_images.make(out, "dream-fights", x["slug"], bout=bout,
                                        eyebrow=f"Dream fight · {x['division']} · 5 rounds · simulated")
    for pg in pages:
        pg.image = img.get(pg.path)


def build(out: Path, profiled: list[tuple[str, str, dict]] | None = None) -> dict[str, Any]:
    """Every search page + page data for the React app. ``profiled``: (fighter_id, name, profile) from the export."""
    data = out / "data"
    f = accuracy_facts(data)
    _FIGHTER_SLUGS.clear()
    _PAST_FIGHTS.clear()
    _PAST_COMPARE.clear()
    _FIGHTER_SLUGS.update(fighter_slugs([(fid, name) for fid, name, _ in profiled or []]))
    _write(data / "fighters" / "slugs.json", {slug: fid for fid, slug in _FIGHTER_SLUGS.items()})
    pages, events, next_fight = upcoming_event_pages(data, f)
    up_slugs = {ev["slug"] for ev in events}
    try:
        past_pages, past = past_event_pages(data, f, up_slugs)
    except Exception as exc:   # an empty or older database has no pick log yet
        log.info("past event pages unavailable: %s", exc)
        past_pages, past = [], []
    pages += past_pages
    from . import calendar_ics   # add-to-calendar files (adds a calendar link to each event's page data)

    try:
        calendar_ics.write(out, events)
    except Exception as exc:
        log.warning("calendar files not written: %s", exc)
    # page data for the React routes
    pd_dir = data / "pages"
    for ev in events:
        if ev.get("page_data"):
            _write(pd_dir / "event" / f"{ev['slug']}.json", ev["page_data"])
        for fd in ev.get("fight_data", []):
            _write(pd_dir / "fight" / f"{fd['slug']}.json", fd)
    for p in past:
        _write(pd_dir / "event" / f"{p['slug']}.json", p)
    _write(pd_dir / "events.json", {
        "upcoming": [{"slug": ev["slug"], "key": ev["key"], "name": ev["name"], "date": ev["date"],
                      "hypothetical": ev["hypothetical"]} for ev in events],
        "past": [{"slug": p["slug"], "name": p["name"], "date": p["date"], "summary": p["summary"]} for p in past]})
    pages += [hub_page(events, past, f), home_page(events, f), model_page(f, data)]
    rh = results_hub(past, data)
    if rh:
        pages.append(rh)
    pages += track_pages(data)
    from . import seo_extra   # schedule, head-to-head comparisons, Elo rankings, next-fight predictions

    pages += seo_extra.build(data, events, {fid: prof for fid, _, prof in profiled or []}, next_fight)
    ch = champions_page(data)
    if ch:
        pages.append(ch)
    dream_pg, dreams = dream_pages(data)
    pages += dream_pg
    for x in dreams:
        _write(pd_dir / "dream" / f"{x['slug']}.json", x)
    _write(pd_dir / "dream" / "index.json", {"fights": [{"slug": x["slug"], "label": x["label"], "summary": x["summary"]}
                                                       for x in dreams]})
    for p, (t, d, b) in STATIC_PAGES.items():
        if p == "/fighters":
            b += fighters_hub(data)
        if p == "/simulator" and dreams:
            b += "<h2>Dream fights</h2><ul>" + "".join(f'<li><a href="{x["path"]}">{e(x["label"])}</a></li>' for x in dreams) + "</ul>"
        pages.append(Page(p, t, d, wrap(b)))
    n_f = 0
    for fid, name, prof in profiled or []:
        nf = next_fight.get(fid)
        prof.setdefault("seo", {})["summary"] = fighter_summary(prof, nf)
        prof["seo"]["path"] = fighter_path(fid)
        if nf:
            prof["seo"]["next_fight"] = nf
        pg = fighter_page(fid, prof, nf)
        if pg:
            pages.append(pg)
            n_f += 1
    for ev in events:   # embeddable pick cards (noindex, not in the sitemap)
        for fd in ev.get("fight_data", []):
            p_ = out / "embed" / "fights" / f"{fd['slug']}.html"
            p_.parent.mkdir(parents=True, exist_ok=True)
            p_.write_text(embed_page(fd), encoding="utf-8")
    _preview_images(out, events, pages, dreams)
    changed = write(out, pages)
    _write(out.parent / f"{out.name}-indexnow.json", {"urls": changed, "generated_at": db.utcnow_iso()})
    from .seo_i18n import build_localized; build_localized(out, events, f)
    try:
        (out / "llms.txt").write_text(llms_txt(events, past, f), encoding="utf-8")
    except Exception as exc:   # a convenience file: never lose the site over it
        log.warning("llms.txt not written: %s", exc)   # Spanish / Portuguese pages (seo_i18n.py)
    log.info("SEO: %d pages (%d events, %d past, %d fighters), %d changed today", len(pages), len(events), len(past), n_f,
             len(changed))
    return {"pages": len(pages), "changed": len(changed), "next_fight": next_fight}


# --------------------------------------------------------------------------- llms.txt
def llms_txt(events: list[dict], past: list[dict], f: dict) -> str:
    """/llms.txt (llmstxt.org): a plain Markdown map of the site for AI assistants and their crawlers - what the site
    is, how accurate it is, and links to the current prediction pages. Picks only, no odds."""
    from .model_names import all_models

    u = SITE_URL()
    L = [f"# {SITE}", "",
         "> Free, independent UFC predictions from statistical models trained on every UFC fight: the winner, method "
         "(KO/TKO, submission or decision) and round of every announced fight, who will headline each event, Fight / "
         "Performance of the Night chances, title chances and next opponents. Updated daily. Not betting advice and "
         "not affiliated with the UFC.", ""]
    acc = accuracy_sentence(f)
    L += ["How accurate it is: " + acc + f" Every published pick is logged before the fight and scored afterwards on "
          f"the public track record ({u}/model).", "",
          "What the fight picks read: fighters' UFC statistics and ratings. One rating looks at each fighter's earlier fights, "
          "including who was favoured going into them, but never at who is favoured in the fight being picked. A second version of "
          "the picks also uses that. The fight simulator uses no betting data.", ""]
    try:
        ms = all_models()
        L += ["Models: " + "; ".join(f"{m['label']} - {m['what'] if m['what'].startswith('Fight of') else m['what'][:1].lower() + m['what'][1:]}" for m in ms.values()) + ".", ""]
    except Exception:
        pass
    L += ["## Main pages", "",
          f"- [UFC predictions for every upcoming event]({u}/predictions): fight-by-fight picks with win chances",
          f"- [Model accuracy and live track record]({u}/model): backtest results and every scored pick",
          f"- [UFC schedule]({u}/ufc-schedule): upcoming events, dates and start times",
          f"- [UFC results]({u}/ufc-results): results of past events next to the model's picks",
          f"- [Next UFC champions]({u}/champions): each contender's chance of winning a title",
          f"- [Who will they fight next?]({u}/next-fight): most likely next opponents",
          f"- [Rankings by the numbers]({u}/rankings): Elo ratings next to the official UFC rankings",
          f"- [Fighter stats and records]({u}/fighters)",
          f"- [Fight simulator]({u}/simulator): any two fighters, as they were in any year",
          f"- [How the predictions are made]({u}/about) and [data sources]({u}/sources)", ""]
    real = [ev for ev in events if not ev.get("hypothetical")]
    if real:
        L += ["## Upcoming events", ""]
        for ev in real[:12]:
            main = next((fd["bout"] for fd in ev.get("fight_data") or [] if fd["bout"].get("is_main_event")), None)
            when = nice_date(ev["date"], False) if ev.get("date") else "date to be announced"
            line = f"- [{ev['name']} predictions]({u}/predictions/{ev['slug']}): {when}"
            if main and (main.get("pick") or {}).get("winner"):
                pk = main["pick"]
                line += (f"; main event {main['fighter1']['name']} vs. {main['fighter2']['name']}, model pick "
                         f"{pk['winner']} ({pct(pk.get('p_win'))})")
            L.append(line)
        L.append("")
    if past:
        L += ["## Recent results vs. predictions", ""]
        L += [f"- [{p['name']}]({u}/predictions/{p['slug']})" for p in past[:6]]
        L.append("")
    L += ["## Other languages", "",
          f"- [Predicciones UFC en español]({u}/es/predicciones)",
          f"- [Palpites UFC em português]({u}/pt/palpites)", "",
          "## Optional", "",
          f"- [Sitemap]({u}/sitemap.xml)", f"- [Privacy]({u}/privacy) and [terms]({u}/terms)", "",
          DISCLAIMER, ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- IndexNow
def ping_indexnow(urls_file: Path) -> int:
    """Tell IndexNow search engines (Bing - which also feeds ChatGPT search and DuckDuckGo - Yandex, Seznam, Naver)
    which pages changed in this deploy. Google does not use IndexNow; it reads the sitemap."""
    import urllib.request

    urls = (_load(urls_file) or {}).get("urls") or []
    if not urls:
        log.info("IndexNow: nothing changed")
        return 0
    import time
    import urllib.error

    host = SITE_URL().split("://", 1)[1]
    key_url = f"{SITE_URL()}/{INDEXNOW_KEY}.txt"
    for _ in range(10):   # right after a deploy the new files can take a moment to be served everywhere
        try:
            with urllib.request.urlopen(key_url, timeout=15) as r:
                if r.read().decode().strip() == INDEXNOW_KEY:
                    break
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(15)
    sent = 0
    for i in range(0, len(urls), 10000):
        body = json.dumps({"host": host, "key": INDEXNOW_KEY, "keyLocation": key_url, "urlList": urls[i:i + 10000]}).encode()
        for attempt in range(4):
            req = urllib.request.Request("https://api.indexnow.org/indexnow", data=body, method="POST",
                                         headers={"Content-Type": "application/json; charset=utf-8"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    log.info("IndexNow: %d URLs -> HTTP %s", len(urls[i:i + 10000]), resp.status)
                break
            except urllib.error.HTTPError as exc:   # 403 = key not verified yet (a fresh deploy): wait and retry
                if exc.code not in (403, 429) or attempt == 3:
                    raise
                log.info("IndexNow: HTTP %s, retrying in a minute", exc.code)
                time.sleep(60)
        sent += len(urls[i:i + 10000])
    return sent


if __name__ == "__main__":   # python -m ufcpredictor.seo indexnow site-indexnow.json
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "indexnow":
        print(f"IndexNow: submitted {ping_indexnow(Path(sys.argv[2]))} URLs")
    else:
        print("usage: python -m ufcpredictor.seo indexnow <site>-indexnow.json")
