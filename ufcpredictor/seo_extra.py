"""More search pages: UFC schedule, head-to-head stat comparisons, Elo rankings vs the official ones, next-fight
predictions (MatchCast). Called once from ``seo.build``; each builder returns Page objects and writes the page data
the React app reads (data/pages/...).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from .seo import (SITE, Page, _load, _write, breadcrumbs, e, fighter_path, nice_date, pct, safe_name, slugify,
                  wrap)

DIVISION_ORDER = ["Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight", "Lightweight", "Featherweight",
                  "Bantamweight", "Flyweight", "Women's Featherweight", "Women's Bantamweight", "Women's Flyweight",
                  "Women's Strawweight"]


def division_slug(div: str) -> str:
    return slugify(div.replace("'", ""))


def _utc(s: str | None) -> str:
    return (s or "").replace("T", " ").replace("Z", " UTC")


# --------------------------------------------------------------------------- 1. schedule
def schedule(events: list[dict], data: Path) -> list[Page]:
    rows, items = [], []
    for ev in events:
        if ev.get("hypothetical"):
            continue
        pd = ev.get("page_data") or {}
        ann = (ev.get("res") or {}).get("announced_main_event")
        main = f"{ann['fighter1']} vs. {ann['fighter2']}" if ann else None
        st = pd.get("start") or {}
        item = {"slug": ev["slug"], "name": ev["name"], "date": ev["date"], "location": ev.get("location"),
                "main_event": main, "n_fights": len(pd.get("fights") or []), "start": st or None,
                "event_type": ev.get("event_type")}
        items.append(item)
        rows.append(f"<tr><td>{e(nice_date(ev['date'], False))}</td><td><a href=\"/predictions/{ev['slug']}\">{e(ev['name'])}</a></td>"
                    f"<td>{e(main or 'TBA')}</td><td>{e(ev.get('location') or 'TBA')}</td>"
                    f"<td>{e(_utc(st.get('main_card_utc'))) if st.get('main_card_utc') else 'TBA'}</td></tr>")
    if not items:
        return []
    from .calendar_ics import feed_links

    _write(data / "pages" / "schedule.json", {"events": items, "calendar": feed_links()})
    yrs = sorted({i["date"][:4] for i in items if i.get("date")})
    yr = f"{yrs[0]}-{yrs[-1][2:]}" if len(yrs) > 1 else (yrs[0] if yrs else "")
    nxt = items[0]
    intro = (f"Every upcoming UFC event with its date, location, main event and start time. Next up: {nxt['name']} on "
             f"{nice_date(nxt['date'])}{' in ' + nxt['location'] if nxt.get('location') else ''}. Each event links to "
             "predictions for every fight. Start times are listed in UTC here; the event pages show them in your time zone.")
    body = (f"<h1>UFC schedule {e(yr)}: upcoming events, dates &amp; start times</h1><p>{e(intro)}</p><table><thead><tr>"
            "<th>Date</th><th>Event</th><th>Main event</th><th>Location</th><th>Main card (UTC)</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table><h2>Add the UFC schedule to your calendar</h2><p>Subscribe once and every "
            "upcoming UFC event, with start times and the model's main-event pick, appears in your calendar and updates "
            "on its own: <a href=\"/calendar/ufc-schedule.ics\">UFC schedule calendar (.ics)</a>.</p>"
            "<p><a href=\"/predictions\">All UFC predictions</a> · <a href=\"/ufc-results\">Latest UFC results</a></p>")
    return [Page("/ufc-schedule", f"UFC Schedule {yr}: Upcoming Events, Dates & Start Times | {SITE}",
                 f"UFC schedule {yr}: every upcoming UFC event with date, location, main event and start time, plus "
                 "predictions for every fight.", wrap(body), [breadcrumbs(("UFC schedule", "/ufc-schedule"))])]


# --------------------------------------------------------------------------- 2. head-to-head comparisons
STAT_ROWS = [  # (label, getter, format, higher is better?)
    ("UFC record", lambda p: (p.get("summary") or {}).get("ufc_record"), "s", None),
    ("Age", lambda p: (p.get("summary") or {}).get("age"), "1", None),
    ("Height", lambda p: (p.get("bio") or {}).get("height_in"), "in", None),
    ("Reach", lambda p: (p.get("bio") or {}).get("reach_in"), "in", True),
    ("Stance", lambda p: (p.get("bio") or {}).get("stance"), "s", None),
    ("Elo rating", lambda p: (p.get("summary") or {}).get("elo"), "0", True),
    ("Sig. strikes landed / min", lambda p: (p.get("stats") or {}).get("slpm"), "2", True),
    ("Sig. strikes absorbed / min", lambda p: (p.get("stats") or {}).get("sapm"), "2", False),
    ("Striking accuracy", lambda p: (p.get("stats") or {}).get("sig_acc"), "%", True),
    ("Striking defence", lambda p: (p.get("stats") or {}).get("sig_def"), "%", True),
    ("Takedowns / 15 min", lambda p: (p.get("stats") or {}).get("td_avg"), "2", True),
    ("Takedown accuracy", lambda p: (p.get("stats") or {}).get("td_acc"), "%", True),
    ("Takedown defence", lambda p: (p.get("stats") or {}).get("td_def"), "%", True),
    ("Submission attempts / 15 min", lambda p: (p.get("stats") or {}).get("sub_avg"), "2", True),
    ("Knockdowns / fight", lambda p: (p.get("stats") or {}).get("kd_per_fight"), "2", True),
    ("Finish rate", lambda p: (p.get("stats") or {}).get("finish_rate"), "%", True),
    ("Wins by KO/TKO", lambda p: (p.get("stats") or {}).get("ko_wins"), "0", None),
    ("Wins by submission", lambda p: (p.get("stats") or {}).get("sub_wins"), "0", None),
    ("Wins by decision", lambda p: (p.get("stats") or {}).get("dec_wins"), "0", None),
]


def _fmt(v: Any, f: str) -> str:
    if v is None or v == "":
        return "-"
    try:
        if f == "%":
            return pct(float(v))
        if f == "in":
            return f"{int(float(v) // 12)}' {int(round(float(v) % 12))}\"" if float(v) > 30 else f"{float(v):.0f} in"
        if f in ("0", "1", "2"):
            return f"{float(v):.{int(f)}f}"
    except (TypeError, ValueError):
        pass
    return str(v)


def compare_rows(pa: dict, pb: dict) -> list[dict]:
    out = []
    for label, get, f, better in STAT_ROWS:
        a, b = get(pa), get(pb)
        if label == "Reach":
            fa, fb = (_fmt(a, "0") + " in" if a else "-"), (_fmt(b, "0") + " in" if b else "-")
        else:
            fa, fb = _fmt(a, f), _fmt(b, f)
        edge = None
        if better is not None and isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != b:
            edge = "a" if (a > b) == better else "b"
        out.append({"label": label, "a": fa, "b": fb, "edge": edge})
    return out


def comparisons(events: list[dict], profiles: dict[str, dict], data: Path) -> list[Page]:
    pages, index = [], []
    seen: set[str] = set()
    for ev in events:
        for fd in ev.get("fight_data") or []:
            b = fd["bout"]
            fa, fb = b["fighter1"].get("fighter_id"), b["fighter2"].get("fighter_id")
            pa, pb = profiles.get(fa or ""), profiles.get(fb or "")
            if not pa or not pb:
                continue
            na, nb = b["fighter1"]["name"], b["fighter2"]["name"]
            slug = f"{slugify(na)}-vs-{slugify(nb)}"
            if slug in seen:
                continue
            seen.add(slug)
            rows = compare_rows(pa, pb)
            ea = sum(1 for r in rows if r["edge"] == "a")
            eb = sum(1 for r in rows if r["edge"] == "b")
            pk = b["pick"]
            intro = (f"{na} vs. {nb} side by side: UFC records, physical measurements, striking and grappling statistics "
                     f"and Elo ratings ahead of their fight at {ev['name']} ({nice_date(ev['date'], False)}). {na} has the "
                     f"edge in {ea} of the compared stats, {nb} in {eb}. The model picks {pk['winner']} "
                     f"({pct(pk['p_win'])} to win).")
            path = f"/compare/{slug}"
            table = "".join(f"<tr><th>{e(r['label'])}</th><td>{e(r['a'])}</td><td>{e(r['b'])}</td></tr>" for r in rows)
            body = (f"<h1>{e(na)} vs. {e(nb)}: stats comparison</h1><p>{e(intro)}</p><table><thead><tr><th>Stat</th>"
                    f"<th>{e(na)}</th><th>{e(nb)}</th></tr></thead><tbody>{table}</tbody></table>"
                    f"<p><a href=\"/fights/{fd['slug']}\">{e(na)} vs. {e(nb)} prediction</a> · "
                    f"<a href=\"{fighter_path(fa)}\">{e(na)} profile</a> · <a href=\"{fighter_path(fb)}\">{e(nb)} profile</a> · "
                    f"<a href=\"{ev['page_data']['path']}\">{e(ev['name'])}</a></p>")
            pages.append(Page(path, f"{na} vs. {nb} Stats Comparison: Record, Reach & Striking | {SITE}",
                              f"{na} vs. {nb} stats side by side - records, reach, striking, takedowns and Elo - ahead of "
                              f"{ev['name']}.", wrap(body),
                              [breadcrumbs(("Compare", "/compare"), (f"{na} vs. {nb}", path))]))
            item = {"slug": slug, "path": path, "a": {"id": fa, "name": na, "path": fighter_path(fa)},
                    "b": {"id": fb, "name": nb, "path": fighter_path(fb)}, "rows": rows, "intro": intro,
                    "edges": {"a": ea, "b": eb}, "fight_path": f"/fights/{fd['slug']}", "event": ev["name"],
                    "event_path": ev["page_data"]["path"], "date": ev["date"]}
            _write(data / "pages" / "compare" / f"{slug}.json", item)
            fp = data / "pages" / "fight" / f"{fd['slug']}.json"   # the fight page links its stats comparison
            fdata = _load(fp)
            if fdata:
                fdata["compare_path"] = path
                _write(fp, fdata)
            index.append({"slug": slug, "label": f"{na} vs. {nb}", "event": ev["name"], "date": ev["date"]})
    if index:
        _write(data / "pages" / "compare" / "index.json", {"comparisons": index})
        lis = "".join(f'<li><a href="/compare/{x["slug"]}">{e(x["label"])}</a> - {e(x["event"])}</li>' for x in index)
        pages.append(Page("/compare", f"UFC Fighter Stats Comparisons: Every Upcoming Fight | {SITE}",
                          "Side-by-side stats for every announced UFC fight: records, reach, striking, takedowns and Elo.",
                          wrap(f"<h1>UFC fighter stats comparisons</h1><p>Side-by-side statistics for every announced "
                               f"fight.</p><ul>{lis}</ul>"), [breadcrumbs(("Compare", "/compare"))]))
    return pages


# --------------------------------------------------------------------------- 3. Elo rankings vs official
def rankings(data: Path) -> list[Page]:
    fighters = (_load(data / "fighters" / "all.json") or {}).get("fighters") or []
    by_div: dict[str, list[dict]] = {}
    for f in fighters:
        if (f.get("roster_status") or {}).get("code") != "active" or not f.get("division") or f.get("elo") is None:
            continue
        if (f.get("days_since_last_fight") or 9999) > 730:
            continue
        by_div.setdefault(f["division"], []).append(f)
    pages, index = [], []
    for div in [d for d in DIVISION_ORDER if d in by_div]:
        xs = sorted(by_div[div], key=lambda f: -f["elo"])
        top = xs[:15]
        rows = []
        for i, f in enumerate(top, 1):
            off = f.get("rank")
            off_label = "C" if f.get("is_champion") else (f"#{off}" if off else "unranked")
            gap = (off - i) if (off and not f.get("is_champion")) else None
            rows.append({"elo_rank": i, "fighter_id": f["fighter_id"], "name": f["name"], "path": fighter_path(f["fighter_id"]),
                         "elo": round(f["elo"]), "official": off_label, "gap": gap, "record": f.get("ufc_record"),
                         "streak": f.get("win_streak") or 0})
        ranked = [r for r in rows if r["gap"] is not None]
        under = max(ranked, key=lambda r: r["gap"], default=None)
        over_pool = [f for f in xs if f.get("rank") and not f.get("is_champion")]
        elo_pos = {f["fighter_id"]: i for i, f in enumerate(xs, 1)}
        over = max(over_pool, key=lambda f: elo_pos[f["fighter_id"]] - f["rank"], default=None)
        notes = []
        if under and under["gap"] > 0:
            notes.append(f"Most underrated by the official rankings: {under['name']} - #{under['elo_rank']} by Elo, "
                         f"{under['official']} officially.")
        if over and elo_pos[over["fighter_id"]] - over["rank"] > 0:
            notes.append(f"Most overrated: {over['name']} - #{over['rank']} officially, #{elo_pos[over['fighter_id']]} by Elo.")
        slug = division_slug(div)
        path = f"/rankings/{slug}"
        intro = (f"The top 15 UFC {div.lower()} fighters by Elo rating - a rating built from every UFC result, where beating "
                 f"strong opponents counts for more - next to the official UFC rankings. Active roster fighters who fought "
                 f"in the last two years. {' '.join(notes)}")
        table = "".join(f"<tr><td>{r['elo_rank']}</td><td><a href=\"{r['path']}\">{e(r['name'])}</a></td><td>{r['elo']}</td>"
                        f"<td>{e(r['official'])}</td><td>{e(r['record'] or '')}</td></tr>" for r in rows)
        body = (f"<h1>UFC {e(div.lower())} rankings by the numbers</h1><p>{e(intro)}</p><table><thead><tr><th>#</th>"
                f"<th>Fighter</th><th>Elo</th><th>Official</th><th>UFC record</th></tr></thead><tbody>{table}</tbody></table>"
                f"<p><a href=\"/rankings\">All divisions</a> · <a href=\"/rankings/all-time-elo\">All-time Elo</a></p>")
        pages.append(Page(path, f"UFC {div} Rankings by Elo vs Official Rankings | {SITE}",
                          f"UFC {div.lower()} top 15 by Elo rating next to the official UFC rankings - who is over- and "
                          "underrated by the numbers.", wrap(body),
                          [breadcrumbs(("Rankings", "/rankings"), (div, path))]))
        _write(data / "pages" / "rankings" / f"{slug}.json", {"division": div, "slug": slug, "intro": intro, "notes": notes,
                                                            "rows": rows, "n_fighters": len(xs)})
        index.append({"division": div, "slug": slug, "leader": rows[0]["name"] if rows else None, "notes": notes})
    if index:
        _write(data / "pages" / "rankings" / "index.json", {"divisions": index})
        lis = "".join(f'<li><a href="/rankings/{x["slug"]}">{e(x["division"])}</a>'
                      f'{" - #1 by Elo: " + e(x["leader"]) if x["leader"] else ""}</li>' for x in index)
        pages.append(Page("/rankings", f"UFC Rankings by the Numbers: Elo vs Official, Every Division | {SITE}",
                          "UFC rankings for every division by Elo rating next to the official rankings - who is over- and "
                          "underrated by the numbers.",
                          wrap(f"<h1>UFC rankings by the numbers</h1><p>Every division's top 15 by Elo rating, next to the "
                               f"official UFC rankings.</p><ul>{lis}</ul><p><a href=\"/rankings/all-time-elo\">All-time "
                               f"Elo ratings</a></p>"), [breadcrumbs(("Rankings", "/rankings"))]))
    return pages


# --------------------------------------------------------------------------- 4. next fight (MatchCast)
_RES = {"W": "beat", "L": "lost to", "D": "drew with", "NC": "no contest with"}
_HOW = {"DEC_U": "unanimous decision", "DEC_S": "split decision", "DEC_M": "majority decision", "SUB": "submission",
        "KO/TKO": "KO/TKO", "Decision": "decision", "Submission": "submission"}


def _last_fight_text(name: str, lf: dict | None) -> str | None:
    """'Sean Strickland beat Khamzat Chimaev by split decision at UFC 328 (May 9, 2026).'"""
    if not lf or not lf.get("opponent"):
        return None
    how = _HOW.get(lf.get("method") or "", (lf.get("method") or "").lower())
    return (f"{name} {_RES.get(lf.get('result') or '', 'fought')} {lf['opponent']}" + (f" by {how}" if how else "")
            + (f" at {lf['event']}" if lf.get("event") else "") + (f" ({nice_date(lf['date'], False)})" if lf.get("date") else "") + ".")


def _side(fi: dict) -> dict:
    """The tale-of-the-tape facts for one fighter of a booked fight (division, rank, UFC record, last fight)."""
    return {"fighter_id": fi.get("fighter_id"), "name": fi.get("name"), "division": fi.get("division"), "rank": fi.get("rank"),
            "ufc_record": fi.get("ufc_record"), "last_fight": _last_fight_text(fi.get("name") or "", fi.get("last_fight"))}


def next_fight(data: Path, next_fights: dict[str, dict] | None = None) -> list[Page]:
    idx = _load(data / "nextfight" / "index.json") or {}
    fighters = idx.get("fighters") or []
    if not fighters:
        return []
    label = (idx.get("model") or {}).get("label") or "MatchCast"
    pages, hub = [], []
    for f in fighters:
        d = _load(data / "nextfight" / f"{safe_name(f['fighter_id'])}.json")
        if not d:
            continue
        name = f["name"]
        slug = fighter_path(f["fighter_id"]).rsplit("/", 1)[-1]
        path = f"/next-fight/{slug}"
        booked = d.get("booked")
        cands = d.get("candidates") or []
        tape = ""
        if booked:
            intro = (f"{name}'s next fight is booked: vs. {booked['opponent']}"
                     + (f" at {booked['event']}" if booked.get("event") else " (event to be announced)")
                     + (f" on {nice_date(booked['date'], False)}" if booked.get("date") else "") + ".")
            # a booked page is more than one line (else search engines treat it as an empty "soft 404"): the fight
            # pick for the booked bout and both fighters' records and last fights; the same data goes to the app
            nf = (next_fights or {}).get(f["fighter_id"]) or {}
            if nf.get("fight_path") and (not booked.get("opponent_id") or nf.get("opponent_id") in (None, booked.get("opponent_id"))):
                booked.update({"fight_path": nf["fight_path"], "pick": nf.get("pick"), "p_win": nf.get("p_win"),
                               "method": nf.get("method")})
            opp = (_load(data / "nextfight" / f"{safe_name(booked['opponent_id'])}.json") or {}).get("fighter") \
                if booked.get("opponent_id") else None
            d["tape"] = [_side(d["fighter"]), _side(opp or {"fighter_id": booked.get("opponent_id"), "name": booked["opponent"]})]
            _write(data / "nextfight" / f"{safe_name(f['fighter_id'])}.json", d)
            if booked.get("pick"):
                intro += (f" The model picks {booked['pick']} to win ({pct(booked['p_win'], 0)})"
                          + (f", most likely by {_HOW.get(booked['method'], booked['method']).lower()}" if booked.get("method") else "")
                          + ".")
            cells = []
            for x in d["tape"]:
                facts = [y for y in (x.get("division"), ("Champion" if x.get("rank") == 0 else f"#{x['rank']} ranked")
                                     if x.get("rank") is not None else None,
                                     f"UFC record {x['ufc_record']}" if x.get("ufc_record") else None) if y]
                cells.append(f"<h3>{e(x['name'])}</h3><p>{e(' · '.join(facts))}</p>"
                             + (f"<p>Last fight: {e(x['last_fight'])}</p>" if x.get("last_fight") else ""))
            tape = (f"<h2>{e(name)} vs. {e(booked['opponent'])}: tale of the tape</h2>" + "".join(cells)
                    + (f"<p><a href=\"{booked['fight_path']}\">{e(name)} vs. {e(booked['opponent'])} prediction</a></p>"
                       if booked.get("fight_path") else "")
                    + f"<p>Once this fight is over, {e(label)} will forecast {e(name)}'s next opponent here.</p>")
        elif cands:
            c = cands[0]
            intro = (f"Who will {name} fight next? {label} rates {c['name']} as the most likely next opponent "
                     f"({pct(c['p'], 1)}). {c.get('summary') or ''} Other possible matchups are listed below - until a "
                     "bout is announced, this is a forecast, not news.")
        else:
            continue
        rows = "".join(f"<tr><td>{i}</td><td><a href=\"{fighter_path(c['opponent_id'])}\">{e(c['name'])}</a></td>"
                       f"<td>{pct(c['p'], 1)}</td><td>{e(c.get('summary') or '')}</td></tr>" for i, c in enumerate(cands[:10], 1))
        body = (f"<h1>{e(name)} next fight prediction</h1><p>{e(intro)}</p>"
                + (f"<h2>Most likely next opponents</h2><table><thead><tr><th>#</th><th>Opponent</th><th>Chance</th>"
                   f"<th>Why</th></tr></thead><tbody>{rows}</tbody></table>" if cands and not booked else "")
                + tape
                + (f"<p><a href=\"{booked['event_path']}\">{e(booked['event'])} predictions</a></p>" if booked and booked.get("event_path") else "")
                + f"<p><a href=\"{fighter_path(f['fighter_id'])}\">{e(name)} stats &amp; record</a> · <a href=\"/next-fight\">"
                  f"Next fights for every fighter</a></p>")
        pages.append(Page(path, f"{name} Next Fight: Who Will {name.split()[-1]} Fight Next? | {SITE}",
                          (intro[:155].rsplit(" ", 1)[0] + "...") if len(intro) > 158 else intro, wrap(body),
                          [breadcrumbs(("Next fights", "/next-fight"), (name, path))]))
        top = f.get("top") or {}
        hub.append(f'<li><a href="{path}">{e(name)}</a> ({e(f.get("division") or "")})'
                   + (" - booked" if f.get("booked") else f" - likely vs. {e(top.get('name'))} ({pct(top.get('p'), 0)})" if top else "")
                   + "</li>")
    pages.append(Page("/next-fight", f"Who Will They Fight Next? UFC Next Fight Predictions | {SITE}",
                      f"Every UFC fighter's most likely next opponent from {label}, with the chance of each matchup and why.",
                      wrap(f"<h1>UFC next fight predictions</h1><p>For every fighter on the UFC roster who is not booked yet, "
                           f"{e(label)} estimates who they will fight next, how likely each matchup is and why. Booked fights "
                           f"are shown as booked.</p><ul>{''.join(hub)}</ul>"), [breadcrumbs(("Next fights", "/next-fight"))]))
    return pages


def build(data: Path, events: list[dict], profiles: dict[str, dict], next_fights: dict[str, dict] | None = None) -> list[Page]:
    out: list[Page] = []
    for fn in (lambda: schedule(events, data), lambda: comparisons(events, profiles, data), lambda: rankings(data),
               lambda: next_fight(data, next_fights)):
        try:
            out += fn()
        except Exception as exc:   # one section failing never stops the rest of the site
            import logging
            logging.getLogger("ufcpredictor.seo_extra").exception("seo_extra section failed: %s", exc)
    return out
