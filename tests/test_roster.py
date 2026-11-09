"""Roster status (retired / released / suspended) from 'List of current UFC fighters'."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from ufcpredictor import db
from ufcpredictor.errors import ParseError
from ufcpredictor.sources import roster as R

from .helpers import make_world

DEBUTED_ROW = """|-
|{{{{#invoke:flag|icon|USA}}}}
|{name}
|{{{{age nts|1990|1|1}}}}
|{{{{height|ft=6|in=0}}}}
|''{nick}''
|{{{{color|green|'''Win'''}}}} – [[UFC 330]] – [[Someone]]
|<ref>x</ref>
|{{{{ntsh|5.1}}}}5–1
|{{{{ntsh|10.1}}}}10–1
"""


def _article(roster_by_div: dict[str, list[tuple[str, str]]], departures=(), suspensions=()) -> str:
    out = ["== Notes/key ==", "text", "== Recent releases and retirements ==",
           '{| class="wikitable sortable"', "! Date", "! Country", "! Name", "! Nickname", "! Reason", "! Division",
           "! Ref", "! Endeavor record", "! MMA record"]
    for d, name, reason, div in departures:
        out += ["|-", f"|{{{{dts|{d[:4]}|{int(d[5:7])}|{int(d[8:])}}}}}", "|{{#invoke:flag|icon|USA}}", f"|{name}",
                "|''X''", f"|{reason}", f"|{div}", "|", "|1–1", "|2–2"]
    out += ["|}", "==Suspended fighters==", '{| class="sortable wikitable"', "! ISO", "! Name", "! Nickname",
            "! Division", "! From", "! Duration", "! Tested positive for / Info", "! By",
            "! Eligible to <br />fight again", "! Ref.", "! Notes"]
    for name, div, until in suspensions:
        out += ["|-", "|{{#invoke:flag|icon|KAZ}}", f"|{name}", "|", f"|{div}", "|{{dts|2026|1|1}}", "|12 months",
                "|X", "|CSAD", f"|{{{{dts|{until[:4]}|{int(until[5:7])}|{int(until[8:])}}}}}", "|", "|"]
    out += ["|}", "==Debuted fighters=="]
    for div, rows in roster_by_div.items():
        out += [f"==={div}s (155 lb, 70 kg)===", '{| class="wikitable sortable"', "!ISO", "!Name", "!Age", "!Ht.",
                "!Nickname", "!Result / next fight / status", "!Ref", "!Endeavor record", "!MMA record"]
        for name, nick in rows:
            out.append(DEBUTED_ROW.format(name=name, nick=nick).rstrip("\n"))
        out.append("|}")
    out += ["==See also=="]
    return "\n".join(out)


def test_parse_roster_sections():
    text = _article({"Lightweight": [("{{sortname|Charles|Oliveira}}", "Do Bronx"),
                                     ("{{sortname|Mason|Jones|Mason Jones (fighter)}}", "The Dragon")],
                     "Welterweight": [("[[Belal Muhammad]]", "Remember the Name"), ("Plain Name", "")]},
                    departures=[("2026-10-10", "{{sortname|Niko|Price}}", "Retired", "Welterweight"),
                                ("2026-10-14", "Farid Basharat", "Contract not renewed", "Bantamweight")],
                    suspensions=[("Alibi Idiris", "Flyweight", "2027-02-21")])
    r = R.parse_roster(text)
    names = {(f["name"], f["title"], f["division"]) for f in r["fighters"]}
    assert ("Charles Oliveira", "Charles Oliveira", "Lightweight") in names
    assert ("Mason Jones", "Mason Jones (fighter)", "Lightweight") in names
    assert ("Belal Muhammad", "Belal Muhammad", "Welterweight") in names
    assert ("Plain Name", None, "Welterweight") in names
    assert next(f for f in r["fighters"] if f["name"] == "Charles Oliveira")["nickname"] == "Do Bronx"
    assert [(d["name"], d["reason"], d["date"]) for d in r["departures"]] == [
        ("Niko Price", "Retired", "2026-10-10"), ("Farid Basharat", "Contract not renewed", "2026-10-14")]
    assert r["suspensions"] == [{"name": "Alibi Idiris", "title": None, "division": "Flyweight", "eligible": "2027-02-21"}]


class FakeWiki:
    def __init__(self, text):
        self.text = text

    def current_wikitext(self, title):
        assert title == R.TITLE
        return {"title": title, "revid": 7, "timestamp": "2026-11-08T12:00:00Z", "wikitext": self.text}


def _recent_world(monkeypatch):
    """make_world() dates its events in the past; shift 'today' so its fighters count as recently active."""
    w = make_world(n_events=40)
    last = max(e["date"] for e in w["events"])
    return w, last


def test_update_marks_missing_fighters_and_matches_name_variants(tmp_db, monkeypatch):
    w, last = _recent_world(monkeypatch)
    monkeypatch.setattr(R, "ACTIVE_SINCE_DAYS", (date.today() - date.fromisoformat(w["events"][0]["date"])).days + 5)
    monkeypatch.setattr(R, "MIN_ROSTER", 5)
    fighters = db.query("SELECT fighter_id, name FROM fighters ORDER BY fighter_id")
    by_div: dict[str, list] = {}
    keep = fighters[:-3]                                   # the last three are not on the roster
    for f in keep:
        div = f["name"].split(" Fighter")[0]
        shown = f["name"]
        if f is keep[0]:
            shown = f["name"].replace("Fighter", "Fightr")     # transliteration variant -> fuzzy pass
        by_div.setdefault(div, []).append((shown, ""))
    gone_retired, gone_released, gone_silent = fighters[-3:]
    text = _article(by_div, departures=[("2026-10-10", gone_retired["name"], "Retired", "Middleweight"),
                                        ("2026-10-12", gone_released["name"], "Released", "Middleweight")],
                    suspensions=[(keep[1]["name"], keep[1]["name"].split(" Fighter")[0],
                                  (date.today() + timedelta(days=200)).isoformat())])
    res = R.update(client=FakeWiki(text), progress=lambda p, m: None)
    assert res["resolved"] == len(keep) and res["unresolved"] == 0
    st = R.statuses()
    assert all(st[f["fighter_id"]]["on_roster"] == 1 for f in keep)
    assert R.describe(st[gone_retired["fighter_id"]])["code"] == "retired"
    assert R.describe(st[gone_released["fighter_id"]])["code"] == "released"
    assert R.describe(st[gone_silent["fighter_id"]])["code"] == "not_on_roster"
    un = R.unavailable()
    assert {gone_retired["fighter_id"], gone_released["fighter_id"], gone_silent["fighter_id"], keep[1]["fighter_id"]} == set(un)
    assert un[keep[1]["fighter_id"]]["code"] == "suspended"
    # suspension over before the event date -> available for that event
    assert keep[1]["fighter_id"] not in R.unavailable((date.today() + timedelta(days=400)).isoformat())
    assert db.get_meta("roster_as_of") == "2026-11-08T12:00:00Z"

    # a later update keeps the first date a fighter went missing, and a returning fighter is active again
    first = st[gone_silent["fighter_id"]]["first_missing_at"]
    by_div.setdefault("Middleweight", []).append((gone_retired["name"], ""))
    R.update(client=FakeWiki(_article(by_div)), progress=lambda p, m: None)
    st2 = R.statuses()
    assert st2[gone_silent["fighter_id"]]["first_missing_at"] == first
    assert st2[gone_retired["fighter_id"]]["on_roster"] == 1 and st2[gone_retired["fighter_id"]]["departure_reason"] is None


def test_broken_roster_changes_nothing(tmp_db):
    make_world(n_events=10)
    with pytest.raises(ParseError):
        R.update(client=FakeWiki(_article({"Lightweight": [("Lightweight Fighter 1", "")]})), progress=lambda p, m: None)
    assert R.statuses() == {} and R.unavailable() == {}


def test_no_roster_data_excludes_nobody(tmp_db):
    db.init_db()
    R.clear_cache()
    assert R.unavailable() == {} and R.describe(None) is None
