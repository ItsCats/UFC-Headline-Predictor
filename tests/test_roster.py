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


# ----------------------------------------------------------------------------- roster history (point-in-time features)
def _snapshot(d, listed, setbacks=None, rev_ts=None, has_status=1, ok=1):
    with db.session() as conn:
        db.upsert_many(conn, "roster_snapshots", [{"snapshot_date": d, "revid": 1, "rev_timestamp": rev_ts or f"{d[:8]}01T00:00:00Z",
                                                   "n_listed": len(listed), "n_matched": len(listed), "n_unresolved": 0,
                                                   "has_status": has_status, "ok": ok, "retrieved_at": "x"}], ["snapshot_date"])
        db.upsert_many(conn, "roster_history", [{"snapshot_date": d, "fighter_id": f, "setback_date": (setbacks or {}).get(f),
                                                 "status_note": None} for f in listed], ["snapshot_date", "fighter_id"])


def test_roster_history_features_are_point_in_time(tmp_db):
    from ufcpredictor.features.builder import EventSpec, FeatureContext

    w = make_world(n_events=40)
    ev = w["events"][-1]
    cutoff = (date.fromisoformat(ev["date"]) - timedelta(days=60)).isoformat()
    pool = FeatureContext().pool(cutoff)
    gone, hurt = pool[0], pool[1]
    listed = [f for f in pool if f != gone]
    before = (date.fromisoformat(cutoff) - timedelta(days=10)).isoformat()
    _snapshot(before, listed, {hurt: (date.fromisoformat(cutoff) - timedelta(days=30)).isoformat()},
              rev_ts=(date.fromisoformat(before) - timedelta(days=1)).isoformat() + "T12:00:00Z")
    # a later snapshot (after the cutoff) that would reveal more must not be used
    _snapshot((date.fromisoformat(cutoff) + timedelta(days=5)).isoformat(), listed[5:])
    ctx = FeatureContext()
    spec = EventSpec(ev["event_id"], ev["name"], ev["date"], "fight_night", None, "Las Vegas")
    ff = ctx.fighter_frame(spec, cutoff)
    assert ff.loc[gone, "roster_off"] == 1.0 and ff.loc[listed[1:6], "roster_off"].eq(0).all()
    assert ff.loc[hurt, "recent_setback"] == 1.0 and ff["recent_setback"].sum() == 1
    # too old a snapshot -> missing, not guessed
    far = (date.fromisoformat(before) + timedelta(days=80)).isoformat()
    ff2 = ctx.fighter_frame(spec, far)
    assert ff2["roster_off"].isna().all() or far >= (date.fromisoformat(cutoff) + timedelta(days=5)).isoformat()
    # snapshot whose revision is dated on/after the cutoff is skipped
    import numpy as np
    pairs = np.array([[0, 1], [1, 2]])
    P = ctx.pair_frame(ff, pairs, spec, cutoff, 60)
    assert {"roster_off_count", "recent_setback_count", "apex_event", "apex_x_rankbest"} <= set(P.columns)
    assert P["apex_event"].eq(1).all()
    P2 = ctx.pair_frame(ff, pairs, EventSpec(ev["event_id"], ev["name"], ev["date"], "numbered", None, "Las Vegas"), cutoff, 60)
    assert P2["apex_event"].eq(0).all()


def test_setback_date_parsing():
    assert R.setback_date("(July 13, 2026) – Undisclosed injury – Out of UFC 282 – X", "2026-08-01") == "2026-07-13"
    assert R.setback_date("Injury (Leg)", "2018-06-01") == "2018-06-01"
    assert R.setback_date("Win – UFC 300 – X", "2024-05-01") is None
    assert R.setback_date(None, "2024-05-01") is None


def _card(pairs, po=0.2):
    import numpy as np

    return {"f1": np.array([a for a, _, _ in pairs], dtype=object), "f2": np.array([b for _, b, _ in pairs], dtype=object),
            "p": np.array([p for _, _, p in pairs], dtype=float), "po": po}


def test_joint_mean_field_shares_a_pairing_between_cards():
    import numpy as np

    from ufcpredictor import predict as PR

    one = _card([("a", "b", 0.5), ("c", "d", 0.3)])
    two = _card([("a", "b", 0.5), ("e", "f", 0.3)])
    alone = _card([("g", "h", 0.8)])
    w1, w2, w3 = (np.exp(lw) for lw in PR._mean_field([one, two, alone]))
    assert w3 == pytest.approx([1.0])                     # no shared fighters: untouched
    assert w1[1] == pytest.approx(1.0) and w2[1] == pytest.approx(1.0)
    assert 0.5 < w1[0] < 0.9 and w1[0] == pytest.approx(w2[0])   # symmetric: both cards give up some of a-b
    # one fighter of the pairing busy elsewhere also lowers it (a vs x on the other card)
    w = np.exp(PR._mean_field([_card([("a", "b", 0.5)]), _card([("a", "x", 0.6)])])[0])
    assert w[0] < 0.6
    # P(neither headlines the other card) counts a pairing once, not once per fighter: a-b at 0.5 elsewhere gives
    # (1 - 0.5 - 0.5 + 0.5) = 0.5 on the first pass, not (1 - 0.5)^2
    w = np.exp(PR._mean_field([_card([("a", "b", 0.01)], po=0.99), _card([("a", "b", 0.5)], po=0.5)], iterations=1)[0])
    assert w[0] == pytest.approx(0.5)


def test_joint_weights_fight_nights_only_and_skip_announced_cards(monkeypatch):
    import numpy as np

    from ufcpredictor import predict as PR

    today = date.today()
    ev = {"name": "UFC Fight Night: X", "date": (today + timedelta(days=60)).isoformat(), "event_id": "fn"}
    nbs = [{"query": "n1", "name": "UFC Fight Night: Y", "date": (today + timedelta(days=67)).isoformat(), "event_id": "n1"},
           {"query": "n2", "name": "UFC 999", "date": (today + timedelta(days=50)).isoformat(), "event_id": "n2"}]
    raws = {"n1": {**_card([("a", "b", 0.4)]), "name": "UFC Fight Night: Y", "announced": False},
            "n2": None}                                   # announced main event / failed prediction: ignored
    monkeypatch.setattr(PR, "_neighbour_events", lambda e: nbs)
    monkeypatch.setattr(PR, "_raw_for", lambda nb: raws[nb["event_id"]])
    monkeypatch.setattr(PR, "live_context", lambda: type("C", (), {"names": {"a": "A", "b": "B"}})())
    me = _card([("a", "b", 0.3), ("c", "d", 0.3)])
    w, note = PR.joint_weights(ev, "fight_night", me["f1"], me["f2"], (me["p"], np.array([0.4])), 60)
    assert w[0] < 0.8 and w[1] == pytest.approx(1.0)
    assert "UFC Fight Night: Y" in note and "UFC 999" not in note and "A (40%)" in note
    # numbered events are booked first: left as scored
    assert PR.joint_weights(ev, "numbered", me["f1"], me["f2"], (me["p"], np.array([0.4])), 60) == (None, "")
    # past events and cards without neighbours: no adjustment
    assert PR.joint_weights(ev, "fight_night", me["f1"], me["f2"], (me["p"], np.array([0.4])), -1) == (None, "")
    monkeypatch.setattr(PR, "_neighbour_events", lambda e: [])
    assert PR.joint_weights(ev, "fight_night", me["f1"], me["f2"], (me["p"], np.array([0.4])), 60) == (None, "")
