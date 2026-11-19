"""Cancelled pairings and title-eliminator billing from eve-of-event Wikipedia revisions (booking_notes.py)."""
from __future__ import annotations

import math

from ufcpredictor import booking_notes as BN
from ufcpredictor import db
from ufcpredictor.fight_week import Card, sentences

ARTICLE = """{{Infobox MMA event|name=UFC Fight Night: Alpha vs. Bravo}}
==Background==
A middleweight bout between [[Tom Delta]] and [[Sam Echo]] was expected to headline the event.<ref>{{cite web|url=a|\
title=a|date=2023-01-02}}</ref> However, Delta withdrew due to injury.<ref>{{cite web|url=b|title=b|date=2023-01-20}}</ref>

Jimmy Flick was expected to face Charles Johnson at the event. However, Flick pulled out and was replaced by \
[[Alessandro Costa]].<ref>{{cite web|url=c|title=c|date=2023-02-01}}</ref>

He was expected to face Rick Foxtrot at UFC 290, but the bout was scrapped.

Max Juliet was briefly linked to a bout with Ned Kilo.

A welterweight title eliminator bout between [[Ana Bravo]] and [[Bea Alpha]] headlined the event.

The winner of Gus Hotel vs. Ivo India will receive a title shot against the champion.<ref>{{cite web|url=d|title=d|\
date=2023-02-10}}</ref>

Kim Lima was rumored to face Ann Oscar at the event.

The co-main event was a flyweight title bout between champion Zed Champ and number one contender Yan Contender.<ref>\
{{cite web|url=e|title=e|date=2023-01-05}}</ref>

The bout between Ann Oscar and Kim Lima was originally scheduled for UFC 280 and was moved to this event.

==Fight card==
{{MMAevent card|Main card}}
{{MMAevent bout|Welterweight
|Ana Bravo|vs.|Bea Alpha|||
|UFC Welterweight title eliminator.}}
{{MMAevent bout|Lightweight|Gus Hotel|vs.|Ivo India||||}}
{{MMAevent bout|Featherweight|Charles Johnson|vs.|Alessandro Costa||||}}
{{MMAevent bout|Bantamweight|Ann Oscar|vs.|Kim Lima||||}}
{{MMAevent bout|Flyweight|Zed Champ|vs.|Yan Contender||||For the UFC Flyweight Championship. Contender bout winner.}}
"""

FIGHTERS = {"td": "Tom Delta", "se": "Sam Echo", "jf": "Jimmy Flick", "cj": "Charles Johnson", "ac": "Alessandro Costa",
            "rf": "Rick Foxtrot", "mj": "Max Juliet", "nk": "Ned Kilo", "ab": "Ana Bravo", "ba": "Bea Alpha",
            "gh": "Gus Hotel", "ii": "Ivo India", "kl": "Kim Lima", "ao": "Ann Oscar", "zc": "Zed Champ",
            "yc": "Yan Contender"}
CARD = [("ab", "ba"), ("gh", "ii"), ("cj", "ac"), ("ao", "kl"), ("zc", "yc")]
DATE = "2023-03-04"


def _names():
    dates = {f: ["2022-06-01"] for f in FIGHTERS}
    return BN.NameIndex(list(FIGHTERS.items()), dates)


def _parse(text=ARTICLE):
    pairs = {frozenset(p) for p in CARD}
    card = Card([(f, FIGHTERS[f]) for p in CARD for f in p])
    return BN.parse_article(sentences(text), _names(), DATE, pairs, {f for p in CARD for f in p},
                            {frozenset(("zc", "yc"))}, card, text)


def test_cancelled_pairings():
    res = _parse()
    got = {frozenset(c["pair"]): c for c in res["cancelled"]}
    assert set(got) == {frozenset(("td", "se")), frozenset(("jf", "cj"))}
    # the next sentence's report date (the withdrawal) counts; the cancelled main event is flagged
    assert got[frozenset(("td", "se"))]["report_date"] == "2023-01-20" and got[frozenset(("td", "se"))]["was_main"] == 1
    assert got[frozenset(("jf", "cj"))]["report_date"] == "2023-02-01" and got[frozenset(("jf", "cj"))]["was_main"] == 0
    st = res["stats"]
    assert st["booking_without_two_names"] >= 1        # "He was expected to face Rick Foxtrot": pronoun, skipped
    assert st["booked_and_fought_here"] >= 1           # Oscar - Lima moved here: not a cancellation of this card
    # "linked" / "rumored" bookings are not counted ("Juliet ... linked", "Lima was rumored to face Oscar")


def test_eliminator_billing():
    res = _parse()
    got = {frozenset(b["pair"]) for b in res["billing"]}
    assert got == {frozenset(("ab", "ba")), frozenset(("gh", "ii"))}
    assert res["stats"].get("contender_wording_in_title_bout", 0) >= 1       # champion vs contender is a title fight


def test_ambiguous_and_unknown_names_are_skipped():
    names = BN.NameIndex([("a1", "Joe Doe"), ("a2", "Joe Doe"), ("b", "Max Kilo")],
                         {"a1": ["2022-01-01"], "a2": ["2021-01-01"], "b": ["2022-01-01"]})
    sents = sentences("Joe Doe was expected to face Max Kilo at the event. Unknown Person was expected to face Max Kilo.")
    res = BN.parse_article(sents, names, DATE, set(), set())
    assert res["cancelled"] == [] and res["stats"]["unmatched_or_ambiguous_name"] == 1
    assert res["stats"]["booking_without_two_names"] == 1


def _store(tmp_db):
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status, source) VALUES ('e1', 'UFC X', '2023-03-04', 'completed', 't'),"
                     " ('e0', 'UFC W', '2020-01-01', 'completed', 't')")
        for f, n in FIGHTERS.items():
            conn.execute("INSERT INTO fighters(fighter_id, name, name_norm, source) VALUES (?,?,?,?)", (f, n, n.lower(), "t"))
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name, "
                     "winner_id) VALUES ('b1', 'e1', 0, 'ab', 'ba', 'Ana Bravo', 'Bea Alpha', 'ba')")
        conn.execute("INSERT INTO booking_notes_state(event_id, title, parser_version) VALUES ('e0', 'UFC W', '1')")
        conn.execute("INSERT INTO bout_cancellations VALUES ('e1', '2023-03-04', 'se', 'td', '2023-01-20', '2023-01-20', 1, 's')")
        conn.execute("INSERT INTO bout_billing VALUES ('e1', '2023-03-04', 'b1', 'ab', 'ba', 'eliminator', 's')")


def test_lookups_are_point_in_time(tmp_db):
    _store(tmp_db)
    n = BN.BookingNotes()
    d, m = n.cancelled("td", "se", "2023-01-20")             # visible from the report date: not yet at that cutoff
    assert math.isnan(d) and m == 0.0
    d, m = n.cancelled("se", "td", "2023-02-19")
    assert d == 30.0 and m == 1.0
    d, _ = n.cancelled("td", "se", "2023-06-01", since="2023-05-01")   # they have fought since: stale
    assert math.isnan(d)
    assert n.won_eliminator("ba", "b1", "2023-03-05") == 1.0 and n.won_eliminator("ab", "b1", "2023-03-05") == 0.0
    assert n.won_eliminator("ba", None, "2023-03-05") == 0.0
    assert math.isnan(n.won_eliminator("ba", "b1", "2019-01-01"))      # before the first article on record


def test_build_parses_each_article_revision_once(tmp_db):
    _store(tmp_db)
    with db.session() as conn:
        conn.execute("INSERT INTO fight_week_state(title, event_id, event_date, parser_version) VALUES ('UFC X', 'e1', '2023-03-04', '1')")
        # the fighters were active around the event (names resolve only for fighters with UFC bouts then)
        for k, f in enumerate(FIGHTERS):
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name) "
                         "VALUES (?, 'e0', ?, ?, 'ab', ?, 'Ana Bravo')", (f"x{k}", k + 1, f, FIGHTERS[f]))
        for k, (a, b) in enumerate(CARD[1:]):
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name, "
                         "is_title_bout) VALUES (?, 'e1', ?, ?, ?, ?, ?, ?)", (f"c{k}", k + 1, a, b, FIGHTERS[a], FIGHTERS[b],
                                                                            int(a == "zc")))
    texts = {"UFC X": {"title": "UFC X", "revid": 5, "wikitext": ARTICLE}}
    res = BN.build(texts=texts)
    assert res["parsed"] == 1
    rows = db.query("SELECT * FROM bout_cancellations WHERE event_id='e1'")
    assert {(r["fighter1_id"], r["fighter2_id"]) for r in rows} == {("se", "td"), ("cj", "jf")}
    assert {r["visible_from"] for r in rows} == {"2023-01-20", "2023-02-01"}
    assert db.query("SELECT bout_id FROM bout_billing WHERE event_id='e1'")[0]["bout_id"] == "b1"
    assert BN.build(texts=texts)["parsed"] == 0                      # same revision: not parsed again
    texts["UFC X"]["revid"] = 6
    assert BN.build(texts=texts)["parsed"] == 1                      # the article changed


def test_post_fight_title_shot_wording_is_ignored():
    text = ("The winner of Gus Hotel vs. Ivo India will receive a title shot.<ref>{{cite web|url=a|title=a|date=2023-03-10}}</ref>\n\n"
            "Subsequently, it was announced that Ana Bravo would receive a title shot.<ref>{{cite web|url=a|title=a|date=2023-02-10}}</ref>")
    res = BN.parse_article(sentences(text), _names(), DATE, {frozenset(p) for p in CARD}, {f for p in CARD for f in p})
    assert res["billing"] == [] and res["stats"]["eliminator_wording_not_dated_before_event"] == 2
