"""Data-quality review of the event-article (rumour/report) signal: ufcpredictor/sources/wiki_event_history.py.

Findings covered (each test failed before the fix):
* the first {{MMAevent bout}} of an upcoming card was taken as the *stated* main event although the revision
  never said so (UFC 300 at -90/-60 days: Zhang-Yan "main", the real main Pereira-Hill was booked later);
* Background sentences about a co-main event / a past booking ("was expected to headline") made a main event;
* an event name "UFC 300: Pereira vs. Hill" was ignored when its bout was not listed first;
* the venue/broadcaster filter of ``linked_names`` dropped fighters by substring ("Lebout" ~ bout, "Foxworth" ~ fox);
* a truncated revision index silently produced a stale (months old) revision for later cutoffs.
"""
from __future__ import annotations

import json

from ufcpredictor import db
from ufcpredictor.ingest.normalize import normalize_name
from ufcpredictor.sources import wiki_event_history as H


def _bout(w, a, b, notes=""):
    return f"{{{{MMAevent bout\n|{w}\n|[[{a}]]\n|vs.\n|[[{b}]]\n|\n|\n|\n|{notes}\n}}}}\n"


def _article(name="UFC 300", background="", bouts=(("Women's Strawweight", "Zhang Weili", "Yan Xiaonan"),
                                                     ("Lightweight", "Charles Oliveira", "Arman Tsarukyan"))):
    card = "".join(_bout(*b) for b in bouts)
    return (f"{{{{Infobox MMA event\n|name= {name}\n|promotion= [[Ultimate Fighting Championship]]\n"
            f"|venue= [[T-Mobile Arena]]\n}}}}\n'''{name}''' is an upcoming event.\n\n==Background==\n{background}\n\n"
            f"==Fight card==\n{{{{MMAevent}}}}\n{{{{MMAevent card|Main card}}}}\n{card}{{{{MMAevent end}}}}\n")


# ----------------------------------------------------------------------------------------------- main event
def test_first_listed_bout_without_statement_is_implicit_not_main():
    st = H.parse_state(_article(background="A bout between [[Zhang Weili]] and [[Yan Xiaonan]] is expected to "
                                           "take place at the event."))
    assert st["main"] is None and st["main_source"] is None
    assert st["implicit_main"] == ("Zhang Weili", "Yan Xiaonan")
    # the implicit pair must not be excluded from headlining; the other announced bouts still are
    assert st["card"] == ["Charles Oliveira", "Arman Tsarukyan"]
    assert {"Zhang Weili", "Yan Xiaonan"} <= set(st["mentioned"])


def test_event_name_states_main_even_when_listed_second():
    st = H.parse_state(_article(name="UFC 300: Pereira vs. Hill",
                                bouts=(("Women's Strawweight", "Zhang Weili", "Yan Xiaonan"),
                                       ("Light Heavyweight", "Alex Pereira", "Jamahal Hill"))))
    assert st["main"] == ("Alex Pereira", "Jamahal Hill") and st["main_source"] == "title"
    assert set(st["card"]) == {"Zhang Weili", "Yan Xiaonan"}
    assert st["implicit_main"] is None


def test_event_name_rematch_number_and_surname_first_names():
    st = H.parse_state(_article(name="UFC 299: O'Malley vs. Vera 2",
                                bouts=(("Bantamweight", "Sean O'Malley", "Marlon Vera"),)))
    assert st["main"] == ("Sean O'Malley", "Marlon Vera") and st["main_source"] == "title"
    st = H.parse_state(_article(name="UFC 300: Zhang vs. Yan"))
    assert st["main"] == ("Zhang Weili", "Yan Xiaonan")


def test_present_tense_headline_sentence_states_main():
    bg = ("A [[UFC Lightweight Championship]] bout between [[Charles Oliveira]] and [[Arman Tsarukyan]] is "
          "expected to headline the event.")
    st = H.parse_state(_article(background=bg))
    assert st["main"] == ("Charles Oliveira", "Arman Tsarukyan") and st["main_source"] == "prose"
    assert set(st["card"]) == {"Zhang Weili", "Yan Xiaonan"}


def test_co_main_and_past_bookings_are_not_main_events():
    # no card yet: the old code turned each of these Background sentences into the stated main event
    for sentence in ("A bout between [[Bo Nickal]] and [[Cody Brundage]] is expected to serve as the co-main event.",
                     "A bout between [[Bo Nickal]] and [[Cody Brundage]] was expected to headline the event.",
                     "A bout between [[Bo Nickal]] and [[Cody Brundage]] was originally scheduled to headline this "
                     "event."):
        text = f"'''UFC 300''' is an upcoming event.\n\n==Background==\n{sentence}\n"
        st = H.parse_state(text)
        assert st["main"] is None, sentence
        assert st["implicit_main"] is None and st["card"] == [], sentence
        assert {"Bo Nickal", "Cody Brundage"} <= set(st["mentioned"])


def test_headline_with_card_but_co_main_sentence_does_not_promote():
    bg = "A lightweight bout between [[Charles Oliveira]] and [[Arman Tsarukyan]] will serve as the co-main event."
    st = H.parse_state(_article(background=bg))
    assert st["main"] is None and st["implicit_main"] == ("Zhang Weili", "Yan Xiaonan")


# ----------------------------------------------------------------------------------------------- mentions
def test_linked_names_filter_is_word_bounded():
    text = ("[[Mickaël Lebout]] and [[Brandon Foxworth]] and [[Tristan Arenal]] are linked. "
            "Venue [[T-Mobile Arena]], [[Madison Square Garden]], [[UFC 299]], [[ESPN+]], [[Fox Sports]], "
            "[[UFC Lightweight Championship|lightweight title]], [[Pay-per-view]], [[2024 in UFC]].")
    assert H.linked_names(text) == ["Mickaël Lebout", "Brandon Foxworth", "Tristan Arenal"]


# ----------------------------------------------------------------------------------------------- storage
def _seed(tmp_db):
    db.init_db()
    fighters = [("f_zh", "Zhang Weili"), ("f_ya", "Yan Xiaonan"), ("f_ol", "Charles Oliveira"),
                ("f_ts", "Arman Tsarukyan"), ("f_pe", "Alex Pereira"), ("f_hi", "Jamahal Hill")]
    with db.session() as conn:
        db.upsert_many(conn, "fighters", [{"fighter_id": i, "name": n, "name_norm": normalize_name(n)}
                                          for i, n in fighters], ["fighter_id"])
        db.upsert_many(conn, "events", [{"event_id": "e300", "name": "UFC 300", "date": "2024-04-13",
                                         "event_type": "numbered", "event_number": 300, "status": "completed",
                                         "wiki_title": "UFC 300"}], ["event_id"])
        db.upsert_many(conn, "bouts", [
            {"bout_id": "b0", "event_id": "e300", "bout_order": 0, "is_main_event": 1, "fighter1_id": "f_pe",
             "fighter2_id": "f_hi", "fighter1_name": "Alex Pereira", "fighter2_name": "Jamahal Hill"},
            {"bout_id": "b1", "event_id": "e300", "bout_order": 1, "is_main_event": 0, "fighter1_id": "f_zh",
             "fighter2_id": "f_ya", "fighter1_name": "Zhang Weili", "fighter2_name": "Yan Xiaonan"}], ["bout_id"])


class _FakeClient:
    """revision_index truncated after an old revision; the revision live at the cutoff is 2 (Pereira-Hill)."""

    def __init__(self):
        self.texts = {1: _article(), 2: _article(name="UFC 300: Pereira vs. Hill",
                                                 bouts=(("Light Heavyweight", "Alex Pereira", "Jamahal Hill"),
                                                        ("Women's Strawweight", "Zhang Weili", "Yan Xiaonan")))}
        self.last_index_truncated = False
        self.as_of_calls = []

    def revision_index(self, title, start_iso=None, end_iso=None, max_requests=60):
        self.last_index_truncated = True
        return [("2023-12-20T10:00:00Z", 1)]

    def revision_as_of(self, title, as_of_iso):
        self.as_of_calls.append(as_of_iso)
        return {"title": title, "revid": 2, "timestamp": "2024-03-12T21:49:39Z", "wikitext": self.texts[2]}

    def revisions_by_ids(self, revids, batch=20):
        return {int(r): {"revid": int(r), "timestamp": "x", "wikitext": self.texts[int(r)]} for r in revids}


def test_backfill_truncated_index_fetches_revision_at_cutoff(tmp_db):
    _seed(tmp_db)
    client = _FakeClient()
    H.backfill((30,), client=client, include_live=False, progress=lambda p, m: None)
    row = db.query("SELECT * FROM event_article_state WHERE event_id='e300' AND horizon=30")[0]
    assert row["revid"] == 2, "stale revision from a truncated index was used"
    assert client.as_of_calls == ["2024-03-13T23:59:59Z"]          # strictly before the 2024-03-14 cutoff
    assert (row["main_f1"], row["main_f2"], row["main_source"]) == ("f_pe", "f_hi", "title")
    assert set(json.loads(row["card_ids"])) == {"f_zh", "f_ya"}


def test_implicit_main_is_stored_but_not_loaded_as_main_and_reparse_fixes_old_rows(tmp_db):
    _seed(tmp_db)
    # a row as the previous parser stored it: first-listed bout as main, section name as source
    with db.session() as conn:
        db.upsert_many(conn, "event_article_state", [{
            "event_id": "e300", "horizon": 90, "cutoff": "2024-01-14", "title": "UFC 300", "revid": 1,
            "rev_timestamp": "2024-01-13T19:47:45Z", "main_f1": "f_zh", "main_f2": "f_ya", "main_source": "fight card",
            "card_ids": json.dumps(["f_ol", "f_ts"]), "mentioned_ids": "[]", "retrieved_at": "x"}],
            ["event_id", "horizon"])
    assert H.load_states()[("e300", 90)]["main"] == ("f_zh", "f_ya")          # old row: wrong stated main
    res = H.reparse({1: _article()})
    assert res == {"rows": 1, "reparsed": 1, "missing": 0, "missing_revids": []}
    st = H.load_states()[("e300", 90)]
    assert st["main"] is None and st["implicit_main"] == ("f_zh", "f_ya") and st["main_source"] == "implicit"
    assert st["card"] == {"f_ol", "f_ts"} and {"f_zh", "f_ya", "f_ol", "f_ts"} <= st["mentioned"]
    a = H.audit()[90]
    assert a["article"] == 1 and a["stated"] == 0 and a["implicit"] == 1 and a["implicit_correct"] == 0
    assert a["headliner_in_card"] == 0 and a["no_main_with_article"] == 1 and a["no_main_headliner_mentioned"] == 0


def test_reparse_leaves_uncached_rows_alone(tmp_db):
    _seed(tmp_db)
    with db.session() as conn:
        db.upsert_many(conn, "event_article_state", [{
            "event_id": "e300", "horizon": 60, "cutoff": "2024-02-13", "title": "UFC 300", "revid": 99,
            "main_f1": "f_zh", "main_f2": "f_ya", "main_source": "main card", "card_ids": "[]",
            "mentioned_ids": "[]", "retrieved_at": "x"}], ["event_id", "horizon"])
    assert H.reparse({}) == {"rows": 1, "reparsed": 0, "missing": 1, "missing_revids": [99]}
    assert H.load_states()[("e300", 60)]["main"] == ("f_zh", "f_ya")


def test_pre_2012_bullet_card_is_parsed():
    """Old articles list the card as bullets under "Main Card" sub-headings instead of {{MMAevent bout}}."""
    from ufcpredictor.sources import wiki_event_history as H
    from ufcpredictor.sources import wiki_parsers as P

    text = """{{Infobox MMA event
|name=UFC 117: Silva vs.  Sonnen
}}
'''UFC 117: Silva vs. Sonnen''' is an upcoming event.
==Official fight card==
===Main Card===
*[[UFC Middleweight Championship|Middleweight Championship]] bout: {{flagicon|Brazil}} [[Anderson Silva]] (c) vs. {{flagicon|United States}} [[Chael Sonnen]]
*Welterweight bout:  {{flagicon|USA}} [[Jon Fitch]] vs. {{flagicon|BRA}} [[Thiago Alves]]
===Preliminary Card===
*Heavyweight bout: {{flagicon|NED}} [[Stefan Struve]] vs. {{flagicon|USA}} [[Christian Morecraft]]
"""
    bouts = P.parse_event_card(text)
    assert [(b["fighter1_name"], b["fighter2_name"]) for b in bouts] == [
        ("Anderson Silva", "Chael Sonnen"), ("Jon Fitch", "Thiago Alves"), ("Stefan Struve", "Christian Morecraft")]
    assert bouts[0]["is_main_event"] and not bouts[1]["is_main_event"]
    st = H.parse_state(text)
    assert st["main"] == ("Anderson Silva", "Chael Sonnen") and st["main_source"] == "title"
    assert "Jon Fitch" in st["card"] and "Anderson Silva" not in st["card"]
