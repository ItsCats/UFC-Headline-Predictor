"""Fight-week notes (weight misses, late replacements) from Wikipedia event articles."""
from __future__ import annotations

import math

from ufcpredictor import db
from ufcpredictor import fight_week as FW

ARTICLE = """{{Infobox MMA event|name=UFC Fight Night: Alpha vs. Bravo}}
'''UFC Fight Night: Alpha vs. Bravo''' was a mixed martial arts event.

==Background==
Jimmy Flick was expected to face Charles Johnson at the event. However, Flick withdrew due to injury and was replaced by \
promotional newcomer [[Alessandro Costa]].<ref name="mmaj">{{cite web|url=https://x|title=a|date=December 6, 2022|access-date=2023-01-01}}</ref>

A lightweight bout between [[Tom Delta]] and [[Sam Echo]] was scheduled. Delta pulled out and [[Rick Foxtrot]] stepped in \
on short notice.<ref>{{cite web|url=https://y|title=b|date=2023-01-10}}</ref> Later, Foxtrot was cited again.<ref name="mmaj"/>

At the weigh-ins, [[Emily Whitmire]] weighed in at 117.5 pounds, 1.5 pounds over the strawweight non-title fight \
limit of 116 pounds. The bout proceeded at catchweight and Whitmire was fined 20% of her purse, which went to her \
opponent [[Polyana Viana]].

At the weigh-ins, [[A.J. Gamma]] and [[Kim Hotel]] missed weight for their respective bouts.<ref>{{cite web|url=https://z|\
title=c|date=2023-01-13}}</ref> Gamma weighed in at 150 \
pounds, four pounds over the featherweight non-title fight limit. Hotel weighed in at 128 pounds, two pounds over the \
women's flyweight non-title fight limit.

[[Lee India]] made weight on her second attempt after weighing 117 pounds, one pound over the limit.

A bout between [[Max Juliet]] and [[Ned Kilo]] was cancelled after Juliet missed weight by three pounds.

{{efn|[[Oscar Lima]] weighed in at 159 pounds, three pounds over the lightweight non-title fight limit.}}

[[Paul Mike]], who missed weight in his previous bout, made weight this time.

==Results==
{| class="wikitable"
| Whitmire missed weight by 9 pounds
|}
"""

CARD = {
    "fighters": [("costa", "Alessandro Costa"), ("johnson", "Charles Johnson"), ("echo", "Sam Echo"),
                 ("foxtrot", "Rick Foxtrot"), ("whitmire", "Emily Whitmire"), ("viana", "Polyana Viana"),
                 ("gamma", "AJ Gamma"), ("x1", "Xavier One"), ("hotel", "Kim Hotel"), ("x2", "Xena Two"),
                 ("india", "Lee India"), ("x3", "Xia Three"), ("lima", "Oscar Lima"), ("x4", "Xu Four"),
                 ("mike", "Paul Mike"), ("x5", "Xi Five")],
    "bouts": {"costa": ("b1", 126.0), "johnson": ("b1", 126.0), "echo": ("b2", 156.0), "foxtrot": ("b2", 156.0),
              "whitmire": ("b3", 116.0), "viana": ("b3", 116.0), "gamma": ("b4", 146.0), "x1": ("b4", 146.0),
              "hotel": ("b5", 126.0), "x2": ("b5", 126.0), "india": ("b6", 116.0), "x3": ("b6", 116.0),
              "lima": ("b7", 156.0), "x4": ("b7", 156.0), "mike": ("b8", 171.0), "x5": ("b8", 171.0)},
}


def test_sentences_keep_reference_dates_and_drop_tables():
    sents = FW.sentences(ARTICLE)
    text = " ".join(s for s, _ in sents)
    assert "missed weight by 9 pounds" not in text                 # result tables are not prose
    costa = next(d for s, d in sents if "replaced by promotional newcomer Alessandro Costa" in s)
    assert costa == ["2022-12-06"]
    fox = next(d for s, d in sents if "Foxtrot stepped in" in s)
    assert fox == ["2023-01-10"]
    again = next(d for s, d in sents if s.startswith("Later, Foxtrot"))
    assert again == ["2022-12-06"]                                  # a reused named reference keeps its date
    assert any(s.startswith("At the weigh-ins, A.J. Gamma and Kim Hotel missed weight") for s, _ in sents)  # no split at "A.J."


def test_weight_misses():
    res = FW.parse_article(ARTICLE, CARD)
    miss = {m["fighter_id"]: m["pounds_over"] for m in res["misses"]}
    # Whitmire (not her opponent), both fighters of the "missed weight for their respective bouts" sentence with their
    # pounds from the following sentences, Juliet is not on the card, Lima from a footnote; India made weight, Mike's
    # miss was in an earlier bout
    assert miss == {"whitmire": 1.5, "gamma": 4.0, "hotel": 2.0, "lima": 3.0}


def test_replacements():
    res = FW.parse_article(ARTICLE, CARD)
    rep = {c["fighter_id"]: c["report_date"] for c in res["changes"]}
    assert rep == {"costa": "2022-12-06", "foxtrot": "2023-01-10"}


def test_number_words():
    assert FW._num("four", "half") == 4.5
    assert FW._num("half a", None) == 0.5
    assert FW._num("2.5", None) == 2.5
    assert FW._num(None, None) is None


def test_build_and_features(tmp_db):
    db.init_db()
    with db.session() as conn:
        db.upsert_many(conn, "events", [
            {"event_id": "e1", "name": "UFC Fight Night: Alpha vs. Bravo", "date": "2023-01-14", "status": "completed",
             "source": "t", "retrieved_at": "x"},
            {"event_id": "e0", "name": "UFC 280", "date": "2021-05-01", "status": "completed", "source": "t", "retrieved_at": "x"},
            {"event_id": "espn:9", "name": "UFC 999", "date": "2099-01-01", "status": "scheduled", "source": "t", "retrieved_at": "x"}],
            ["event_id"])
        rows = list(CARD["fighters"])
        db.upsert_many(conn, "fighters", [{"fighter_id": f, "name": n, "name_norm": n.lower(), "source": "t", "retrieved_at": "x"}
                                          for f, n in rows], ["fighter_id"])
        bouts = []
        for k in range(0, len(rows), 2):
            (fa, na), (fb, nb) = rows[k], rows[k + 1]
            bouts.append({"bout_id": f"b{k // 2 + 1}", "event_id": "e1", "bout_order": k // 2, "fighter1_id": fa,
                          "fighter2_id": fb, "fighter1_name": na, "fighter2_name": nb, "weight_class": "Lightweight",
                          "is_title_bout": 0, "source": "t", "retrieved_at": "x"})
        bouts.append({"bout_id": "b0", "event_id": "e0", "bout_order": 0, "fighter1_id": "whitmire", "fighter2_id": "x5",
                      "fighter1_name": "Emily Whitmire", "fighter2_name": "Xi Five", "weight_class": "Strawweight",
                      "is_title_bout": 0, "source": "t", "retrieved_at": "x"})
        db.upsert_many(conn, "bouts", bouts, ["bout_id"])
        db.upsert_many(conn, "scheduled_bouts", [
            {"event_id": "espn:9", "source": "espn", "bout_order": 0, "is_main_event": 1, "fighter1_name": "Emily Whitmire",
             "fighter2_name": "Xia Three", "fighter1_id": "whitmire", "fighter2_id": "x3", "weight_class": "Strawweight"}],
            ["event_id", "source", "fighter1_name", "fighter2_name"])

    old = "At the weigh-ins, [[Emily Whitmire]] weighed in at 118 pounds, two pounds over the strawweight non-title fight limit."
    live = "At the weigh-ins, [[Emily Whitmire]] missed weight."
    lst = ("==Scheduled events==\n{| class=\"wikitable\"\n! Event !! Date !! Venue !! Location\n|-\n"
           "| [[UFC 999]] || Jan 1, 2099 || A || Las Vegas, Nevada, U.S.\n|}\n"
           "==Past events==\n{| class=\"wikitable\"\n! # !! Event !! Date !! Venue !! Location\n|-\n"
           "| 2 || [[UFC Fight Night: Alpha vs. Bravo]] || Jan 14, 2023 || A || Las Vegas, Nevada, U.S.\n|-\n"
           "| 1 || [[UFC 280]] || May 1, 2021 || A || Las Vegas, Nevada, U.S.\n|}\n")
    texts = {"UFC Fight Night: Alpha vs. Bravo": ARTICLE, "UFC 280": old, "UFC 999": live}

    class Client:
        def current_wikitext(self, title):
            return {"title": title, "revid": 1, "wikitext": lst}

        def _api(self, params, cache_ttl=None):
            pages = [{"title": t, "revisions": [{"revid": 7, "slots": {"main": {"content": texts[t]}}}]}
                     for t in params["titles"].split("|") if t in texts]
            return {"query": {"pages": pages}}

    out = FW.build(client=Client(), progress=lambda p, m: None)
    assert out["read"] == 3 and out["misses"] == 6
    live_row = db.query("SELECT * FROM weight_misses WHERE event_id='espn:9'")
    assert len(live_row) == 1 and live_row[0]["bout_id"] is None and live_row[0]["fighter_id"] == "whitmire"
    fw = FW.FightWeek()
    assert fw.missed("whitmire", "2023-01-14") == (1.0, 1.5)
    assert fw.missed("viana", "2023-01-14") == (0.0, 0.0)
    assert all(math.isnan(v) for v in fw.missed("viana", "2001-01-01"))          # before the first article: unknown
    assert fw.misses_before("whitmire", "2023-01-14") == 1.0                       # 2021 counts, this event does not
    assert fw.misses_before("whitmire", "2099-01-01") == 0.0                       # both older than 3 years
    assert fw.replacement("costa", "2023-01-14") == (1.0, 39.0)
    r, d = fw.replacement("johnson", "2023-01-14")
    assert r == 0.0 and math.isnan(d)
    # a second run reads only the events that need it (upcoming / recent) - here the 2099 card
    out2 = FW.build(client=Client(), progress=lambda p, m: None)
    assert out2["read"] == 1
