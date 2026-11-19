"""Batch-3 data: fight-night bonus history, dated follower counts (Wikidata P8687), venue capacity and UFC contract
status - parsers, collectors and point-in-time lookups (each with a no-leakage check: deleting every row dated on or
after the cutoff must not change what the lookup returns)."""
from __future__ import annotations

import math

from ufcpredictor import db
from ufcpredictor.features import promo_signals as PS
from ufcpredictor.sources import contract_status as CS
from ufcpredictor.sources import venues as V
from ufcpredictor.sources import wikidata as WD


# --------------------------------------------------------------------------- follower counts
def _count(n, when, prec=11, qual="P6552", rank="normal"):
    q = {"P585": [{"datavalue": {"value": {"time": f"+{when}T00:00:00Z", "precision": prec}}}]} if when else {}
    if qual:
        q[qual] = [{"datavalue": {"value": "123"}}]
    return {"mainsnak": {"datavalue": {"value": {"amount": f"+{n}"}}}, "rank": rank, "qualifiers": q}


def test_parse_followers_needs_a_date_and_ends_coarse_dates():
    e = {"id": "Q1", "claims": {"P8687": [
        _count(1000, "2020-05-10"), _count(2000, "2021-03-00", prec=10, qual="P2003"), _count(3000, "2022-00-00", prec=9),
        _count(4000, None), _count(5000, "2023-01-01", rank="deprecated")]}}
    rows = WD.parse_followers(e)
    assert [(r["platform"], r["point_in_time"], r["followers"]) for r in rows] == [
        ("instagram", "2021-03-31", 2000), ("x", "2020-05-10", 1000), ("x", "2022-12-31", 3000)]
    assert WD.parse_entity({**e, "sitelinks": {}})["followers"] == rows
    assert WD.parse_followers({"id": "Q2", "missing": ""}) == []


def _store_followers(rows):
    with db.session() as conn:
        for f, p, d, n in rows:
            conn.execute("INSERT INTO wikidata_followers(fighter_id, qid, platform, point_in_time, followers) "
                         "VALUES (?,?,?,?,?)", (f, "Q1", p, d, n))


def test_followers_point_in_time_and_no_leakage(tmp_db):
    _store_followers([("a", "x", "2019-01-01", 999), ("a", "x", "2021-06-01", 99_999), ("a", "youtube", "2021-05-31", 10)])
    f = PS.Followers()
    assert math.isnan(f.log_followers("a", "2019-01-01"))                    # the cutoff day itself is excluded
    assert abs(f.log_followers("a", "2020-01-01") - math.log10(1000)) < 1e-9
    assert abs(f.log_followers("a", "2021-06-02") - math.log10(100_000)) < 1e-9
    assert abs(f.log_followers("a", "2023-01-02") - math.log10(100_000)) < 1e-9
    assert math.isnan(f.log_followers("a", "2024-07-01"))                    # older than 3 years: stale
    assert math.isnan(f.log_followers("a", "2021-06-02", notable=0.0))
    cut = "2021-06-01"
    before = f.log_followers("a", cut)
    with db.session() as conn:
        conn.execute("DELETE FROM wikidata_followers WHERE point_in_time >= ?", (cut,))
    assert PS.Followers().log_followers("a", cut) == before


class FakeEntities:
    def __init__(self, items):
        self.items, self.calls = items, 0

    def entities(self, qids):
        self.calls += 1
        return {q: WD.parse_entity(self.items.get(q)) for q in qids}


def test_update_followers_reads_each_item_once(tmp_db):
    with db.session() as conn:
        conn.execute("INSERT INTO wikidata_fighters(fighter_id, qid, checked_at) VALUES ('a', 'Q1', '2026-01-01')")
        conn.execute("INSERT INTO wikidata_fighters(fighter_id, qid, checked_at) VALUES ('b', 'Q2', '2026-01-01')")
        conn.execute("INSERT INTO wikidata_fighters(fighter_id, qid, checked_at) VALUES ('c', NULL, '2026-01-01')")
    items = {"Q1": {"id": "Q1", "claims": {"P8687": [_count(500, "2024-02-02")]}}, "Q2": {"id": "Q2", "claims": {}}}
    cl = FakeEntities(items)
    res = WD.update_followers(client=cl)
    assert res["read"] == 2 and res["fighters_with_counts"] == 1 and res["values"] == 1
    again = WD.update_followers(client=cl)
    assert again["read"] == 0 and cl.calls == 1


# --------------------------------------------------------------------------- bonuses
def _card(tmp_db):
    with db.session() as conn:
        for eid, d in (("e1", "2020-03-01"), ("e2", "2025-06-01"), ("e3", "2026-02-07"), ("e4", "2026-05-01")):
            conn.execute("INSERT INTO events(event_id, name, date, event_type, status) VALUES (?,?,?,?, 'completed')",
                         (eid, f"UFC {eid}", d, "numbered"))
        bouts = [("b1", "e1", "a", "b", "a", "DEC_U"), ("b2", "e2", "a", "c", "a", "KO/TKO"),
                 ("b3", "e3", "a", "d", "a", "SUB"), ("b4", "e4", "b", "a", "b", "KO/TKO")]
        for bid, eid, f1, f2, w, m in bouts:
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, "
                         "fighter2_name, winner_id, method) VALUES (?,?,0,?,?,?,?,?,?)", (bid, eid, f1, f2, f1, f2, w, m))
        conn.execute("INSERT INTO bonus_awards VALUES ('e1', 'b1', NULL, 'fotn', 'Fight of the Night', '2020-03-01', 'w')")
        conn.execute("INSERT INTO bonus_awards VALUES ('e2', 'b2', 'a', 'potn', 'Performance of the Night', '2025-06-01', 'w')")
        conn.execute("INSERT INTO bonus_awards VALUES ('e4', 'b4', 'b', 'potn', 'Performance of the Night', '2026-05-01', 'w')")
        conn.execute("INSERT INTO bonus_state(title, event_id, event_date, fotn, potn) VALUES ('UFC e1', 'e1', '2020-03-01', 1, 0)")


def test_bonus_history_counts_fotn_potn_and_2026_finishes(tmp_db):
    _card(tmp_db)
    p = PS.PromoHistory()
    assert all(math.isnan(x) for x in p.features("a", "2020-03-01", 0, None))     # no bonus data before the first
    assert p.features("b", "2020-03-02", 1, "b1") == (1.0, 1.0, 1.0, 1.0)          # FOTN: both fighters
    career, recent, per, last = p.features("a", "2026-03-01", 3, "b3")
    assert (career, recent, last) == (3.0, 2.0, 1.0) and abs(per - 1.0) < 1e-9     # FOTN + POTN + $25k finish (2026)
    assert p.features("a", "2026-06-01", 4, "b4")[0] == 3.0                        # lost b4: no bonus
    assert p.features("b", "2026-06-01", 2, "b4")[0] == 2.0                        # POTN finish is not counted twice
    assert p.features("a", "2025-06-01", 1, "b1")[0] == 1.0                        # the cutoff day is excluded


def test_bonus_history_no_leakage(tmp_db):
    _card(tmp_db)
    cut = "2026-03-01"
    before = {f: PS.PromoHistory().features(f, cut, 3, None) for f in "abcd"}
    with db.session() as conn:
        conn.execute("DELETE FROM bonus_awards WHERE event_date >= ?", (cut,))
        conn.execute("DELETE FROM bouts WHERE event_id IN (SELECT event_id FROM events WHERE date >= ?)", (cut,))
        conn.execute("DELETE FROM events WHERE date >= ?", (cut,))
    after = {f: PS.PromoHistory().features(f, cut, 3, None) for f in "abcd"}
    assert before == after


# --------------------------------------------------------------------------- venues
EVENT = """{{Infobox MMA event
| name = UFC 999
| venue = [[Crypto.com Arena|Staples Center]]<ref>x</ref>
| city = [[Los Angeles]]
| attendance = 18,000
}}
'''UFC 999''' was a mixed martial arts event."""

VENUE = """{{Infobox venue
| name = Arena
| opened = 1999
| capacity = Basketball: 19,068<br />Ice hockey: 18,145<br />Boxing: 20,000<ref>c</ref>
| owner = City
}}"""


def test_venue_title_and_capacity():
    assert V.venue_title(EVENT) == "Crypto.com Arena"
    assert V.venue_title("{{Infobox MMA event\n| venue = Fight Island\n}}") is None
    assert V.parse_capacity(VENUE)[0] == 20_000                                    # combat-sports layout first
    assert V.parse_capacity("{{Infobox venue\n| capacity = Basketball: 17,500<br>Concerts: 19,000\n}}")[0] == 17_500
    assert V.parse_capacity("{{Infobox venue\n| opened = 2008\n| capacity = 1,000 (2020)\n}}")[0] == 1_000
    assert V.parse_capacity("{{Infobox venue\n| name = X\n}}") == (None, None)
    msg = "{{Infobox venue\n| capacity = {{ubl|[[Basketball]]: 20,012|[[Boxing]]/[[Mixed Martial Arts|MMA]]: 20,789 |Concerts: 22,000}}\n}}"
    assert V.parse_capacity(msg)[0] == 20_789


def test_venue_update_reads_each_venue_once(tmp_db):
    with db.session() as conn:
        conn.execute("INSERT INTO fight_week_state(title, event_id, event_date) VALUES ('UFC 999', 'e9', '2026-01-01')")

    class Client:
        calls = 0

        def _api(self, params, cache_ttl=None):
            Client.calls += 1
            return {"query": {"pages": [{"title": "Crypto.com Arena", "revisions": [
                {"revid": 7, "slots": {"main": {"content": VENUE}}}]}]}}

    texts = {"UFC 999": {"title": "UFC 999", "revid": 1, "wikitext": EVENT}}
    res = V.update(client=Client(), texts=texts)
    assert res["events_with_capacity"] == 1 and Client.calls == 1
    assert PS.VenueCapacity().capacity("e9") == 20_000
    V.update(client=Client(), texts=texts)
    assert Client.calls == 1


# --------------------------------------------------------------------------- contract status
ARTICLE = """'''Jo Doe''' is an American mixed martial artist.

==Mixed martial arts career==
===Bellator MMA===
In 2015, Doe signed a new four-fight contract with Bellator.

===Ultimate Fighting Championship===
Doe made his promotional debut in 2017.
On June 3, 2021, it was announced that Doe had re-signed with the promotion on a new six-fight deal.<ref>{{cite web|title=x}}</ref>
Doe faced Al Roe at UFC 290 on July 8, 2023. The bout was the last fight of his contract.
In August 2023, Doe became a free agent.
It was reported that Doe could become a free agent if he lost.

==Personal life==
He was signed by the Jets as an undrafted free agent.
"""


def test_parse_contract_notes_keeps_ufc_sentences_only():
    notes = {n["kind"]: n for n in CS.parse_contract_notes(ARTICLE)}
    assert set(notes) == {"resigned", "last_fight", "free_agent"}
    assert notes["resigned"]["event_date"] == "2021-06-03"
    assert notes["free_agent"]["event_date"] == "2023-08-01"
    assert "Bellator" not in " ".join(n["sentence"] for n in notes.values())
    assert CS.sentence_date("In late 2019 he left.") == "2019-01-01"
    assert CS.classify("It was reported that Basharat completed his fight contract and was not re-signed by the UFC.") == "last_fight"
    assert CS.classify("The fight was the last bout of his contract, and he decided to re-sign with the UFC.") == "resigned"
    assert CS.classify("Jones had fought out his contract and elected not to re-sign with the organization.") == "last_fight"
    assert CS.classify("He won the fight by knockout.") is None
    assert CS.sentence_date("no date here") is None


def _notes(rows):
    with db.session() as conn:
        for f, kind, d, vis in rows:
            conn.execute("INSERT INTO contract_notes(fighter_id, kind, event_date, sentence_key, sentence, visible_from) "
                         "VALUES (?,?,?,?,?,?)", (f, kind, d, f"{kind} {d}", "s", vis))


def test_contract_status_point_in_time_and_no_leakage(tmp_db):
    _notes([("a", "resigned", "2021-06-03", "2021-06-04T10:00:00Z"),
            ("a", "last_fight", "2023-07-08", "2023-07-09T10:00:00Z"),
            ("b", "last_fight", "2023-07-08", None)])                             # never dated: never used
    assert all(math.isnan(x) for x in CS.ContractStatus().at("a", "2023-08-01", "2023-07-08"))   # nothing scanned
    with db.session() as conn:
        conn.execute("INSERT INTO contract_state(fighter_id, wiki_title, parser_version) VALUES ('a', 'A', '2')")
    c = CS.ContractStatus()
    assert all(math.isnan(x) for x in c.at("a", "2016-12-31", "2016-01-01"))   # before START
    assert c.at("a", "2021-06-04", "2021-01-01") == (0.0, 0.0, 0.0)              # visible later that day
    assert c.at("a", "2021-07-01", "2021-01-01") == (0.0, 1.0, 0.0)
    assert c.at("a", "2023-08-01", "2023-07-08") == (1.0, 0.0, 0.0)
    assert c.at("a", "2025-08-01", "2025-07-01") == (0.0, 0.0, 0.0)              # stale
    assert c.at("b", "2024-01-01", "2023-07-08") == (0.0, 0.0, 0.0)
    cut = "2023-07-09"
    before = c.at("a", cut, "2023-07-08")
    with db.session() as conn:
        conn.execute("DELETE FROM contract_notes WHERE visible_from >= ?", (cut,))
    assert CS.ContractStatus().at("a", cut, "2023-07-08") == before


class FakeHistory:
    """Revision history where the target sentence appears from revision index 5 on."""

    def __init__(self, n=13, first=5):
        self.revs = [(f"2024-01-{i + 1:02d}T00:00:00Z", 100 + i) for i in range(n)]
        self.first = first
        self.reads = 0

    def revision_index(self, title, start_iso=None, end_iso=None, max_requests=60):
        return [r for r in self.revs if not start_iso or r[0][:10] >= start_iso]

    def revision_by_id(self, revid):
        self.reads += 1
        i = revid - 100
        text = ARTICLE if i >= self.first else ARTICLE.replace("The bout was the last fight of his contract.", "")
        return {"revid": revid, "wikitext": text}

    def revisions_by_ids(self, revids, batch=20):
        self.requests = getattr(self, "requests", 0) + -(-len(revids) // batch)
        return {r: self.revision_by_id(r) for r in revids}


def test_first_revision_with_binary_search():
    import time

    target = next(n for n in CS.parse_contract_notes(ARTICLE) if n["kind"] == "last_fight")
    for n, first in ((13, 5), (13, 0), (13, 12), (900, 437), (900, 899)):
        h = FakeHistory(n=n, first=first)
        h.revs = [(f"2024-01-01T{i // 60:02d}:{i % 60:02d}:00Z", 100 + i) for i in range(n)]
        hit = CS.first_revision_with(h, "Jo Doe", target, time.monotonic() + 60)
        assert hit == h.revs[first]
        assert h.requests <= 4                                   # 20-ary search: ~log20(n) + 1 requests
    h2 = FakeHistory(first=99)
    assert CS.first_revision_with(h2, "Jo Doe", target, time.monotonic() + 60) is None


def test_pipeline_wires_the_new_steps_with_budgets():
    from ufcpredictor.ingest import pipeline as P

    # Not adopted by any model, so they stay out of the daily run (runnable by hand with --steps <name>).
    for name in ("venues", "contract_status"):
        assert name in P.STEPS and P.STEP_SOURCE[name] == "wikipedia"
        assert name not in P.STEP_ORDER
    for name in ("youtube_views", "hidden_benchmark"):          # the existing log-only steps stay
        assert name in P.STEP_ORDER


def test_contract_update_scans_then_dates_within_budget(tmp_db):
    from datetime import date

    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, event_type, status) "
                     "VALUES ('e1', 'UFC 1', ?, 'numbered', 'completed')", (date.today().isoformat(),))
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, "
                     "fighter2_name) VALUES ('b1', 'e1', 0, 'jd', 'ar', 'Jo Doe', 'Al Roe')")
        conn.execute("INSERT INTO wiki_titles(fighter_id, wiki_title) VALUES ('jd', 'Jo Doe')")

    class Client(FakeHistory):
        def _api(self, params, cache_ttl=None):
            return {"query": {"pages": [{"title": "Jo Doe", "revisions": [
                {"revid": 112, "slots": {"main": {"content": ARTICLE}}}]}]}}

    res = CS.update(client=Client(), max_minutes=1.0)
    assert res["scanned"] == 1 and res["found"] == 3 and res["dated"] == 3 and res["coverage"]["dated"] == 3
    rows = {r["kind"]: r for r in db.query("SELECT kind, visible_from FROM contract_notes")}
    assert rows["last_fight"]["visible_from"] == "2024-01-06T00:00:00Z"
    again = CS.update(client=Client(), max_minutes=1.0)
    assert again["scanned"] == 0 and again["dated"] == 0
