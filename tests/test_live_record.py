"""Live record: fight picks scored against real results, 'called it' headliner hits and perfect calls."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from ufcpredictor import db
from ufcpredictor import live_record as L


def _seed(tmp_db):
    db.init_db()
    past = (date.today() - timedelta(days=6)).isoformat()
    with db.session() as conn:
        db.upsert_many(conn, "events", [
            {"event_id": "sched", "name": "UFC 990: A vs. B", "date": past, "event_type": "numbered", "status": "scheduled",
             "source": "espn", "retrieved_at": "x"},
            {"event_id": "done", "name": "UFC 990: A vs. B", "date": past, "event_type": "numbered", "status": "completed",
             "source": "ufcstats_mirror", "retrieved_at": "x"}], ["event_id"])
        db.upsert_many(conn, "fighters", [{"fighter_id": f, "name": f.upper(), "name_norm": f, "source": "t", "retrieved_at": "x"}
                                          for f in ("a", "b", "c", "d", "e", "f")], ["fighter_id"])
        db.upsert_many(conn, "bouts", [
            {"bout_id": "m", "event_id": "done", "bout_order": 0, "is_main_event": 1, "fighter1_id": "a", "fighter2_id": "b",
             "fighter1_name": "A", "fighter2_name": "B", "winner_id": "a", "result": "win", "method": "KO/TKO", "round": 2,
             "source": "t", "retrieved_at": "x"},
            {"bout_id": "c1", "event_id": "done", "bout_order": 1, "is_main_event": 0, "fighter1_id": "c", "fighter2_id": "d",
             "fighter1_name": "C", "fighter2_name": "D", "winner_id": "d", "result": "win", "method": "DEC_U", "round": 3,
             "source": "t", "retrieved_at": "x"}], ["bout_id"])
        # headliner prediction made 40 days early, ranking A vs B #1, scored against the announcement
        payload = {"matchups": [{"rank": 1, "probability": 0.21, "fighter1": {"fighter_id": "a"}, "fighter2": {"fighter_id": "b"}}],
                   "fighters": []}
        conn.execute("""INSERT INTO predictions(created_at, event_id, event_name, event_date, days_ahead, model_version,
                        main_event_announced, top_pair, top_prob, payload, outcome_pair, outcome_rank, outcome_prob, scored_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                     ((date.today() - timedelta(days=46)).isoformat() + "T10:00:00Z", "sched", "UFC 990: A vs. B", past, 40,
                      "v", 0, "A vs B", 0.21, json.dumps(payload), "A vs B", 1, 0.21, "x"))
        conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name, "
                     "fighter1_id, fighter2_id, weight_class, first_seen_at, last_seen_at) VALUES "
                     "('sched','espn',0,1,'A','B','a','b','Lightweight',?,?)",
                     ((date.today() - timedelta(days=30)).isoformat() + "T00:00:00Z", "x"))

    def pick(pair, f1, f2, winner, method, rnd, main):
        base = {"event_id": "sched", "pair": pair, "event_name": "UFC 990: A vs. B", "event_date": past, "fighter1_id": f1,
                "fighter2_id": f2, "fighter1_name": f1.upper(), "fighter2_name": f2.upper(), "is_main_event": main,
                "made_at": "x", "days_ahead": 5, "winner_id": winner, "winner_name": winner.upper(), "p_win": 0.6,
                "method": method, "p_method": 0.3, "round": rnd, "payload": "{}"}
        return [{**base, "kind": "first"}, {**base, "kind": "last"}]

    with db.session() as conn:
        db.upsert_many(conn, "pick_log", pick("a|b", "a", "b", "a", "KO/TKO", 2, 1) + pick("c|d", "c", "d", "c", "Decision", None, 0)
                       + pick("e|f", "e", "f", "e", "Submission", 1, 0), ["event_id", "pair", "kind"])


def test_score_and_called_it(tmp_db):
    _seed(tmp_db)
    res = L.score_fight_picks()
    assert res == {"scored": 4, "cancelled": 2}            # e vs f never happened (2 rows: first + last)
    rec = L.live_record()
    fp = rec["fight_picks"]["all"]
    assert fp["n"] == 2 and fp["winner_hits"] == 1 and fp["method_hits"] == 1 and fp["round_hits"] == 1
    assert rec["fight_picks"]["main_events"]["winner_rate"] == 1.0
    calls = rec["called_it"]
    assert len(calls) == 1 and calls[0]["best_rank"] == 1 and calls[0]["days_before_event"] == 40
    assert calls[0]["perfect_call"] and calls[0]["perfect_with_round"] and rec["perfect_calls"] == 1
    assert calls[0]["last_pick"]["winner"] == "A" and calls[0]["last_pick"]["actual_method"] == "KO/TKO"


def test_log_fight_picks_keeps_default_and_stats_only_pick(tmp_db, monkeypatch):
    from ufcpredictor import fight_picks as F

    db.init_db()
    future = (date.today() + timedelta(days=5)).isoformat()

    def pick(winner, wid, p):
        return {"winner": winner, "winner_id": wid, "p_win": p, "method": "Decision", "p_method": 0.3,
                "p_method_given_win": 0.5, "round": None}

    bout = {"is_main_event": True, "fighter1": {"fighter_id": "a", "name": "A"}, "fighter2": {"fighter_id": "b", "name": "B"},
            "p_fighter1_wins": 0.4, "pick": pick("B", "b", 0.6), "variant": "market",
            "stats_only": {"p_fighter1_wins": 0.55, "pick": pick("A", "a", 0.55)},
            "market": {"available": True, "favourite": "B"}}
    card = {"event": {"event_id": "up", "name": "UFC 999", "date": future}, "bouts": [bout],
            "variants": {"default": "market"}}
    monkeypatch.setattr(F, "upcoming_picks", lambda: [card])
    assert L.log_fight_picks() == {"bouts_logged": 1}
    rows = db.query("SELECT * FROM pick_log WHERE kind='last'")
    assert len(rows) == 1 and rows[0]["winner_id"] == "b" and rows[0]["p_win"] == 0.6      # the default pick
    stored = json.loads(rows[0]["payload"])
    assert stored["variant"] == "market" and stored["stats_only"]["pick"]["winner_id"] == "a"   # scorable later


def test_espn_winner_before_method_and_unknown_fighter(tmp_db, monkeypatch):
    """ESPN posts a fight's winner before its method: such a bout waits (it used to be closed as "cancelled" for
    good, and an earlier wrongly closed one is re-scored). A fighter UFCStats has no page for yet is logged under a
    "name:<slug>" id and scored by name."""
    db.init_db()
    yday = (date.today() - timedelta(days=1)).isoformat()
    with db.session() as conn:
        db.upsert_many(conn, "events", [{"event_id": "espn:9", "name": "UFC Fight Night", "date": yday,
                                         "event_type": "fight_night", "status": "scheduled", "source": "espn",
                                         "retrieved_at": "x"}], ["event_id"])

    def row(pair, f1, n1, f2, n2, wid, wname, method, rnd, **kw):
        return {"event_id": "espn:9", "pair": pair, "kind": "last", "event_name": "UFC Fight Night", "event_date": yday,
                "fighter1_id": f1, "fighter2_id": f2, "fighter1_name": n1, "fighter2_name": n2, "is_main_event": 0,
                "made_at": "x", "days_ahead": 1, "winner_id": wid, "winner_name": wname, "p_win": 0.6, "method": method,
                "p_method": 0.3, "round": rnd, "payload": "{}", **kw}

    with db.session() as conn:
        db.upsert_many(conn, "fighters", [{"fighter_id": f, "name": n, "name_norm": f, "espn_id": e, "source": "t",
                                           "retrieved_at": "x"} for f, n, e in (("st", "Navajo Stirling", "1"),
                                                                                ("pr", "Jiri Prochazka", "2"),
                                                                                ("yo", "Shoaib Yousaf", "3"))], ["fighter_id"])
        db.upsert_many(conn, "pick_log", [
            # closed by the old code: winner known, no method
            row("pr|st", "st", "Navajo Stirling", "pr", "Jiri Prochazka", "st", "Navajo Stirling", "KO/TKO", 1,
                status="no_contest_or_cancelled", actual_winner_id="st", scored_at="x"),
            row("name:john-mitchell|yo", "name:john-mitchell", "John Mitchell", "yo", "Shoaib Yousaf",
                "name:john-mitchell", "John Mitchell", "KO/TKO", 1),
            # both fighters known to us, but ESPN's id of one is not linked: matched by name
            row("lo|nu", "nu", "Diyar Nurgozhay", "lo", "Alik Lorenz", "nu", "Diyar Nurgozhay", "KO/TKO", 1)],
            ["event_id", "pair", "kind"])

    card = {"bouts": [
        {"status": "post", "fighter1_name": "Jiří Procházka", "fighter2_name": "Navajo Stirling", "winner_name": "Navajo Stirling",
         "fighter1_ref": {"espn_id": "2"}, "fighter2_ref": {"espn_id": "1"}, "result": "win", "method": None, "round": 2},
        {"status": "post", "fighter1_name": "Shoaib Yousaf", "fighter2_name": "John Mitchell", "winner_name": "John Mitchell",
         "fighter1_ref": {"espn_id": "3"}, "fighter2_ref": {"espn_id": "77"}, "result": "win", "method": "KO/TKO", "round": 1},
        {"status": "post", "fighter1_name": "Diyar Nurgozhay", "fighter2_name": "Alik Lorenz", "winner_name": "Diyar Nurgozhay",
         "fighter1_ref": {"espn_id": "88"}, "fighter2_ref": {"espn_id": "99"}, "result": "win", "method": "KO/TKO", "round": 2}]}
    from ufcpredictor.sources import espn
    monkeypatch.setattr(espn, "event_card", lambda *a, **k: card)
    assert L.score_fight_picks() == {"scored": 2, "cancelled": 0}     # Stirling waits for the method
    r = {x["pair"]: x for x in db.query("SELECT * FROM pick_log")}
    assert r["pr|st"]["status"] is None and r["pr|st"]["scored_at"] is None   # re-opened (pending), not "cancelled"
    m = r["name:john-mitchell|yo"]
    assert m["status"] == "scored" and m["winner_hit"] == 1 and m["method_hit"] == 1 and m["round_hit"] == 1
    assert m["actual_winner_id"] == "name:john-mitchell"
    n = r["lo|nu"]
    assert n["status"] == "scored" and n["actual_winner_id"] == "nu" and n["method_hit"] == 1 and n["round_hit"] == 0
    card["bouts"][0]["method"] = "KO/TKO"
    assert L.score_fight_picks() == {"scored": 1, "cancelled": 0}
    s = db.query("SELECT * FROM pick_log WHERE pair='pr|st'")[0]
    assert s["status"] == "scored" and s["winner_hit"] == 1 and s["method_hit"] == 1 and s["round_hit"] == 0


def test_log_fight_picks_unknown_fighter_gets_name_key(tmp_db, monkeypatch):
    from ufcpredictor import fight_picks as F

    db.init_db()
    future = (date.today() + timedelta(days=5)).isoformat()
    pk = {"winner": "John Mitchell", "winner_id": None, "p_win": 0.52, "method": "KO/TKO", "p_method": 0.3, "round": {"round": 1}}
    bout = {"is_main_event": False, "fighter1": {"fighter_id": None, "name": "John Mitchell"},
            "fighter2": {"fighter_id": "yo", "name": "Shoaib Yousaf"}, "pick": pk}
    monkeypatch.setattr(F, "upcoming_picks", lambda: [{"event": {"event_id": "espn:9", "name": "UFC Fight Night",
                                                                 "date": future}, "bouts": [bout]}])
    assert L.log_fight_picks() == {"bouts_logged": 1}
    r = db.query("SELECT * FROM pick_log WHERE kind='last'")[0]
    assert r["fighter1_id"] == "name:john-mitchell" and r["winner_id"] == "name:john-mitchell"
    from ufcpredictor import seo
    assert seo.fighter_path("name:john-mitchell") == "/fighters"


def test_log_fight_picks_keeps_ids_and_names_together(tmp_db, monkeypatch):
    """A source can list a bout's fighters the other way round the next day: ids and names must flip together."""
    from ufcpredictor import fight_picks as F

    db.init_db()
    future = (date.today() + timedelta(days=5)).isoformat()
    sides = [{"fighter_id": "a", "name": "A"}, {"fighter_id": "b", "name": "B"}]
    pk = {"winner": "A", "winner_id": "a", "p_win": 0.6, "method": "Decision", "p_method": 0.3, "round": None}
    for order in ((0, 1), (1, 0)):
        bout = {"is_main_event": True, "fighter1": sides[order[0]], "fighter2": sides[order[1]], "pick": pk}
        monkeypatch.setattr(F, "upcoming_picks", lambda b=bout: [{"event": {"event_id": "up", "name": "UFC 999", "date": future}, "bouts": [b]}])
        L.log_fight_picks()
        r = db.query("SELECT * FROM pick_log WHERE kind='last'")
        assert len(r) == 1 and (r[0]["fighter1_id"], r[0]["fighter2_id"]) == (r[0]["fighter1_name"].lower(), r[0]["fighter2_name"].lower())


def test_run_decides_the_version_after_scoring_and_before_logging(tmp_db, monkeypatch):
    from ufcpredictor import versions as V

    db.init_db()
    order = []
    monkeypatch.setattr(L, "score_fight_picks", lambda: order.append("score") or {})
    monkeypatch.setattr(V, "update_default", lambda: order.append("version") or {"default": "stats"})
    monkeypatch.setattr(L, "log_fight_picks", lambda: order.append("log") or {})
    out = L.run()
    assert order == ["score", "version", "log"] and out["version"]["default"] == "stats"


def _card_event(days: int, starts_in_hours: float | None) -> dict:
    """A scheduled event dated ``days`` from today (UTC), with ESPN's first bout ``starts_in_hours`` from now."""
    db.init_db()
    ev = {"event_id": "espn:77", "name": "UFC Fight Night", "date": (datetime.now(timezone.utc).date() + timedelta(days=days)).isoformat()}
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status, espn_id) VALUES (?,?,?,'scheduled','77')",
                     (ev["event_id"], ev["name"], ev["date"]))
        if starts_in_hours is not None:
            first = datetime.now(timezone.utc) + timedelta(hours=starts_in_hours)
            for cid, t, seg, n in (("p", first, "prelims1", 9), ("m", first + timedelta(hours=3), "main", 1)):
                conn.execute("INSERT INTO bout_start_times(espn_competition_id, espn_event_id, event_id, start_utc, "
                             "card_segment, match_number) VALUES (?,'77','espn:77',?,?,?)", (cid, t.strftime("%Y-%m-%dT%H:%MZ"), seg, n))
    return ev


@pytest.mark.parametrize("days", [-1, 0, 1])
@pytest.mark.parametrize("hours,started", [(-1.0, True), (1.0, False)])
def test_espn_start_time_alone_decides_whether_a_card_has_started(tmp_db, days, hours, started):
    """A Sunday card in Australia starts on Saturday UTC, a late US card on its next day: the date must not matter."""
    assert L._card_started(_card_event(days, hours)) is started


def test_without_a_start_time_the_date_decides(tmp_db):
    noon = datetime.now(timezone.utc).hour >= 12
    ev = _card_event(1, None)
    assert L._card_started(ev) is False
    assert L._card_started({**ev, "date": (date.today() - timedelta(days=1)).isoformat()}) is True
    assert L._card_started({**ev, "date": date.today().isoformat()}) is noon
    assert L._card_started({"event_id": None, "date": None}) is False


def _overseas_pick(monkeypatch, winner: str) -> dict:
    from ufcpredictor import fight_picks as F

    ev = db.query("SELECT event_id, name, date FROM events WHERE event_id='espn:77'")[0]
    pk = {"winner": winner, "winner_id": winner.lower(), "p_win": 0.6, "method": "Decision", "p_method": 0.3, "round": None}
    bout = {"is_main_event": True, "fighter1": {"fighter_id": "a", "name": "A"}, "fighter2": {"fighter_id": "b", "name": "B"}, "pick": pk}
    monkeypatch.setattr(F, "upcoming_picks", lambda: [{"event": ev, "bouts": [bout]}])
    return L.log_fight_picks()


def test_overseas_card_freezes_at_its_first_bout_and_is_scored_the_same_evening(tmp_db, monkeypatch):
    from ufcpredictor import bonuscast as BC
    from ufcpredictor.sources import espn

    ev = _card_event(1, 1.0)
    assert _overseas_pick(monkeypatch, "A") == {"bouts_logged": 1}
    bonus = {"events": [{"event": ev, "bouts": [{"fighter1": {"fighter_id": "a", "name": "A"}, "fighter2": {"fighter_id": "b", "name": "B"},
                                                 "p_fotn": 0.2, "p_potn": 0.3, "rank_fotn": 1, "rank_potn": 1}]}]}
    assert BC.log_predictions(bonus) == {"logged": 1}
    monkeypatch.setattr(espn, "event_card", lambda *a, **k: {"bouts": []})
    assert L.score_fight_picks() == {"scored": 0, "cancelled": 0}            # not fought yet: nothing is closed
    with db.session() as conn:      # the card is on; its date is still tomorrow
        conn.execute("UPDATE bout_start_times SET start_utc=? WHERE espn_competition_id='p'",
                     ((datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ"),))
    assert _overseas_pick(monkeypatch, "B") == {"bouts_logged": 0} and BC.log_predictions(bonus) == {"logged": 0}
    assert db.query("SELECT winner_id FROM pick_log WHERE kind='last'")[0]["winner_id"] == "a"
    monkeypatch.setattr(espn, "event_card", lambda *a, **k: {"bouts": [
        {"status": "post", "fighter1_name": "A", "fighter2_name": "B", "winner_name": "A", "result": "win", "method": "DEC_U", "round": 3}]})
    assert L.score_fight_picks() == {"scored": 2, "cancelled": 0}            # first + last pick


# --------------------------------------------------------------------------- what the pages show during a card
def _card(day, winner, extra=()):
    bouts = [{"fighter1": {"fighter_id": "a", "name": "A"}, "fighter2": {"fighter_id": "b", "name": "B"}, "is_main_event": True,
              "pick": {"winner": winner, "winner_id": winner.lower(), "p_win": 0.6, "method": "KO/TKO", "p_method": 0.3, "round": None}}]
    return {"available": True, "event": {"event_id": "ev", "name": "UFC 991", "date": day}, "bouts": bouts}


def test_the_site_keeps_showing_the_locked_picks_once_the_card_has_started(tmp_db, monkeypatch):
    """The record is locked at the first bout; a refresh during the card must not show other picks than the record."""
    from ufcpredictor import fight_picks as F

    db.init_db()
    today, started = date.today().isoformat(), {"v": False}
    monkeypatch.setattr(L, "_card_started", lambda ev: started["v"])
    monkeypatch.setattr(F, "upcoming_picks", lambda: [_card(today, "A")])
    L.log_fight_picks()
    assert L.shown("picks", [_card(today, "B")])[0]["bouts"][0]["pick"]["winner"] == "B"          # before: always the newest
    started["v"] = True
    monkeypatch.setattr(F, "upcoming_picks", lambda: [_card(today, "B")])
    L.log_fight_picks()                                                                            # a refresh mid-card
    out = L.shown("picks", [_card(today, "B")])
    assert len(out) == 1 and out[0]["bouts"][0]["pick"]["winner"] == "A"
    assert db.query("SELECT DISTINCT winner_name FROM pick_log")[0]["winner_name"] == "A"
    other = {**_card(today, "B"), "event": {"event_id": "never-stored", "name": "X", "date": today}}
    assert L.shown("picks", [other]) == [other]                                                    # nothing locked: as computed
    assert L.shown("bonuses", [_card(today, "B")])[0]["bouts"][0]["pick"]["winner"] == "B"         # kinds are kept apart


def test_locked_cards_are_dropped_a_while_after_the_event(tmp_db, monkeypatch):
    db.init_db()
    monkeypatch.setattr(L, "_card_started", lambda ev: False)
    old = (date.today() - timedelta(days=40)).isoformat()
    with db.session() as conn:
        conn.execute("INSERT INTO locked_cards(event_id, kind, event_date, payload, made_at) VALUES ('old','picks',?,'{}','x')", (old,))
    L.lock("picks", [_card(date.today().isoformat(), "A")])
    assert [r["event_id"] for r in db.query("SELECT event_id FROM locked_cards")] == ["ev"]


def test_the_exported_page_shows_the_locked_card(tmp_db, tmp_path, monkeypatch):
    from helpers import make_world

    from ufcpredictor import fight_picks as F
    from ufcpredictor.export import export_site

    make_world(n_events=12, start=date.today() - timedelta(days=400))
    today = date.today().isoformat()
    monkeypatch.setattr(L, "_card_started", lambda ev: False)
    L.lock("picks", [_card(today, "A")])
    monkeypatch.setattr(L, "_card_started", lambda ev: True)
    monkeypatch.setattr(F, "upcoming_picks", lambda: [_card(today, "B")])
    export_site(tmp_path / "site")
    out = json.loads((tmp_path / "site" / "data" / "picks" / "ev.json").read_text())
    assert out["bouts"][0]["pick"]["winner"] == "A"
