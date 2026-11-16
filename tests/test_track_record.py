"""Track-record analytics (ufcpredictor/track_record.py) on a tiny synthetic history."""
import pandas as pd

from ufcpredictor import track_record as T


def test_tiers():
    assert T.tier(0.75) == "Strong" and T.tier(0.25) == "Strong"
    assert T.tier(0.65) == "Lean" and T.tier(0.55) == "Toss-up"
    assert T.tier(None) is None


def _setup(tmp_db, monkeypatch):
    from ufcpredictor import db, fight_picks as F

    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status) VALUES ('e1', 'UFC 1: A vs. B', '2020-01-01', 'completed')")
        rows = [("b1", "a", "b", "A One", "B Two", "a"), ("b2", "a", "c", "A One", "C Three", "c"),
                ("b3", "b", "c", "B Two", "C Three", "b")]
        for i, (bid, f1, f2, n1, n2, w) in enumerate(rows):
            conn.execute("""INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name,
                            fighter2_name, winner_id, result, method, round) VALUES (?,?,?,?,?,?,?,?, 'win', 'KO/TKO', 1)""",
                         (bid, "e1", i, f1, f2, n1, n2, w))
    bb = pd.DataFrame([
        {"bout_id": "b1", "year": 2020, "y": 0, "p0": 0.5, "p1": 0.1, "p2": 0.2, "p3": 0.1, "p4": 0.05, "p5": 0.05},   # A 80%, A won
        {"bout_id": "b2", "year": 2020, "y": 3, "p0": 0.3, "p1": 0.2, "p2": 0.15, "p3": 0.2, "p4": 0.1, "p5": 0.05},  # A 65%, B won
        {"bout_id": "b3", "year": 2020, "y": 0, "p0": 0.2, "p1": 0.1, "p2": 0.15, "p3": 0.3, "p4": 0.1, "p5": 0.15},  # A 45%, A won
    ])
    monkeypatch.setattr(F, "load", lambda: {"backtest_bouts": bb, "evaluation": {"elo_winner_accuracy": 0.5, "n_bouts": 3,
                                                                                 "winner_accuracy": 1 / 3}})


def test_trust_upsets_records(tmp_db, monkeypatch):
    _setup(tmp_db, monkeypatch)
    t = T.trust_panel()
    assert t["tested"]["n"] == 3 and t["tested"]["hits"] == 1
    strong = next(x for x in t["tested"]["tiers"] if x["tier"] == "Strong")
    assert strong["n"] == 1 and strong["rate"] == 1.0
    assert t["baselines"][0]["key"] == "elo"
    ups = T.upsets(2)
    assert ups[0]["winner"] == "C Three" and round(ups[0]["p_winner"], 2) == 0.35
    rec = T.fighter_records()
    assert rec["a"]["tested"] == {"n": 2, "hits": 1}


def test_pick_changes_and_lock(tmp_db):
    from ufcpredictor import db

    base = {"event_id": "espn:1", "pair": "a|b", "event_name": "UFC 2", "event_date": "2030-01-01", "fighter1_id": "a",
            "fighter2_id": "b", "fighter1_name": "A One", "fighter2_name": "B Two", "is_main_event": 1, "days_ahead": 5,
            "method": "Decision", "p_method": 0.3, "round": None, "payload": "{}"}
    with db.session() as conn:
        for kind, w, p, at in (("first", "a", 0.55, "2029-12-01T00:00:00Z"), ("last", "b", 0.58, "2029-12-31T00:00:00Z")):
            r = {**base, "kind": kind, "winner_id": w, "winner_name": "A One" if w == "a" else "B Two", "p_win": p, "made_at": at}
            conn.execute(f"INSERT INTO pick_log({', '.join(r)}) VALUES ({', '.join(':' + k for k in r)})", r)
    ch = T.pick_changes("espn:1")
    assert ch and ch[0]["first_pick"] == "A One" and ch[0]["last_pick"] == "B Two"
    lock = T.picks_lock("espn:1")
    assert lock["n"] == 1 and len(lock["sha256"]) == 64 and lock["locked_at"] == "2029-12-31T00:00:00Z"
