"""Which KnockoutCast version is published (versions.py): the one with more winners right live, switching by itself."""
import json
from datetime import date, timedelta

from ufcpredictor import db
from ufcpredictor import versions as V

TODAY = date(2026, 12, 24)


def _pick(w, p=0.6, method="Decision"):
    return {"pick": {"winner": w.upper(), "winner_id": w, "p_win": p, "method": method}}


def _payload(stats, odds=None, published="stats", old=False):
    """The bout JSON behind a logged pick. ``old``: as logged before both versions were stored (no ``with_odds``)."""
    p = {"variant": published if odds else "stats", "stats_only": _pick(stats), **_pick(odds if published == "market" and odds else stats)}
    if not old:
        p["with_odds"] = _pick(odds) if odds else None
    return json.dumps(p)


def _log(event, days_ago, bouts):
    """bouts: (stats pick, odds pick or None, actual winner or None for "not scored yet")"""
    d = (TODAY - timedelta(days=days_ago)).isoformat()
    rows = []
    for i, (payload, published_pick, actual) in enumerate(bouts):
        rows.append({"event_id": event, "pair": f"p{i}", "kind": "last", "event_name": event, "event_date": d, "fighter1_id": "a",
                     "fighter2_id": "b", "fighter1_name": "A", "fighter2_name": "B", "is_main_event": int(i == 0), "made_at": "x",
                     "days_ahead": 0, "winner_id": published_pick, "winner_name": published_pick.upper(), "p_win": 0.6,
                     "method": "Decision", "p_method": 0.4, "round": None, "payload": payload,
                     "status": "scored" if actual else None, "actual_winner_id": actual, "actual_method": "Decision" if actual else None,
                     "winner_hit": int(published_pick == actual) if actual else None})
    with db.session() as conn:
        db.upsert_many(conn, "pick_log", rows, ["event_id", "pair", "kind"])


def _card(event, days_ago, stats_right, odds_right, both_right=0, pending=0, published="market", old=True):
    """A card on which the versions disagree in ``stats_right + odds_right`` fights."""
    bouts = [(_payload("a", "b", published, old), "b" if published == "market" else "a", "a")] * stats_right
    bouts += [(_payload("a", "b", published, old), "b" if published == "market" else "a", "b")] * odds_right
    bouts += [(_payload("a", "a", published, old), "a", "a")] * both_right
    bouts += [(_payload("a", "b", published, old), "b" if published == "market" else "a", None)] * pending
    _log(event, days_ago, bouts)


def test_both_picks_reads_old_and_new_payloads(tmp_db):
    row = {"winner_id": "b", "winner_name": "B", "p_win": 0.6, "method": "Decision", "fighter1_id": "a", "fighter2_id": "b",
           "fighter1_name": "A", "fighter2_name": "B"}
    # logged with the odds version published, before both versions were stored
    bp = V.both_picks({**row, "payload": _payload("a", "b", "market", old=True)})
    assert (bp["published"], bp["stats"]["winner_id"], bp["market"]["winner_id"], bp["line"]) == ("market", "a", "b", True)
    # logged with stats only published: the odds pick is stored next to it
    bp = V.both_picks({**row, "winner_id": "a", "winner_name": "A", "payload": _payload("a", "b", "stats")})
    assert (bp["published"], bp["stats"]["winner_id"], bp["market"]["winner_id"], bp["line"]) == ("stats", "a", "b", True)
    # no betting line: the same pick for both
    bp = V.both_picks({**row, "winner_id": "a", "winner_name": "A", "payload": _payload("a", None)})
    assert bp["market"] == bp["stats"] and bp["line"] is False
    # before the odds version existed (and unreadable payloads): stats only
    for payload in ('{"pick": {}}', None, "not json"):
        bp = V.both_picks({**row, "payload": payload})
        assert bp["published"] == "stats" and bp["market"] is None and bp["stats"]["winner_id"] == "b"
    # a fighter without a UFCStats page: the pick names them, the log has their "name:" id
    p = json.loads(_payload("a", "b", "market"))
    p["stats_only"]["pick"].update(winner_id=None, winner="A")
    bp = V.both_picks({**row, "payload": json.dumps(p)})
    assert bp["stats"]["winner_id"] == "name:a"


def test_default_follows_the_live_record_and_switches_by_itself(tmp_db, monkeypatch):
    db.init_db()
    monkeypatch.setattr(V, "_backtest_choice", lambda: "market")
    assert V.default_version() == "market"                       # nothing scored: the backtest's choice
    _card("e1", 40, stats_right=3, odds_right=1, both_right=5)
    st = V.update_default(TODAY)
    assert st["default"] == "stats" and not st["switched"]       # the first decision is not a switch
    assert st["scores"]["n"] == 9 and st["scores"]["stats"]["winner_hits"] == 8 and st["scores"]["market"]["winner_hits"] == 6
    assert V.default_version() == "stats"
    # the odds version catches up: a tie keeps the current default
    _card("e2", 20, stats_right=0, odds_right=2, both_right=2, published="stats", old=False)
    st = V.update_default(TODAY)
    assert st["scores"]["stats"]["winner_hits"] == st["scores"]["market"]["winner_hits"] == 10
    assert st["default"] == "stats" and not st["switched"]
    # one more right than stats only: it takes over, and the date of the change is kept
    _card("e3", 10, stats_right=0, odds_right=1, published="stats", old=False)
    st = V.update_default(TODAY)
    assert st["default"] == "market" and st["switched"] and st["since"] == TODAY.isoformat() and st["previous"] == "stats"
    st = V.update_default(TODAY + timedelta(days=1))
    assert st["default"] == "market" and not st["switched"] and st["since"] == TODAY.isoformat()
    # ... and back again
    _card("e4", 5, stats_right=2, odds_right=0)
    assert V.update_default(TODAY)["default"] == "stats"
    assert V.public_state()["live"]["events"] == 4


def test_a_card_still_being_scored_does_not_count(tmp_db, monkeypatch):
    db.init_db()
    monkeypatch.setattr(V, "_backtest_choice", lambda: "market")
    _card("e1", 40, stats_right=1, odds_right=0)
    assert V.update_default(TODAY)["default"] == "stats"
    _card("tonight", 0, stats_right=0, odds_right=3, pending=4)          # the prelims are in, the main card is not
    st = V.update_default(TODAY)
    assert st["default"] == "stats" and st["scores"]["n"] == 1
    st = V.update_default(TODAY + timedelta(days=V.SETTLED_DAYS))        # two days later it counts, whatever is still open
    assert st["default"] == "market" and st["scores"]["n"] == 4
    _card("done", 0, stats_right=5, odds_right=0)                        # every result in: counts at once
    assert V.live_scores(TODAY)["stats"]["winner_hits"] == 6


def test_picks_from_before_the_odds_version_do_not_count(tmp_db):
    db.init_db()
    _log("old", 60, [('{"pick": {}}', "a", "a"), ('{"pick": {}}', "a", "b")])
    assert V.live_scores(TODAY)["n"] == 0
