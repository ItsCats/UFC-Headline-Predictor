"""Live accuracy tracking: scoring predictions against announced / actual main events."""
import json

from ufcpredictor import db


def _pred(event_id, created_at, matchups, event_date="2030-01-10"):
    payload = {"matchups": [{"rank": i + 1, "probability": p, "fighter1": {"fighter_id": a}, "fighter2": {"fighter_id": b}}
                            for i, (a, b, p) in enumerate(matchups)],
               "fighters": [{"fighter": {"fighter_id": a}} for a, _, _ in matchups]}
    with db.session() as conn:
        conn.execute("INSERT INTO predictions(created_at, event_id, event_name, event_date, days_ahead, model_version, "
                     "main_event_announced, top_pair, top_prob, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (created_at, event_id, "UFC Test", event_date, 40, "v", 0, "x", matchups[0][2], json.dumps(payload)))


def _event(event_id, status="scheduled", date="2030-01-10"):
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, status, event_type) VALUES (?,?,?,?,?)",
                     (event_id, "UFC Test", date, status, "numbered"))


def _announce(event_id, a, b, first_seen):
    with db.session() as conn:
        conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name, "
                     "fighter1_id, fighter2_id, first_seen_at, last_seen_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (event_id, "espn", 0, 1, a.upper(), b.upper(), a, b, first_seen, first_seen))


def test_scoring_only_counts_predictions_made_before_the_announcement(tmp_db):
    from ufcpredictor.tracking import live_accuracy, score_announcements

    _event("espn:1")
    _pred("espn:1", "2029-11-01T00:00:00Z", [("a", "b", 0.3), ("c", "d", 0.2)])
    _pred("espn:1", "2029-12-20T00:00:00Z", [("c", "d", 0.5), ("a", "b", 0.1)])    # made AFTER the announcement
    _announce("espn:1", "c", "d", "2029-12-01T00:00:00Z")
    res = score_announcements()
    assert res["scored"] == 1
    rows = db.query("SELECT created_at, outcome_rank, outcome_prob FROM predictions ORDER BY id")
    assert rows[0]["outcome_rank"] == 2 and abs(rows[0]["outcome_prob"] - 0.2) < 1e-9
    assert rows[1]["outcome_rank"] is None                      # never scored: it saw the answer
    acc = live_accuracy()
    assert acc["n_scored_events"] == 1
    assert acc["metrics"]["top1"]["live_hits"] == 0 and acc["metrics"]["top3"]["live_hits"] == 1


def test_actual_result_overrides_fallen_through_announcement(tmp_db):
    from ufcpredictor.tracking import score_announcements

    _event("espn:2")
    _pred("espn:2", "2029-11-01T00:00:00Z", [("a", "b", 0.3), ("e", "f", 0.1)])
    _announce("espn:2", "a", "b", "2029-12-01T00:00:00Z")
    score_announcements()
    assert db.query("SELECT outcome_rank FROM predictions")[0]["outcome_rank"] == 1
    # the bout falls through; the event happens with e vs f headlining
    with db.session() as conn:
        conn.execute("UPDATE events SET status='completed' WHERE event_id='espn:2'")
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name) "
                     "VALUES ('x', 'espn:2', 0, 'e', 'f', 'E', 'F')")
    res = score_announcements()
    assert res["outcome_changed"] == 1
    assert db.query("SELECT outcome_rank FROM predictions")[0]["outcome_rank"] == 2


def test_bayesian_estimate_moves_with_results(tmp_db):
    from ufcpredictor.tracking import _beta_interval

    prior = _beta_interval(0, 0, 0.3)["estimate"]
    up = _beta_interval(8, 10, 0.3)["estimate"]
    down = _beta_interval(0, 10, 0.3)["estimate"]
    assert down < prior < up and abs(prior - 0.3) < 1e-9
