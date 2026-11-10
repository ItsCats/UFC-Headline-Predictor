"""Withdrawal timing from roster status notes."""
from __future__ import annotations

from ufcpredictor import db
from ufcpredictor import withdrawals as W


def test_parse_note_formats():
    p = W.parse_note("(July 13, 2026) – Undisclosed injury – Out of UFC Fight Night 282 (Abu Dhabi) – Magomed Ankalaev")
    assert p == {"note_date": "2026-07-13", "event_ref": "UFC Fight Night 282", "city": "Abu Dhabi",
                 "reason_text": "Undisclosed injury", "opponent": "Magomed Ankalaev"}
    p = W.parse_note("(October 29, 2026) – Knee staph infection – Bout cancelled – UFC Fight Night 293 (Las Vegas) – Gabriel Bonfim")
    assert p["event_ref"] == "UFC Fight Night 293" and p["city"] == "Las Vegas" and "staph" in p["reason_text"]
    p = W.parse_note("(July 29, 2026) – Undisclosed reasons – Out of UFC 330 (Philadelphia) – Chidi Njokuani")
    assert p["event_ref"] == "UFC 330" and p["opponent"] == "Chidi Njokuani"
    assert W.parse_note("Win – UFC 327 (Miami) – Jiří Procházka") is None            # a result, not a withdrawal
    assert W.parse_note("Injury (Broken arm, out of UFC 219)") is None                # undated (2018 format)


def test_reason_categories():
    assert W.reason_category("Knee staph infection") == "Illness / medical"
    assert W.reason_category("Torn ACL") == "Injury"
    assert W.reason_category("Missed weight") == "Weight / weight cut"
    assert W.reason_category("Visa issues") == "Visa / travel"
    assert W.reason_category("Undisclosed reasons") == "Undisclosed"
    assert W.reason_category(None) == "Undisclosed"


def test_build_and_view(tmp_db):
    db.init_db()
    with db.session() as conn:
        db.upsert_many(conn, "events", [
            {"event_id": "e330", "name": "UFC 330: A vs. B", "date": "2026-08-01", "city": "Philadelphia", "country": "USA",
             "event_type": "numbered", "event_number": 330, "status": "completed", "source": "t", "retrieved_at": "x"},
            {"event_id": "efn", "name": "UFC Fight Night: C vs. D", "date": "2026-11-01", "city": "Las Vegas", "country": "USA",
             "event_type": "fight_night", "event_number": None, "status": "completed", "source": "t", "retrieved_at": "x"}],
            ["event_id"])
        db.upsert_many(conn, "fighters", [{"fighter_id": f, "name": n, "name_norm": n.lower(), "source": "t", "retrieved_at": "x"}
                                          for f, n in (("f1", "Fighter One"), ("f2", "Chidi Njokuani"), ("f3", "Fighter Three"))],
                       ["fighter_id"])
        notes = [("2026-07-15", "f1", "(July 29, 2026) – Undisclosed reasons – Out of UFC 330 (Philadelphia) – Chidi Njokuani"),
                 ("2026-08-01", "f1", "(July 29, 2026) – Undisclosed reasons – Out of UFC 330 (Philadelphia) – Chidi Njokuani"),
                 # the opponent's note about the same bout change -> counted once
                 ("2026-08-01", "f2", "(July 29, 2026) – Opponent injured – Bout cancelled – UFC 330 (Philadelphia) – Fighter One"),
                 ("2026-11-01", "f3", "(October 31, 2026) – Missed weight – Bout cancelled – UFC Fight Night 293 (Las Vegas) – X Y")]
        db.upsert_many(conn, "roster_history", [{"snapshot_date": s, "fighter_id": f, "setback_date": "2026-07-29", "status_note": n}
                                                for s, f, n in notes], ["snapshot_date", "fighter_id"])

    class NoWiki:
        def resolve_titles(self, names):
            return {n: None for n in names}

    res = W.build(client=NoWiki(), progress=lambda p, m: None)
    assert res["matched_bouts"] == 2           # UFC 330 by number (deduplicated), FN by unique city in the window
    v = W.view()
    assert v["n"] == 2 and v["kpis"]["within_2_days"] == 0.5
    by_day = {r["days_before"]: r["withdrawals"] for r in v["by_day"]}
    assert by_day[3] == 1 and by_day[1] == 1
    assert {r["reason"] for r in v["reasons"]} == {"Undisclosed", "Weight / weight cut"}
