"""ESPN careers: physical attributes, point-in-time pre-UFC records, seed round trip."""
from __future__ import annotations

from ufcpredictor import db
from ufcpredictor.sources import espn_careers as C
from ufcpredictor.sources import pre_ufc as P


def test_physicals_parsing_and_bounds():
    p = C._physicals({"height": 69.0, "reach": 74.0, "stance": {"text": "southpaw"}, "dateOfBirth": "1988-07-14T07:00Z"})
    assert p == {"height_in": 69.0, "reach_in": 74.0, "stance": "Southpaw", "dob": "1988-07-14"}
    assert C._physicals({"height": 12, "reach": 300})["height_in"] is None      # implausible values dropped


def test_methods():
    assert C._method({"name": "tko"}) == "KO" and C._method({"name": "submission"}) == "SUB"
    assert C._method({"name": "decision-unanimous"}) == "DEC" and C._method(None) == "OTHER"


def test_summaries_only_count_fights_before_the_debut_and_seed_round_trip(tmp_db, tmp_path):
    db.init_db()
    with db.session() as conn:
        conn.execute("INSERT INTO espn_log_status VALUES ('f1','1','2020-01-01',3,'x','1')")
        for cid, d, res, m in (("a", "2018-01-01", "W", "KO"), ("b", "2019-01-01", "L", "SUB"), ("c", "2019-06-01", "W", "DEC")):
            conn.execute("INSERT INTO espn_fight_log(fighter_id, comp_id, date, result, method, league) VALUES ('f1',?,?,?,?,'other')",
                         (cid, d, res, m))
        conn.execute("INSERT INTO espn_fight_log(fighter_id, comp_id, date, result, method, league) "
                     "VALUES ('f1','late','2021-01-01','L','KO','other')")      # after the debut: ignored
    s = C.summaries()["f1"]
    assert (s["n_fights"], s["wins"], s["losses"], s["ko_wins"], s["streak"]) == (3, 2, 1, 1, 1)
    assert P.records()["f1"]["source"] == "espn"
    seed = tmp_path / "seed.json.gz"
    assert C.export_seed(seed) == 4
    with db.session() as conn:
        conn.execute("DELETE FROM espn_fight_log")
        conn.execute("DELETE FROM espn_log_status")
    assert C.import_seed(seed) == 1 and C.summaries()["f1"]["n_fights"] == 3
