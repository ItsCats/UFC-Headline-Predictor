"""Future-champion forecast building blocks."""
import numpy as np
import pandas as pd

from ufcpredictor import champions_forecast as CF


def _panel():
    rows = []
    for y in (2010, 2012, 2020):
        for i in range(4):
            rows.append({"snapshot": f"{y}-01-01", "division": "Lightweight",
                         "next_title_date": f"{y + 2}-06-01" if i == 0 else (f"{y + 8}-06-01" if i == 1 else None),
                         **{f: float(i) for f in CF.FEATURES}})
    return pd.DataFrame(rows)


def test_labels_and_observation_window():
    p = _panel()
    y3, obs3 = CF._labels(p, 3)
    # fighter 0 wins 2.5 years after each snapshot -> positive for k=3; fighter 1 only after 8.5 years
    assert y3.reshape(3, 4)[:, 0].tolist() == [1, 1, 1] and y3.reshape(3, 4)[:, 1].tolist() == [0, 0, 0]
    y10, obs10 = CF._labels(p, 10)
    assert y10.reshape(3, 4)[0, 1] == 1            # 2010 snapshot: title in 2018 is within 10 years
    # the 2020 snapshot's 10-year window has not elapsed: negatives are not observed yet (never used for training)
    assert not obs10.reshape(3, 4)[2, 2] and obs10.reshape(3, 4)[0, 2]


def test_design_has_horizon_terms():
    d = CF._design(_panel(), 5)
    assert "log_horizon" in d and np.allclose(d["log_horizon"], np.log(5))
    assert all(f"{c}_x_logk" in d for c in CF.HORIZON_INTERACT)


def test_expected_new_champions_per_division():
    e = CF._expected_new_champions(_panel())
    assert e[("Lightweight", 3)] == 1.0             # one future champion per snapshot within 3 years


def test_booked_title_fights_detection(monkeypatch):
    """Challenger vs current champion -> booked title fight with a calibrated win chance; vacant belt only for a
    numbered main event between two top-5 fighters of a division without a champion; other bouts ignored."""
    import pandas as pd
    from ufcpredictor import champions_forecast as CF

    cur = pd.DataFrame({"division": ["Flyweight", "Flyweight", "Lightweight", "Lightweight", "Heavyweight", "Heavyweight"],
                        "elo": [1700.0, 1600.0, 1550.0, 1540.0, 1500.0, 1500.0],
                        "rank_official": [0, 1, 2, 3, 1, 9]},
                       index=["champ", "chal", "lw2", "lw3", "hw1", "hw9"])
    champs_now = cur.loc[["champ"]]
    cand = cur.drop(index="champ")
    rows = [{"f1": "champ", "f2": "chal", "wc": "Flyweight", "main": 1, "event": "UFC 336: Van vs. Kape", "date": "2027-01-30", "event_type": "numbered"},
            {"f1": "lw2", "f2": "lw3", "wc": "Lightweight", "main": 1, "event": "UFC 337", "date": "2027-02-27", "event_type": "numbered"},
            {"f1": "hw1", "f2": "hw9", "wc": "Heavyweight", "main": 1, "event": "UFC 338", "date": "2027-03-27", "event_type": "numbered"}]
    monkeypatch.setattr(CF.db, "query", lambda *a, **k: rows)
    monkeypatch.setattr(CF, "title_win_calibration", lambda ctx: (-0.666, 0.512))
    ctx = type("C", (), {"names": {"champ": "Joshua Van", "chal": "Manel Kape"}})()
    out = CF.booked_title_fights(ctx, cur, champs_now, cand, "2026-11-10")
    assert set(out) == {"chal", "lw2", "lw3"}                      # heavyweight #9 is not a vacant-title bout
    k = out["chal"]
    assert k["opponent"] == "Joshua Van" and not k["vacant"] and k["date"] == "2027-01-30"
    # Elo alone gives the underdog ~36%; recalibrated toward the historical challenger rate it is lower
    assert 0.2 < k["p_win"] < 0.36 and 0.2 < k["years_until"] < 0.25
    assert out["lw2"]["vacant"] and abs(out["lw2"]["p_win"] + out["lw3"]["p_win"] - 1) < 1e-3
