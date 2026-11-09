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
