import pandas as pd

from ufcpredictor.reigns import title_reigns


def _b(date, f1, f2, w, interim=0, div="Light Heavyweight", result="win"):
    return {"date": date, "bout_order": 0, "fighter1_id": f1, "fighter2_id": f2, "winner_id": w, "result": result,
            "weight_class": div, "is_title_bout": 1, "is_interim_title": interim}


def test_jones_like_history():
    b = pd.DataFrame([
        _b("2011-03-19", "J", "S", "J"), _b("2012-01-01", "J", "A", "J"), _b("2015-01-03", "J", "C", "J"),
        _b("2015-05-23", "C", "X", "C"),                       # J stripped; C wins vacant title
        _b("2016-04-23", "J", "O", "J", interim=1),            # J interim
        _b("2017-07-29", "C", "J", None, result="nc"),         # unification overturned -> NC ends the interim reign
        _b("2018-12-29", "J", "G", "J"), _b("2019-03-02", "J", "T", "J"),
        _b("2020-09-26", "R", "B", "R"),                       # J vacated; title won by R
        _b("2023-03-04", "J", "G2", "J", div="Heavyweight"), _b("2024-11-16", "J", "M", "J", div="Heavyweight"),
    ])
    r = title_reigns(b, "J", current_divisions=set())
    assert [(x["division"], x["interim"], x["start"], x["end"], x["defenses"]) for x in r] == [
        ("Light Heavyweight", False, "2011-03-19", "2015-05-23", 2),
        ("Light Heavyweight", True, "2016-04-23", "2017-07-29", 0),
        ("Light Heavyweight", False, "2018-12-29", "2020-09-26", 1),
        ("Heavyweight", False, "2023-03-04", "vacated/unknown", 1),
    ]
    assert title_reigns(b, "J", current_divisions={"Heavyweight"})[-1]["end"] is None
