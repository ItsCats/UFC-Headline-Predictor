"""End-to-end on a synthetic world: features -> backtest -> production training -> live prediction -> API."""
from datetime import date, timedelta

import numpy as np
import pytest

from helpers import make_world


@pytest.fixture()
def world(tmp_db, monkeypatch):
    from ufcpredictor import config
    from ufcpredictor.config import ModelConfig
    from ufcpredictor.ingest import validate

    monkeypatch.setattr(validate, "MIN_EVENTS", 100)
    monkeypatch.setattr(validate, "MIN_BOUTS", 500)
    config.configure(model=ModelConfig(horizons=(30, 60), primary_horizon=60, train_start="2010-01-01",
                                       backtest_first_year=date.today().year - 1, per_division_k=4,
                                       per_division_k2=6, cross_k1=2, cross_k2=3, max_pairs=300,
                                       train_negatives_per_event=60))
    start = date.today() - timedelta(days=14 * 230)
    return make_world(n_events=230, fighters_per_div=14, start=start)


def test_full_pipeline(world):
    from fastapi.testclient import TestClient

    from ufcpredictor.api.app import create_app
    from ufcpredictor.backtest import run_backtest
    from ufcpredictor.features import dataset
    from ufcpredictor.predict import predict_event
    from ufcpredictor.training import train_production

    store = dataset.build()
    assert len(store.groups) > 300
    # synthetic Fight Night headliners are random pairs (unpredictable by design); numbered events (1/3) are title
    # fights between the champion and a top-5 contender, which the candidate generator must capture
    assert store.recall["60"]["pair_recall"] > 0.25
    g = store.groups
    numbered = g[(g["event_type"] == "numbered") & (g["horizon"] == 60)]
    assert numbered["has_positive"].mean() > 0.8

    rep = run_backtest(quick=True, ablations=False, store=store)
    names = {c["model"] for c in rep["comparison"]}
    assert {"conditional_logit", "rank_heuristic", "lightgbm_ranker"} <= names
    for c in rep["comparison"]:
        assert 0 <= c["top1"] <= c["top3"] <= c["top5"] <= 1
        assert np.isfinite(c["log_loss"]) and c["log_loss"] > 0

    meta = train_production(quick=True)
    assert meta["selected_model"] in meta["models"] + ["ensemble"]

    res = predict_event("UFC 9999", date_override=(date.today() + timedelta(days=45)).isoformat(), country="Brazil",
                        event_type="numbered", top_n=5)
    assert res["event"]["hypothetical"] and res["matchups"]
    probs = [m["probability"] for m in res["matchups"]]
    assert probs == sorted(probs, reverse=True)
    assert 0 <= res["other_probability"] <= 1 and sum(probs) + res["other_probability"] <= 1 + 1e-6
    assert all(0 <= f["probability"] <= 1 for f in res["fighters"])
    assert res["disclaimer"] and "not guarantees" in res["disclaimer"]

    client = TestClient(create_app(), raise_server_exceptions=False)
    r = client.post("/api/predict", json={"event": "UFC 9999", "date": (date.today() + timedelta(days=40)).isoformat()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["matchups"][0]["explanation"]["summary"]
    perf = client.get("/api/model/performance").json()
    assert perf["available"] and perf["comparison"]
    assert client.get("/api/dashboard").status_code == 200
    assert client.get("/api/predictions/history").json()["predictions"]
    bad = client.post("/api/predict", json={"event": "Nonexistent Show"})
    assert bad.status_code == 404 and bad.json()["error"]["component"] == "prediction"
