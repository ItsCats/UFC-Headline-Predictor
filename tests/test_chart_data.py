"""Chart builder datasets: every topic builds, columns line up with the field catalogue, values are sane."""
from __future__ import annotations

import pytest

from ufcpredictor import chart_data as C

from .helpers import make_world


@pytest.mark.parametrize("name", C.DATASETS)
def test_every_dataset_builds_with_aligned_columns(tmp_db, name):
    make_world(n_events=30)
    p = C.build(name)
    assert p["dataset"] == name and p["label"]
    for f in p["fields"]:
        assert f["key"] in p["columns"] and len(p["columns"][f["key"]]) == p["n"]
        assert f["type"] in ("number", "category")
        if f["type"] == "category":
            assert all(v is None or isinstance(v, str) for v in p["columns"][f["key"]])
        else:
            assert all(v is None or isinstance(v, (int, float)) for v in p["columns"][f["key"]])
    assert len(p["columns"][p["label_key"]]) == p["n"]


def test_fight_counts_add_up(tmp_db):
    make_world(n_events=30)
    fights = C.build("fights")
    years = C.build("years")
    assert sum(years["columns"]["fights"]) == fights["n"]
    ko = sum(1 for m in fights["columns"]["method"] if m == "KO/TKO")
    assert sum(years["columns"]["ko_count"]) == ko


def test_unknown_dataset():
    with pytest.raises(ValueError):
        C.build("nope")
