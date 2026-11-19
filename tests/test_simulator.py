"""Fight Simulator: the browser model (frontend/src/lib/simModel.ts) must give the same probabilities as Python."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ufcpredictor import fight_picks as F
from ufcpredictor import simulator as S

from .helpers import add_fightmatrix_rows, make_world

ROOT = Path(__file__).resolve().parents[1]
ESBUILD = ROOT / "frontend" / "node_modules" / ".bin" / "esbuild"


def _ctx():
    from ufcpredictor.features.builder import FeatureContext

    return FeatureContext()


@pytest.fixture()
def trained(tmp_db, monkeypatch):
    make_world(n_events=70)
    add_fightmatrix_rows()          # v8: the stats-only model reads FightMatrix's rating / rank of every fighter
    D = F.training_data(_ctx(), start="2000-01-01")
    model = F.FightPickModel().fit(D)
    # the small test world may leave the round model at the prior: fix its penalty / blend so the export carries it
    model.rounds = F.RoundModel(lam=1.0, weight=0.8).fit(D)
    bundle = {"model": model, "trained_at": "x", "n_bouts": len(D), "feature_signature": F.feature_signature(),
              "evaluation": None}
    monkeypatch.setattr(F, "load", lambda: bundle)
    return bundle


def test_export_and_snapshots(trained):
    mj = S.export_model(trained)
    assert mj["cols"] == trained["model"].cols and len(mj["forests"][0]) % 6 == 0
    rm = mj["rounds"]["model"]
    assert rm and rm["weight"] == 0.8 and len(rm["beta"]["0"]) == len(rm["med"]) == len(F.ROUND_COLS)
    snaps = S.fighter_snapshots(_ctx())
    assert snaps and all(s["snapshots"] for s in snaps.values())
    one = next(iter(snaps.values()))
    assert len(one["snapshots"][0]["side"]) == len(mj["side_cols"])
    json.dumps(mj), json.dumps(one)          # serialisable (no NaN)


def test_snapshots_carry_fightmatrix_as_of_the_snapshot(trained):
    """v8: the model reads fm_elo_all / fm_lrank_all; a past year's snapshot carries the rating after the fighter's
    last card before the end of that year (never a later card's value)."""
    from datetime import date

    from ufcpredictor import db

    mj = S.export_model(trained)
    assert "fm_elo_all" in mj["side_cols"] and any(c.endswith("fm_elo_all") for c in mj["cols"])
    j = mj["side_cols"].index("fm_elo_all")
    checked = 0
    for fid, f in S.fighter_snapshots(_ctx()).items():
        for snap in f["snapshots"]:
            if snap["year"] >= date.today().year:
                continue
            last = db.query("SELECT elo_post FROM fightmatrix_ranks WHERE fighter_id=? AND event_date < ? "
                            "ORDER BY event_date DESC LIMIT 1", (fid, f"{snap['year'] + 1}-01-01"))
            assert last and snap["side"][j] == pytest.approx(last[0]["elo_post"])
            checked += 1
    assert checked > 10


def test_dream_fights_have_no_fight_week_shift(trained):
    """v6: the stats-only model shifts P(win) for short-notice replacements; the browser model does not implement the
    shift, so a dream fight must never carry one (snapshots: not a short-notice replacement)."""
    mj = S.export_model(trained)
    snaps = list(S.fighter_snapshots(_ctx()).values())
    j = mj["side_cols"].index("short_notice")
    assert all(s["side"][j] == 0.0 for f in snaps for s in f["snapshots"])
    a, b = snaps[0], snaps[1]
    venue = {"label": "UFC Apex", "country": "United States", "region": "North America", "altitude_m": 610.0, "apex": 1}
    m = trained["model"]
    m.fw = None
    ref = S.simulate(a, a["snapshots"][-1], b, b["snapshots"][-1], "Lightweight", 5, False, venue)
    m.fw = {"beta": -0.7, "n": 50, "from": "x"}
    try:
        got = S.simulate(a, a["snapshots"][-1], b, b["snapshots"][-1], "Lightweight", 5, False, venue)
    finally:
        m.fw = None
    assert np.allclose(got["p"], ref["p"], atol=1e-12)


def test_export_is_stats_only(trained):
    import copy

    mkt = copy.copy(trained["model"])
    mkt.cols = list(mkt.cols) + ["market_p_a", "has_market"]
    # a bundle with both variants: the simulator always exports the stats-only model (no line for a dream fight)
    mj = S.export_model({**trained, "market_model": mkt, "default_variant": "market"})
    assert mj["cols"] == trained["model"].cols and not set(mj["cols"]) & set(F.MARKET_COLS)
    with pytest.raises(ValueError):
        S.export_model({**trained, "model": mkt})


@pytest.mark.skipif(not ESBUILD.exists() or shutil.which("node") is None, reason="needs node + frontend deps")
def test_browser_model_matches_python(trained, tmp_path):
    mj = S.export_model(trained)
    snaps = list(S.fighter_snapshots(_ctx()).values())
    venues = [{"label": "UFC Apex", "country": "United States", "region": "North America", "altitude_m": 610.0, "apex": 1},
              {"label": "Rio", "country": "Brazil", "region": "Latin America", "altitude_m": 0.0, "apex": 0},
              {"label": "Nowhere", "country": None, "region": None, "altitude_m": 0.0, "apex": 0}]
    rng = np.random.default_rng(0)
    cases = []
    for i in range(40):
        fa, fb = rng.choice(len(snaps), 2, replace=False)
        a, b = snaps[fa], snaps[fb]
        sa, sb = a["snapshots"][rng.integers(len(a["snapshots"]))], b["snapshots"][rng.integers(len(b["snapshots"]))]
        div = ["Lightweight", "Welterweight", "Middleweight", "Women's Strawweight"][i % 4]
        rounds = 5 if i % 2 else 3
        venue = venues[i % 3]
        ref = S.simulate(a, sa, b, sb, div, rounds, bool(i % 3 == 0), venue)
        A = S.side_for_bout(mj, a, sa, div, venue)
        B = S.side_for_bout(mj, b, sb, div, venue)
        clean = lambda d: {k: (None if v != v else v) for k, v in d.items()}   # noqa: E731 - NaN -> null
        cases.append({"A": clean(A), "B": clean(B), "ctx": S.bout_context(mj, div, rounds, bool(i % 3 == 0), venue),
                      "rounds": rounds, "expected": ref})
    (tmp_path / "model.json").write_text(json.dumps(mj))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    runner = tmp_path / "run.ts"
    runner.write_text(f"""
import {{ readFileSync }} from "fs";
import {{ outcomeProba, pairRow, roundProba }} from "{(ROOT / 'frontend/src/lib/simModel.ts').as_posix()}";
const m = JSON.parse(readFileSync("{(tmp_path / 'model.json').as_posix()}", "utf8"));
const cases = JSON.parse(readFileSync("{(tmp_path / 'cases.json').as_posix()}", "utf8"));
const nan = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, v === null ? NaN : v]));
let worst = 0;
const rounds1 = new Set();
for (const c of cases) {{
  const p = outcomeProba(m, nan(c.A), nan(c.B), c.ctx);
  p.forEach((v, j) => {{ worst = Math.max(worst, Math.abs(v - c.expected.p[j])); }});
  const x = pairRow(m, nan(c.A), nan(c.B), c.ctx);
  const rko = roundProba(m, false, c.rounds, x), rsub = roundProba(m, true, c.rounds, x);
  rko.forEach((v, j) => {{ worst = Math.max(worst, Math.abs(v - c.expected.r_ko[j])); }});
  rsub.forEach((v, j) => {{ worst = Math.max(worst, Math.abs(v - c.expected.r_sub[j])); }});
  rounds1.add(rko[0].toFixed(6));
  if (Math.abs(rko.reduce((a, b) => a + b, 0) - 1) > 1e-9) worst = 1;
}}
console.log(JSON.stringify({{ worst, n: cases.length, distinct_r1: rounds1.size }}));
""")
    out = tmp_path / "run.cjs"
    subprocess.run([str(ESBUILD), str(runner), "--bundle", "--platform=node", "--format=cjs", f"--outfile={out}"],
                   check=True, capture_output=True)
    res = json.loads(subprocess.run(["node", str(out)], check=True, capture_output=True, text=True).stdout)
    assert res["n"] == 40 and res["worst"] < 1e-9, res
    assert res["distinct_r1"] > 2, res        # the round model, not the fixed prior, was compared
