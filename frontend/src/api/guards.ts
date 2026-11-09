/**
 * Defensive fill-ins for list fields. The contract promises these arrays, but a backend that is mid-development
 * (or a partially trained model) may omit some; replacing a missing list with [] keeps the page rendering and lets
 * the UI show its empty state instead of crashing. Values are never invented - only absent lists become empty.
 */
import type { AccuracyResponse, ChampionForecastResponse, DashboardResponse, FighterDetail, ModelPerformanceResponse, PredictionResult } from "./types";

type Obj = Record<string, unknown>;

function lists<T>(o: T, keys: string[]): T {
  if (typeof o !== "object" || o === null) return o;
  const r = o as unknown as Obj;
  for (const k of keys) if (!Array.isArray(r[k])) r[k] = [];
  return o;
}

export function guardDashboard(d: DashboardResponse): DashboardResponse {
  lists(d, ["freshness", "upcoming_events", "champions", "warnings"]);
  if (!d.model) (d as unknown as Obj).model = { trained: false, model_name: null, version: null, trained_at: null, backtest: null };
  if (!d.last_update) (d as unknown as Obj).last_update = { finished_at: null, status: null };
  return d;
}

export function guardPrediction(p: PredictionResult): PredictionResult {
  lists(p, ["matchups", "fighters", "data_warnings"]);
  if (p.event) lists(p.event, ["notes"]);
  for (const m of p.matchups) {
    if (m.explanation) lists(m.explanation, ["factors_up", "factors_down"]);
    else (m as unknown as Obj).explanation = { summary: "", factors_up: [], factors_down: [], championship: "", availability: "" };
  }
  for (const f of p.fighters) lists(f, ["most_likely_opponents"]);
  return p;
}

export function guardFighter(f: FighterDetail): FighterDetail {
  lists(f, ["fights", "elo_history", "rank_history", "trend", "pageviews", "warnings"]);
  if (f.headlining) lists(f.headlining, ["reigns"]);
  return f;
}

export function guardPerformance(m: ModelPerformanceResponse): ModelPerformanceResponse {
  lists(m, [
    "comparison", "by_horizon", "by_era", "by_event_type", "by_year", "calibration", "fighter_calibration",
    "feature_importance", "factor_analysis", "candidate_recall", "ablations",
  ]);
  for (const c of [...m.calibration, ...m.fighter_calibration]) lists(c, ["bins"]);
  if (typeof m.config !== "object" || m.config === null) (m as unknown as Obj).config = {};
  return m;
}

export function guardAccuracy(a: AccuracyResponse): AccuracyResponse {
  lists(a, ["events"]);
  if (typeof a.metrics !== "object" || a.metrics === null) (a as unknown as Obj).metrics = {};
  if (typeof a.n_scored_events !== "number") (a as unknown as Obj).n_scored_events = a.events.length;
  if (typeof a.pending_events !== "number") (a as unknown as Obj).pending_events = 0;
  return a;
}

export function guardChampionForecast(f: ChampionForecastResponse): ChampionForecastResponse {
  if (typeof f !== "object" || f === null) return { available: false, message: "The champion forecast response was empty." } as ChampionForecastResponse;
  lists(f, ["horizons", "years", "fighters", "prospects", "ranked", "division_races", "current_champions", "evaluation", "excluded"]);
  for (const r of f.division_races) lists(r, ["contenders"]);
  for (const e of f.evaluation) lists(e, ["calibration"]);
  for (const x of [...f.fighters, ...f.prospects, ...f.ranked]) {
    lists(x, ["origin"]);
    if (typeof x.p_within !== "object" || x.p_within === null) (x as unknown as Obj).p_within = {};
    if (typeof x.p_by_year !== "object" || x.p_by_year === null) (x as unknown as Obj).p_by_year = {};
  }
  for (const r of f.division_races) for (const c of r.contenders) if (typeof c.p_within !== "object" || c.p_within === null) (c as unknown as Obj).p_within = {};
  f.available = f.available === true;
  return f;
}
