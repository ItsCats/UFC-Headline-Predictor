/**
 * DEVELOPMENT-ONLY placeholder API responses (loaded only when import.meta.env.DEV && VITE_USE_MOCKS === "1").
 *
 * Everything here is deliberately fake and labelled as such ("Fighter A", "Placeholder Event 1", "Country A"):
 * it exists only so the UI can be laid out while the backend is being built. The objects are typed against
 * `api/types.ts`, so the TypeScript compiler checks that every mock conforms to the contract.
 * Values come from a seeded PRNG so screenshots are reproducible.
 */
import type {
  AccuracyResponse,
  DashboardResponse,
  DataIssuesResponse,
  DiagnosticsResponse,
  DivisionsResponse,
  FighterDetail,
  FighterSummary,
  HealthResponse,
  ModelPerformanceResponse,
  PredictionHistoryResponse,
  PredictionResult,
  SourcesResponse,
  UpcomingEvent,
} from "../api/types";
import { DIVISIONS } from "../lib/constants";

// ------------------------------------------------------------------------------------------------ helpers

function mulberry32(seed: number) {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(337);
const r = (lo: number, hi: number) => lo + rnd() * (hi - lo);
const ri = (lo: number, hi: number) => Math.floor(r(lo, hi + 1));
const round = (x: number, d = 3) => Math.round(x * 10 ** d) / 10 ** d;

const TODAY = new Date();
const iso = (d: Date) => d.toISOString();
const day = (offsetDays: number) => {
  const d = new Date(TODAY.getTime() + offsetDays * 86400000);
  return d.toISOString().slice(0, 10);
};

/** "Fighter A" .. "Fighter Z", "Fighter AA", ... */
export function letterName(i: number): string {
  let s = "";
  let n = i;
  do {
    s = String.fromCharCode(65 + (n % 26)) + s;
    n = Math.floor(n / 26) - 1;
  } while (n >= 0);
  return s;
}
const COUNTRIES = ["Country A", "Country B", "Country C", "Country D", "Country E", "Country F", "Country G", "Country H"];

// ------------------------------------------------------------------------------------------------ fighters

function makeFighter(i: number): FighterSummary {
  const division = DIVISIONS[i % DIVISIONS.length];
  const rank = i < 12 ? 0 : i < 120 ? ((Math.floor(i / 12) - 1) % 15) + 1 : null;
  const wins = ri(3, 22);
  const losses = ri(0, 8);
  const ws = ri(0, 6);
  return {
    fighter_id: `mock-${i}`,
    name: `Fighter ${letterName(i)}`,
    nationality: i % 9 === 8 ? null : COUNTRIES[i % COUNTRIES.length],
    division,
    rank,
    rank_source: rank === null ? null : "placeholder snapshot",
    is_champion: rank === 0,
    is_interim_champion: false,
    ufc_record: `${wins}-${losses}-0`,
    win_streak: ws,
    loss_streak: ws === 0 ? ri(0, 2) : 0,
    last_fight: {
      date: day(-ri(30, 400)),
      event: `Placeholder Event ${ri(1, 40)}`,
      opponent: `Fighter ${letterName(ri(0, 150))}`,
      result: rnd() > 0.3 ? "W" : "L",
      method: ["KO/TKO", "Submission", "Decision (unanimous)", "Decision (split)"][ri(0, 3)],
      round: ri(1, 5),
    },
    days_since_last_fight: ri(30, 400),
    age: ri(23, 38),
    elo: round(r(1450, 1850), 0),
    elo_rank_division: rank === null ? null : rank + 1,
    main_events: rank === 0 ? ri(4, 12) : ri(0, 4),
    title_fights: rank === 0 ? ri(2, 8) : ri(0, 1),
    title_fight_wins: rank === 0 ? ri(1, 5) : 0,
    title_defenses: rank === 0 ? ri(0, 4) : 0,
    booked: rnd() > 0.6 ? { event: `Placeholder Event ${ri(41, 44)}`, date: day(ri(10, 90)), opponent: `Fighter ${letterName(ri(0, 150))}`, source: "placeholder" } : null,
    pageviews_monthly: ri(2000, 250000),
  };
}

export const FIGHTERS: FighterSummary[] = Array.from({ length: 160 }, (_, i) => makeFighter(i));
FIGHTERS[13].is_interim_champion = true;
FIGHTERS[13].rank = 0;

// ------------------------------------------------------------------------------------------------ events / dashboard

export const UPCOMING: UpcomingEvent[] = [
  { name: "Placeholder Event 41", type: "numbered" as const, days: 5, ann: true },
  { name: "Placeholder Fight Night 42", type: "fight_night" as const, days: 12, ann: true },
  { name: "Placeholder Fight Night 43", type: "fight_night" as const, days: 19, ann: false },
  { name: "Placeholder Event 44", type: "numbered" as const, days: 33, ann: false },
  { name: "Placeholder Special 45", type: "special" as const, days: null, ann: false },
].map((e, i) => ({
  event_id: `mock-ev-${i}`,
  name: e.name,
  date: e.days === null ? null : day(e.days),
  days_until: e.days,
  location: e.days === null ? null : `City ${letterName(i)}, ${COUNTRIES[i % 4]}`,
  country: COUNTRIES[i % 4],
  event_type: e.type,
  sources: ["placeholder"],
  announced_main_event: e.ann ? { fighter1: FIGHTERS[i].name, fighter2: FIGHTERS[i + 12].name, source: "placeholder" } : null,
  top_prediction: i < 4 ? { label: `${FIGHTERS[i].name} vs ${FIGHTERS[i + 12].name}`, probability: round(r(0.15, 0.7)) } : null,
  confidence: i < 4 ? (["high", "medium", "low", "low"] as const)[i] : null,
}));

export const HEALTH: HealthResponse = {
  status: "ok",
  version: "0.0.0-mock",
  debug: true,
  time: iso(TODAY),
  db_path: "(mock - no database)",
  model_trained: true,
};

const FRESHNESS_SOURCES = ["wikipedia", "espn", "ufcstats_mirror", "octagon", "ufc_com", "ufcstats_direct", "sherdog"];

export const DASHBOARD: DashboardResponse = {
  last_update: { finished_at: iso(new Date(TODAY.getTime() - 3 * 3600000)), status: "succeeded" },
  freshness: FRESHNESS_SOURCES.map((s, i) => ({
    source: s,
    status: ["ok", "ok", "ok", "stale", "blocked", "blocked", "ok"][i],
    data_as_of: day(-[0, 0, 2, 40, 90, 90, 1][i]),
    last_success_at: iso(new Date(TODAY.getTime() - [3, 3, 50, 900, 2000, 2000, 30][i] * 3600000)),
    stale: i === 3,
    message: i === 3 ? "Placeholder: freshness unverifiable" : i >= 4 && i <= 5 ? "Placeholder: HTTP 403 / challenge page" : null,
  })),
  upcoming_events: UPCOMING,
  champions: DIVISIONS.map((d, i) => ({
    division: d,
    fighter: i === 7 ? null : FIGHTERS[i],
    vacant: i === 7,
    interim: i === 1 ? FIGHTERS[13] : null,
    source: "placeholder snapshot",
  })),
  model: {
    trained: true,
    model_name: "placeholder-ensemble",
    version: "mock-1",
    trained_at: iso(new Date(TODAY.getTime() - 26 * 3600000)),
    backtest: { top1: 0.412, top3: 0.687, top5: 0.794, log_loss: 1.83, n_events: 312, horizon_days: 28 },
  },
  warnings: ["MOCK DATA: this is the development placeholder API - none of these numbers are real."],
};

// ------------------------------------------------------------------------------------------------ prediction

export function makePrediction(eventName: string, topN = 15): PredictionResult {
  const local = mulberry32(eventName.length * 97 + topN);
  const n = Math.min(topN, 20);
  let remaining = 0.86;
  const probs: number[] = [];
  for (let i = 0; i < n; i++) {
    const p = i === n - 1 ? remaining * 0.5 : remaining * (0.3 + local() * 0.15);
    probs.push(round(p, 4));
    remaining -= p;
  }
  probs.sort((a, b) => b - a);
  const total = probs.reduce((a, b) => a + b, 0);
  const matchups = probs.map((p, i) => {
    const f1 = FIGHTERS[(i * 2) % 40];
    const f2 = FIGHTERS[(i * 2 + 12) % 60];
    return {
      rank: i + 1,
      fighter1: f1,
      fighter2: f2,
      probability: p,
      probability_range: [round(p * 0.7, 4), round(Math.min(1, p * 1.35), 4)] as [number, number],
      division: f1.division,
      is_title_fight: i % 3 === 0,
      is_rematch: i === 2,
      explanation: {
        summary: `Placeholder explanation #${i + 1}: this mock text stands in for the model's summary of why ${f1.name} vs ${f2.name} could headline.`,
        factors_up: [
          { label: "Placeholder factor: title implications", detail: "Mock detail text.", impact: round(0.9 - i * 0.03, 2) },
          { label: "Placeholder factor: both fighters ranked", detail: "Mock detail text.", impact: round(0.5 - i * 0.02, 2) },
          { label: "Placeholder factor: recent activity", detail: "Mock detail text.", impact: 0.21 },
        ],
        factors_down: [
          { label: "Placeholder factor: long layoff", detail: "Mock detail text.", impact: -0.35 },
          { label: "Placeholder factor: different home region", detail: "Mock detail text.", impact: -0.12 },
        ],
        championship: "Placeholder: championship implications text.",
        availability: "Placeholder: availability / booking text.",
      },
    };
  });
  const fighters = FIGHTERS.slice(0, 18).map((f, i) => ({
    fighter: f,
    probability: round(Math.max(0.004, 0.62 - i * 0.034 - local() * 0.02), 4),
    most_likely_opponents: [
      { name: FIGHTERS[(i + 12) % 60].name, probability: round(0.2 - i * 0.008, 4) },
      { name: FIGHTERS[(i + 24) % 60].name, probability: round(0.09 - i * 0.003, 4) },
    ],
  }));
  return {
    event: {
      event_id: null,
      name: eventName,
      date: day(26),
      date_estimated: !eventName.startsWith("Placeholder"),
      location: "City A, Country A",
      country: "Country A",
      event_type: /fight night/i.test(eventName) ? "fight_night" : "numbered",
      hypothetical: !eventName.startsWith("Placeholder"),
      notes: ["MOCK DATA: placeholder prediction from the development mock API."],
    },
    as_of: iso(TODAY),
    days_ahead: 26,
    model: { name: "placeholder-ensemble", version: "mock-1", trained_at: iso(new Date(TODAY.getTime() - 26 * 3600000)), backtest_top1: 0.412, backtest_top3: 0.687 },
    announced_main_event: eventName === UPCOMING[0].name
      ? { fighter1: matchups[1].fighter1.name, fighter2: matchups[1].fighter2.name, source: "placeholder", model_rank: 2, model_probability: matchups[1].probability }
      : null,
    matchups,
    other_probability: round(1 - total, 4),
    fighters,
    data_warnings: ["Placeholder warning: rankings snapshot is 9 days old.", "Placeholder warning: 2 fighters have unknown nationality."],
    disclaimer:
      "These are model estimates, not guarantees. (Placeholder disclaimer from the mock API.)",
  };
}

export const HISTORY: PredictionHistoryResponse = {
  predictions: Array.from({ length: 6 }, (_, i) => ({
    id: i + 1,
    created_at: iso(new Date(TODAY.getTime() - (i + 1) * 9 * 86400000)),
    event_name: `Placeholder Event ${30 + i}`,
    event_date: day(-(i + 1) * 7),
    top_pair: `${FIGHTERS[i].name} vs ${FIGHTERS[i + 12].name}`,
    top_prob: round(r(0.2, 0.6)),
    main_event_announced: i % 2 === 0,
    outcome_pair: i < 4 ? `${FIGHTERS[i].name} vs ${FIGHTERS[i + 12].name}` : null,
    outcome_rank: i < 4 ? (i % 3) + 1 : null,
    outcome_prob: i < 4 ? round(r(0.05, 0.5)) : null,
  })),
  summary: { n_scored: 4, top1: 0.5, top3: 1 },
};

// ------------------------------------------------------------------------------------------------ fighter detail

export function makeFighterDetail(id: string): FighterDetail | null {
  const summary = FIGHTERS.find((f) => f.fighter_id === id);
  if (!summary) return null;
  const local = mulberry32(id.length * 31 + Number(id.replace(/\D/g, "") || 0));
  const nFights = 14;
  let elo = 1500;
  const fights = Array.from({ length: nFights }, (_, k) => {
    const i = nFights - 1 - k; // oldest first while building
    const won = local() > 0.3;
    const before = elo;
    elo = round(elo + (won ? 1 : -1) * (12 + local() * 25), 0);
    return {
      date: day(-(i + 1) * 150),
      event: `Placeholder Event ${40 - i}`,
      event_id: `mock-ev-past-${i}`,
      opponent: `Fighter ${letterName(ri(0, 150))}`,
      opponent_id: `mock-${ri(0, 159)}`,
      result: won ? ("W" as const) : ("L" as const),
      method: ["KO/TKO", "Submission", "Decision (unanimous)"][Math.floor(local() * 3)],
      round: 1 + Math.floor(local() * 3),
      time: `${1 + Math.floor(local() * 4)}:${String(Math.floor(local() * 60)).padStart(2, "0")}`,
      weight_class: summary.division,
      is_main_event: local() > 0.7,
      is_title_bout: local() > 0.85,
      elo_before: before,
      elo_after: elo,
    };
  }).reverse();
  const asc = [...fights].reverse();
  return {
    summary,
    bio: { dob: "1990-01-01", height_in: 70 + Math.floor(local() * 8), reach_in: 70 + Math.floor(local() * 10), stance: "Orthodox", nickname: "Placeholder", nationality_source: "placeholder" },
    fights,
    elo_history: asc.map((f) => ({ date: f.date, elo: f.elo_after! })),
    rank_history: asc.slice(6).map((f, k) => ({ date: f.date, division: summary.division ?? "Lightweight", rank: Math.max(0, 12 - k * 2) })),
    stats: { slpm: 4.21, sapm: 3.05, sig_acc: 0.51, sig_def: 0.58, td_avg: 1.4, td_acc: 0.38, td_def: 0.72, sub_avg: 0.4, kd_per_fight: 0.3, finish_rate: 0.62, ko_wins: 6, sub_wins: 3, dec_wins: 4 },
    trend: asc.map((f) => ({ date: f.date, slpm: round(3 + local() * 3, 2), sapm: round(2 + local() * 2.5, 2), elo: f.elo_after! })),
    headlining: {
      main_events: summary.main_events,
      numbered_main_events: Math.floor(summary.main_events / 2),
      title_fights: summary.title_fights,
      title_fight_wins: summary.title_fight_wins,
      title_defenses: summary.title_defenses,
      reigns: summary.is_champion ? [{ division: summary.division ?? "Lightweight", start: day(-700), end: null, defenses: summary.title_defenses, interim: false }] : [],
    },
    pageviews: Array.from({ length: 36 }, (_, k) => {
      const d = new Date(TODAY.getFullYear(), TODAY.getMonth() - 36 + k, 1);
      return { month: `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}`, views: Math.round(20000 + local() * 80000 + (k % 6 === 0 ? 120000 : 0)) };
    }),
  };
}

export const DIVISIONS_RESP: DivisionsResponse = {
  divisions: DIVISIONS.map((d, i) => ({
    division: d,
    champion: FIGHTERS[i],
    interim: null,
    ranked: FIGHTERS.filter((f) => f.division === d && f.rank !== null && f.rank > 0),
    source: "placeholder snapshot",
    as_of: day(-9),
  })),
};

// ------------------------------------------------------------------------------------------------ model performance

const MODELS = ["placeholder-ensemble", "placeholder-clogit", "placeholder-lgbm", "rank-heuristic", "elo-baseline"];

export const PERFORMANCE: ModelPerformanceResponse = {
  available: true,
  message: null,
  selected_model: MODELS[0],
  generated_at: iso(new Date(TODAY.getTime() - 26 * 3600000)),
  config: { note: "placeholder config", horizons: [7, 28, 90], test_years: [2019, 2020, 2021, 2022, 2023, 2024, 2025] },
  comparison: MODELS.map((m, i) => ({
    model: m,
    top1: round(0.42 - i * 0.05),
    top3: round(0.69 - i * 0.06),
    top5: round(0.8 - i * 0.05),
    log_loss: round(1.8 + i * 0.25),
    brier: round(0.62 + i * 0.03),
    ece: round(0.02 + i * 0.012),
    fighter_top1: round(0.7 - i * 0.05),
    fighter_top5: round(0.9 - i * 0.04),
    n_events: 312,
  })),
  by_horizon: MODELS.flatMap((m, i) => [7, 14, 28, 60, 90].map((h, k) => ({ model: m, horizon_days: h, top1: round(0.5 - i * 0.05 - k * 0.04), top3: round(0.78 - i * 0.05 - k * 0.04), top5: round(0.86 - i * 0.04 - k * 0.03), log_loss: round(1.5 + i * 0.25 + k * 0.12) }))),
  by_era: MODELS.flatMap((m, i) => ["2014–2017", "2018–2020", "2021–2023", "2024+"].map((e, k) => ({ era: e, model: m, n_events: 70 + k * 5, top1: round(0.36 - i * 0.04 + k * 0.02), top3: round(0.62 - i * 0.05 + k * 0.02), top5: round(0.75 - i * 0.04 + k * 0.01), log_loss: round(1.9 + i * 0.2 - k * 0.05) }))),
  by_event_type: MODELS.flatMap((m, i) => ["numbered", "fight_night", "special"].map((e, k) => ({ event_type: e, model: m, n_events: [110, 180, 22][k], top1: round(0.5 - i * 0.05 - k * 0.08), top3: round(0.75 - i * 0.05 - k * 0.06), log_loss: round(1.6 + i * 0.25 + k * 0.2) }))),
  by_year: MODELS.flatMap((m, i) => [2019, 2020, 2021, 2022, 2023, 2024, 2025].map((y, k) => ({ year: y, model: m, n_events: 40 + k, top1: round(0.38 - i * 0.05 + ((k * 7) % 5) * 0.012), top3: round(0.65 - i * 0.05 + ((k * 3) % 4) * 0.01), log_loss: round(1.9 + i * 0.2 - k * 0.02) }))),
  calibration: MODELS.map((m, i) => ({
    model: m,
    ece: round(0.02 + i * 0.012),
    bins: [0.002, 0.01, 0.025, 0.05, 0.09, 0.15, 0.24, 0.36, 0.5, 0.68].map((p, k) => ({ p_mean: p, freq: round(Math.max(0, p * (1 + (i * 0.12 - 0.05) * (k % 2 ? 1 : -1)))), count: Math.round(4000 / (k + 1)) })),
  })),
  fighter_calibration: MODELS.map((m, i) => ({
    model: m,
    ece: round(0.03 + i * 0.01),
    bins: [0.005, 0.02, 0.05, 0.1, 0.18, 0.28, 0.4, 0.55, 0.7, 0.85].map((p, k) => ({ p_mean: p, freq: round(Math.min(1, p * (1 + (i * 0.1 - 0.04) * (k % 2 ? -1 : 1)))), count: Math.round(3000 / (k + 1)) })),
  })),
  feature_importance: Array.from({ length: 22 }, (_, i) => ({ feature: `feature_${i}`, label: `Placeholder feature ${letterName(i)}`, importance: round(1 / (i + 1.5), 4), method: "placeholder" })),
  factor_analysis: Array.from({ length: 12 }, (_, i) => ({ feature: `feature_${i}`, label: `Placeholder feature ${letterName(i)}`, correlation: round((i % 3 === 2 ? -1 : 1) * (0.45 - i * 0.03)), headliner_rate_top_decile: round(0.3 - i * 0.015), headliner_rate_bottom_decile: round(0.01 + i * 0.002) })),
  candidate_recall: [7, 14, 28, 60, 90].map((h, k) => ({ horizon_days: h, pair_recall: round(0.95 - k * 0.04), fighter_recall: round(0.99 - k * 0.02) })),
  ablations: ["full model", "no rankings", "no Elo", "no popularity", "no booking signals"].map((n, i) => ({ name: n, description: `Placeholder ablation ${i}`, top1: round(0.42 - i * 0.03), top3: round(0.69 - i * 0.03), log_loss: round(1.8 + i * 0.1) })),
  baselines_note: "Placeholder note: rank-heuristic and elo-baseline are non-learned baselines.",
};

// ------------------------------------------------------------------------------------------------ ops

export const SOURCES: SourcesResponse = {
  sources: FRESHNESS_SOURCES.map((s, i) => ({
    source: s,
    description: `Placeholder description of the ${s} source.`,
    role: ["events, cards, rankings history", "schedule, cards, nationality", "historical bouts & stats", "current rankings (undated)", "official rankings", "upcoming events", "nationality fallback"][i],
    status: DASHBOARD.freshness[i].status,
    last_attempt_at: iso(new Date(TODAY.getTime() - 3 * 3600000)),
    last_success_at: DASHBOARD.freshness[i].last_success_at,
    last_error: i === 4 ? "Placeholder error: HTTP 403 Forbidden (CDN block)\nhint: try from a residential network" : i === 5 ? "Placeholder error: anti-bot challenge page detected (not bypassed)" : null,
    records: [12000, 800, 7400, 180, null, null, 300][i],
    data_as_of: DASHBOARD.freshness[i].data_as_of,
    notes: i === 3 ? "Placeholder: carries no date; freshness unverifiable" : null,
    stale: DASHBOARD.freshness[i].stale,
  })),
};

export const ISSUES: DataIssuesResponse = {
  issues: Array.from({ length: 9 }, (_, i) => ({
    id: i + 1,
    created_at: iso(new Date(TODAY.getTime() - i * 3600000)),
    component: ["ingest.resolve", "sources.wikipedia", "ingest.validate"][i % 3],
    severity: ["error", "warning", "info"][i % 3],
    code: ["unresolved_fighter", "revision_failed_validation", "duplicate_bout"][i % 3],
    message: `Placeholder issue ${i + 1}: example message text.`,
    details: { example: true, index: i },
  })),
};

export const DIAGNOSTICS: DiagnosticsResponse = {
  network: [
    { url: "https://example.invalid/a", host: "host-a.placeholder", dns: "ok", status: 200, ok: true, latency_ms: 120 },
    { url: "https://example.invalid/b", host: "host-b.placeholder", dns: "ok", status: 403, ok: false, error: "Placeholder: HTTP 403", latency_ms: 88 },
    { url: "http://example.invalid/c", host: "host-c.placeholder", dns: "ok", status: 200, ok: false, challenge: true, error: "Placeholder: challenge page", latency_ms: 301 },
  ],
  environment: { python: "3.x (mock)", platform: "mock", packages: { placeholder: "0.0.0" }, data_dir: "(mock)", debug: true },
  database: { path: "(mock)", counts: { events: 0, bouts: 0, fighters: 0 }, size_bytes: 0 },
  recent_fetches: Array.from({ length: 6 }, (_, i) => ({
    source: FRESHNESS_SOURCES[i % 3],
    url: `https://example.invalid/placeholder/${i}`,
    started_at: iso(new Date(TODAY.getTime() - i * 60000)),
    status_code: i === 4 ? 429 : 200,
    outcome: i === 4 ? "retry" : i % 2 ? "cache" : "ok",
    error: i === 4 ? "Placeholder: rate limited" : null,
    duration_ms: 50 + i * 40,
  })),
};

export const LOG_LINES = Array.from({ length: 60 }, (_, i) => {
  const lvl = i % 17 === 0 ? "ERROR" : i % 7 === 0 ? "WARNING" : i % 3 === 0 ? "DEBUG" : "INFO";
  return `2026-01-01 00:${String(i).padStart(2, "0")}:00 ${lvl.padEnd(7)} mock.component  Placeholder log line ${i + 1}`;
});

// ------------------------------------------------------------------------------------------------ insights (shapes per api/insights.ts)

export const INSIGHTS_OVERVIEW = {
  totals: { events: 100, bouts: 1000, fighters: 500, countries: 8 },
  date_range: { start: "2000-01-01", end: day(-5) },
  method_split: [
    { method: "KO/TKO", count: 320 },
    { method: "Submission", count: 190 },
    { method: "Decision", count: 470 },
    { method: "Other", count: 20 },
  ],
  finish_rate: 0.51,
  highlights: [
    { key: "most_ko_division", label: "Highest KO/TKO rate", subject: "Heavyweight", value: 0.45, detail: "Placeholder: 45.0% of decisive bouts" },
    { key: "best_country", label: "Best fighters (country score)", subject: "Country A", value: 1720, detail: "Placeholder detail" },
    { key: "most_wins_fighter", label: "Most UFC wins (fighter)", subject: "Fighter A", value: 30, detail: "Placeholder detail" },
  ],
  note: "MOCK DATA: placeholder insights.",
  definitions: { "Finish rate": "Placeholder definition." },
};

export function insightsCountries(minFighters: number) {
  const rows = COUNTRIES.map((c, i) => ({
    country: c,
    fighters: 120 - i * 13,
    ufc_bouts: 600 - i * 60,
    wins: 320 - i * 30,
    losses: 280 - i * 28,
    win_rate: round(0.53 - i * 0.012),
    finish_rate: round(0.55 - i * 0.02),
    ko_rate: round(0.3 - i * 0.01),
    sub_rate: round(0.2 - i * 0.008),
    champions_ever: 9 - i,
    title_fight_wins: 20 - i * 2,
    active_fighters: 60 - i * 6,
    ranked_now: 20 - i * 2,
    mean_elo_active: 1560 - i * 9,
    top_fighters: [0, 1, 2].map((k) => ({ fighter_id: `mock-${i * 3 + k}`, name: FIGHTERS[i * 3 + k].name, elo: 1800 - i * 20 - k * 15 })),
    score: 1720 - i * 18,
  })).filter((r) => r.fighters >= minFighters);
  return {
    countries: rows,
    unknown_nationality: 17,
    note: "MOCK DATA: placeholder countries.",
    definitions: {
      score: "Placeholder: mean Elo of the country's top-5 active fighters.",
      active: "Placeholder: fought within 2 years of the latest data.",
      "win_rate": "Placeholder: wins / (wins + losses) in UFC bouts.",
    },
  };
}

export function insightsDivisions() {
  return {
    divisions: DIVISIONS.map((d, i) => {
      const ko = round(0.45 - i * 0.022);
      const sub = round(0.18 + (i % 4) * 0.02);
      return {
        division: d,
        bouts: 900 - i * 55,
        ko_tko_rate: ko,
        sub_rate: sub,
        decision_rate: round(1 - ko - sub),
        finish_rate: round(ko + sub),
        avg_fight_minutes: round(8 + i * 0.5, 1),
        first_round_finish_rate: round(0.3 - i * 0.015),
        sig_strikes_landed_per_min: round(6 + i * 0.35, 2),
        takedowns_per_15: round(1 + (i % 5) * 0.3, 2),
        title_bouts: 40 - i * 2,
        current_champion: FIGHTERS[i].name,
        knockdowns_per_fight: round(0.5 - i * 0.03, 2),
      };
    }),
    highlights: [
      { metric: "ko_tko_rate", label: "Highest KO/TKO rate", division: "Heavyweight", value: 0.45 },
      { metric: "sub_rate", label: "Highest submission rate", division: "Bantamweight", value: 0.24 },
      { metric: "avg_fight_minutes", label: "Longest fights on average", division: "Women's Strawweight", value: 13.5 },
    ],
    definitions: { ko_tko_rate: "Placeholder: share of completed bouts ending by KO/TKO (excl. NC / overturned)." },
  };
}

export function insightsTrends() {
  return {
    years: Array.from({ length: 27 }, (_, k) => {
      const y = 2000 + k;
      const ko = round(0.38 - k * 0.003 + Math.sin(k) * 0.02);
      const sub = round(0.28 - k * 0.005);
      return {
        year: y,
        events: Math.round(10 + k * 1.8),
        bouts: Math.round(100 + k * 18),
        finish_rate: round(ko + sub),
        ko_rate: ko,
        sub_rate: sub,
        decision_rate: round(1 - ko - sub),
        avg_fight_minutes: round(7 + k * 0.12, 1),
        sig_strikes_per_min: round(5 + k * 0.08, 2),
        international_share: round(Math.min(0.5, 0.05 + k * 0.015)),
      };
    }),
    definitions: ["Placeholder: per-year aggregates of completed UFC bouts."],
  };
}

export function insightsLeaders(category: string, limit: number) {
  return {
    category,
    leaders: Array.from({ length: limit }, (_, i) => ({
      rank: i + 1,
      fighter_id: `mock-${i}`,
      name: FIGHTERS[i].name,
      nationality: FIGHTERS[i].nationality,
      division: FIGHTERS[i].division,
      value: category === "finish_rate" ? round(0.9 - i * 0.012) : category.startsWith("elo") ? 1900 - i * 11 : 30 - i,
      detail: i % 4 === 0 ? "placeholder detail" : null,
    })),
    definitions: { [category]: "Placeholder definition for this category." },
  };
}

export function insightsMethods() {
  return {
    methods: ["KO/TKO", "Submission", "Decision (unanimous)", "Decision (split)", "DQ"],
    rounds: ["1", "2", "3", "4", "5"],
    matrix: [
      [180, 90, 50, 8, 5],
      [120, 70, 35, 4, 2],
      [0, 0, 300, 0, 40],
      [0, 0, 80, 0, 12],
      [3, 2, 1, 0, 0],
    ],
    finishes_by_round: [1, 2, 3, 4, 5].map((r, i) => ({ round: r, ko_tko: [180, 90, 50, 8, 5][i], submissions: [120, 70, 35, 4, 2][i], finishes: [300, 160, 85, 12, 7][i], share_of_finishes: round([0.53, 0.28, 0.15, 0.02, 0.01][i]), finish_hazard: round([0.3, 0.2, 0.12, 0.1, 0.08][i]) })),
    finish_minute: [1, 2, 3, 4, 5].map((m, i) => ({ minute: String(m), finishes: [140, 120, 100, 95, 110][i], share: round([0.25, 0.21, 0.18, 0.17, 0.19][i]) })),
    unknown: 4,
    definitions: { round: "Placeholder: round in which the bout ended." },
  };
}

export function insightsUpsets(limit: number) {
  return {
    upsets: Array.from({ length: limit }, (_, i) => ({
      date: day(-200 - i * 90),
      event: `Placeholder Event ${20 - (i % 20)}`,
      division: DIVISIONS[i % 12],
      winner: FIGHTERS[i + 40].name,
      winner_id: `mock-${i + 40}`,
      loser: FIGHTERS[i].name,
      loser_id: `mock-${i}`,
      winner_prob: round(0.08 + i * 0.006, 4),
      winner_elo: 1480 + i * 3,
      loser_elo: 1840 - i * 4,
      method: ["KO/TKO", "Submission", "Decision (split)"][i % 3],
      round: (i % 3) + 1,
    })),
    summary: { eligible_bouts: 900, underdog_wins: 310, underdog_win_rate: 0.344 },
    definitions: { winner_prob: "Placeholder: winner's pre-fight Elo win probability." },
  };
}

// ------------------------------------------------------------------------------------------------ live accuracy

const ACC_EVENTS = Array.from({ length: 5 }, (_, i) => {
  const rank = [1, 4, null, 2, 9][i];
  return {
    event_name: `Placeholder Event ${20 + i}`,
    event_date: day(-(i + 1) * 14),
    predicted_at: iso(new Date(TODAY.getTime() - ((i + 1) * 14 + 30) * 86400000)),
    days_ahead: 30 + i,
    top_pick: `${FIGHTERS[i].name} vs ${FIGHTERS[i + 12].name}`,
    top_pick_probability: round(r(0.15, 0.45)),
    actual: rank === 1 ? `${FIGHTERS[i].name} vs ${FIGHTERS[i + 12].name}` : `${FIGHTERS[i + 30].name} vs ${FIGHTERS[i + 40].name}`,
    actual_rank: rank,
    actual_probability: rank === null ? null : round(r(0.01, 0.3)),
    fighter_top5_hit: i !== 2,
    outcome_kind: i % 2 === 0 ? "actual" : "announced",
  };
});

/** Placeholder live track record (shape of tracking.live_accuracy()). */
export const ACCURACY: AccuracyResponse = {
  n_scored_events: ACC_EVENTS.length,
  pending_events: 3,
  metrics: {
    top1: { live_hits: 1, live_rate: 0.2, backtest_rate: 0.3, estimate: 0.28, low: 0.15, high: 0.43 },
    top3: { live_hits: 2, live_rate: 0.4, backtest_rate: 0.5, estimate: 0.48, low: 0.32, high: 0.64 },
    top5: { live_hits: 3, live_rate: 0.6, backtest_rate: 0.6, estimate: 0.6, low: 0.44, high: 0.75 },
    fighter_top5: { live_hits: 4, live_rate: 0.8, backtest_rate: 0.7, estimate: 0.72, low: 0.57, high: 0.85 },
  },
  live_log_loss: 2.4,
  events: ACC_EVENTS,
  backtest_model: "placeholder_model",
  backtest_generated_at: iso(new Date(TODAY.getTime() - 5 * 86400000)),
  method: "Placeholder method text from the mock API.",
  updated_at: iso(TODAY),
};
