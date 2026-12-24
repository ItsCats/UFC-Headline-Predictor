/**
 * TypeScript mirror of the HTTP API in docs/CONTRACTS.md section 7 (and section 6 for /api/insights/*).
 *
 * Section 7 types are transcribed exactly. The insights payloads (section 6) are only described in prose in the
 * contract, so their types below are the shapes this UI expects; `api/insights.ts` normalises the raw responses
 * into these shapes and tolerates a few alternative key names.
 */

// ------------------------------------------------------------------------------------------------ errors

/** Body of every non-2xx API response. */
export interface ApiErrorBody {
  error: {
    type: string;
    component: string;
    message: string;
    hint: string | null;
    details: unknown;
    traceback?: string | null;
  };
}

// ------------------------------------------------------------------------------------------------ shared

export type FightResult = "W" | "L" | "D" | "NC";

export interface LastFight {
  date: string;
  event: string;
  opponent: string;
  result: FightResult;
  method: string | null;
  round: number | null;
}

export interface Booking {
  event: string;
  date: string | null;
  opponent: string | null;
  source: string;
}

export interface FighterSummary {
  fighter_id: string;
  name: string;
  nationality: string | null;
  division: string | null;
  /** 0 = champion, 1..15, null = unranked/unknown */
  rank: number | null;
  rank_source: string | null;
  is_champion: boolean;
  is_interim_champion: boolean;
  ufc_record: string;
  win_streak: number;
  loss_streak: number;
  last_fight: LastFight | null;
  days_since_last_fight: number | null;
  age: number | null;
  elo: number | null;
  elo_rank_division: number | null;
  main_events: number;
  title_fights: number;
  title_fight_wins: number;
  title_defenses: number;
  booked: Booking | null;
  pageviews_monthly: number | null;
  /** From Wikipedia's 'List of current UFC fighters'; null when the roster has not been fetched. */
  roster_status?: RosterStatus | null;
}

export type RosterStatusCode = "active" | "retired" | "released" | "not_on_roster" | "suspended" | "inactive";

export interface RosterStatus {
  code: RosterStatusCode;
  label: string;
  date: string | null;
}

// ------------------------------------------------------------------------------------------------ health / dashboard

export interface HealthResponse {
  status: "ok";
  version: string;
  debug: boolean;
  time: string;
  db_path: string;
  model_trained: boolean;
}

export type EventType = "numbered" | "fight_night" | "tuf_finale" | "special";
export type Confidence = "high" | "medium" | "low";

export interface UpcomingEvent {
  event_id: string;
  /** /predictions/<slug> page (static site) */
  slug?: string;
  name: string;
  date: string | null;
  days_until: number | null;
  location: string | null;
  country: string | null;
  event_type: EventType;
  sources: string[];
  announced_main_event: { fighter1: string; fighter2: string; source: string } | null;
  top_prediction: { label: string; probability: number } | null;
  confidence: Confidence | null;
}

export interface FreshnessEntry {
  source: string;
  status: string;
  data_as_of: string | null;
  last_success_at: string | null;
  stale: boolean;
  message: string | null;
}

export interface ChampionEntry {
  division: string;
  fighter: FighterSummary | null;
  vacant: boolean;
  interim: FighterSummary | null;
  source: string;
}

export interface BacktestSummary {
  top1: number | null;
  top3: number | null;
  top5: number | null;
  log_loss: number | null;
  n_events: number;
  horizon_days: number;
}

export interface DashboardResponse {
  last_update: { finished_at: string | null; status: string | null };
  freshness: FreshnessEntry[];
  upcoming_events: UpcomingEvent[];
  champions: ChampionEntry[];
  model: {
    trained: boolean;
    model_name: string | null;
    version: string | null;
    trained_at: string | null;
    backtest: BacktestSummary | null;
  };
  warnings: string[];
}

export interface UpcomingEventsResponse {
  events: UpcomingEvent[];
  warnings: string[];
}

export interface ResolveMatch {
  event_id: string | null;
  name: string;
  date: string | null;
  hypothetical: boolean;
  note: string;
}

export interface ResolveResponse {
  matches: ResolveMatch[];
}

// ------------------------------------------------------------------------------------------------ prediction

export interface PredictRequest {
  event: string;
  date?: string;
  country?: string;
  event_type?: string;
  top_n?: number;
}

export interface Factor {
  label: string;
  detail: string;
  impact: number;
}

export interface Matchup {
  rank: number;
  fighter1: FighterSummary;
  fighter2: FighterSummary;
  probability: number;
  probability_range: [number, number] | null;
  division: string | null;
  is_title_fight: boolean;
  is_rematch: boolean;
  explanation: {
    summary: string;
    factors_up: Factor[];
    factors_down: Factor[];
    championship: string;
    availability: string;
  };
}

export interface FighterProbability {
  fighter: FighterSummary;
  probability: number;
  most_likely_opponents: { name: string; probability: number }[];
}

export interface PredictionResult {
  event: {
    event_id: string | null;
    name: string;
    date: string;
    date_estimated: boolean;
    location: string | null;
    country: string | null;
    event_type: string;
    hypothetical: boolean;
    notes: string[];
  };
  as_of: string;
  days_ahead: number;
  model: {
    name: string;
    version: string;
    trained_at: string;
    backtest_top1: number | null;
    backtest_top3: number | null;
  };
  announced_main_event: {
    fighter1: string;
    fighter2: string;
    source: string;
    model_rank: number | null;
    model_probability: number | null;
  } | null;
  matchups: Matchup[];
  other_probability: number;
  fighters: FighterProbability[];
  data_warnings: string[];
  disclaimer: string;
}

export interface PredictionHistoryResponse {
  predictions: {
    id: number;
    created_at: string;
    event_name: string;
    event_date: string;
    top_pair: string;
    top_prob: number;
    main_event_announced: boolean;
    outcome_pair: string | null;
    outcome_rank: number | null;
    outcome_prob: number | null;
  }[];
  summary: { n_scored: number; top1: number | null; top3: number | null };
}

// ------------------------------------------------------------------------------------------------ live accuracy

/** One accuracy metric: live hits + Bayesian estimate (backtest prior updated with live results). */
export interface AccuracyMetric {
  live_hits: number;
  live_rate: number | null;
  backtest_rate: number | null;
  /** Posterior mean (0..1). */
  estimate: number | null;
  /** 90% credible interval (0..1). */
  low: number | null;
  high: number | null;
}

export type AccuracyMetricKey = "top1" | "top3" | "top5" | "fighter_top5";

export interface AccuracyEvent {
  event_name: string;
  event_date: string;
  predicted_at: string;
  days_ahead: number | null;
  top_pick: string;
  top_pick_probability: number | null;
  actual: string | null;
  /** Rank the model gave the actual pairing; null = not in the logged top 50. */
  actual_rank: number | null;
  actual_probability: number | null;
  fighter_top5_hit: boolean | null;
  /** "announced" (scheduled card) or "actual" (event took place). */
  outcome_kind: string | null;
}

/** GET /api/accuracy (static: data/accuracy.json) - ufcpredictor/tracking.py live_accuracy(). */
export interface AccuracyResponse {
  n_scored_events: number;
  pending_events: number;
  metrics: Partial<Record<AccuracyMetricKey, AccuracyMetric>>;
  live_log_loss: number | null;
  events: AccuracyEvent[];
  backtest_model: string | null;
  backtest_generated_at: string | null;
  method: string;
  updated_at: string | null;
  /** Backtest hit rates at the primary horizon: all events, and events whose pairing was already public. */
  backtest_overall?: {
    horizon_days: number;
    all_events: { top1: number | null; top3: number | null; top5: number | null; n_events: number | null } | null;
    numbered?: { top1: number | null; top3: number | null; top5: number | null; n_events: number | null } | null;
    already_public: { top1: number | null; top3: number | null; top5: number | null; n_events: number | null } | null;
  } | null;
}

// ------------------------------------------------------------------------------------------------ future champions

/** Horizon in years as a string key of `p_within` ("1", "2", "3", "5", "7", "10"). */
export type ForecastHorizonKey = string;
export type ForecastGroup = "prospect" | "ranked" | "other";
export type ForecastOrigin = "dwcs" | "dwcs_winner" | "tuf_winner" | "tuf_finalist";

export interface ForecastFighter {
  fighter_id: string;
  name: string;
  division: string | null;
  nationality: string | null;
  age: number | null;
  ufc_record: string;
  ufc_fights: number;
  /** 0 = champion, null = unranked. */
  rank: number | null;
  elo: number | null;
  win_streak: number;
  group: ForecastGroup;
  origin: ForecastOrigin[];
  former_champion: boolean;
  /** P(wins a UFC title within N years), keyed by horizon. */
  p_within: Record<ForecastHorizonKey, number>;
  /** P(the title win happens in that calendar year), keyed by year. */
  p_by_year: Record<string, number>;
  most_likely_year: number | null;
  /** A scheduled title fight already booked for this fighter (null when none). */
  title_fight?: BookedTitleFight | null;
  /** How often fighters of this rank in this division got a title shot / won a title (ranked fighters only). */
  title_shot_rate?: TitleShotRate | null;
}

export interface TitleShotRate {
  /** Rank group, e.g. "#1" or "#6-10". */
  ranks: string;
  p_shot_6m: number;
  p_shot_12m: number;
  p_win_12m: number;
}

export interface BookedTitleFight {
  event: string;
  date: string;
  opponent: string;
  opponent_id: string;
  /** Vacant belt (no current champion in the division). */
  vacant: boolean;
  /** P(wins that fight): Elo, recalibrated on past title fights. */
  p_win: number;
}

export interface ForecastContender {
  fighter_id: string;
  name: string;
  title_fight?: BookedTitleFight | null;
  p_within: Record<ForecastHorizonKey, number>;
  most_likely_year: number | null;
  group: ForecastGroup;
}

export interface DivisionRace {
  division: string;
  current_champion: string | null;
  contenders: ForecastContender[];
}

export interface ForecastEvaluation {
  horizon_years: number;
  n_forecasts: number;
  n_snapshots: number;
  base_rate: number | null;
  auc: number | null;
  brier: number | null;
  mean_predicted: number | null;
  /** Share of the model's ten highest-rated fighters per snapshot year who won a title within the horizon. */
  top10_hit_rate: number | null;
  calibration: CalibrationBin[];
}

export interface ExcludedFighter {
  fighter_id: string;
  name: string;
  division: string | null;
  status: RosterStatusCode;
  status_label: string;
  status_date: string | null;
  /** 10-year probability the model would have given had the fighter still been on the roster. */
  p10_if_active: number;
}

/** GET /api/forecast/champions (static: data/forecast_champions.json). */
export interface ChampionForecastResponse {
  available: boolean;
  message?: string | null;
  generated_at?: string | null;
  as_of?: string | null;
  horizons: number[];
  years: number[];
  fighters: ForecastFighter[];
  prospects: ForecastFighter[];
  ranked: ForecastFighter[];
  division_races: DivisionRace[];
  current_champions: { fighter_id: string; name: string; division: string }[];
  evaluation: ForecastEvaluation[];
  /** Fighters left out because they are no longer on the UFC roster (highest would-be probability first). */
  excluded?: ExcludedFighter[];
  roster_as_of?: string | null;
  adjustments?: string | null;
  method?: string | null;
  caveat?: string | null;
}

// ------------------------------------------------------------------------------------------------ static snapshot

/** data/manifest.json written by ufcpredictor/export.py; its presence switches the UI to static mode. */
export interface StaticManifest {
  mode: "static";
  generated_at: string;
  predictions?: number;
  fighters?: number;
  warnings?: string[];
  note?: string | null;
}

export interface PredictionIndexEntry {
  key: string;
  /** /predictions/<slug> page (static site) */
  slug?: string;
  file: string;
  name: string;
  date: string | null;
  hypothetical: boolean;
}

/** data/predictions/index.json */
export interface PredictionIndex {
  events: PredictionIndexEntry[];
}

// ------------------------------------------------------------------------------------------------ fighters

export interface FightersResponse {
  fighters: FighterSummary[];
  warnings?: string[];
}

export interface FighterFight {
  date: string;
  event: string;
  event_id: string;
  opponent: string;
  opponent_id: string | null;
  result: FightResult;
  method: string | null;
  round: number | null;
  time: string | null;
  weight_class: string | null;
  is_main_event: boolean;
  is_title_bout: boolean;
  elo_before: number | null;
  elo_after: number | null;
}

export interface FighterStats {
  slpm: number | null;
  sapm: number | null;
  sig_acc: number | null;
  sig_def: number | null;
  td_avg: number | null;
  td_acc: number | null;
  td_def: number | null;
  sub_avg: number | null;
  kd_per_fight: number | null;
  finish_rate: number | null;
  ko_wins: number;
  sub_wins: number;
  dec_wins: number;
}

/** UFC medians of the career stats (fighters with >= min_fights UFC bouts), for context on profiles. */
export interface StatBenchmarks {
  median: Partial<Record<keyof FighterStats, number | null>>;
  n_fighters: number;
  min_fights: number;
}

export interface Reign {
  division: string;
  start: string;
  end: string | null;
  defenses: number;
  interim: boolean;
}

export interface FighterDetail {
  summary: FighterSummary;
  bio: {
    dob: string | null;
    height_in: number | null;
    reach_in: number | null;
    stance: string | null;
    nickname: string | null;
    nationality_source: string | null;
  };
  fights: FighterFight[];
  elo_history: { date: string; elo: number }[];
  rank_history: { date: string; division: string; rank: number }[];
  stats: FighterStats;
  stat_benchmarks?: StatBenchmarks | null;
  trend: { date: string; slpm: number | null; sapm: number | null; elo: number }[];
  headlining: {
    main_events: number;
    numbered_main_events: number;
    title_fights: number;
    title_fight_wins: number;
    title_defenses: number;
    reigns: Reign[];
  };
  pageviews: { month: string; views: number }[];
  warnings?: string[];
  /** Plain-language summary + next booked fight (written by the static export, seo.py). */
  seo?: { summary?: string; next_fight?: NextFight; path?: string };
  /** How often the fight-pick model got this fighter's fights right (tested since 2015 / live). */
  model_record?: { tested: { n: number; hits: number }; live: { n: number; hits: number } };
}

export interface NextFight {
  opponent: string; opponent_id: string | null; event: string; event_path: string; date: string | null;
  fight_path: string; pick: string; p_win: number;
}

/** data/pages/... - search-friendly event and fight pages (seo.py). */
export interface FaqItem { q: string; a: string }
export interface EventPageFight { slug: string; label: string; fighter1_id: string; fighter2_id: string; main: boolean }
export interface EventPageResult {
  fight: string; main: boolean; pick: string; p_win: number; method: string; round: number | null;
  actual_winner: string | null; actual_method: string | null; actual_round: number | null; outcome: string;
  method_hit: boolean | null; fighter1_id: string; fighter2_id: string;
  winner_id?: string | null; loser?: string | null; result_text?: string | null; weight_class?: string | null; title?: boolean;
  /** both versions' picks, scored (with_odds: null before the odds version existed); published: which one the pick above came
   *  from; line: whether the fight had a betting line (without one both versions make the same pick) */
  stats_only?: VariantResult; with_odds?: VariantResult | null; published?: "market" | "stats"; line?: boolean | null;
}
export interface VariantResult { pick: string; p_win: number; method: string; outcome: string | null; method_hit: boolean | null }
export interface ResultsSummary { scored: number; winner_hits: number; method_hits: number }
export interface ResultsHubFight {
  fight: string; main: boolean; actual_winner: string | null; actual_method: string | null; outcome: string; pick: string;
  method: string; method_hit: boolean | null; line?: boolean | null; stats_only?: VariantResult | null; with_odds?: VariantResult | null;
}
export interface ResultsHubEvent {
  slug: string; path: string; name: string; date: string; location: string | null; headline: string | null;
  /** the published picks' record; then both versions, and which one was published on this card */
  summary: ResultsSummary; summary_stats_only?: ResultsSummary | null; summary_with_odds?: ResultsSummary | null;
  odds_version?: boolean; published_version?: "market" | "stats"; fights?: ResultsHubFight[];
}
/** Which KnockoutCast version the site publishes now, and the live head-to-head behind it (versions.py). */
export interface VersionState {
  default: "market" | "stats"; since?: string | null; rule: string;
  live: { n: number; events: number; since: string | null; until: string | null;
    stats: { winner_hits: number; method_hits: number }; market: { winner_hits: number; method_hits: number } };
}
export interface PickChange { fight: string; first_pick: string; first_p: number; first_at: string; last_pick: string; last_p: number; last_at: string }
export interface PicksLock { locked_at: string; sha256: string; n: number }
export interface TierStat { tier: string; from: number; to: number; n: number; hits: number; rate: number | null }
export interface TrustPanel {
  tiers_definition: { tier: string; from: number; to: number }[];
  tested: { n: number; hits: number; rate: number | null; tiers: TierStat[]; brier?: number; years?: number[];
    calibration: { from: number; to: number; n: number; mean_confidence: number; win_accuracy: number }[] };
  baselines: { key: string; label: string; n: number; rate: number; model_rate: number; disagreements?: number; model_right_when_disagree?: number }[];
  live: { n: number; hits: number; rate: number | null; tiers: TierStat[]; events?: number; since?: string };
  model: { trained_at?: string; n_bouts?: number; version?: string };
  version?: VersionState;
  note: string;
}
export interface UpsetItem {
  bout_id: string; date: string; event: string; event_id: string; winner: string; winner_id: string; loser: string; loser_id: string;
  p_winner: number; method: string | null; round: number | null; weight_class: string | null; main_event: boolean; title: boolean;
}
export interface PredictableFighter { fighter_id: string; name: string; n: number; hits: number; rate: number; log_loss: number }
export interface EventPage {
  slug: string; path: string; status: "upcoming" | "hypothetical" | "past"; name: string; short_name: string;
  date: string | null; location?: string | null; event_id?: string; title: string; h1: string; intro: string; faq: FaqItem[];
  fights?: EventPageFight[]; others?: { slug: string; name: string; date: string | null }[];
  results?: EventPageResult[]; summary?: { scored: number; winner_hits: number; method_hits: number };
  summary_stats_only?: ResultsSummary | null; summary_with_odds?: ResultsSummary | null; odds_version?: boolean;
  published_version?: "market" | "stats";
  headline?: string | null; upsets?: { text: string; fight: string }[]; next?: { name: string; path: string }[];
  pick_changes?: PickChange[]; lock?: PicksLock | null; facts?: string[];
  start?: { first_bout_utc: string | null; main_card_utc: string | null; main_event_utc: string | null } | null;
  disagreements?: { fight: string; model_pick: string; p_win: number; favourite: string }[];
  favourites_known?: number;
  calendar?: { ics: string; google: string | null; timed: boolean } | null;
  bonuses?: BonusSection;
  vs_favourites?: { n: number; model: number; favourites: number; model_right_when_disagree: number;
    disagreements: { fight: string; model_pick: string; model_right: boolean; favourite_right: boolean }[] };
}
/** BonusCast picks of an upcoming card (seo.py bonus_section): lines shown verbatim after the model name. */
export interface BonusSection {
  model: string; intro: string;
  fotn: { fight: string; p: number; line: string }[];
  potn: { fight: string; p: number; line: string }[];
}
/** One fight's BonusCast chances (seo.py bonus_bout). */
export interface BonusBout { model: string; p_fotn: number; p_potn: number; line: string; reasons: string[] }
/** One fighter's UFC finishes by round (seo.py round_history_rows); counts keyed by method then round ("1".."5"). */
export interface RoundHistory {
  name: string; fighter_id?: string | null; fights: number;
  won: Record<string, Record<string, number>>; lost: Record<string, Record<string, number>>;
  dec_won: number; dec_lost: number; line: string;
}
export interface FightPage {
  slug: string; title: string; h1: string; intro: string; faq: FaqItem[]; description: string;
  bonus?: BonusBout;
  round_history?: RoundHistory[];
  event: { slug: string; name: string; short_name: string; date: string | null; location?: string | null; path: string };
  bout: BoutPick;
  /** /compare/<slug> stats comparison (seo_extra.py). */
  compare_path?: string;
}
export interface DreamSummary {
  winner: string; winner_year: number; p_win: number; p_a: number; winner_method: string; winner_round: number | null;
  top: { name: string; method: string; round: number | null; p: number }; p_decision: number; p_ko: number; p_sub: number;
}
export interface DreamFighter { id: string; name: string; year: number; record?: string | null }
export interface DreamFight {
  slug: string; path: string; label: string; title: string; h1: string; intro: string; faq: FaqItem[]; simulator: string;
  summary: DreamSummary; a: DreamFighter; b: DreamFighter; division: string; rounds: number; venue: string;
}
export interface DreamIndex { fights: { slug: string; label: string; summary: DreamSummary }[] }
export interface EventPagesIndex {
  upcoming: { slug: string; key: string; name: string; date: string | null; hypothetical: boolean }[];
  past: { slug: string; name: string; date: string | null; summary: { scored: number; winner_hits: number; method_hits: number } }[];
}

export interface DivisionsResponse {
  divisions: {
    division: string;
    champion: FighterSummary | null;
    interim: FighterSummary | null;
    ranked: FighterSummary[];
    source: string;
    as_of: string | null;
  }[];
}

// ------------------------------------------------------------------------------------------------ model performance

export interface CalibrationBin {
  p_mean: number;
  freq: number;
  count: number;
}

export interface CalibrationSeries {
  model: string;
  bins: CalibrationBin[];
  ece: number | null;
}

/** Metric values may be null when undefined for a slice (e.g. no fighter-level truth). */
export interface FightPickSummary {
  n_bouts: number;
  years: [number, number];
  winner_accuracy: number;
  elo_winner_accuracy: number;
  winner_log_loss: number;
  method_accuracy_given_winner: number;
  exact_outcome_accuracy: number;
  round_accuracy_finishes: number;
  debut_bouts?: number;
  debut_winner_accuracy?: number | null;
  share_decisions?: number;
}

export interface ModelPerformanceResponse {
  available: boolean;
  /** Fight-pick model backtest summary (winner / method / round). */
  fight_picks?: FightPickSummary | null;
  by_announcement?: { event_type: string; announced: boolean; horizon_days: number; model: string; n_events: number;
    top1: number | null; top3: number | null; top5: number | null; log_loss: number }[];
  primary_horizon?: number;
  numbered_model?: string;
  message: string | null;
  selected_model: string | null;
  generated_at: string | null;
  config: Record<string, unknown>;
  comparison: {
    model: string;
    top1: number | null;
    top3: number | null;
    top5: number | null;
    log_loss: number | null;
    brier: number | null;
    ece: number | null;
    fighter_top1: number | null;
    fighter_top5: number | null;
    n_events: number;
  }[];
  by_horizon: { model: string; horizon_days: number; top1: number | null; top3: number | null; top5: number | null; log_loss: number }[];
  by_era: { era: string; model: string; n_events: number; top1: number | null; top3: number | null; top5: number | null; log_loss: number }[];
  by_event_type: { event_type: string; model: string; n_events: number; top1: number | null; top3: number | null; top5?: number | null; log_loss: number }[];
  by_year: { year: number; model: string; n_events: number; top1: number | null; top3: number | null; log_loss: number }[];
  calibration: CalibrationSeries[];
  fighter_calibration: CalibrationSeries[];
  feature_importance: { feature: string; label: string; importance: number | null; method: string }[];
  factor_analysis: {
    feature: string;
    label: string;
    correlation: number | null;
    headliner_rate_top_decile: number | null;
    headliner_rate_bottom_decile: number | null;
  }[];
  candidate_recall: { horizon_days: number; pair_recall: number | null; fighter_recall: number }[];
  ablations: { name: string; description: string; top1: number | null; top3: number | null; log_loss: number }[];
  baselines_note: string;
}

// ------------------------------------------------------------------------------------------------ data sources / ops

export interface SourceStatus {
  source: string;
  description: string;
  role: string;
  status: string;
  last_attempt_at: string | null;
  last_success_at: string | null;
  last_error: string | null;
  records: number | null;
  data_as_of: string | null;
  notes: string | null;
  stale: boolean;
}

export interface SourcesResponse {
  sources: SourceStatus[];
}

export interface DataIssue {
  id: number;
  created_at: string;
  component: string;
  severity: string;
  code: string;
  message: string;
  details: Record<string, unknown> | null;
}

export interface DataIssuesResponse {
  issues: DataIssue[];
}

export interface NetworkCheck {
  url: string;
  host: string;
  dns: string;
  status?: number;
  ok: boolean;
  challenge?: boolean;
  error?: string;
  latency_ms: number;
}

export interface DiagnosticsResponse {
  network: NetworkCheck[];
  environment: {
    python: string;
    platform: string;
    packages: Record<string, string>;
    data_dir: string;
    debug: boolean;
  };
  database: { path: string; counts: Record<string, number>; size_bytes: number };
  recent_fetches: {
    source: string;
    url: string;
    started_at: string;
    status_code: number | null;
    outcome: string;
    error: string | null;
    duration_ms: number;
  }[];
}

export type JobKind = "update" | "train" | "backtest" | "full";
export type JobStatus = "queued" | "running" | "succeeded" | "failed";

export interface Job {
  id: number;
  kind: string;
  status: JobStatus;
  /** 0..1 (values > 1 are treated as percent by the UI) */
  progress: number;
  message: string;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
  traceback: string | null;
  log: string[];
}

export interface JobsResponse {
  jobs: Job[];
}

export interface LogsResponse {
  lines: string[];
}

// ------------------------------------------------------------------------------------------------ insights (section 6)

/** `definitions` may arrive as a {term: explanation} map, a list of strings, or a single string. */
export type Definitions = Record<string, string> | string[] | string | null | undefined;

export interface InsightsBase {
  definitions?: Definitions;
  note?: string | null;
  warnings?: string[];
  filters?: Record<string, unknown>;
}

export interface Highlight {
  label: string;
  subject: string;
  value: number | null;
  detail: string | null;
  metric: string | null;
}

export interface InsightsOverview extends InsightsBase {
  highlights: Highlight[];
  totals: Record<string, number | string | null>;
  date_range: { start: string | null; end: string | null } | null;
  method_split: { method: string; count: number; share: number | null }[];
  finish_rate: number | null;
}

export interface TopFighterRef {
  fighter_id?: string | null;
  name: string;
  elo?: number | null;
}

export interface CountryRow {
  country: string;
  fighters: number;
  ufc_bouts: number;
  wins: number;
  losses: number;
  win_rate: number | null;
  finish_rate: number | null;
  ko_rate: number | null;
  sub_rate: number | null;
  champions_ever: number;
  title_fight_wins: number;
  active_fighters: number;
  ranked_now: number;
  mean_elo_active: number | null;
  top_fighters: TopFighterRef[];
  score: number | null;
}

export interface InsightsCountries extends InsightsBase {
  countries: CountryRow[];
  unknown_nationality: number | null;
  /** Countries left out by the min-fighters filter. */
  excluded: { country: string; fighters: number }[];
}

export interface DivisionStatRow {
  division: string;
  bouts: number;
  ko_tko_rate: number | null;
  sub_rate: number | null;
  decision_rate: number | null;
  finish_rate: number | null;
  avg_fight_minutes: number | null;
  first_round_finish_rate: number | null;
  sig_strikes_landed_per_min: number | null;
  takedowns_per_15: number | null;
  title_bouts: number | null;
  current_champion: string | null;
  knockdowns_per_fight: number | null;
}

export interface InsightsDivisions extends InsightsBase {
  divisions: DivisionStatRow[];
  highlights: Highlight[];
}

export interface TrendRow {
  year: number;
  events: number | null;
  bouts: number | null;
  finish_rate: number | null;
  ko_rate: number | null;
  sub_rate: number | null;
  decision_rate: number | null;
  avg_fight_minutes: number | null;
  sig_strikes_per_min: number | null;
  international_share: number | null;
}

export interface InsightsTrends extends InsightsBase {
  years: TrendRow[];
}

export interface LeaderRow {
  rank: number;
  fighter_id: string | null;
  name: string;
  nationality: string | null;
  division: string | null;
  value: number | null;
  detail: string | null;
}

export interface InsightsLeaders extends InsightsBase {
  category: string;
  categories: string[];
  category_descriptions: Record<string, string>;
  leaders: LeaderRow[];
}

export interface InsightsMethods extends InsightsBase {
  methods: string[];
  rounds: string[];
  /** counts[methodIndex][roundIndex] */
  counts: number[][];
  finishes_by_round: { round: string; ko_tko: number | null; submissions: number | null; finishes: number; share_of_finishes: number | null; finish_hazard: number | null }[];
  finish_minute: { minute: string; finishes: number; share: number | null }[];
  unknown: number | null;
}

export interface UpsetRow {
  date: string | null;
  event: string | null;
  division: string | null;
  winner: string;
  winner_id: string | null;
  loser: string;
  loser_id: string | null;
  winner_prob: number | null;
  winner_elo: number | null;
  loser_elo: number | null;
  method: string | null;
  round: number | null;
  is_title_bout: boolean;
  is_main_event: boolean;
}

export interface InsightsUpsets extends InsightsBase {
  upsets: UpsetRow[];
  summary: { eligible_bouts: number | null; underdog_wins: number | null; underdog_win_rate: number | null } | null;
}

export const LEADER_CATEGORIES = [
  "wins",
  "ko_wins",
  "sub_wins",
  "title_fight_wins",
  "main_events",
  "fights",
  "win_streak",
  "elo_peak",
  "elo_current",
  "finish_rate",
  "sig_strikes_landed",
  "takedowns_landed",
  "knockdowns",
] as const;

// ------------------------------------------------------------------------------------------------ fight picks

export interface PickFighter {
  fighter_id: string | null;
  name: string;
  elo: number | null;
  ufc_fights: number;
  /** Pro record before the UFC debut (Wikipedia record table as of the debut), when known. */
  pre_ufc?: { record: string; finishes: number } | null;
}

export interface BoutPick {
  bout_order: number;
  is_main_event: boolean;
  weight_class: string | null;
  scheduled_rounds: number;
  title_fight: boolean;
  fighter1: PickFighter;
  fighter2: PickFighter;
  /** P(fighter 1 wins); fighter 2 = 1 - this (draws / no contests left out). */
  p_fighter1_wins: number;
  /** Why the model picked this winner: factors for and against, strongest first. */
  why?: { summary: string; factors_for: Factor[]; factors_against: Factor[] } | null;
  /** Which KnockoutCast version the top-level fields are ("market" = with betting odds). */
  variant?: "market" | "stats";
  /** The version the site publishes by default (a fight without a betting line is stats only either way). */
  default_version?: "market" | "stats";
  /** The stats-only prediction (always present once the model has both variants). */
  stats_only?: Pick<BoutPick, "p_fighter1_wins" | "pick" | "outcomes" | "p_decision" | "p_ko" | "p_sub" | "finish_by_round" | "why">;
  /** The prediction with betting odds (null without a betting line). */
  with_odds?: Pick<BoutPick, "p_fighter1_wins" | "pick" | "outcomes" | "p_decision" | "p_ko" | "p_sub" | "finish_by_round" | "why"> | null;
  /** Who the betting favourite is (never odds or bookmakers). */
  market?: { available: boolean; favourite: string | null };
  pick: {
    winner: string;
    winner_id: string | null;
    p_win: number;
    method: string;
    /** P(the pick wins by this method). */
    p_method: number;
    p_method_given_win: number;
    round: { round: number; p_given_method: number } | null;
  };
  outcomes: Record<string, number>;
  p_decision: number;
  p_ko: number;
  p_sub: number;
  /** P(the bout ends inside the distance in that round), either fighter. */
  finish_by_round: Record<string, number>;
  debut: string[];
}

export interface FightPicksEvaluation {
  available: boolean;
  n_bouts?: number;
  years?: number[];
  winner_accuracy?: number;
  elo_winner_accuracy?: number;
  exact_outcome_accuracy?: number;
  method_accuracy_given_winner?: number;
  round_accuracy_finishes?: number | null;
  share_decisions?: number;
  confidence_buckets?: { from: number; to: number; n: number; mean_confidence: number; win_accuracy: number }[];
}

export interface FightPicksResponse {
  available: boolean;
  message?: string;
  event?: { event_id: string | null; name: string; date: string };
  bouts?: BoutPick[];
  model?: { trained_at: string; n_bouts: number; data_until: string };
  evaluation?: FightPicksEvaluation | null;
  disclaimer?: string;
  method?: string;
  variants?: { default: "market" | "stats"; market_name: string; stats_name: string; with_line: number } & Partial<Omit<VersionState, "default">>;
  /** Backtest of the with-betting-odds variant (``evaluation`` is the stats-only one). */
  evaluation_market?: FightPicksEvaluation | null;
}

// ------------------------------------------------------------------------------------------------ live record

export interface LivePick {
  made_at: string;
  days_ahead: number;
  winner: string;
  p_win: number;
  method: string;
  p_method: number;
  round: number | null;
  status: string | null;
  actual_winner_id: string | null;
  actual_method: string | null;
  actual_round: number | null;
  winner_hit: number | null;
  method_hit: number | null;
  round_hit: number | null;
  fighter1: string;
  fighter2: string;
}

export interface PickSummary {
  n: number;
  winner_hits: number;
  method_hits: number;
  round_hits: number;
  winner_rate: number | null;
  method_rate: number | null;
  round_rate_when_method_right: number | null;
}

export interface CalledIt {
  event_name: string;
  event_date: string;
  main_event: string;
  best_rank: number;
  rank_at_last_prediction: number;
  probability: number | null;
  called_on: string;
  days_before_event: number;
  first_pick: LivePick | null;
  last_pick: LivePick | null;
  perfect_call: boolean;
  perfect_with_round: boolean;
}

export interface LiveRecordResponse {
  generated_at: string;
  fight_picks: {
    all: PickSummary;
    main_events: PickSummary;
    pending_events: number;
    recent_events: { event_name: string; event_date: string; bouts: LivePick[]; summary: { n: number; winner_hits: number; method_hits: number } }[];
  };
  called_it: CalledIt[];
  perfect_calls: number;
  /** MatchCast: next fights it named as #1 at least 60 days before they were announced. */
  nextfight_calls?: { fighter: string; fighter_id: string; opponent: string; opponent_id: string; predicted_at: string;
    announced_at: string; days_early: number; rank: number; p: number; event: string | null; event_date: string | null }[];
  nextfight_calls_count?: number;
  definitions: Record<string, string>;
  disclaimer: string;
}

// ------------------------------------------------------------------------------------------------ chart builder

export interface ChartField {
  key: string;
  label: string;
  type: "number" | "category";
  fmt: "int" | "dec1" | "dec2" | "pct" | "year";
  group: string;
  description: string;
  unit?: string;
  /** Natural order of a category's values (time windows, card slots...). */
  order?: string[];
}

export interface ChartDataset {
  dataset: string;
  label: string;
  description: string;
  n: number;
  label_key: string;
  fields: ChartField[];
  columns: Record<string, (number | string | null)[]>;
  notes: string[];
  generated_at?: string;
}

// ------------------------------------------------------------------------------------------------ fight simulator

export interface SimVenue {
  label: string;
  city: string;
  country: string | null;
  region: string | null;
  altitude_m: number;
  apex: number;
  events: number | null;
}

export interface SimSnapshot {
  year: number;
  as_of: string;
  record: string;
  weight_class: string | null;
  side: (number | null)[];
}

export interface SimFighter {
  id: string;
  name: string;
  nationality: string | null;
  region: string | null;
  snapshots: SimSnapshot[];
}

export interface SimIndexEntry {
  id: string;
  name: string;
  years: number[];
  division: string | null;
}

// ------------------------------------------------------------------------------------------------ schedule / compare / rankings / next fight
export interface ScheduleEvent {
  slug: string; name: string; date: string; location: string | null; main_event: string | null; n_fights: number;
  start: { first_bout_utc: string | null; main_card_utc: string | null } | null; event_type?: string | null;
}
export interface CompareRow { label: string; a: string; b: string; edge: "a" | "b" | null }
export interface ComparePage {
  slug: string; path: string; a: { id: string; name: string; path: string }; b: { id: string; name: string; path: string };
  rows: CompareRow[]; intro: string; edges: { a: number; b: number }; fight_path: string; event: string; event_path: string; date: string;
}
export interface RankingRow { elo_rank: number; fighter_id: string; name: string; path: string; elo: number; official: string; gap: number | null; record: string | null; streak: number }
export interface RankingsDivision { division: string; slug: string; intro: string; notes: string[]; rows: RankingRow[]; n_fighters: number }
export interface NextFightCandidate {
  opponent_id: string; name: string; division?: string | null; rank?: number | null; ufc_record?: string | null; p: number; summary?: string;
  factors_for?: { label: string; detail: string }[]; factors_against?: { label: string; detail: string }[];
}
export interface NextFightPage {
  fighter: { fighter_id: string; name: string; division?: string | null; rank?: number | null; ufc_record?: string | null };
  booked: { opponent: string; opponent_id: string | null; event: string; event_path: string | null; date: string | null;
    fight_path?: string | null; pick?: string | null; p_win?: number | null; method?: string | null } | null;
  /** booked fights: both fighters' division, rank, UFC record and last fight (seo_extra.next_fight) */
  tape?: { fighter_id: string | null; name: string; division?: string | null; rank?: number | null; ufc_record?: string | null; last_fight?: string | null }[];
  as_of: string; model: { name: string; label: string }; candidates: NextFightCandidate[]; p_other: number;
  evaluation?: { top1: number; top3: number; top5: number; n: number; horizon_days: number } | null; disclaimer?: string;
}
export interface NextFightIndex {
  model: { name: string; label: string }; as_of: string; evaluation?: NextFightPage["evaluation"];
  fighters: { fighter_id: string; name: string; division: string | null; rank: number | null; booked: boolean; top: { opponent_id: string; name: string; p: number } | null }[];
}
