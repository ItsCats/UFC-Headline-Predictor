/**
 * Normalisers for /api/insights/* payloads.
 *
 * docs/CONTRACTS.md section 6 describes these responses in prose ("per nationality: fighters, ufc_bouts, ...")
 * rather than as exact JSON, so the backend may name a few keys slightly differently. Each normaliser maps
 * the raw payload onto the strict types in `types.ts`, accepting a short list of aliases per field. Unknown or
 * missing values become `null` - nothing is invented.
 */
import type {
  CountryRow,
  Definitions,
  DivisionStatRow,
  Highlight,
  InsightsBase,
  InsightsCountries,
  InsightsDivisions,
  InsightsLeaders,
  InsightsMethods,
  InsightsOverview,
  InsightsTrends,
  InsightsUpsets,
  LeaderRow,
  TopFighterRef,
  TrendRow,
  UpsetRow,
} from "./types";
import { LEADER_CATEGORIES } from "./types";

type Raw = Record<string, unknown>;

const isObj = (x: unknown): x is Raw => typeof x === "object" && x !== null && !Array.isArray(x);

/** First present (non-undefined) value among the given keys. */
function pick(row: Raw, keys: string[]): unknown {
  for (const k of keys) {
    if (k in row && row[k] !== undefined) return row[k];
  }
  return undefined;
}

function num(row: Raw, keys: string[]): number | null {
  const v = pick(row, keys);
  if (v === null || v === undefined || v === "") return null;
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : null;
}

function int0(row: Raw, keys: string[]): number {
  return num(row, keys) ?? 0;
}

function str(row: Raw, keys: string[]): string | null {
  const v = pick(row, keys);
  if (v === null || v === undefined) return null;
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  if (isObj(v)) {
    const n = pick(v, ["name", "fighter_name", "label"]);
    return typeof n === "string" ? n : null;
  }
  return null;
}

/** Find the row list: the first matching key that holds an array of objects. */
function rows(payload: Raw, keys: string[]): Raw[] {
  for (const k of keys) {
    const v = payload[k];
    if (Array.isArray(v)) return v.filter(isObj);
  }
  return [];
}

function base(payload: Raw): InsightsBase {
  const warnings = Array.isArray(payload.warnings) ? payload.warnings.map(String) : [];
  const note = typeof payload.note === "string" ? payload.note : null;
  return {
    definitions: payload.definitions as Definitions,
    note,
    warnings,
    filters: isObj(payload.filters) ? payload.filters : undefined,
  };
}

/**
 * Rates are expected as fractions 0..1. If an entire column is clearly on a 0..100 scale (some value > 1.5),
 * convert it, so either convention renders correctly.
 */
function fractionise<T extends object>(list: T[], keys: (keyof T)[]): T[] {
  for (const k of keys) {
    const vals = list.map((r) => r[k]).filter((v): v is T[keyof T] & number => typeof v === "number");
    if (vals.length && vals.some((v) => v > 1.5) && vals.every((v) => v <= 100)) {
      for (const r of list) {
        const v = r[k];
        if (typeof v === "number") (r as Record<keyof T, unknown>)[k] = v / 100;
      }
    }
  }
  return list;
}

function asPayload(raw: unknown): Raw {
  return isObj(raw) ? raw : {};
}

function highlights(v: unknown): Highlight[] {
  if (!Array.isArray(v)) return [];
  return v.filter(isObj).map((h) => ({
    label: str(h, ["label", "title"]) ?? "",
    subject: str(h, ["subject", "division", "country", "name"]) ?? "—",
    value: num(h, ["value"]),
    detail: str(h, ["detail"]),
    metric: str(h, ["metric", "key"]),
  }));
}

// ------------------------------------------------------------------------------------------------ overview

export function normalizeOverview(raw: unknown): InsightsOverview {
  const p = asPayload(raw);
  const totalsRaw = isObj(p.totals) ? p.totals : p;
  const totals: Record<string, number | string | null> = {};
  for (const [k, v] of Object.entries(totalsRaw)) {
    if (typeof v === "number" || typeof v === "string") totals[k] = v;
  }
  for (const k of ["definitions", "note", "finish_rate"]) delete totals[k];
  const dr = isObj(p.date_range) ? p.date_range : null;
  const msRaw = pick(p, ["method_split", "methods", "method_counts"]);
  let method_split: InsightsOverview["method_split"] = [];
  if (Array.isArray(msRaw)) {
    method_split = msRaw.filter(isObj).map((r) => ({
      method: str(r, ["label", "method", "name"]) ?? "Unknown",
      count: int0(r, ["count", "n", "bouts"]),
      share: num(r, ["share", "rate", "pct"]),
    }));
  } else if (isObj(msRaw)) {
    const entries = Object.entries(msRaw).filter(([, v]) => typeof v === "number" || isObj(v));
    method_split = entries.map(([method, v]) =>
      typeof v === "number" ? { method, count: v, share: null } : { method, count: int0(v as Raw, ["count", "n"]), share: num(v as Raw, ["share", "rate"]) },
    );
  }
  const total = method_split.reduce((a, b) => a + b.count, 0);
  if (total > 0) method_split = method_split.map((m) => ({ ...m, share: m.share ?? m.count / total }));
  return {
    ...base(p),
    highlights: highlights(p.highlights),
    totals,
    date_range: dr ? { start: str(dr, ["start", "min", "from", "first"]), end: str(dr, ["end", "max", "to", "last"]) } : null,
    method_split,
    finish_rate: num(p, ["finish_rate"]) ?? (isObj(p.totals) ? num(p.totals, ["finish_rate"]) : null),
  };
}

// ------------------------------------------------------------------------------------------------ countries

function topFighters(v: unknown): TopFighterRef[] {
  if (!Array.isArray(v)) return [];
  return v
    .map((x): TopFighterRef | null => {
      if (typeof x === "string") return { name: x };
      if (isObj(x)) {
        const name = str(x, ["name", "fighter", "fighter_name"]);
        if (!name) return null;
        return { name, fighter_id: str(x, ["fighter_id", "id"]), elo: num(x, ["elo", "elo_current", "rating"]) };
      }
      return null;
    })
    .filter((x): x is TopFighterRef => x !== null);
}

export function normalizeCountries(raw: unknown): InsightsCountries {
  const p = asPayload(raw);
  const list: CountryRow[] = rows(p, ["countries", "rows", "items", "data"]).map((r) => ({
    country: str(r, ["country", "nationality", "name"]) ?? "Unknown",
    fighters: int0(r, ["fighters", "n_fighters", "fighter_count"]),
    ufc_bouts: int0(r, ["ufc_bouts", "bouts", "fights"]),
    wins: int0(r, ["wins"]),
    losses: int0(r, ["losses"]),
    win_rate: num(r, ["win_rate", "win_pct"]),
    finish_rate: num(r, ["finish_rate"]),
    ko_rate: num(r, ["ko_rate", "ko_tko_rate"]),
    sub_rate: num(r, ["sub_rate", "submission_rate"]),
    champions_ever: int0(r, ["champions_ever", "champions"]),
    title_fight_wins: int0(r, ["title_fight_wins", "title_wins"]),
    active_fighters: int0(r, ["active_fighters", "active"]),
    ranked_now: int0(r, ["ranked_now", "ranked", "currently_ranked"]),
    mean_elo_active: num(r, ["mean_elo_active", "avg_elo_active", "mean_elo"]),
    top_fighters: topFighters(pick(r, ["top_fighters", "top"])),
    score: num(r, ["score", "best_fighters_score", "top5_mean_elo"]),
  }));
  fractionise(list, ["win_rate", "finish_rate", "ko_rate", "sub_rate"]);
  const unk = pick(p, ["unknown_nationality", "unknown_nationality_count", "unknown", "unknown_fighters"]);
  const exRaw = pick(p, ["excluded"]);
  const exList = Array.isArray(exRaw) ? exRaw : isObj(exRaw) && Array.isArray(exRaw.countries) ? exRaw.countries : [];
  return {
    ...base(p),
    countries: list,
    unknown_nationality: typeof unk === "number" ? unk : isObj(unk) ? num(unk, ["fighters", "count"]) : null,
    excluded: exList.filter(isObj).map((e) => ({ country: str(e, ["country"]) ?? "?", fighters: int0(e, ["fighters"]) })),
  };
}

// ------------------------------------------------------------------------------------------------ divisions

export function normalizeDivisions(raw: unknown): InsightsDivisions {
  const p = asPayload(raw);
  const list: DivisionStatRow[] = rows(p, ["divisions", "rows", "items", "data"]).map((r) => ({
    division: str(r, ["division", "weight_class", "name"]) ?? "Unknown",
    bouts: int0(r, ["bouts", "n_bouts", "fights"]),
    ko_tko_rate: num(r, ["ko_tko_rate", "ko_rate"]),
    sub_rate: num(r, ["sub_rate", "submission_rate"]),
    decision_rate: num(r, ["decision_rate", "dec_rate"]),
    finish_rate: num(r, ["finish_rate"]),
    avg_fight_minutes: num(r, ["avg_fight_minutes", "avg_minutes", "mean_fight_minutes"]),
    first_round_finish_rate: num(r, ["first_round_finish_rate", "r1_finish_rate"]),
    sig_strikes_landed_per_min: num(r, ["sig_strikes_landed_per_min", "sig_str_per_min", "sig_strikes_per_min"]),
    takedowns_per_15: num(r, ["takedowns_per_15", "td_per_15", "takedowns_per_15_min"]),
    title_bouts: num(r, ["title_bouts", "title_fights"]),
    current_champion: str(r, ["current_champion", "champion"]),
    knockdowns_per_fight: num(r, ["knockdowns_per_fight", "kd_per_fight", "knockdowns_per_bout"]),
  }));
  fractionise(list, ["ko_tko_rate", "sub_rate", "decision_rate", "finish_rate", "first_round_finish_rate"]);
  return { ...base(p), divisions: list, highlights: highlights(p.highlights) };
}

// ------------------------------------------------------------------------------------------------ trends

export function normalizeTrends(raw: unknown): InsightsTrends {
  const p = asPayload(raw);
  const list: TrendRow[] = rows(p, ["years", "trends", "rows", "items", "data"])
    .map((r) => ({
      year: int0(r, ["year"]),
      events: num(r, ["events", "n_events"]),
      bouts: num(r, ["bouts", "n_bouts"]),
      finish_rate: num(r, ["finish_rate"]),
      ko_rate: num(r, ["ko_rate", "ko_tko_rate"]),
      sub_rate: num(r, ["sub_rate", "submission_rate"]),
      decision_rate: num(r, ["decision_rate", "dec_rate"]),
      avg_fight_minutes: num(r, ["avg_fight_minutes", "avg_minutes"]),
      sig_strikes_per_min: num(r, ["sig_strikes_per_min", "sig_str_per_min", "sig_strikes_landed_per_min"]),
      international_share: num(r, [
        "international_share",
        "share_outside_usa",
        "share_events_outside_usa",
        "events_outside_usa_share",
        "intl_share",
        "non_us_share",
      ]),
    }))
    .filter((r) => r.year > 0)
    .sort((a, b) => a.year - b.year);
  fractionise(list, ["finish_rate", "ko_rate", "sub_rate", "decision_rate", "international_share"]);
  return { ...base(p), years: list };
}

// ------------------------------------------------------------------------------------------------ leaders

export function normalizeLeaders(raw: unknown, requested: string): InsightsLeaders {
  const p = asPayload(raw);
  const list: LeaderRow[] = rows(p, ["leaders", "rows", "items", "data"]).map((r, i) => ({
    rank: num(r, ["rank"]) ?? i + 1,
    fighter_id: str(r, ["fighter_id", "id"]),
    name: str(r, ["name", "fighter", "fighter_name"]) ?? "Unknown",
    nationality: str(r, ["nationality", "country"]),
    division: str(r, ["division", "weight_class"]),
    value: num(r, ["value", requested, "count", "score"]),
    detail: str(r, ["detail", "details", "note", "extra"]),
  }));
  const cats = Array.isArray(p.categories) ? p.categories.map(String) : [...LEADER_CATEGORIES];
  const descRaw = pick(p, ["category_descriptions"]);
  const category_descriptions: Record<string, string> = {};
  if (isObj(descRaw)) for (const [k, v] of Object.entries(descRaw)) if (typeof v === "string") category_descriptions[k] = v;
  return { ...base(p), category: str(p, ["category"]) ?? requested, categories: cats, category_descriptions, leaders: list };
}

// ------------------------------------------------------------------------------------------------ methods x round

export function normalizeMethods(raw: unknown): InsightsMethods {
  const p = asPayload(raw);
  const out: InsightsMethods = {
    ...base(p),
    methods: [],
    rounds: [],
    counts: [],
    finishes_by_round: rows(p, ["finishes_by_round"]).map((r) => ({
      round: str(r, ["round"]) ?? "?",
      ko_tko: num(r, ["ko_tko"]),
      submissions: num(r, ["submissions"]),
      finishes: int0(r, ["finishes"]),
      share_of_finishes: num(r, ["share_of_finishes"]),
      finish_hazard: num(r, ["finish_hazard"]),
    })),
    finish_minute: rows(p, ["finish_minute"]).map((r) => ({ minute: str(r, ["minute"]) ?? "?", finishes: int0(r, ["finishes"]), share: num(r, ["share"]) })),
    unknown: num(p, ["unknown"]),
  };
  const labels = pick(p, ["method_labels"]);
  const methods = pick(p, ["methods", "row_labels"]);
  const rounds = pick(p, ["rounds", "col_labels", "columns"]);
  const matrix = pick(p, ["matrix", "counts", "values"]);

  // Shape A: {methods: [...], rounds: [...], matrix: [[...]]}
  if (Array.isArray(methods) && Array.isArray(rounds) && Array.isArray(matrix) && matrix.every(Array.isArray)) {
    out.methods = Array.isArray(labels) && labels.length === methods.length ? labels.map(String) : methods.map(String);
    out.rounds = rounds.map(String);
    out.counts = (matrix as unknown[][]).map((row) => row.map((v) => (typeof v === "number" ? v : Number(v) || 0)));
    return out;
  }
  // Shape B: {matrix: {method: {round: count}}}
  if (isObj(matrix)) {
    const ms = Object.keys(matrix);
    const rs = new Set<string>();
    for (const m of ms) if (isObj(matrix[m])) Object.keys(matrix[m] as Raw).forEach((r) => rs.add(r));
    out.methods = ms;
    out.rounds = [...rs].sort((a, b) => Number(a) - Number(b) || a.localeCompare(b));
    out.counts = ms.map((m) => out.rounds.map((r) => Number((matrix[m] as Raw)?.[r] ?? 0) || 0));
    return out;
  }
  // Shape C: long format [{method, round, count}]
  const long = rows(p, ["cells", "rows", "data", "items"]);
  if (long.length) {
    const ms: string[] = [];
    const rs: string[] = [];
    for (const r of long) {
      const m = str(r, ["method"]) ?? "Unknown";
      const rd = str(r, ["round"]) ?? "?";
      if (!ms.includes(m)) ms.push(m);
      if (!rs.includes(rd)) rs.push(rd);
    }
    rs.sort((a, b) => Number(a) - Number(b) || a.localeCompare(b));
    out.methods = ms;
    out.rounds = rs;
    out.counts = ms.map(() => rs.map(() => 0));
    for (const r of long) {
      const mi = ms.indexOf(str(r, ["method"]) ?? "Unknown");
      const ri = rs.indexOf(str(r, ["round"]) ?? "?");
      out.counts[mi][ri] += int0(r, ["count", "n", "bouts"]);
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ upsets

export function normalizeUpsets(raw: unknown): InsightsUpsets {
  const p = asPayload(raw);
  const list: UpsetRow[] = rows(p, ["upsets", "rows", "items", "data"]).map((r) => ({
    date: str(r, ["date", "event_date"]),
    event: str(r, ["event", "event_name"]),
    division: str(r, ["division", "weight_class"]),
    winner: str(r, ["winner", "winner_name"]) ?? "Unknown",
    winner_id: str(r, ["winner_id"]),
    loser: str(r, ["loser", "loser_name"]) ?? "Unknown",
    loser_id: str(r, ["loser_id"]),
    winner_prob: num(r, ["winner_prob", "winner_win_prob", "pre_fight_win_prob", "p_winner", "win_prob"]),
    winner_elo: num(r, ["winner_elo", "winner_elo_before", "elo_winner"]),
    loser_elo: num(r, ["loser_elo", "loser_elo_before", "elo_loser"]),
    method: str(r, ["method"]),
    round: num(r, ["round"]),
    is_title_bout: pick(r, ["is_title_bout"]) === true,
    is_main_event: pick(r, ["is_main_event"]) === true,
  }));
  fractionise(list, ["winner_prob"]);
  const sm = isObj(p.summary) ? p.summary : null;
  return {
    ...base(p),
    upsets: list,
    summary: sm ? { eligible_bouts: num(sm, ["eligible_bouts"]), underdog_wins: num(sm, ["underdog_wins"]), underdog_win_rate: num(sm, ["underdog_win_rate"]) } : null,
  };
}
