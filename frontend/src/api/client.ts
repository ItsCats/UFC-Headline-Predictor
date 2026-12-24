/**
 * Typed client for the UFC Headline Predictor HTTP API (docs/CONTRACTS.md section 7).
 *
 * Every call resolves to the typed payload or rejects with an {@link ApiError} that carries the backend's
 * `{error: {type, component, message, hint, details, traceback}}` body - or a synthesised one describing the
 * client-side failure (network down, non-JSON response, ...), so the UI can always show component + message + hint.
 *
 * Two data modes:
 *  - live (default): requests go to the FastAPI backend under /api.
 *  - static ("online snapshot"): when /data/manifest.json exists with `mode: "static"` (written by
 *    ufcpredictor/export.py for Netlify hosting), every request is answered from the exported JSON files under
 *    /data instead. The URL -> file mapping lives in {@link staticRequest} and mirrors export.py, so pages call the
 *    same `api.*` functions in both modes.
 */
import type { SimModel } from "../lib/simModel";
import type {
  ComparePage,
  NextFightIndex,
  NextFightPage,
  RankingsDivision,
  ScheduleEvent,
  ResultsHubEvent, VersionState,
  PredictableFighter,
  TrustPanel,
  UpsetItem,
  DreamFight,
  DreamIndex,
  EventPage,
  EventPagesIndex,
  FightPage,
  ChartDataset,
  SimFighter,
  SimIndexEntry,
  SimVenue,
  AccuracyResponse,
  ApiErrorBody,
  ChampionForecastResponse,
  FightPicksResponse,
  LiveRecordResponse,
  DashboardResponse,
  DataIssuesResponse,
  DiagnosticsResponse,
  DivisionsResponse,
  FighterDetail,
  FightersResponse,
  HealthResponse,
  Job,
  JobKind,
  JobsResponse,
  LogsResponse,
  ModelPerformanceResponse,
  PredictionHistoryResponse,
  PredictionIndex,
  PredictionIndexEntry,
  PredictionResult,
  PredictRequest,
  ResolveResponse,
  SourcesResponse,
  StaticManifest,
  UpcomingEventsResponse,
} from "./types";

import { guardAccuracy, guardChampionForecast, guardDashboard, guardFighter, guardPerformance, guardPrediction } from "./guards";

const API_BASE = "/api";

/** Error raised for any failed API call. Mirrors the backend error body. */
export class ApiError extends Error {
  readonly status: number;
  readonly type: string;
  readonly component: string;
  readonly hint: string | null;
  readonly details: unknown;
  readonly traceback: string | null;
  readonly path: string;

  constructor(opts: {
    status: number;
    type: string;
    component: string;
    message: string;
    hint?: string | null;
    details?: unknown;
    traceback?: string | null;
    path: string;
  }) {
    super(opts.message);
    this.name = "ApiError";
    this.status = opts.status;
    this.type = opts.type;
    this.component = opts.component;
    this.hint = opts.hint ?? null;
    this.details = opts.details ?? null;
    this.traceback = opts.traceback ?? null;
    this.path = opts.path;
  }
}

/** Convert anything thrown into an ApiError so error components have one shape to render. */
export function toApiError(err: unknown, path = ""): ApiError {
  if (err instanceof ApiError) return err;
  const message = err instanceof Error ? err.message : String(err);
  return new ApiError({
    status: 0,
    type: err instanceof Error ? err.name : "Error",
    component: "frontend",
    message,
    hint: "Unexpected error in the web UI. Reload the page; if it persists, check the browser console.",
    path,
  });
}

function isErrorBody(x: unknown): x is ApiErrorBody {
  return (
    typeof x === "object" &&
    x !== null &&
    "error" in x &&
    typeof (x as { error: unknown }).error === "object" &&
    (x as { error: unknown }).error !== null
  );
}

type Query = Record<string, string | number | boolean | null | undefined>;

function buildUrl(path: string, query?: Query): string {
  const url = `${API_BASE}${path}`;
  if (!query) return url;
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v === undefined || v === null || v === "") continue;
    params.set(k, String(v));
  }
  const qs = params.toString();
  return qs ? `${url}?${qs}` : url;
}

/** Low-level request helper. Exported for tests / ad-hoc calls; prefer the typed `api.*` functions. */
export async function request<T>(
  method: "GET" | "POST",
  path: string,
  opts: { query?: Query; body?: unknown; signal?: AbortSignal } = {},
): Promise<T> {
  await initDataMode();
  if (manifest) return staticRequest<T>(method, path, opts);
  const url = buildUrl(path, opts.query);
  let resp: Response;
  try {
    resp = await fetch(url, {
      method,
      headers: opts.body !== undefined ? { "Content-Type": "application/json", Accept: "application/json" } : { Accept: "application/json" },
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: opts.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError({
      status: 0,
      type: "NetworkError",
      component: "frontend/api-client",
      message: `Could not reach the backend API (${method} ${url}): ${err instanceof Error ? err.message : String(err)}`,
      hint: "Make sure the FastAPI backend is running (default http://127.0.0.1:8000) and reload the page.",
      path: url,
    });
  }

  const text = await resp.text();
  let data: unknown = undefined;
  if (text.length > 0) {
    try {
      data = JSON.parse(text);
    } catch {
      data = undefined;
    }
  }

  if (!resp.ok) {
    if (isErrorBody(data)) {
      const e = data.error;
      throw new ApiError({
        status: resp.status,
        type: e.type || `HTTP ${resp.status}`,
        component: e.component || "api",
        message: e.message || `HTTP ${resp.status} ${resp.statusText}`,
        hint: e.hint,
        details: e.details,
        traceback: e.traceback ?? null,
        path: url,
      });
    }
    throw new ApiError({
      status: resp.status,
      type: `HTTP ${resp.status}`,
      component: "api",
      message: `${method} ${url} failed with HTTP ${resp.status} ${resp.statusText}`.trim(),
      hint:
        resp.status === 404
          ? "This API route does not exist on the running backend - is the backend up to date?"
          : resp.status >= 500
            ? "The backend hit an internal error. See Data Sources -> Debug log for details."
            : null,
      details: text.slice(0, 2000) || null,
      path: url,
    });
  }

  if (data === undefined) {
    const looksHtml = /^\s*</.test(text);
    throw new ApiError({
      status: resp.status,
      type: "InvalidResponse",
      component: "frontend/api-client",
      message: looksHtml
        ? `${method} ${url} returned an HTML page instead of JSON.`
        : `${method} ${url} returned a response that is not valid JSON.`,
      hint: looksHtml
        ? "The API backend is probably not running (the request was answered by a static file server). Start the FastAPI backend and reload."
        : "Check the backend log for this request.",
      details: text.slice(0, 500),
      path: url,
    });
  }
  return data as T;
}

// ================================================================================================ static mode

/** Shown wherever a feature is not part of the website (it only exists in the operator's local backend). */
export const NOT_ON_SITE = "This isn't available on the website.";
const STATIC_COMPONENT = "frontend/static-snapshot";

let manifest: StaticManifest | null = null;
let modePromise: Promise<StaticManifest | null> | null = null;

async function detectStaticMode(): Promise<StaticManifest | null> {
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), 6000);
  try {
    const resp = await fetch("/data/manifest.json", { headers: { Accept: "application/json" }, cache: "no-cache", signal: ctrl.signal });
    if (resp.status !== 200) return null;
    const text = await resp.text();
    // the FastAPI backend and SPA fallbacks answer unknown paths with index.html - that means "live mode"
    if (/^\s*</.test(text)) return null;
    const data: unknown = JSON.parse(text);
    if (typeof data === "object" && data !== null && (data as { mode?: unknown }).mode === "static") {
      manifest = data as StaticManifest;
      return manifest;
    }
  } catch {
    /* no manifest (or unreadable): live API mode */
  } finally {
    window.clearTimeout(timer);
  }
  return null;
}

/**
 * Decide the data mode once per page load: fetch /data/manifest.json and switch to static mode when it is a
 * static-export manifest. Safe to call repeatedly; every request awaits it.
 */
export function initDataMode(): Promise<StaticManifest | null> {
  if (!modePromise) modePromise = detectStaticMode();
  return modePromise;
}

/** True once the static manifest has been detected (always resolved before the app renders). */
export const isStaticMode = (): boolean => manifest !== null;
export const getManifest = (): StaticManifest | null => manifest;

/** File-system/URL-safe key - mirrors `safe_name` in ufcpredictor/export.py. */
export function safeName(s: string): string {
  return s.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 120) || "x";
}

/** Lower-case, accent-free, punctuation-collapsed text for forgiving name matching. */
export function foldText(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

const staticCache = new Map<string, Promise<unknown>>();

function notInSnapshot(url: string, what: string): ApiError {
  return new ApiError({
    status: 404,
    type: "NotInSnapshot",
    component: STATIC_COMPONENT,
    message: `${what} is not included in this online snapshot.`,
    hint: "The website holds the current roster, upcoming events and their predictions, refreshed every day.",
    path: url,
  });
}

async function fetchStaticFile(file: string, what: string): Promise<unknown> {
  const url = `/data/${file}`;
  let resp: Response;
  try {
    resp = await fetch(url, { headers: { Accept: "application/json" } });
  } catch (err) {
    throw new ApiError({
      status: 0,
      type: "NetworkError",
      component: STATIC_COMPONENT,
      message: `Could not download ${url}: ${err instanceof Error ? err.message : String(err)}`,
      hint: "Check your internet connection and reload the page.",
      path: url,
    });
  }
  const text = await resp.text();
  // a missing file is a 404 - or, behind an SPA rewrite rule, index.html served with 200
  if (resp.status === 404 || (resp.ok && /^\s*</.test(text))) throw notInSnapshot(url, what);
  if (!resp.ok) {
    throw new ApiError({
      status: resp.status,
      type: `HTTP ${resp.status}`,
      component: STATIC_COMPONENT,
      message: `GET ${url} failed with HTTP ${resp.status} ${resp.statusText}`.trim(),
      hint: "The static host could not serve this file. Reload the page in a minute.",
      path: url,
    });
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new ApiError({
      status: resp.status,
      type: "InvalidResponse",
      component: STATIC_COMPONENT,
      message: `${url} is not valid JSON.`,
      hint: "The snapshot may be mid-deploy. Reload the page in a minute.",
      details: text.slice(0, 300),
      path: url,
    });
  }
}

/** Load (and cache) one exported JSON file; returns a private copy so callers may mutate it. */
async function loadStatic<T>(file: string, what: string, signal?: AbortSignal): Promise<T> {
  let p = staticCache.get(file);
  if (!p) {
    p = fetchStaticFile(file, what);
    staticCache.set(file, p);
    p.catch(() => staticCache.delete(file));
  }
  const data = await abortable(p, signal);
  return structuredClone(data) as T;
}

function abortable<T>(p: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return p;
  if (signal.aborted) return Promise.reject(new DOMException("Aborted", "AbortError"));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new DOMException("Aborted", "AbortError"));
    signal.addEventListener("abort", onAbort, { once: true });
    p.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
  });
}

function notOnSite(what: string, path: string): ApiError {
  return new ApiError({
    status: 501,
    type: "UnavailableInSnapshot",
    component: STATIC_COMPONENT,
    message: `${what} ${what.endsWith("s") ? "are" : "is"} not available in the online snapshot.`,
    hint: NOT_ON_SITE,
    path,
  });
}

const loadPredictionIndex = (signal?: AbortSignal) =>
  loadStatic<PredictionIndex>("predictions/index.json", "The prediction index", signal).then((ix) => ({
    events: Array.isArray(ix?.events) ? ix.events : [],
  }));

/** Event number in "UFC 330", "ufc330: X vs Y" (not "UFC Fight Night 250"). */
const ufcNumber = (s: string): string | null => /^ufc (\d{2,4})\b/.exec(foldText(s))?.[1] ?? null;

/** Find a precomputed prediction: exact key, then case/accent-insensitive name, then "UFC <number>". */
export function findPrecomputed(events: PredictionIndexEntry[], query: string): PredictionIndexEntry | null {
  const q = query.trim();
  if (!q) return null;
  const exact = events.find((e) => e.key === q);
  if (exact) return exact;
  const fq = foldText(q);
  const byName = events.find((e) => foldText(e.name) === fq || foldText(e.key) === fq);
  if (byName) return byName;
  const n = ufcNumber(q);
  if (n) return events.find((e) => ufcNumber(e.name) === n || ufcNumber(e.key) === n) ?? null;
  return null;
}

/**
 * The exported dashboard only carries top picks from *logged* predictions; the snapshot also holds a precomputed
 * prediction for every upcoming event, so fill missing picks from those files (label and confidence thresholds as in
 * services.upcoming()). Nothing is invented: events without a precomputed file keep `top_prediction: null`.
 */
async function withPrecomputedPicks(d: DashboardResponse, signal?: AbortSignal): Promise<DashboardResponse> {
  const events = Array.isArray(d?.upcoming_events) ? d.upcoming_events : [];
  if (!events.some((e) => !e.top_prediction)) return d;
  let ix: PredictionIndex;
  try {
    ix = await loadPredictionIndex(signal);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    return d;
  }
  await Promise.all(
    events.map(async (e) => {
      if (e.top_prediction) return;
      const entry = ix.events.find((x) => x.key === e.event_id) ?? ix.events.find((x) => foldText(x.name) === foldText(e.name));
      if (!entry) return;
      try {
        const p = await loadStatic<PredictionResult>(entry.file.replace(/^\/+/, ""), `The prediction for ${entry.name}`, signal);
        const top = Array.isArray(p?.matchups) ? p.matchups[0] : undefined;
        if (!top || typeof top.probability !== "number") return;
        e.top_prediction = { label: `${top.fighter1.name} vs ${top.fighter2.name}`, probability: top.probability };
        e.confidence = top.probability >= 0.35 ? "high" : top.probability >= 0.15 ? "medium" : "low";
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") throw err;
      }
    }),
  );
  return d;
}

type HistoryRow = PredictionHistoryResponse["predictions"][number];

/** Same scoring rule as GET /api/predictions/history (genuine forecasts only), for exports without `summary`. */
function historySummary(rows: HistoryRow[]): PredictionHistoryResponse["summary"] {
  const scored = rows.filter((r) => r.outcome_pair && !r.main_event_announced && r.event_date && (r.created_at ?? "").slice(0, 10) < r.event_date);
  const n = scored.length;
  return {
    n_scored: n,
    top1: n ? scored.filter((r) => r.outcome_rank === 1).length / n : null,
    top3: n ? scored.filter((r) => r.outcome_rank !== null && r.outcome_rank <= 3).length / n : null,
  };
}

/** Answer an API request from the exported files (mirrors ufcpredictor/export.py). */
async function staticRequest<T>(
  method: "GET" | "POST",
  rawPath: string,
  opts: { query?: Query; body?: unknown; signal?: AbortSignal },
): Promise<T> {
  const path = rawPath.replace(/\/+$/, "");
  const q = opts.query ?? {};
  const signal = opts.signal;
  const str = (k: string) => (q[k] === undefined || q[k] === null ? "" : String(q[k]));
  const out = <R,>(p: Promise<R>) => p as unknown as Promise<T>;

  if (method === "GET") {
    switch (path) {
      case "/dashboard":
        return out(loadStatic<DashboardResponse>("dashboard.json", "The dashboard", signal).then((d) => withPrecomputedPicks(d, signal)));
      case "/events/upcoming":
        return out(
          loadStatic<DashboardResponse>("dashboard.json", "The dashboard", signal).then((d) => ({
            events: Array.isArray(d?.upcoming_events) ? d.upcoming_events : [],
            warnings: [],
          })),
        );
      case "/events/resolve":
        return out(
          loadPredictionIndex(signal).then((ix) => {
            const fq = foldText(str("q"));
            const hit = findPrecomputed(ix.events, str("q"));
            const list = fq ? ix.events.filter((e) => e === hit || foldText(e.name).includes(fq) || foldText(e.key).includes(fq)) : [];
            return {
              matches: list.map((e) => ({
                event_id: e.hypothetical ? null : e.key,
                name: e.name,
                date: e.date,
                hypothetical: e.hypothetical,
                note: "Precomputed prediction in this online snapshot.",
              })),
            };
          }),
        );
      case "/predictions/history":
        return out(
          loadStatic<Partial<PredictionHistoryResponse>>("predictions_history.json", "The prediction history", signal).then((h) => {
            const predictions = (Array.isArray(h?.predictions) ? h.predictions : []).map((r) => ({ ...r, main_event_announced: !!r.main_event_announced }));
            return { predictions, summary: h?.summary ?? historySummary(predictions) };
          }),
        );
      case "/fighters": {
        // active roster (small, default list) or every fighter with a UFC bout (searches / other statuses)
        const activeOnly = str("active_only") !== "false";
        const file = activeOnly ? "fighters/index.json" : "fighters/all.json";
        return out(
          loadStatic<FightersResponse>(file, "The fighter list", signal).then((r) => {
            const all = Array.isArray(r?.fighters) ? r.fighters : [];
            const tokens = foldText(str("q")).split(" ").filter(Boolean);
            const division = str("division");
            const status = str("status");
            const limit = Number(str("limit")) || 50;
            const fighters = all
              .filter((f) => !division || f.division === division)
              .filter((f) => !status || statusGroup(f) === status)
              .filter((f) => {
                if (tokens.length === 0) return true;
                const name = foldText(f.name);
                return tokens.every((t) => name.includes(t));
              })
              .slice(0, limit);
            return { fighters, warnings: r?.warnings };
          }),
        );
      }
      case "/divisions":
        return out(loadStatic<DivisionsResponse>("divisions.json", "Division rankings", signal));
      case "/model/performance":
        return out(loadStatic<ModelPerformanceResponse>("model_performance.json", "Model performance", signal));
      case "/accuracy":
        return out(loadStatic<AccuracyResponse>("accuracy.json", "The live accuracy record", signal));
      case "/live-record":
        return out(loadStatic<LiveRecordResponse>("live_record.json", "The live track record", signal));
      case "/picks": {
        const id = str("event_id");
        return out(
          loadStatic<FightPicksResponse>(`picks/${safeName(id)}.json`, "The fight picks", signal).catch((e: unknown) => {
            if (e instanceof ApiError && e.type === "NotInSnapshot") {
              return { available: false, message: "No fight picks for this event in the online snapshot (no announced card yet)." } as FightPicksResponse;
            }
            throw e;
          }),
        );
      }
      case "/forecast/champions":
        return out(
          loadStatic<ChampionForecastResponse>("forecast_champions.json", "The future-champions forecast", signal).catch((e: unknown) => {
            // snapshots exported before the forecast existed simply have no file: same as the API's "not available yet"
            if (e instanceof ApiError && e.type === "NotInSnapshot") {
              return { available: false, message: "This online snapshot does not include the future-champions forecast yet." } as ChampionForecastResponse;
            }
            throw e;
          }),
        );
      case "/sources":
        return out(loadStatic<SourcesResponse>("sources.json", "Source status", signal));
      case "/data/issues":
        return out(
          loadStatic<DataIssuesResponse>("issues.json", "The data-issue list", signal).then((r) => {
            const sev = str("severity").toLowerCase();
            const issues = Array.isArray(r?.issues) ? r.issues : [];
            return { issues: sev ? issues.filter((i) => (i.severity ?? "").toLowerCase() === sev) : issues };
          }),
        );
      case "/health":
        throw notOnSite("Backend health", rawPath);
      case "/diagnostics":
        throw notOnSite("Diagnostics", rawPath);
      case "/logs":
        throw notOnSite("The debug log", rawPath);
      case "/jobs":
        throw notOnSite("Background jobs", rawPath);
    }
    const fighter = /^\/fighters\/(.+)$/.exec(path);
    if (fighter) {
      const id = decodeURIComponent(fighter[1]);
      return out(loadStatic<FighterDetail>(`fighters/${safeName(id)}.json`, `The profile of fighter "${id}"`, signal));
    }
    if (path === "/sim/model") return out(loadStatic<unknown>("sim/model.json", "The simulator model", signal));
    if (path === "/sim/venues") return out(loadStatic<unknown>("sim/venues.json", "The venue list", signal));
    if (path === "/sim/index") return out(loadStatic<unknown>("sim/index.json", "The simulator fighter list", signal));
    const simF = /^\/sim\/fighter\/(.+)$/.exec(path);
    if (simF) {
      const id = decodeURIComponent(simF[1]);
      return out(loadStatic<unknown>(`sim/f/${safeName(id)}.json`, `The simulator data of fighter "${id}"`, signal));
    }
    const chart = /^\/chart-data\/([a-z]+)$/.exec(path);
    if (chart) return out(loadStatic<unknown>(`chart/${chart[1]}.json`, `The ${chart[1]} chart data`, signal));
    const insight = /^\/insights\/([a-z_]+)$/.exec(path);
    if (insight) {
      const kind = insight[1];
      // filtered views are pre-computed per division x era preset (export.py: filter_suffix)
      const suffix = (str("division") ? `__d-${safeName(str("division"))}` : "") + (str("since_year") ? `__s-${str("since_year")}` : "");
      const file = kind === "leaders" ? `insights/leaders_${safeName(str("category") || "wins")}${suffix}.json` : `insights/${kind}${suffix}.json`;
      return out(loadStatic<unknown>(file, kind === "leaders" ? `The "${str("category") || "wins"}" leaderboard` : `The ${kind} insights`, signal));
    }
    if (/^\/jobs\/\d+$/.test(path)) throw notOnSite("Background jobs", rawPath);
  } else {
    if (path === "/predict") {
      const req = (opts.body ?? {}) as Partial<PredictRequest>;
      const ix = await loadPredictionIndex(signal);
      const entry = findPrecomputed(ix.events, String(req.event ?? ""));
      if (!entry) {
        const names = ix.events.map((e) => e.name);
        throw new ApiError({
          status: 404,
          type: "NotPrecomputed",
          component: STATIC_COMPONENT,
          message: `There is no precomputed prediction for "${String(req.event ?? "").trim()}" in this online snapshot.`,
          hint: names.length ? `Predictions are available for the scheduled events: ${names.join(", ")}.` : "Predictions appear here once upcoming events are scheduled.",
          details: { available: ix.events },
          path: rawPath,
        });
      }
      return out(loadStatic<PredictionResult>(entry.file.replace(/^\/+/, ""), `The prediction for ${entry.name}`, signal));
    }
    if (/^\/jobs\/[a-z]+$/.test(path)) throw notOnSite("Background jobs", rawPath);
  }
  throw notOnSite(`${method} ${rawPath}`, rawPath);
}

// ================================================================================================ typed endpoints

const get = <T,>(path: string, query?: Query, signal?: AbortSignal) => request<T>("GET", path, { query, signal });
const post = <T,>(path: string, body?: unknown, signal?: AbortSignal) => request<T>("POST", path, { body, signal });

/** Typed endpoint functions. Each takes an optional AbortSignal as last argument. */
export const api = {
  health: (signal?: AbortSignal) => get<HealthResponse>("/health", undefined, signal),
  dashboard: (signal?: AbortSignal) => get<DashboardResponse>("/dashboard", undefined, signal).then(guardDashboard),
  upcomingEvents: (signal?: AbortSignal) => get<UpcomingEventsResponse>("/events/upcoming", undefined, signal),
  resolveEvent: (q: string, signal?: AbortSignal) => get<ResolveResponse>("/events/resolve", { q }, signal),
  predict: (body: PredictRequest, signal?: AbortSignal) => post<PredictionResult>("/predict", body, signal).then(guardPrediction),
  predictionHistory: (signal?: AbortSignal) => get<PredictionHistoryResponse>("/predictions/history", undefined, signal),

  fighters: (q: { q?: string; division?: string; active_only?: boolean; status?: FighterStatusGroup; limit?: number }, signal?: AbortSignal) =>
    get<FightersResponse>("/fighters", q, signal).then((r) =>
      q.status && !isStaticMode() ? { ...r, fighters: (r.fighters ?? []).filter((f) => statusGroup(f) === q.status) } : r),
  fighter: (id: string, signal?: AbortSignal) => get<FighterDetail>(`/fighters/${encodeURIComponent(id)}`, undefined, signal).then(guardFighter),
  divisions: (signal?: AbortSignal) => get<DivisionsResponse>("/divisions", undefined, signal),

  modelPerformance: (signal?: AbortSignal) => get<ModelPerformanceResponse>("/model/performance", undefined, signal).then(guardPerformance),
  /** Live track record + Bayesian accuracy estimate (static: data/accuracy.json). */
  liveRecord: (signal?: AbortSignal) => get<LiveRecordResponse>("/live-record", undefined, signal),
  accuracy: (signal?: AbortSignal) => get<AccuracyResponse>("/accuracy", undefined, signal).then(guardAccuracy),
  /** Who will win a UFC title in the next 1-10 years, and when (static: data/forecast_champions.json). */
  /** Winner / method / round picks for every announced bout of an event. */
  fightPicks: (eventId: string, signal?: AbortSignal) =>
    isStaticMode()
      ? get<FightPicksResponse>("/picks", { event_id: eventId }, signal)
      : get<FightPicksResponse>(`/picks/${encodeURIComponent(eventId)}`, undefined, signal),
  championForecast: (signal?: AbortSignal) =>
    get<ChampionForecastResponse>("/forecast/champions", undefined, signal).then(guardChampionForecast),

  /** Search-friendly event / fight pages (static site only: data/pages/...). */
  /** Fighter page names -> fighter ids (static site: data/fighters/slugs.json). */
  fighterSlugs: (signal?: AbortSignal) => loadStatic<Record<string, string>>("fighters/slugs.json", "The fighter list", signal),
  results: (signal?: AbortSignal) => loadStatic<{ events: ResultsHubEvent[]; version?: VersionState }>("pages/results.json", "UFC results", signal),
  schedule: (signal?: AbortSignal) => loadStatic<{ events: ScheduleEvent[]; calendar?: { ics: string; webcal: string; google: string; outlook: string } }>("pages/schedule.json", "The schedule", signal),
  compareIndex: (signal?: AbortSignal) =>
    loadStatic<{ comparisons: { slug: string; label: string; event: string; date: string }[] }>("pages/compare/index.json", "The comparisons", signal),
  comparePage: (slug: string, signal?: AbortSignal) =>
    loadStatic<ComparePage>(`pages/compare/${encodeURIComponent(slug)}.json`, "This comparison", signal),
  rankingsIndex: (signal?: AbortSignal) =>
    loadStatic<{ divisions: { division: string; slug: string; leader: string | null; notes: string[] }[] }>("pages/rankings/index.json", "The rankings", signal),
  rankings: (slug: string, signal?: AbortSignal) =>
    loadStatic<RankingsDivision>(`pages/rankings/${encodeURIComponent(slug)}.json`, "These rankings", signal),
  nextFightIndex: (signal?: AbortSignal) => loadStatic<NextFightIndex>("nextfight/index.json", "The next-fight predictions", signal),
  nextFight: (fighterId: string, signal?: AbortSignal) =>
    loadStatic<NextFightPage>(`nextfight/${safeName(fighterId)}.json`, "This fighter's next-fight prediction", signal),
  trust: (signal?: AbortSignal) => loadStatic<TrustPanel>("track/trust.json", "The track record", signal),
  upsets: (signal?: AbortSignal) => loadStatic<{ upsets: UpsetItem[] }>("track/upsets.json", "The upsets list", signal),
  predictable: (signal?: AbortSignal) =>
    loadStatic<{ most: PredictableFighter[]; least: PredictableFighter[]; min_fights: number }>("track/predictable.json", "The predictability list", signal),
  dreamFights: (signal?: AbortSignal) => loadStatic<DreamIndex>("pages/dream/index.json", "The dream fights", signal),
  dreamFight: (slug: string, signal?: AbortSignal) =>
    loadStatic<DreamFight>(`pages/dream/${encodeURIComponent(slug)}.json`, "This dream fight", signal),
  eventPages: (signal?: AbortSignal) => loadStatic<EventPagesIndex>("pages/events.json", "The event list", signal),
  eventPage: (slug: string, signal?: AbortSignal) =>
    loadStatic<EventPage>(`pages/event/${encodeURIComponent(slug)}.json`, "This event page", signal),
  fightPage: (slug: string, signal?: AbortSignal) =>
    loadStatic<FightPage>(`pages/fight/${encodeURIComponent(slug)}.json`, "This fight page", signal),

  /** Static mode only: the events with a precomputed prediction (data/predictions/index.json). */
  predictionIndex: async (signal?: AbortSignal): Promise<PredictionIndex> => {
    await initDataMode();
    if (!manifest) return { events: [] };
    return loadPredictionIndex(signal);
  },

  sources: (signal?: AbortSignal) => get<SourcesResponse>("/sources", undefined, signal),
  dataIssues: (severity?: string, signal?: AbortSignal) => get<DataIssuesResponse>("/data/issues", { severity }, signal),
  diagnostics: (signal?: AbortSignal) => get<DiagnosticsResponse>("/diagnostics", undefined, signal),
  startJob: (kind: JobKind) => post<{ job_id: number }>(`/jobs/${kind}`),
  job: (id: number, signal?: AbortSignal) => get<Job>(`/jobs/${id}`, undefined, signal),
  jobs: (signal?: AbortSignal) => get<JobsResponse>("/jobs", undefined, signal),
  logs: (lines = 200, signal?: AbortSignal) => get<LogsResponse>("/logs", { lines }, signal),

  /** "Make Your Own Chart" dataset: one row per fighter / fight / event (static: data/chart/<dataset>.json). */
  /** Fight Simulator: the model, host cities, fighter list and one fighter's year-by-year snapshots. */
  simModel: (signal?: AbortSignal) => get<SimModel>("/sim/model", undefined, signal),
  simVenues: (signal?: AbortSignal) => get<{ venues: SimVenue[] }>("/sim/venues", undefined, signal),
  simIndex: (signal?: AbortSignal) => get<{ fighters: SimIndexEntry[] }>("/sim/index", undefined, signal),
  simFighter: (id: string, signal?: AbortSignal) => get<SimFighter>(`/sim/fighter/${encodeURIComponent(id)}`, undefined, signal),
  chartData: (dataset: string, signal?: AbortSignal) => get<ChartDataset>(`/chart-data/${dataset}`, undefined, signal),
  /** Raw insights payloads; normalise with the helpers in `api/insights.ts`. */
  insights: (
    kind:
      | "overview" | "countries" | "divisions" | "trends" | "leaders" | "methods" | "upsets"
      | "fighter_stats" | "geography" | "striking" | "grappling" | "rounds" | "events" | "physical" | "judging" | "withdrawals",
    query: Query = {},
    signal?: AbortSignal,
  ) => get<unknown>(`/insights/${kind}`, query, signal),
};


/** Status groups of the Fighters page filter. */
export type FighterStatusGroup = "active" | "departed" | "inactive";

export function statusGroup(f: { roster_status?: { code: string } | null }): FighterStatusGroup {
  const c = f.roster_status?.code;
  if (c === "retired" || c === "released" || c === "not_on_roster") return "departed";
  if (c === "inactive") return "inactive";
  return "active";
}
