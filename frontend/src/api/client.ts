/**
 * Typed client for the UFC Headline Predictor HTTP API (docs/CONTRACTS.md section 7).
 *
 * Every call resolves to the typed payload or rejects with an {@link ApiError} that carries the backend's
 * `{error: {type, component, message, hint, details, traceback}}` body - or a synthesised one describing the
 * client-side failure (network down, non-JSON response, ...), so the UI can always show component + message + hint.
 */
import type {
  ApiErrorBody,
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
  PredictionResult,
  PredictRequest,
  ResolveResponse,
  SourcesResponse,
  UpcomingEventsResponse,
} from "./types";

import { guardDashboard, guardFighter, guardPerformance, guardPrediction } from "./guards";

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

  fighters: (q: { q?: string; division?: string; active_only?: boolean; limit?: number }, signal?: AbortSignal) =>
    get<FightersResponse>("/fighters", q, signal),
  fighter: (id: string, signal?: AbortSignal) => get<FighterDetail>(`/fighters/${encodeURIComponent(id)}`, undefined, signal).then(guardFighter),
  divisions: (signal?: AbortSignal) => get<DivisionsResponse>("/divisions", undefined, signal),

  modelPerformance: (signal?: AbortSignal) => get<ModelPerformanceResponse>("/model/performance", undefined, signal).then(guardPerformance),

  sources: (signal?: AbortSignal) => get<SourcesResponse>("/sources", undefined, signal),
  dataIssues: (severity?: string, signal?: AbortSignal) => get<DataIssuesResponse>("/data/issues", { severity }, signal),
  diagnostics: (signal?: AbortSignal) => get<DiagnosticsResponse>("/diagnostics", undefined, signal),
  startJob: (kind: JobKind) => post<{ job_id: number }>(`/jobs/${kind}`),
  job: (id: number, signal?: AbortSignal) => get<Job>(`/jobs/${id}`, undefined, signal),
  jobs: (signal?: AbortSignal) => get<JobsResponse>("/jobs", undefined, signal),
  logs: (lines = 200, signal?: AbortSignal) => get<LogsResponse>("/logs", { lines }, signal),

  /** Raw insights payloads; normalise with the helpers in `api/insights.ts`. */
  insights: (
    kind: "overview" | "countries" | "divisions" | "trends" | "leaders" | "methods" | "upsets",
    query: Query = {},
    signal?: AbortSignal,
  ) => get<unknown>(`/insights/${kind}`, query, signal),
};
