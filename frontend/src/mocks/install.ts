/**
 * DEVELOPMENT-ONLY fetch shim that answers /api/* with the placeholder responses in ./fixtures.
 *
 * Loaded by main.tsx only when `import.meta.env.DEV && VITE_USE_MOCKS === "1"` (npm run dev:mocks), so it is
 * never part of a production build. Special inputs to exercise error states:
 *   - predicting an event whose name contains "fail" returns a contract-shaped 422 error with a traceback;
 *   - fighter id "mock-missing" returns 404;
 *   - append `?mockfail=1` to the page URL to make every endpoint fail (backend-down simulation).
 */
import type { ApiErrorBody, Job } from "../api/types";
import * as F from "./fixtures";

type Handler = (url: URL, body: unknown) => unknown | Promise<unknown>;

class MockHttpError extends Error {
  constructor(public status: number, public body: ApiErrorBody) {
    super(body.error.message);
  }
}

function fail(status: number, type: string, component: string, message: string, hint: string, traceback?: string): never {
  throw new MockHttpError(status, { error: { type, component, message, hint, details: { mock: true }, traceback } });
}

// ------------------------------------------------------------------------------------------------ simulated jobs

const jobs: Job[] = [
  {
    id: 1, kind: "update", status: "succeeded", progress: 1, message: "Placeholder: done", started_at: new Date(Date.now() - 4 * 3600000).toISOString(),
    finished_at: new Date(Date.now() - 3 * 3600000).toISOString(), error: null, traceback: null, log: ["placeholder log"],
  },
  {
    id: 2, kind: "train", status: "failed", progress: 0.4, message: "Placeholder: failed", started_at: new Date(Date.now() - 2 * 3600000).toISOString(),
    finished_at: new Date(Date.now() - 2 * 3600000 + 60000).toISOString(), error: "Placeholder: InsufficientDataError - not enough events", traceback: "Traceback (most recent call last):\n  File \"placeholder.py\", line 1\nPlaceholderError: mock", log: [],
  },
];
const jobStart = new Map<number, number>();

function tickJob(j: Job): Job {
  const t0 = jobStart.get(j.id);
  if (t0 === undefined || j.status === "succeeded" || j.status === "failed") return j;
  const elapsed = (Date.now() - t0) / 1000;
  const progress = Math.min(1, elapsed / 12);
  const steps = Math.floor(elapsed * 1.5);
  while (j.log.length < steps) j.log.push(`${new Date().toISOString()} INFO    mock.job  Placeholder step ${j.log.length + 1} of ${j.kind}`);
  j.progress = progress;
  j.status = progress >= 1 ? "succeeded" : "running";
  j.message = progress >= 1 ? "Placeholder: finished" : `Placeholder: step ${steps}`;
  if (progress >= 1) j.finished_at = new Date().toISOString();
  return j;
}

// ------------------------------------------------------------------------------------------------ routes

const routes: [RegExp, "GET" | "POST", Handler][] = [
  [/^\/api\/health$/, "GET", () => F.HEALTH],
  [/^\/api\/dashboard$/, "GET", () => F.DASHBOARD],
  [/^\/api\/events\/upcoming$/, "GET", () => ({ events: F.UPCOMING, warnings: [] })],
  [
    /^\/api\/events\/resolve$/,
    "GET",
    (u) => {
      const q = (u.searchParams.get("q") ?? "").toLowerCase();
      const known = F.UPCOMING.filter((e) => e.name.toLowerCase().includes(q)).map((e) => ({ event_id: e.event_id, name: e.name, date: e.date, hypothetical: false, note: "Placeholder: scheduled event" }));
      return { matches: known.length ? known : [{ event_id: null, name: u.searchParams.get("q") ?? "", date: null, hypothetical: true, note: "Placeholder: not on the schedule - will be predicted as a hypothetical event" }] };
    },
  ],
  [
    /^\/api\/predict$/,
    "POST",
    (_u, body) => {
      const b = (body ?? {}) as { event?: string; top_n?: number };
      const ev = (b.event ?? "").trim();
      if (!ev) fail(422, "ValidationError", "api.predict", "Field 'event' is required.", "Send {\"event\": \"UFC 337\"}.");
      if (/fail/i.test(ev)) {
        fail(422, "EventResolutionError", "predict.resolve_event", `Placeholder: could not resolve event "${ev}".`, "Placeholder hint: check the spelling or provide a date override.",
          "Traceback (most recent call last):\n  File \"ufcpredictor/predict.py\", line 0, in placeholder\nEventResolutionError: mock");
      }
      return F.makePrediction(ev, b.top_n ?? 15);
    },
  ],
  [/^\/api\/predictions\/history$/, "GET", () => F.HISTORY],
  [
    /^\/api\/fighters$/,
    "GET",
    (u) => {
      const q = (u.searchParams.get("q") ?? "").toLowerCase();
      const div = u.searchParams.get("division");
      const limit = Number(u.searchParams.get("limit") ?? 50);
      const list = F.FIGHTERS.filter((f) => (!q || f.name.toLowerCase().includes(q)) && (!div || f.division === div));
      return { fighters: list.slice(0, limit) };
    },
  ],
  [
    /^\/api\/fighters\/([^/]+)$/,
    "GET",
    (u) => {
      const id = decodeURIComponent(u.pathname.split("/").pop() ?? "");
      const d = F.makeFighterDetail(id);
      if (!d) fail(404, "NotFound", "api.fighters", `No fighter with id "${id}".`, "Search for the fighter on the Fighters page.");
      return d;
    },
  ],
  [/^\/api\/divisions$/, "GET", () => F.DIVISIONS_RESP],
  [/^\/api\/model\/performance$/, "GET", () => F.PERFORMANCE],
  [/^\/api\/accuracy$/, "GET", () => F.ACCURACY],
  // no placeholder forecast numbers: the page shows its "not available" state in mock mode
  [/^\/api\/forecast\/champions$/, "GET", () => ({ available: false, message: "Placeholder: the mock API has no champion forecast - run the real backend (python -m ufcpredictor forecast)." })],
  [/^\/api\/sources$/, "GET", () => F.SOURCES],
  [
    /^\/api\/data\/issues$/,
    "GET",
    (u) => {
      const s = u.searchParams.get("severity");
      return { issues: s ? F.ISSUES.issues.filter((i) => i.severity === s) : F.ISSUES.issues };
    },
  ],
  [/^\/api\/diagnostics$/, "GET", () => F.DIAGNOSTICS],
  [/^\/api\/logs$/, "GET", (u) => ({ lines: F.LOG_LINES.slice(-Number(u.searchParams.get("lines") ?? 200)) })],
  [/^\/api\/jobs$/, "GET", () => ({ jobs: [...jobs].reverse().map(tickJob) })],
  [
    /^\/api\/jobs\/(\d+)$/,
    "GET",
    (u) => {
      const id = Number(u.pathname.split("/").pop());
      const j = jobs.find((x) => x.id === id);
      if (!j) fail(404, "NotFound", "api.jobs", `No job ${id}.`, "List jobs with GET /api/jobs.");
      return tickJob(j);
    },
  ],
  [
    /^\/api\/jobs\/(update|train|backtest|full)$/,
    "POST",
    (u) => {
      if (jobs.some((j) => tickJob(j).status === "running")) fail(409, "Conflict", "api.jobs", "A job is already running.", "Wait for it to finish.");
      const kind = u.pathname.split("/").pop()!;
      const j: Job = { id: jobs.length + 1, kind, status: "running", progress: 0, message: "Placeholder: starting", started_at: new Date().toISOString(), finished_at: null, error: null, traceback: null, log: [] };
      jobs.push(j);
      jobStart.set(j.id, Date.now());
      return { job_id: j.id };
    },
  ],
  [/^\/api\/insights\/overview$/, "GET", () => F.INSIGHTS_OVERVIEW],
  [/^\/api\/insights\/countries$/, "GET", (u) => F.insightsCountries(Number(u.searchParams.get("min_fighters") ?? 3))],
  [/^\/api\/insights\/divisions$/, "GET", () => F.insightsDivisions()],
  [/^\/api\/insights\/trends$/, "GET", () => F.insightsTrends()],
  [/^\/api\/insights\/leaders$/, "GET", (u) => F.insightsLeaders(u.searchParams.get("category") ?? "wins", Number(u.searchParams.get("limit") ?? 20))],
  [/^\/api\/insights\/methods$/, "GET", () => F.insightsMethods()],
  [/^\/api\/insights\/upsets$/, "GET", (u) => F.insightsUpsets(Number(u.searchParams.get("limit") ?? 20))],
];

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/** Replace window.fetch for /api/* requests. Other requests pass through untouched. */
export function installMockApi(): void {
  const realFetch = window.fetch.bind(window);
  const failAll = new URLSearchParams(window.location.search).get("mockfail") === "1";
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const url = new URL(raw, window.location.origin);
    if (!url.pathname.startsWith("/api/")) return realFetch(input, init);
    const method = (init?.method ?? "GET").toUpperCase();
    await new Promise((res) => setTimeout(res, 120 + Math.random() * 260));
    if (init?.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    if (failAll) {
      return json(503, { error: { type: "SourceUnavailableError", component: "mock.api", message: "Placeholder: simulated backend failure (?mockfail=1).", hint: "Remove ?mockfail=1 from the URL.", details: null, traceback: "Traceback (most recent call last):\n  mock\nSourceUnavailableError: simulated" } });
    }
    const route = routes.find(([re, m]) => m === method && re.test(url.pathname));
    if (!route) {
      return json(404, { error: { type: "NotFound", component: "mock.api", message: `Mock API has no route for ${method} ${url.pathname}.`, hint: "Add it to src/mocks/install.ts.", details: null } });
    }
    try {
      const body = init?.body && typeof init.body === "string" ? JSON.parse(init.body) : undefined;
      // deep-copy so UI code can never mutate the shared fixtures
      return json(200, JSON.parse(JSON.stringify(await route[2](url, body))));
    } catch (e) {
      if (e instanceof MockHttpError) return json(e.status, e.body);
      return json(500, { error: { type: "MockError", component: "mock.api", message: String(e), hint: "Bug in src/mocks.", details: null } });
    }
  };
  // eslint-disable-next-line no-console
  console.info("[ufcp] Mock API installed: all /api responses are development placeholders.");
}
