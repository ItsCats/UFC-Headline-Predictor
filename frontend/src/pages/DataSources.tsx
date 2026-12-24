/**
 * Data Sources: source status, background jobs (update / train / backtest / full refresh) with live progress,
 * data-quality issues, diagnostics and the debug log.
 */
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, getManifest, isStaticMode, toApiError, type ApiError } from "../api/client";
import { useApi, useInterval } from "../api/hooks";
import type { DataIssue, Job, JobKind, SourceStatus } from "../api/types";
import { Badge, SeverityBadge, StatusPill } from "../components/Badges";
import { Card, PageHeader, Segmented, Tabs } from "../components/Common";
import { DataTable } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { IconChevron, IconPlay, IconRefresh } from "../components/Icons";
import { Async, EmptyState, SkeletonLines } from "../components/States";
import { bytes, date, dateTime, num, relative } from "../lib/format";

// ------------------------------------------------------------------------------------------------ sources

function SourcesTable({ sources }: { sources: SourceStatus[] }) {
  const [open, setOpen] = useState<string | null>(null);
  if (sources.length === 0) return <EmptyState title="No sources registered yet">Sources register themselves on the first data update.</EmptyState>;
  return (
    <div className="table-wrap">
      <table className="table">
        <caption className="sr-only">Data source status</caption>
        <thead>
          <tr>
            <th scope="col">Source</th>
            <th scope="col">Status</th>
            <th scope="col">Last success</th>
            <th scope="col">Data as of</th>
            <th scope="col" className="num">Records</th>
            <th scope="col"><span className="sr-only">Details</span></th>
          </tr>
        </thead>
        <tbody>
          {sources.map((s) => {
            const isOpen = open === s.source;
            const hasDetail = !!(s.last_error || s.notes || s.description);
            return (
              <Fragment key={s.source}>
                <tr
                  style={{ cursor: hasDetail ? "pointer" : undefined, background: s.stale ? "var(--warning-soft)" : undefined }}
                  onClick={() => hasDetail && setOpen(isOpen ? null : s.source)}
                  aria-expanded={hasDetail ? isOpen : undefined}
                >
                  <td>
                    <div className="strong">{s.source}</div>
                    <div className="tiny muted">{s.role}</div>
                  </td>
                  <td>
                    <StatusPill status={s.status} stale={s.stale} />
                    {s.last_error && !isOpen && <div className="tiny" style={{ color: "var(--critical-text)", maxWidth: 280 }}><span className="ellipsis" style={{ display: "block" }}>{s.last_error}</span></div>}
                  </td>
                  <td className="small nowrap">
                    {relative(s.last_success_at)}
                    <div className="tiny muted">attempt {relative(s.last_attempt_at)}</div>
                  </td>
                  <td className="small nowrap">{s.data_as_of ? date(s.data_as_of.slice(0, 10)) : "unknown"}</td>
                  <td className="num">{num(s.records)}</td>
                  <td>{hasDetail && <IconChevron size={14} open={isOpen} />}</td>
                </tr>
                {isOpen && (
                  <tr>
                    <td colSpan={6} style={{ background: "var(--surface-2)" }}>
                      <div className="stack" style={{ gap: 8 }}>
                        {s.description && <div className="small secondary">{s.description}</div>}
                        {s.notes && <div className="small"><strong>Notes:</strong> {s.notes}</div>}
                        <div className="small muted">
                          Last attempt {dateTime(s.last_attempt_at)} · last success {dateTime(s.last_success_at)} · data as of {s.data_as_of ?? "unknown"}
                        </div>
                        {s.last_error && !isStaticMode() && <pre className="code" style={{ whiteSpace: "pre-wrap" }}>{s.last_error}</pre>}
                        {s.last_error && isStaticMode() && <div className="small" style={{ color: "var(--critical-text)" }}>Last error: {s.last_error.split("\n")[0]}</div>}
                      </div>
                    </td>
                  </tr>
                )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ jobs

const JOB_BUTTONS: { kind: JobKind; label: string; desc: string; primary?: boolean }[] = [
  { kind: "update", label: "Update data", desc: "Fetch events, cards, rankings and bios from every source", primary: true },
  { kind: "train", label: "Train", desc: "Train the headliner models on the stored data" },
  { kind: "backtest", label: "Backtest", desc: "Walk-forward evaluation of every model" },
  { kind: "full", label: "Full refresh", desc: "Update data, then train and backtest" },
];

const progressFrac = (p: number) => (p > 1 ? p / 100 : p);

function JobView({ job }: { job: Job }) {
  const logRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [job.log.length]);
  const frac = Math.max(0, Math.min(1, progressFrac(job.progress)));
  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="spread">
        <div className="row">
          <span className="strong">Job #{job.id}</span>
          <Badge tone="outline">{job.kind}</Badge>
          <StatusPill status={job.status} />
        </div>
        <span className="small muted">
          started {dateTime(job.started_at)}
          {job.finished_at && ` · finished ${dateTime(job.finished_at)}`}
        </span>
      </div>
      <div className={`progress ${job.status}`} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(frac * 100)}>
        <div style={{ width: `${frac * 100}%` }} />
      </div>
      <div className="small secondary">
        {Math.round(frac * 100)}% · {job.message || "…"}
      </div>
      {job.error && (
        <div className="alert alert-error">
          <div className="alert-body">
            <div className="alert-title">Job failed</div>
            <div className="small">{job.error}</div>
            {job.traceback && (
              <details className="trace">
                <summary>Traceback</summary>
                <pre className="code">{job.traceback}</pre>
              </details>
            )}
          </div>
        </div>
      )}
      {job.log.length > 0 && (
        <div className="log-view" ref={logRef} style={{ maxHeight: 240 }} aria-label="Job log">
          {job.log.slice(-200).map((l, i) => <div key={i} className={`log-line ${levelClass(l)}`}>{l}</div>)}
        </div>
      )}
    </div>
  );
}

function Jobs({ onFinished }: { onFinished: () => void }) {
  const jobs = useApi((s) => api.jobs(s), []);
  const [active, setActive] = useState<Job | null>(null);
  const [startError, setStartError] = useState<ApiError | null>(null);
  const [pollError, setPollError] = useState<ApiError | null>(null);
  const [starting, setStarting] = useState<JobKind | null>(null);

  // attach to a job that is already running when the page opens
  useEffect(() => {
    if (!active && jobs.data) {
      const running = jobs.data.jobs.find((j) => j.status === "running" || j.status === "queued");
      if (running) setActive(running);
    }
  }, [jobs.data, active]);

  const running = !!active && (active.status === "running" || active.status === "queued");
  useInterval(
    () => {
      if (!active) return;
      api
        .job(active.id)
        .then((j) => {
          setPollError(null);
          setActive(j);
          if (j.status === "succeeded" || j.status === "failed") {
            jobs.reload();
            onFinished();
          }
        })
        .catch((e) => setPollError(toApiError(e)));
    },
    1500,
    running,
  );

  const start = (kind: JobKind) => {
    setStarting(kind);
    setStartError(null);
    api
      .startJob(kind)
      .then(({ job_id }) => api.job(job_id))
      .then((j) => setActive(j))
      .catch((e) => setStartError(toApiError(e)))
      .finally(() => setStarting(null));
  };

  const history = (jobs.data?.jobs ?? []).filter((j) => j.id !== active?.id).slice(0, 8);
  return (
    <Card title="Jobs" sub="Long-running tasks run in the background; progress updates live">
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))", gap: 10 }}>
        {JOB_BUTTONS.map((b) => (
          <div key={b.kind} className="champ" style={{ gap: 8 }}>
            <button type="button" className={`btn ${b.primary ? "btn-primary" : ""}`} disabled={running || starting !== null} onClick={() => start(b.kind)}>
              <IconPlay size={13} /> {starting === b.kind ? "Starting…" : b.label}
            </button>
            <span className="tiny secondary">{b.desc}</span>
          </div>
        ))}
      </div>
      {running && <div className="small muted mt-8">A job is running - new jobs can start when it finishes.</div>}
      {startError && <div className="mt-16"><ErrorPanel error={startError} title={startError.status === 409 ? "A job is already running" : "Could not start job"} /></div>}
      {pollError && <div className="mt-16"><ErrorPanel error={pollError} title="Lost contact with the job (still retrying)" /></div>}
      {active && <div className="mt-16"><JobView job={active} /></div>}
      {jobs.error && <div className="mt-16"><ErrorPanel error={jobs.error} onRetry={jobs.reload} title="Job list unavailable" /></div>}
      {history.length > 0 && (
        <details className="disclosure">
          <summary>Recent jobs ({history.length})</summary>
          <DataTable
            compact
            rows={history}
            rowKey={(j) => j.id}
            onRowClick={(j) => setActive(j)}
            columns={[
              { key: "id", header: "#", render: (j) => j.id },
              { key: "kind", header: "Kind", render: (j) => j.kind },
              { key: "status", header: "Status", render: (j) => <StatusPill status={j.status} /> },
              { key: "start", header: "Started", render: (j) => <span className="nowrap">{dateTime(j.started_at)}</span> },
              { key: "msg", header: "Message", render: (j) => <span className="small secondary">{j.error ?? j.message}</span> },
            ]}
          />
        </details>
      )}
    </Card>
  );
}

/** Static snapshot: jobs are run by the scheduled pipeline, not from the browser. */
function SnapshotJobs() {
  const m = getManifest();
  return (
    <Card title="Jobs" sub="Data updates, training and backtests">
      <div className="stack" style={{ gap: 10 }}>
        <div className="small secondary">
          This online snapshot is rebuilt by a scheduled pipeline{m ? <> - the current one was generated <strong>{dateTime(m.generated_at)}</strong></> : null}. Data
          updates, model training and backtests run automatically every day.
        </div>
        {m?.warnings && m.warnings.length > 0 && (
          <details className="disclosure">
            <summary>Snapshot warnings ({m.warnings.length})</summary>
            <ul className="small secondary" style={{ margin: "6px 0 0", paddingLeft: 18 }}>
              {m.warnings.map((w, i) => <li key={i}>{w}</li>)}
            </ul>
          </details>
        )}
      </div>
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ issues

function Issues() {
  const [severity, setSeverity] = useState<"" | "error" | "warning" | "info">("");
  const st = useApi((s) => api.dataIssues(severity || undefined, s), [severity]);
  const [open, setOpen] = useState<number | null>(null);
  return (
    <div className="stack">
      <div className="spread">
        <Segmented label="Severity" value={severity} onChange={setSeverity} options={[{ key: "", label: "All" }, { key: "error", label: "Errors" }, { key: "warning", label: "Warnings" }, { key: "info", label: "Info" }]} />
        {!isStaticMode() && <button type="button" className="btn btn-sm" onClick={st.reload}><IconRefresh size={14} /> Refresh</button>}
      </div>
      <Async state={st} errorTitle="Data issues unavailable">
        {(d) => (
          <Card flush>
            <DataTable<DataIssue>
              compact
              rows={d.issues}
              rowKey={(i) => i.id}
              maxHeight={560}
              onRowClick={(i) => setOpen(open === i.id ? null : i.id)}
              empty={<EmptyState title="No data issues recorded">{severity ? `No ${severity}-level issues.` : "Validation found nothing to report."}</EmptyState>}
              columns={[
                { key: "sev", header: "Severity", sortValue: (i) => i.severity, render: (i) => <SeverityBadge severity={i.severity} /> },
                { key: "when", header: "When", sortValue: (i) => i.created_at, render: (i) => <span className="nowrap small">{dateTime(i.created_at)}</span> },
                { key: "comp", header: "Component", sortValue: (i) => i.component, render: (i) => <span className="mono">{i.component}</span> },
                { key: "code", header: "Code", sortValue: (i) => i.code, render: (i) => <span className="mono small">{i.code}</span> },
                {
                  key: "msg",
                  header: "Message",
                  render: (i) => (
                    <div>
                      <div className="small">{i.message}</div>
                      {open === i.id && i.details && Object.keys(i.details).length > 0 && <pre className="code">{JSON.stringify(i.details, null, 2)}</pre>}
                    </div>
                  ),
                },
              ]}
            />
          </Card>
        )}
      </Async>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ diagnostics

function Diagnostics() {
  const [run, setRun] = useState(0);
  const st = useApi((s) => api.diagnostics(s), [run], run > 0);
  return (
    <div className="stack">
      <div className="spread">
        <span className="small secondary">Checks DNS + HTTPS reachability of every source host (one polite request each), and reports the environment and database.</span>
        <button type="button" className="btn btn-sm btn-primary" onClick={() => setRun((r) => r + 1)} disabled={st.loading}>
          <IconPlay size={13} /> {st.loading ? "Running…" : run > 0 ? "Run again" : "Run diagnostics"}
        </button>
      </div>
      {run === 0 && !st.data && <div className="card"><EmptyState title="Diagnostics not run yet">Network checks contact external hosts, so they only run when you ask.</EmptyState></div>}
      {st.loading && !st.data && <SkeletonLines lines={6} height={18} />}
      {st.error && <ErrorPanel error={st.error} onRetry={st.reload} title="Diagnostics failed" />}
      {st.data && (
        <>
          <Card title="Network" flush>
            <DataTable
              compact
              rows={st.data.network}
              rowKey={(n, i) => `${n.url}-${i}`}
              columns={[
                { key: "host", header: "Host", render: (n) => <span className="stack" style={{ gap: 0 }}><span className="strong">{n.host}</span><span className="tiny muted ellipsis" style={{ maxWidth: 320 }}>{n.url}</span></span> },
                { key: "ok", header: "Result", render: (n) => (n.ok ? <Badge tone="good">reachable</Badge> : n.challenge ? <Badge tone="serious">anti-bot challenge</Badge> : <Badge tone="critical">failed</Badge>) },
                { key: "dns", header: "DNS", render: (n) => <span className="mono small">{n.dns}</span> },
                { key: "status", header: "HTTP", numeric: true, render: (n) => n.status ?? "—" },
                { key: "lat", header: "Latency", numeric: true, render: (n) => `${num(n.latency_ms)} ms` },
                { key: "err", header: "Error", render: (n) => <span className="small" style={{ color: "var(--critical-text)" }}>{n.error ?? ""}</span> },
              ]}
            />
          </Card>
          <div className="grid grid-2">
            <Card title="Environment">
              <dl className="kv" style={{ marginTop: 0 }}>
                <dt>Python</dt><dd className="mono">{st.data.environment.python}</dd>
                <dt>Platform</dt><dd className="mono">{st.data.environment.platform}</dd>
                <dt>Data dir</dt><dd className="mono">{st.data.environment.data_dir}</dd>
                <dt>Debug</dt><dd>{st.data.environment.debug ? "on" : "off"}</dd>
              </dl>
              <details className="disclosure">
                <summary>Packages ({Object.keys(st.data.environment.packages).length})</summary>
                <dl className="kv">
                  {Object.entries(st.data.environment.packages).map(([k, v]) => (
                    <Fragment key={k}><dt className="mono">{k}</dt><dd className="mono">{v}</dd></Fragment>
                  ))}
                </dl>
              </details>
            </Card>
            <Card title="Database" sub={`${st.data.database.path} · ${bytes(st.data.database.size_bytes)}`}>
              <dl className="kv" style={{ marginTop: 0 }}>
                {Object.entries(st.data.database.counts).map(([k, v]) => (
                  <Fragment key={k}><dt className="mono">{k}</dt><dd className="tabular">{num(v)}</dd></Fragment>
                ))}
              </dl>
            </Card>
          </div>
          <Card title="Recent fetches" flush>
            <DataTable
              compact
              rows={st.data.recent_fetches}
              rowKey={(f, i) => `${f.started_at}-${i}`}
              maxHeight={420}
              empty={<EmptyState title="No fetches logged yet" />}
              columns={[
                { key: "when", header: "When", render: (f) => <span className="nowrap small">{dateTime(f.started_at)}</span> },
                { key: "src", header: "Source", render: (f) => f.source },
                { key: "url", header: "URL", render: (f) => <span className="mono tiny" style={{ wordBreak: "break-all" }}>{f.url}</span> },
                { key: "code", header: "HTTP", numeric: true, render: (f) => f.status_code ?? "—" },
                { key: "out", header: "Outcome", render: (f) => <StatusPill status={f.outcome === "ok" || f.outcome === "cache" ? "ok" : f.outcome} /> },
                { key: "ms", header: "ms", numeric: true, render: (f) => num(f.duration_ms) },
                { key: "err", header: "Error", render: (f) => <span className="small" style={{ color: "var(--critical-text)" }}>{f.error ?? ""}</span> },
              ]}
            />
          </Card>
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ logs

function levelClass(line: string): string {
  if (/\b(ERROR|CRITICAL|Traceback)\b/.test(line)) return "l-error";
  if (/\bWARN(ING)?\b/.test(line)) return "l-warning";
  if (/\bDEBUG\b/.test(line)) return "l-debug";
  return "";
}

function Logs() {
  const [lines, setLines] = useState(200);
  const [filter, setFilter] = useState("");
  const [auto, setAuto] = useState(false);
  const st = useApi((s) => api.logs(lines, s), [lines]);
  useInterval(st.reload, 3000, auto);
  const ref = useRef<HTMLDivElement>(null);
  const shown = useMemo(() => {
    const all = st.data?.lines ?? [];
    const f = filter.trim().toLowerCase();
    return f ? all.filter((l) => l.toLowerCase().includes(f)) : all;
  }, [st.data, filter]);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [shown.length]);
  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <label className="field" style={{ flex: "1 1 200px" }}>
          <span>Filter</span>
          <input className="input" placeholder="text, e.g. ERROR or wikipedia" value={filter} onChange={(e) => setFilter(e.target.value)} />
        </label>
        <label className="field" style={{ width: 110 }}>
          <span>Lines</span>
          <select className="select" value={lines} onChange={(e) => setLines(Number(e.target.value))}>
            {[100, 200, 500, 1000, 2000].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <label className="checkbox" style={{ height: 34 }}>
          <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Auto-refresh
        </label>
        <button type="button" className="btn btn-sm" style={{ height: 34 }} onClick={st.reload}><IconRefresh size={14} /> Refresh</button>
      </div>
      {st.error && <ErrorPanel error={st.error} onRetry={st.reload} title="Log unavailable" />}
      {!st.data && !st.error && <SkeletonLines lines={10} />}
      {st.data && (
        <div className="log-view" ref={ref} aria-label="Debug log" tabIndex={0}>
          {shown.length === 0 ? <span className="muted">{filter ? "No lines match the filter." : "The log is empty."}</span> : shown.map((l, i) => <div key={i} className={`log-line ${levelClass(l)}`}>{l}</div>)}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ credits

const Ext = ({ href, children }: { href: string; children: ReactNode }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;

/** Who the data comes from and on what terms. The closing-odds dataset's licence (CC BY 4.0) requires a visible credit. */
function Credits() {
  return (
    <Card title="Credits and licences">
      <ul className="small" style={{ margin: 0, paddingLeft: 18 }}>
        <li><strong>UFCStats</strong>, through the open-source <Ext href="https://github.com/Greco1899/scrape_ufc_stats">scrape_ufc_stats</Ext> project - results and fight statistics</li>
        <li><strong>ESPN</strong> - schedules, fight cards, nationality, and who the betting favourite is</li>
        <li><strong>Wikipedia</strong> - rankings, events, records and page views; text under <Ext href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</Ext></li>
        <li><strong>World Bank</strong> - country populations, <Ext href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</Ext></li>
        <li>
          <strong>Closing odds since 2013</strong> - <Ext href="https://github.com/nlbair/ufc-data">UFC Data: scorecards, round statistics, and
          betting odds, 2013 to 2026</Ext> by Noah Bair, collected from BestFightOdds, licensed under{" "}
          <Ext href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</Ext>. Changed for this site: only who was favoured, and how
          clearly, is kept. The fight picks learn from it; the odds are never shown.
        </li>
        <li>
          <strong>Official UFC rankings, 2013 to 2017</strong> - Kaggle dataset{" "}
          <Ext href="https://www.kaggle.com/datasets/martj42/ufc-rankings">martj42/ufc-rankings</Ext>, public domain (CC0)
        </li>
        <li>
          <strong>Booking headlines</strong> - <Ext href="https://www.mmanews.com">MMA News</Ext> and <Ext href="https://www.sherdog.com">Sherdog</Ext>.
          Only the article addresses and dates in their public sitemaps are read, never the articles. Used for the next-opponent forecasts.
        </li>
      </ul>
      <p className="tiny muted" style={{ margin: "10px 0 0" }}>None of these sources is affiliated with this site or endorses it.</p>
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ page

type Tab = "issues" | "diagnostics" | "logs";

export function DataSources() {
  const sources = useApi((s) => api.sources(s), []);
  const [tab, setTab] = useState<Tab>("issues");
  const staticMode = isStaticMode();
  return (
    <>
      <PageHeader
        title="Data Sources"
        actions={staticMode ? undefined : <button type="button" className="btn btn-sm" onClick={sources.reload}><IconRefresh size={14} /> Refresh status</button>}
      >
        {staticMode
          ? "Where the data comes from and how fresh it was when this snapshot was generated."
          : "Where the data comes from, how fresh it is, and the tools to refresh it, retrain the model and debug problems."}
      </PageHeader>
      <div className="stack">
        {staticMode ? <SnapshotJobs /> : <Jobs onFinished={sources.reload} />}
        <Card title="Source status" sub="Click a row for details and the last error · stale sources are highlighted" flush>
          {sources.error ? (
            <div style={{ padding: 16 }}><ErrorPanel error={sources.error} onRetry={sources.reload} title="Source status unavailable" /></div>
          ) : !sources.data ? (
            <div style={{ padding: 16 }}><SkeletonLines lines={6} height={22} /></div>
          ) : (
            <SourcesTable sources={sources.data.sources} />
          )}
        </Card>
        <Credits />
        <div>
          {staticMode ? (
            <>
              <Tabs label="Debugging tools" value="issues" onChange={() => undefined} tabs={[{ key: "issues", label: "Data issues" }]} />
              <Issues />
            </>
          ) : (
            <>
              <Tabs label="Debugging tools" value={tab} onChange={setTab} tabs={[{ key: "issues", label: "Data issues" }, { key: "diagnostics", label: "Diagnostics" }, { key: "logs", label: "Debug log" }]} />
              {tab === "issues" && <Issues />}
              {tab === "diagnostics" && <Diagnostics />}
              {tab === "logs" && <Logs />}
            </>
          )}
        </div>
      </div>
    </>
  );
}
