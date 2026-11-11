/**
 * "How accurate is it?" - the live track record from GET /api/accuracy (static: data/accuracy.json).
 *
 * The backend's estimate is Bayesian: a prior centred on the out-of-sample backtest accuracy, updated with every
 * live hit or miss once a predicted event's main event is announced. Values are shown exactly as returned.
 */
import { useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { AccuracyEvent, AccuracyMetric, AccuracyMetricKey, AccuracyResponse } from "../api/types";
import { date, dateTime, fixed, pct, prob } from "../lib/format";
import { Badge } from "./Badges";
import { Card } from "./Common";
import { DataTable } from "./DataTable";
import { ErrorPanel } from "./ErrorPanel";
import { EmptyState, Skeleton } from "./States";

export const ACCURACY_LABEL: Record<AccuracyMetricKey, string> = {
  top1: "Model's #1 pick is the exact main event",
  top3: "Exact main event in the model's top 3",
  top5: "Exact main event in the model's top 5",
  fighter_top5: "At least one headliner among the model's top-5 fighters",
};
const SHORT_LABEL: Record<AccuracyMetricKey, string> = {
  top1: "Top-1 pairing",
  top3: "Top-3 pairings",
  top5: "Top-5 pairings",
  fighter_top5: "Headliner in top-5 fighters",
};

export const NO_LIVE_YET = "No live results yet - the first will appear once an upcoming main event is announced.";
export const ESTIMATE_EXPLAINER =
  "The estimate starts from the historical backtest and moves up or down automatically each time a main event is announced.";

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** An estimate is meaningful once there is a backtest prior or at least one live result. */
function hasEstimate(a: AccuracyResponse, m: AccuracyMetric | undefined): m is AccuracyMetric {
  return !!m && m.estimate !== null && m.estimate !== undefined && (m.backtest_rate !== null || a.n_scored_events > 0);
}

const interval = (m: AccuracyMetric) => (m.low === null || m.high === null ? "—" : `${pct(m.low, 0)}–${pct(m.high, 0)}`);

/** "Based on the historical backtest + N live events (M awaiting announcement)." */
export function basisText(a: AccuracyResponse): string {
  const anyBacktest = Object.values(a.metrics).some((m) => m && m.backtest_rate !== null);
  const live = plural(a.n_scored_events, "live event");
  const pending = `${a.pending_events} awaiting announcement`;
  return anyBacktest ? `Based on the historical backtest + ${live} (${pending}).` : `Based on ${live} (${pending}); no backtest available yet.`;
}

function Tile({ a, k, detail }: { a: AccuracyResponse; k: AccuracyMetricKey; detail?: boolean }) {
  const m = a.metrics[k];
  const ok = hasEstimate(a, m);
  return (
    <div className="acc-tile">
      <div className="acc-label">{ACCURACY_LABEL[k]}</div>
      <div className="acc-value" aria-label={ok ? `Estimated ${pct(m.estimate, 0)}` : "No estimate yet"}>{ok ? pct(m.estimate, 0) : "—"}</div>
      <div className="acc-ci">
        {ok ? (
          <>
            90% interval <strong className="tabular">{interval(m)}</strong>
          </>
        ) : (
          "No backtest or live results yet"
        )}
      </div>
      {m && (
        <div className="acc-sub tabular">
          Backtest {pct(m.backtest_rate, 0)} · Live {a.n_scored_events > 0 ? `${m.live_hits}/${a.n_scored_events}` : "—"}
          {detail && m.live_rate !== null && ` (${pct(m.live_rate, 0)})`}
        </div>
      )}
    </div>
  );
}

/** Backtest hit rates for all events and for events whose booking was already public. */
function OverallBacktest({ o }: { o: NonNullable<AccuracyResponse["backtest_overall"]> }) {
  const all = o.all_events!;
  const pub = o.already_public;
  return (
    <div className="acc-overall">
      <div>
        <span className="acc-label">All events, {o.horizon_days} days ahead (backtest)</span>
        <span className="acc-overall-nums">
          #1 pick <strong>{pct(all.top1, 0)}</strong> · top 3 <strong>{pct(all.top3, 0)}</strong> · top 5 <strong>{pct(all.top5, 0)}</strong>
        </span>
      </div>
      {o.numbered && (
        <div>
          <span className="acc-label">Numbered (PPV) events, {o.horizon_days} days ahead</span>
          <span className="acc-overall-nums">
            #1 pick <strong>{pct(o.numbered.top1, 0)}</strong> · top 3 <strong>{pct(o.numbered.top3, 0)}</strong> · top 5 <strong>{pct(o.numbered.top5, 0)}</strong>
          </span>
        </div>
      )}
      {pub && (
        <div>
          <span className="acc-label">When the booking is already public (rankings / reports)</span>
          <span className="acc-overall-nums">
            #1 pick <strong>{pct(pub.top1, 0)}</strong> · top 3 <strong>{pct(pub.top3, 0)}</strong> · top 5 <strong>{pct(pub.top5, 0)}</strong>
          </span>
        </div>
      )}
    </div>
  );
}

/** Dashboard card: the three headline accuracy numbers. */
export function AccuracyCard() {
  const st = useApi((s) => api.accuracy(s), []);
  const a = st.data;
  return (
    <Card
      className="card-feature"
      title="How accurate is the engine?"
      sub="Current estimated hit rates, with 90% intervals"
      actions={<Link className="small" to="/model#accuracy">Full track record →</Link>}
    >
      {st.error && !a ? (
        <div className="small muted">Accuracy record unavailable: {st.error.message}</div>
      ) : !a ? (
        <Skeleton height={132} />
      ) : (
        <>
          {a.backtest_overall?.all_events && <OverallBacktest o={a.backtest_overall} />}
          <div className="small secondary" style={{ margin: "4px 0 8px" }}>
            <strong>Before anything is public</strong> - the hardest case, and what the live track record scores:
          </div>
          <div className="acc-grid">
            {(["top3", "top5", "fighter_top5"] as const).map((k) => <Tile key={k} a={a} k={k} />)}
          </div>
          <div className="acc-foot">
            <span>
              <strong>{basisText(a)}</strong> {a.n_scored_events === 0 && <span className="muted">{NO_LIVE_YET}</span>}
            </span>
            {a.updated_at && <span className="tiny muted">Updated {dateTime(a.updated_at)}</span>}
          </div>
        </>
      )}
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ model performance section

/** 0-100% meter: 90% interval band, estimate marker, backtest tick, live rate dot. */
function Meter({ m }: { m: AccuracyMetric }) {
  const x = (v: number) => `${Math.max(0, Math.min(100, v * 100))}%`;
  return (
    <div className="meter" role="img" aria-label={`Estimate ${pct(m.estimate, 0)}, interval ${interval(m)}, backtest ${pct(m.backtest_rate, 0)}, live ${pct(m.live_rate, 0)}`}>
      <div className="meter-track" />
      {m.low !== null && m.high !== null && <div className="meter-band" style={{ left: x(m.low), width: `calc(${x(m.high)} - ${x(m.low)})` }} />}
      {m.backtest_rate !== null && <div className="meter-bt" style={{ left: x(m.backtest_rate) }} />}
      {m.live_rate !== null && <div className="meter-live" style={{ left: x(m.live_rate) }} />}
      {m.estimate !== null && <div className="meter-est" style={{ left: x(m.estimate) }} />}
    </div>
  );
}

function ResultBadgeFor({ e }: { e: AccuracyEvent }) {
  const r = e.actual_rank;
  if (r === null) return <Badge tone="critical">Miss</Badge>;
  if (r === 1) return <Badge tone="good">Hit · #1</Badge>;
  if (r <= 3) return <Badge tone="good">Top-3 hit</Badge>;
  if (r <= 5) return <Badge tone="good">Top-5 hit</Badge>;
  return <Badge tone="critical">Miss</Badge>;
}

const KEYS: AccuracyMetricKey[] = ["top1", "top3", "top5", "fighter_top5"];

export function AccuracySection() {
  const st = useApi((s) => api.accuracy(s), []);
  const ref = useRef<HTMLDivElement>(null);
  const a = st.data;
  useEffect(() => {
    if (a && window.location.hash === "#accuracy") ref.current?.scrollIntoView({ block: "start" });
  }, [a]);

  return (
    <div id="accuracy" ref={ref} style={{ scrollMarginTop: 16 }}>
      <Card className="card-feature" title="How accurate is it? Live track record" sub="Prospective predictions, scored as main events are announced">
        {st.error && !a && <ErrorPanel error={st.error} onRetry={st.reload} title="Live accuracy unavailable" />}
        {!a && !st.error && <Skeleton height={220} />}
        {a && (
          <div className="stack" style={{ gap: 18 }}>
            <p style={{ margin: 0 }} className="secondary">
              <strong style={{ color: "var(--text-primary)" }}>{ESTIMATE_EXPLAINER}</strong> {basisText(a)}
            </p>
            <div className="acc-grid four">
              {KEYS.map((k) => <Tile key={k} a={a} k={k} detail />)}
            </div>

            <div>
              <h3 style={{ marginBottom: 10 }}>Backtest vs live</h3>
              <div className="table-wrap">
                <table className="table compact">
                  <caption className="sr-only">Backtest and live accuracy per metric</caption>
                  <thead>
                    <tr>
                      <th scope="col">Metric</th>
                      <th scope="col" className="num">Backtest</th>
                      <th scope="col" className="num">Live</th>
                      <th scope="col" className="num">Estimate</th>
                      <th scope="col" className="num">90% interval</th>
                      <th scope="col" style={{ minWidth: 180 }}>0 – 100%</th>
                    </tr>
                  </thead>
                  <tbody>
                    {KEYS.map((k) => {
                      const m = a.metrics[k];
                      if (!m) return null;
                      const ok = hasEstimate(a, m);
                      return (
                        <tr key={k}>
                          <td className="strong">{SHORT_LABEL[k]}</td>
                          <td className="num">{pct(m.backtest_rate)}</td>
                          <td className="num nowrap">
                            {a.n_scored_events > 0 ? (
                              <>
                                {pct(m.live_rate)} <span className="muted tiny">({m.live_hits}/{a.n_scored_events})</span>
                              </>
                            ) : (
                              "—"
                            )}
                          </td>
                          <td className="num strong accent">{ok ? pct(m.estimate) : "—"}</td>
                          <td className="num nowrap">{ok ? interval(m) : "—"}</td>
                          <td>{ok ? <Meter m={m} /> : <span className="muted small">—</span>}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="meter-legend mt-8">
                <span><i style={{ width: 4, height: 12, background: "var(--accent)" }} /> Current estimate</span>
                <span><i style={{ width: 16, height: 8, background: "var(--accent)", opacity: 0.22 }} /> 90% interval</span>
                <span><i style={{ width: 2, height: 14, background: "var(--text-primary)" }} /> Backtest</span>
                <span><i style={{ width: 8, height: 8, borderRadius: "50%", border: "2px solid var(--text-primary)" }} /> Live so far</span>
              </div>
              <div className="small secondary mt-8">
                Live log loss {fixed(a.live_log_loss, 2)} · backtest model {a.backtest_model ?? "—"}
                {a.backtest_generated_at && <> (backtest {dateTime(a.backtest_generated_at)})</>}
                {a.updated_at && <> · updated {dateTime(a.updated_at)}</>}
              </div>
            </div>

            <div>
              <h3 style={{ marginBottom: 10 }}>Scored events</h3>
              {a.events.length === 0 ? (
                <div className="card" style={{ background: "var(--surface-2)" }}>
                  <EmptyState title="No live results yet">
                    {NO_LIVE_YET} {a.pending_events > 0 && `${plural(a.pending_events, "event")} with a logged prediction ${a.pending_events === 1 ? "is" : "are"} waiting.`}
                  </EmptyState>
                </div>
              ) : (
                <div className="card card-flush">
                  <DataTable<AccuracyEvent>
                    compact
                    caption="Live predictions scored against the announced main event"
                    rows={a.events}
                    rowKey={(e, i) => `${e.event_name}-${e.predicted_at}-${i}`}
                    initialSort={{ key: "date", dir: "desc" }}
                    maxHeight={520}
                    columns={[
                      {
                        key: "event",
                        header: "Event",
                        sortValue: (e) => e.event_name,
                        render: (e) => (
                          <span className="stack" style={{ gap: 0 }}>
                            <span className="strong nowrap">{e.event_name}</span>
                            <span className="tiny muted nowrap">predicted {date(e.predicted_at?.slice(0, 10))}{e.days_ahead !== null ? ` · ${e.days_ahead} days ahead` : ""}</span>
                          </span>
                        ),
                      },
                      { key: "date", header: "Date", sortValue: (e) => e.event_date, render: (e) => <span className="nowrap">{date(e.event_date)}</span> },
                      {
                        key: "pick",
                        header: "Predicted top pick",
                        render: (e) => (
                          <span>
                            {e.top_pick} <span className="muted tiny nowrap">({prob(e.top_pick_probability)})</span>
                          </span>
                        ),
                      },
                      {
                        key: "actual",
                        header: "Actual main event",
                        render: (e) => (
                          <span>
                            {e.actual ?? "—"}{" "}
                            {e.outcome_kind && <Badge tone="outline">{e.outcome_kind === "actual" ? "took place" : e.outcome_kind}</Badge>}
                          </span>
                        ),
                      },
                      {
                        key: "rank",
                        header: "Model's rank for it",
                        numeric: true,
                        sortValue: (e) => e.actual_rank ?? 999,
                        render: (e) =>
                          e.actual_rank === null ? (
                            <span className="muted nowrap">not in top 50</span>
                          ) : (
                            <span className="nowrap">
                              <strong>#{e.actual_rank}</strong> <span className="muted tiny">({prob(e.actual_probability)})</span>
                            </span>
                          ),
                      },
                      {
                        key: "result",
                        header: "Result",
                        sortValue: (e) => e.actual_rank ?? 999,
                        render: (e) => (
                          <span className="stack" style={{ gap: 3, alignItems: "flex-start" }}>
                            <ResultBadgeFor e={e} />
                            {e.fighter_top5_hit !== null && (
                              <span className="tiny muted nowrap">headliner in top-5 fighters: {e.fighter_top5_hit ? "yes" : "no"}</span>
                            )}
                          </span>
                        ),
                      },
                    ]}
                  />
                </div>
              )}
            </div>

            {a.method && (
              <details className="disclosure">
                <summary>How the estimate is computed</summary>
                <p className="small secondary" style={{ margin: "6px 0 0" }}>{a.method}</p>
              </details>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}
