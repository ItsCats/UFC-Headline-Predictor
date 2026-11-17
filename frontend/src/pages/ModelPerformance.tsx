/** Model Performance: walk-forward backtest comparison, breakdowns, calibration, feature importance, ablations. */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api, isStaticMode } from "../api/client";
import { useApi } from "../api/hooks";
import type { CalibrationSeries, ModelPerformanceResponse } from "../api/types";
import { AccuracySection } from "../components/Accuracy";
import { AtAGlance } from "../components/AtAGlance";
import { LiveRecord } from "../components/LiveRecord";
import { TrustPanel } from "../components/TrustPanel";
import { Badge } from "../components/Badges";
import { ChartLegend, ThemedTooltip, useAxisProps, type SeriesSpec } from "../components/charts";
import { Card, PageHeader, Segmented } from "../components/Common";
import { DataTable } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { IconGauge } from "../components/Icons";
import { EmptyState, SkeletonCard } from "../components/States";
import { dateTime, fixed, num, pct, signed } from "../lib/format";
import { useChartColors } from "../lib/theme";
import { ModelName } from "../components/ModelName";

type Metric = "top1" | "top3" | "log_loss";
const METRICS: { key: Metric; label: string }[] = [
  { key: "top1", label: "Top-1" },
  { key: "top3", label: "Top-3" },
  { key: "log_loss", label: "Log loss" },
];
const fmtMetric = (m: Metric) => (v: number) => (m === "log_loss" ? v.toFixed(2) : pct(v, v > 0 && v < 0.1 ? 1 : 0));
/** Zero-based domain whose top hugs the data (rates capped at 100%) so small accuracies stay readable. */
const metricDomain = (m: Metric): [number, (max: number) => number] => [
  0,
  (max: number) => (m === "log_loss" ? Math.ceil(max * 1.1) || 1 : Math.min(1, Math.max(0.05, Math.ceil(max * 1.15 * 20) / 20))),
];
const MAX_PLOTTED = 4;
const round4 = (x: number) => Math.round(x * 1e4) / 1e4;

function ModelPicker({ models, selected, onToggle, colorOf }: {
  models: string[]; selected: string[]; onToggle: (m: string) => void; colorOf: (m: string) => string;
}) {
  return (
    <div className="row" style={{ gap: 6 }} role="group" aria-label="Models shown in charts">
      {models.map((m) => {
        const on = selected.includes(m);
        return (
          <button key={m} type="button" className="btn btn-sm" aria-pressed={on} onClick={() => onToggle(m)}
            disabled={!on && selected.length >= MAX_PLOTTED} style={{ opacity: on ? 1 : 0.55 }}
            title={!on && selected.length >= MAX_PLOTTED ? `At most ${MAX_PLOTTED} models at once` : undefined}>
            <span className="legend-swatch" style={{ background: on ? colorOf(m) : "transparent", border: `1px solid ${colorOf(m)}` }} />
            {m}
          </button>
        );
      })}
    </div>
  );
}

/** Long rows (dim, model, metrics) -> wide rows keyed by model for Recharts. */
function pivot<T extends { model: string }>(rows: T[], dim: keyof T, metric: Metric, models: string[]) {
  const map = new Map<string | number, Record<string, number | string>>();
  for (const r of rows) {
    if (!models.includes(r.model)) continue;
    const k = r[dim] as unknown as string | number;
    const row = map.get(k) ?? { dim: k };
    const v = (r as unknown as Record<string, number>)[metric];
    if (typeof v === "number") row[r.model] = v;
    if ("n_events" in r) row[`${r.model}__n`] = (r as unknown as { n_events: number }).n_events;
    map.set(k, row);
  }
  return [...map.values()];
}

function BreakdownLine({ data, series, metric, xLabel }: { data: Record<string, number | string>[]; series: SeriesSpec[]; metric: Metric; xLabel: (v: unknown) => string }) {
  const c = useChartColors();
  const axis = useAxisProps();
  if (data.length === 0) return <EmptyState title="No data" />;
  return (
    <>
      <ChartLegend series={series} kind="line" />
      <div className="chart-box" style={{ height: 240 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis dataKey="dim" tickFormatter={xLabel} {...axis} />
            <YAxis tickFormatter={fmtMetric(metric)} width={44} domain={metricDomain(metric)} {...axis} />
            <Tooltip content={<ThemedTooltip fmt={fmtMetric(metric)} labelFmt={xLabel} />} />
            {series.map((s) => (
              <Line key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} dot={{ r: 3, strokeWidth: 0, fill: s.color }} connectNulls />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function BreakdownBars({ data, series, metric }: { data: Record<string, number | string>[]; series: SeriesSpec[]; metric: Metric }) {
  const c = useChartColors();
  const axis = useAxisProps();
  if (data.length === 0) return <EmptyState title="No data" />;
  return (
    <>
      <ChartLegend series={series} />
      <div className="chart-box" style={{ height: 240 }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }} barGap={2} barCategoryGap="22%">
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis dataKey="dim" tickFormatter={(v: string) => String(v).replace("_", " ")} {...axis} interval={0} />
            <YAxis tickFormatter={fmtMetric(metric)} width={44} domain={metricDomain(metric)} {...axis} />
            <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={fmtMetric(metric)} />} />
            {series.map((s) => (
              <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} radius={[3, 3, 0, 0]} maxBarSize={28} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function Reliability({ series, models, colorOf }: { series: CalibrationSeries[]; models: string[]; colorOf: (m: string) => string }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const shown = series.filter((s) => models.includes(s.model) && s.bins.length > 0);
  if (shown.length === 0) return <EmptyState title="No calibration bins for the selected models" />;
  const maxP = Math.max(0.05, ...shown.flatMap((s) => s.bins.flatMap((b) => [b.p_mean, b.freq])));
  const lim = Math.min(1, Math.ceil(maxP * 10) / 10);
  const step = lim <= 0.3 ? 0.05 : lim <= 0.6 ? 0.1 : 0.2;
  const ticks = Array.from({ length: Math.floor(lim / step + 1e-9) + 1 }, (_, i) => round4(i * step));
  const legend: SeriesSpec[] = shown.map((s) => ({ key: s.model, label: `${s.model} (ECE ${fixed(s.ece, 4)})`, color: colorOf(s.model) }));
  return (
    <>
      {legend.length >= 2 ? <ChartLegend series={legend} /> : <div className="small secondary" style={{ marginBottom: 8 }}>{legend[0].label}</div>}
      <div className="chart-box" style={{ height: 280 }}>
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
            <CartesianGrid stroke={c.grid} />
            <XAxis type="number" dataKey="p_mean" name="Predicted" domain={[0, lim]} ticks={ticks} tickFormatter={(v: number) => pct(v, 0)} {...axis}
              label={{ value: "Predicted probability", position: "insideBottom", offset: -10, fill: c.axis, fontSize: 11.5 }} />
            <YAxis type="number" dataKey="freq" name="Observed" domain={[0, lim]} ticks={ticks} tickFormatter={(v: number) => pct(v, 0)} width={44} {...axis} />
            <ZAxis type="number" dataKey="count" range={[40, 220]} name="Rows" />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: lim, y: lim }]} stroke={c.axis} strokeDasharray="4 4" ifOverflow="hidden" />
            <Tooltip
              cursor={{ strokeDasharray: "3 3" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const b = payload[0].payload as { p_mean: number; freq: number; count: number; model: string };
                return (
                  <div className="chart-tooltip">
                    <div className="t-title">{b.model}</div>
                    <div className="t-row"><span>Mean predicted</span><span>{pct(b.p_mean)}</span></div>
                    <div className="t-row"><span>Observed frequency</span><span>{pct(b.freq)}</span></div>
                    <div className="t-row"><span>Rows in bin</span><span>{num(b.count)}</span></div>
                  </div>
                );
              }}
            />
            {shown.map((s) => (
              <Scatter key={s.model} name={s.model} data={s.bins.map((b) => ({ ...b, model: s.model }))} fill={colorOf(s.model)} line={{ stroke: colorOf(s.model), strokeWidth: 2 }} stroke={c.surface} strokeWidth={2} />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="tiny muted">Dashed diagonal = perfect calibration. Marker size ∝ number of rows in the bin.</div>
    </>
  );
}

function Importance({ rows }: { rows: ModelPerformanceResponse["feature_importance"] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const data = rows.filter((r) => r.importance !== null).sort((a, b) => (b.importance ?? 0) - (a.importance ?? 0)).slice(0, 20);
  if (data.length === 0) return <EmptyState title="No feature importance available" />;
  const narrow = typeof window !== "undefined" && window.innerWidth < 520;
  const methods = [...new Set(data.map((d) => d.method))];
  return (
    <>
      <div className="small secondary" style={{ marginBottom: 8 }}>Method: {methods.join(", ")}</div>
      <div className="chart-box" style={{ height: data.length * 24 + 40 }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }} barCategoryGap={4}>
            <CartesianGrid horizontal={false} stroke={c.grid} />
            <XAxis type="number" {...axis} tickFormatter={(v: number) => (Math.abs(v) < 10 ? v.toFixed(2) : num(v))} />
            <YAxis type="category" dataKey="label" width={narrow ? 120 : 210} interval={0} {...axis} tick={{ ...axis.tick, fill: c.text }} />
            <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => v.toFixed(4)} extra={(r) => `${r.feature as string} · ${r.method as string}`} />} />
            <Bar dataKey="importance" name="Importance" fill={c.series[0]} radius={[0, 4, 4, 0]} maxBarSize={14} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function Correlation({ v }: { v: number }) {
  const w = Math.min(50, Math.abs(v) * 50);
  return (
    <span className="row" style={{ flexWrap: "nowrap", gap: 8 }}>
      <span className="tabular" style={{ width: 46, textAlign: "right" }}>{signed(v, 2)}</span>
      <span style={{ position: "relative", width: 80, height: 8, background: "var(--surface-3)", flex: "none" }} aria-hidden="true">
        <span style={{ position: "absolute", left: "50%", top: -2, bottom: -2, width: 1, background: "var(--text-muted)" }} />
        <span style={{ position: "absolute", top: 0, bottom: 0, background: v >= 0 ? "var(--accent)" : "var(--text-muted)", left: v >= 0 ? "50%" : `${50 - w}%`, width: `${w}%` }} />
      </span>
    </span>
  );
}

export function ModelPerformance() {
  const st = useApi((s) => api.modelPerformance(s), []);
  const [metric, setMetric] = useState<Metric>("top1");
  const [picked, setPicked] = useState<string[] | null>(null);
  const c = useChartColors();
  const d = st.data;

  const allModels = useMemo(() => {
    if (!d) return [];
    // the selected model comes first so it always gets the accent colour ("our pick")
    const ms = d.selected_model ? [d.selected_model] : [];
    for (const r of [...d.comparison, ...d.by_horizon, ...d.by_year, ...d.calibration]) if (!ms.includes(r.model)) ms.push(r.model);
    return ms;
  }, [d]);
  // Colour follows the model (selected model first, then the comparison order), never its rank in a filtered view.
  const colorOf = (m: string) => c.series[Math.max(0, allModels.indexOf(m)) % c.series.length];
  const shown = picked ?? (d ? [d.selected_model, ...allModels.filter((m) => m !== d.selected_model)].filter((m): m is string => !!m).slice(0, 3) : []);
  const toggle = (m: string) => setPicked((p) => {
    const cur = p ?? shown;
    return cur.includes(m) ? cur.filter((x) => x !== m) : cur.length < MAX_PLOTTED ? [...cur, m] : cur;
  });
  const seriesFor = shown.map((m) => ({ key: m, label: m, color: colorOf(m) }));

  return (
    <>
      <PageHeader title="Model accuracy & performance">
        Walk-forward backtest: each past event is predicted using only data available before it. Compare models, horizons and eras, and check
        whether the probabilities are calibrated.
      </PageHeader>
      {d && d.available && <div style={{ marginBottom: 20 }}><AtAGlance d={d} /></div>}
      {isStaticMode() && <div style={{ marginBottom: 20 }}><TrustPanel /></div>}
      <div style={{ marginBottom: 20 }}>
        <AccuracySection />
        <LiveRecord />
      </div>
      <h2 style={{ fontSize: 20, margin: "8px 0 14px" }}>Historical backtest</h2>
      {st.error && <ErrorPanel error={st.error} onRetry={st.reload} title="Could not load model performance" />}
      {!d && !st.error && <div className="stack"><SkeletonCard height={200} /><div className="grid grid-2"><SkeletonCard height={240} /><SkeletonCard height={240} /></div></div>}
      {d && !d.available && (
        <div className="card">
          <EmptyState title="No backtest results yet" icon={<IconGauge size={28} />}>
            {d.message ?? "The model has not been trained / backtested."} {isStaticMode() ? "" : <>Start a Train or Backtest job on the <Link to="/sources">Data Sources</Link> page.</>}
          </EmptyState>
        </div>
      )}
      {d && d.available && (
        <div className="stack">
          <div className="small secondary">
            Headliner model <ModelName kind="headliner" /> <span className="muted">({d.selected_model ?? "—"})</span> · generated {dateTime(d.generated_at)}
            {d.baselines_note && <div className="muted mt-8">{d.baselines_note}</div>}
          </div>

          <Card title="Model comparison" sub="Primary horizon, all test years pooled · selected model highlighted" flush>
            <DataTable
              rows={d.comparison}
              rowKey={(r) => r.model}
              rowClassName={(r) => (r.model === d.selected_model ? "selected" : undefined)}
              initialSort={{ key: "top1", dir: "desc" }}
              columns={[
                {
                  key: "model",
                  header: "Model",
                  sortValue: (r) => r.model,
                  render: (r) => (
                    <span className="row nowrap" style={{ gap: 6, flexWrap: "nowrap" }}>
                      <span className="legend-swatch" style={{ background: colorOf(r.model) }} />
                      <span className="strong">{r.model}</span>
                      {r.model === d.selected_model && <Badge tone="accent">selected</Badge>}
                    </span>
                  ),
                },
                { key: "top1", header: "Top-1", numeric: true, sortValue: (r) => r.top1, render: (r) => pct(r.top1) },
                { key: "top3", header: "Top-3", numeric: true, sortValue: (r) => r.top3, render: (r) => pct(r.top3) },
                { key: "top5", header: "Top-5", numeric: true, sortValue: (r) => r.top5, render: (r) => pct(r.top5) },
                { key: "ll", header: "Log loss", numeric: true, title: "Lower is better", sortValue: (r) => r.log_loss, render: (r) => fixed(r.log_loss) },
                { key: "brier", header: "Brier", numeric: true, title: "Lower is better", sortValue: (r) => r.brier, render: (r) => fixed(r.brier) },
                { key: "ece", header: "ECE", numeric: true, title: "Expected calibration error (lower is better)", sortValue: (r) => r.ece, render: (r) => fixed(r.ece, 4) },
                { key: "f1", header: "Fighter top-1", numeric: true, sortValue: (r) => r.fighter_top1, render: (r) => pct(r.fighter_top1) },
                { key: "f5", header: "Fighter top-5", numeric: true, sortValue: (r) => r.fighter_top5, render: (r) => pct(r.fighter_top5) },
                { key: "n", header: "Events", numeric: true, sortValue: (r) => r.n_events, render: (r) => num(r.n_events) },
              ]}
            />
          </Card>

          <Card
            title="Breakdowns"
            sub="Choose the metric and up to four models"
            actions={<Segmented label="Metric" options={METRICS} value={metric} onChange={setMetric} />}
          >
            <ModelPicker models={allModels} selected={shown} onToggle={toggle} colorOf={colorOf} />
            <div className="grid grid-2 mt-16">
              <div>
                <h3 style={{ marginBottom: 8 }}>By prediction horizon</h3>
                <BreakdownLine data={pivot(d.by_horizon, "horizon_days", metric, shown).sort((a, b) => Number(a.dim) - Number(b.dim))} series={seriesFor} metric={metric} xLabel={(v) => `${v} d`} />
              </div>
              <div>
                <h3 style={{ marginBottom: 8 }}>By year</h3>
                <BreakdownLine data={pivot(d.by_year, "year", metric, shown).sort((a, b) => Number(a.dim) - Number(b.dim))} series={seriesFor} metric={metric} xLabel={(v) => String(v)} />
              </div>
              <div>
                <h3 style={{ marginBottom: 8 }}>By era</h3>
                <BreakdownBars data={pivot(d.by_era, "era", metric, shown)} series={seriesFor} metric={metric} />
              </div>
              <div>
                <h3 style={{ marginBottom: 8 }}>By event type</h3>
                <BreakdownBars data={pivot(d.by_event_type, "event_type", metric, shown)} series={seriesFor} metric={metric} />
              </div>
            </div>
          </Card>

          <div className="grid grid-2">
            <Card title="Calibration · matchups" sub="Reliability diagram: P(pairing headlines) vs observed rate">
              <Reliability series={d.calibration} models={shown} colorOf={colorOf} />
            </Card>
            <Card title="Calibration · fighters" sub="P(fighter headlines) vs observed rate">
              <Reliability series={d.fighter_calibration} models={shown} colorOf={colorOf} />
            </Card>
          </div>

          <div className="grid grid-2">
            <Card title="Feature importance" sub={`Top 20 features of ${d.selected_model ?? "the selected model"}`}>
              <Importance rows={d.feature_importance} />
            </Card>
            <Card title="Factor analysis" sub="Univariate: correlation with headlining, and the headline rate among candidates in the feature's top vs bottom decile" flush>
              <DataTable
                compact
                rows={d.factor_analysis}
                rowKey={(r) => r.feature}
                initialSort={{ key: "corr", dir: "desc" }}
                maxHeight={560}
                empty={<EmptyState title="No factor analysis" />}
                columns={[
                  { key: "label", header: "Feature", sortValue: (r) => r.label, render: (r) => <span title={r.feature}>{r.label}</span> },
                  { key: "corr", header: "Correlation", sortValue: (r) => (r.correlation === null ? null : Math.abs(r.correlation)), render: (r) => (r.correlation === null ? "—" : <Correlation v={r.correlation} />) },
                  { key: "top", header: "Top 10%", title: "Headline rate in the top decile of this feature", numeric: true, sortValue: (r) => r.headliner_rate_top_decile, render: (r) => pct(r.headliner_rate_top_decile) },
                  { key: "bot", header: "Bottom 10%", title: "Headline rate in the bottom decile of this feature", numeric: true, sortValue: (r) => r.headliner_rate_bottom_decile, render: (r) => pct(r.headliner_rate_bottom_decile) },
                ]}
              />
            </Card>
          </div>

          <div className="grid grid-2">
            <Card title="Candidate recall" sub="Share of actual main events (pairs / fighters) that were in the candidate set" flush>
              <DataTable
                compact
                rows={d.candidate_recall}
                rowKey={(r) => r.horizon_days}
                empty={<EmptyState title="No candidate recall data" />}
                columns={[
                  { key: "h", header: "Horizon", sortValue: (r) => r.horizon_days, render: (r) => `${r.horizon_days} days` },
                  { key: "pair", header: "Pair recall", numeric: true, sortValue: (r) => r.pair_recall, render: (r) => pct(r.pair_recall) },
                  { key: "fighter", header: "Fighter recall", numeric: true, sortValue: (r) => r.fighter_recall, render: (r) => pct(r.fighter_recall) },
                ]}
              />
            </Card>
            <Card title="Ablations" sub="Selected model retrained without a feature group" flush>
              <DataTable
                compact
                rows={d.ablations}
                rowKey={(r) => r.name}
                empty={<EmptyState title="No ablation results" />}
                columns={[
                  { key: "name", header: "Variant", sortValue: (r) => r.name, render: (r) => (<span className="stack" style={{ gap: 0 }}><span className="strong">{r.name}</span><span className="tiny muted">{r.description}</span></span>) },
                  { key: "t1", header: "Top-1", numeric: true, sortValue: (r) => r.top1, render: (r) => pct(r.top1) },
                  { key: "t3", header: "Top-3", numeric: true, sortValue: (r) => r.top3, render: (r) => pct(r.top3) },
                  { key: "ll", header: "Log loss", numeric: true, sortValue: (r) => r.log_loss, render: (r) => fixed(r.log_loss) },
                ]}
              />
            </Card>
          </div>

          {d.config && Object.keys(d.config).length > 0 && (
            <details className="disclosure card">
              <summary style={{ marginTop: 0, fontWeight: 650, color: "var(--text-primary)" }}>Backtest configuration</summary>
              <pre className="code">{JSON.stringify(d.config, null, 2)}</pre>
            </details>
          )}
        </div>
      )}
    </>
  );
}
