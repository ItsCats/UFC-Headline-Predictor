/** Trends: per-year finish/KO/submission rates, fight length, pace and internationalisation. */
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import { useApi } from "../../api/hooks";
import { normalizeTrends } from "../../api/insights";
import type { TrendRow } from "../../api/types";
import { ChartLegend, ThemedTooltip, useAxisProps, type SeriesSpec } from "../../components/charts";
import { Card } from "../../components/Common";
import { DataTable } from "../../components/DataTable";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { DivisionSelect, ResponseMeta, StaticFilterNote } from "./shared";

function Lines({ rows, series, fmt, domain, height = 240 }: {
  rows: TrendRow[]; series: SeriesSpec[]; fmt: (v: number) => string; domain?: [number, number]; height?: number;
}) {
  const c = useChartColors();
  const axis = useAxisProps();
  const present = series.filter((s) => rows.some((r) => typeof r[s.key as keyof TrendRow] === "number"));
  if (present.length === 0) return <EmptyState title="No data for this chart" />;
  return (
    <>
      <ChartLegend series={present} kind="line" />
      <div className="chart-box" style={{ height }}>
        <ResponsiveContainer>
          <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis dataKey="year" minTickGap={20} {...axis} />
            <YAxis domain={domain ?? ["auto", "auto"]} tickFormatter={fmt} width={44} {...axis} />
            <Tooltip content={<ThemedTooltip fmt={fmt} extra={(r) => (r.bouts ? `${num(r.bouts as number)} bouts` : null)} />} />
            {present.map((s) => (
              <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} dot={false} activeDot={{ r: 4 }} connectNulls />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function VolumeBars({ rows }: { rows: TrendRow[] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  if (!rows.some((r) => r.events !== null)) return <EmptyState title="No event counts" />;
  return (
    <div className="chart-box" style={{ height: 240 }}>
      <ResponsiveContainer>
        <BarChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }} barCategoryGap={2}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis dataKey="year" minTickGap={20} {...axis} />
          <YAxis width={36} allowDecimals={false} {...axis} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => num(v)} extra={(r) => (r.bouts ? `${num(r.bouts as number)} bouts` : null)} />} />
          <Bar dataKey="events" name="Events" fill={c.series[0]} radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function TrendsTab() {
  const [division, setDivision] = useState("");
  const st = useApi((s) => api.insights("trends", { division: division || undefined }, s).then(normalizeTrends), [division]);
  const c = useChartColors();
  const rateSeries: SeriesSpec[] = [
    { key: "finish_rate", label: "Finish rate", color: c.series[0] },
    { key: "ko_rate", label: "KO/TKO rate", color: c.series[1] },
    { key: "sub_rate", label: "Submission rate", color: c.series[2] },
  ];
  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <DivisionSelect value={division} onChange={setDivision} />
        <StaticFilterNote />
      </div>
      <Async state={st} skeleton={<SkeletonCard height={360} />} errorTitle="Trend data unavailable">
        {(d) => (
          <ResponseMeta data={d}>
            {d.years.length === 0 ? (
              <div className="card"><EmptyState title="No yearly data">No completed bouts match this filter.</EmptyState></div>
            ) : (
              <>
                <Card title="Finish rates over time" sub={division || "All divisions"}>
                  <Lines rows={d.years} series={rateSeries} fmt={(v) => pct(v, 0)} domain={[0, 1]} height={280} />
                </Card>
                <div className="grid grid-2">
                  <Card title="Average fight length" sub="Minutes per bout">
                    <Lines rows={d.years} series={[{ key: "avg_fight_minutes", label: "Avg minutes", color: c.series[0] }]} fmt={(v) => v.toFixed(1)} />
                  </Card>
                  <Card title="International share" sub="Share of events held outside the USA">
                    <Lines rows={d.years} series={[{ key: "international_share", label: "Outside USA", color: c.series[0] }]} fmt={(v) => pct(v, 0)} domain={[0, 1]} />
                  </Card>
                  <Card title="Striking pace" sub="Significant strikes landed per minute">
                    <Lines rows={d.years} series={[{ key: "sig_strikes_per_min", label: "Sig. strikes / min", color: c.series[0] }]} fmt={(v) => v.toFixed(1)} />
                  </Card>
                  <Card title="Events per year">
                    <VolumeBars rows={d.years} />
                  </Card>
                </div>
                <details className="disclosure card">
                  <summary style={{ marginTop: 0, fontWeight: 650, color: "var(--text-primary)" }}>Table view</summary>
                  <div className="mt-8">
                    <DataTable
                      compact
                      rows={d.years}
                      rowKey={(r) => r.year}
                      initialSort={{ key: "year", dir: "desc" }}
                      maxHeight={420}
                      columns={[
                        { key: "year", header: "Year", sortValue: (r) => r.year, render: (r) => r.year },
                        { key: "events", header: "Events", numeric: true, sortValue: (r) => r.events, render: (r) => num(r.events) },
                        { key: "bouts", header: "Bouts", numeric: true, sortValue: (r) => r.bouts, render: (r) => num(r.bouts) },
                        { key: "fin", header: "Finish", numeric: true, sortValue: (r) => r.finish_rate, render: (r) => pct(r.finish_rate) },
                        { key: "ko", header: "KO/TKO", numeric: true, sortValue: (r) => r.ko_rate, render: (r) => pct(r.ko_rate) },
                        { key: "sub", header: "Sub", numeric: true, sortValue: (r) => r.sub_rate, render: (r) => pct(r.sub_rate) },
                        { key: "dec", header: "Decision", numeric: true, sortValue: (r) => r.decision_rate, render: (r) => pct(r.decision_rate) },
                        { key: "min", header: "Avg min", numeric: true, sortValue: (r) => r.avg_fight_minutes, render: (r) => (r.avg_fight_minutes === null ? "—" : r.avg_fight_minutes.toFixed(1)) },
                        { key: "spm", header: "Sig str/min", numeric: true, sortValue: (r) => r.sig_strikes_per_min, render: (r) => (r.sig_strikes_per_min === null ? "—" : r.sig_strikes_per_min.toFixed(2)) },
                        { key: "intl", header: "Outside USA", numeric: true, sortValue: (r) => r.international_share, render: (r) => pct(r.international_share) },
                      ]}
                    />
                  </div>
                </details>
              </>
            )}
          </ResponseMeta>
        )}
      </Async>
    </div>
  );
}
