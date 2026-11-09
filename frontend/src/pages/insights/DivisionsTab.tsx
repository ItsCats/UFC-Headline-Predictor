/** Divisions: how fights end per weight class (KO/TKO vs submission vs decision), fight length, pace. */
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import { useApi } from "../../api/hooks";
import { normalizeDivisions } from "../../api/insights";
import type { DivisionStatRow } from "../../api/types";
import { ChartLegend, ThemedTooltip, useAxisProps, type SeriesSpec } from "../../components/charts";
import { Card } from "../../components/Common";
import { DataTable } from "../../components/DataTable";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { Highlights, ResponseMeta, SinceYear, StaticFilterNote } from "./shared";

const short = (d: string) => d.replace("Women's ", "W ").replace("Light Heavyweight", "Light Heavy");

function MethodStack({ rows }: { rows: DivisionStatRow[] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const series: SeriesSpec[] = [
    { key: "ko_tko_rate", label: "KO/TKO", color: c.series[0] },
    { key: "sub_rate", label: "Submission", color: c.series[1] },
    { key: "decision_rate", label: "Decision", color: c.series[2] },
  ];
  const narrow = typeof window !== "undefined" && window.innerWidth < 520;
  // most knockouts first - answers "which division gets the most KOs?" at a glance
  const data = [...rows].sort((a, b) => (b.ko_tko_rate ?? -1) - (a.ko_tko_rate ?? -1));
  return (
    <>
      <ChartLegend series={series} />
      <div className="chart-box" style={{ height: rows.length * 30 + 40 }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }} barCategoryGap={5}>
            <CartesianGrid horizontal={false} stroke={c.grid} />
            <XAxis type="number" domain={[0, 1]} tickFormatter={(v: number) => pct(v, 0)} {...axis} />
            <YAxis type="category" dataKey="division" width={narrow ? 96 : 150} tickFormatter={narrow ? short : undefined} interval={0} {...axis} tick={{ ...axis.tick, fill: c.text }} />
            <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => pct(v)} extra={(r) => `${num(r.bouts as number)} bouts`} />} />
            {series.map((s, i) => (
              <Bar key={s.key} dataKey={s.key} name={s.label} stackId="m" fill={s.color} stroke={c.surface} strokeWidth={1}
                radius={i === series.length - 1 ? [0, 4, 4, 0] : i === 0 ? [4, 0, 0, 4] : 0} maxBarSize={20} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function SingleBars({ rows, dataKey, label, fmt }: { rows: DivisionStatRow[]; dataKey: keyof DivisionStatRow; label: string; fmt: (v: number) => string }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const data = rows.filter((r) => typeof r[dataKey] === "number");
  if (data.length === 0) return <EmptyState title={`No ${label.toLowerCase()} data`}>Per-bout statistics are not available for these bouts.</EmptyState>;
  const narrow = typeof window !== "undefined" && window.innerWidth < 520;
  return (
    <div className="chart-box" style={{ height: data.length * 26 + 40 }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }} barCategoryGap={5}>
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" tickFormatter={fmt} {...axis} />
          <YAxis type="category" dataKey="division" width={narrow ? 96 : 108} tickFormatter={short} interval={0} {...axis} tick={{ ...axis.tick, fill: c.text }} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={fmt} />} />
          <Bar dataKey={dataKey as string} name={label} fill={c.series[0]} radius={[0, 4, 4, 0]} maxBarSize={16} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function DivisionsTab() {
  const [since, setSince] = useState<number | null>(null);
  const st = useApi((s) => api.insights("divisions", { since_year: since }, s).then(normalizeDivisions), [since]);
  const f2 = (v: number | null) => (v === null ? "—" : v.toFixed(2));
  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <SinceYear value={since} onChange={setSince} />
        <StaticFilterNote />
      </div>
      <Async state={st} skeleton={<SkeletonCard height={360} />} errorTitle="Division stats unavailable">
        {(d) => (
          <ResponseMeta data={d}>
            {d.divisions.length === 0 ? (
              <div className="card"><EmptyState title="No division data">No completed bouts match these filters.</EmptyState></div>
            ) : (
              <>
                <Highlights items={d.highlights.map((h) => ({ ...h, detail: h.detail ?? null }))} />
                <Card title="How fights end, by division" sub="Share of completed bouts by method, sorted by KO/TKO rate">
                  <MethodStack rows={d.divisions} />
                </Card>
                <div className="grid grid-3">
                  <Card title="Average fight length" sub="Minutes of fight time per bout">
                    <SingleBars rows={d.divisions} dataKey="avg_fight_minutes" label="Avg minutes" fmt={(v) => v.toFixed(1)} />
                  </Card>
                  <Card title="Striking pace" sub="Significant strikes landed per minute (both fighters)">
                    <SingleBars rows={d.divisions} dataKey="sig_strikes_landed_per_min" label="Sig. strikes / min" fmt={(v) => v.toFixed(1)} />
                  </Card>
                  <Card title="First-round finishes" sub="Share of bouts finished in round 1">
                    <SingleBars rows={d.divisions} dataKey="first_round_finish_rate" label="R1 finish rate" fmt={(v) => pct(v, 0)} />
                  </Card>
                </div>
                <Card title="Division table" flush>
                  <DataTable
                    compact
                    rows={d.divisions}
                    rowKey={(r) => r.division}
                    columns={[
                      { key: "division", header: "Division", sortValue: (r) => r.division, render: (r) => <span className="strong nowrap">{r.division}</span> },
                      { key: "bouts", header: "Bouts", numeric: true, sortValue: (r) => r.bouts, render: (r) => num(r.bouts) },
                      { key: "ko", header: "KO/TKO", numeric: true, sortValue: (r) => r.ko_tko_rate, render: (r) => pct(r.ko_tko_rate) },
                      { key: "sub", header: "Sub", numeric: true, sortValue: (r) => r.sub_rate, render: (r) => pct(r.sub_rate) },
                      { key: "dec", header: "Decision", numeric: true, sortValue: (r) => r.decision_rate, render: (r) => pct(r.decision_rate) },
                      { key: "fin", header: "Finish", numeric: true, sortValue: (r) => r.finish_rate, render: (r) => pct(r.finish_rate) },
                      { key: "r1", header: "R1 finish", numeric: true, sortValue: (r) => r.first_round_finish_rate, render: (r) => pct(r.first_round_finish_rate) },
                      { key: "min", header: "Avg min", numeric: true, sortValue: (r) => r.avg_fight_minutes, render: (r) => (r.avg_fight_minutes === null ? "—" : r.avg_fight_minutes.toFixed(1)) },
                      { key: "spm", header: "Sig str/min", numeric: true, sortValue: (r) => r.sig_strikes_landed_per_min, render: (r) => f2(r.sig_strikes_landed_per_min) },
                      { key: "td", header: "TD / 15", numeric: true, sortValue: (r) => r.takedowns_per_15, render: (r) => f2(r.takedowns_per_15) },
                      { key: "kd", header: "KD / fight", numeric: true, sortValue: (r) => r.knockdowns_per_fight, render: (r) => f2(r.knockdowns_per_fight) },
                      { key: "tb", header: "Title bouts", numeric: true, sortValue: (r) => r.title_bouts, render: (r) => num(r.title_bouts) },
                      { key: "champ", header: "Champion", render: (r) => <span className="nowrap">{r.current_champion ?? "—"}</span> },
                    ]}
                  />
                </Card>
              </>
            )}
          </ResponseMeta>
        )}
      </Async>
    </div>
  );
}
