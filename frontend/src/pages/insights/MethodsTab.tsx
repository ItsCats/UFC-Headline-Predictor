/** Methods by round: heatmap-style table of finish method x round. */
import { useState } from "react";
import { api } from "../../api/client";
import { useApi } from "../../api/hooks";
import { normalizeMethods } from "../../api/insights";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { InsightsMethods } from "../../api/types";
import { ChartLegend, ThemedTooltip, useAxisProps, type SeriesSpec } from "../../components/charts";
import { Card, Segmented } from "../../components/Common";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { DivisionSelect, ResponseMeta, SinceYear, StaticFilterNote } from "./shared";

type Mode = "count" | "row" | "all";

function FinishTiming({ d }: { d: InsightsMethods }) {
  const c = useChartColors();
  const axis = useAxisProps();
  if (d.finishes_by_round.length === 0 && d.finish_minute.length === 0) return null;
  const series: SeriesSpec[] = [
    { key: "ko_tko", label: "KO/TKO", color: c.series[0] },
    { key: "submissions", label: "Submission", color: c.series[1] },
  ];
  const byRound = d.finishes_by_round.map((r) => ({ ...r, label: /^\d+$/.test(r.round) ? `R${r.round}` : r.round }));
  return (
    <div className="grid grid-2">
      {byRound.length > 0 && (
        <Card title="Finishes by round" sub="Counts; tooltip shows the finish hazard (finishes / bouts reaching the round)">
          <ChartLegend series={series} />
          <div className="chart-box" style={{ height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={byRound} margin={{ top: 8, right: 12, left: 0, bottom: 0 }} barCategoryGap="25%">
                <CartesianGrid vertical={false} stroke={c.grid} />
                <XAxis dataKey="label" {...axis} />
                <YAxis width={44} allowDecimals={false} {...axis} />
                <Tooltip
                  cursor={{ fill: c.grid, opacity: 0.5 }}
                  content={<ThemedTooltip fmt={(v) => num(v)} extra={(r) => (r.finish_hazard !== null && r.finish_hazard !== undefined ? `Finish hazard ${pct(r.finish_hazard as number)} · ${pct(r.share_of_finishes as number)} of all finishes` : null)} />}
                />
                {series.map((s, i) => (
                  <Bar key={s.key} dataKey={s.key} name={s.label} stackId="f" fill={s.color} stroke={c.surface} strokeWidth={1} radius={i === series.length - 1 ? [4, 4, 0, 0] : 0} maxBarSize={48} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}
      {d.finish_minute.length > 0 && (
        <Card title="When in the round do finishes happen?" sub="KO/TKO + submission wins by minute of the round">
          <div className="chart-box" style={{ height: 262 }}>
            <ResponsiveContainer>
              <BarChart data={d.finish_minute.map((m) => ({ ...m, label: `Min ${m.minute}` }))} margin={{ top: 8, right: 12, left: 0, bottom: 0 }} barCategoryGap="25%">
                <CartesianGrid vertical={false} stroke={c.grid} />
                <XAxis dataKey="label" {...axis} />
                <YAxis width={44} allowDecimals={false} {...axis} />
                <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => num(v)} extra={(r) => (typeof r.share === "number" ? `${pct(r.share)} of finishes` : null)} />} />
                <Bar dataKey="finishes" name="Finishes" fill={c.series[0]} radius={[4, 4, 0, 0]} maxBarSize={48} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}
    </div>
  );
}

export function MethodsTab() {
  const [division, setDivision] = useState("");
  const [since, setSince] = useState<number | null>(null);
  const [mode, setMode] = useState<Mode>("count");
  const st = useApi((s) => api.insights("methods", { division: division || undefined, since_year: since }, s).then(normalizeMethods), [division, since]);
  const c = useChartColors();
  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <DivisionSelect value={division} onChange={setDivision} />
        <SinceYear value={since} onChange={setSince} />
        <StaticFilterNote />
      </div>
      <Async state={st} skeleton={<SkeletonCard height={260} />} errorTitle="Method data unavailable">
        {(d) => {
          const total = d.counts.flat().reduce((a, b) => a + b, 0);
          const rowTotals = d.counts.map((r) => r.reduce((a, b) => a + b, 0));
          const colTotals = d.rounds.map((_, j) => d.counts.reduce((a, r) => a + (r[j] ?? 0), 0));
          const value = (i: number, j: number) => {
            const v = d.counts[i]?.[j] ?? 0;
            return mode === "count" ? v : mode === "row" ? (rowTotals[i] ? v / rowTotals[i] : 0) : total ? v / total : 0;
          };
          let max = 0;
          d.methods.forEach((_, i) => d.rounds.forEach((__, j) => (max = Math.max(max, value(i, j)))));
          // Single-hue intensity: alpha grows with the value so small cells recede toward the surface in both themes.
          const rgb = c.series[0].match(/[0-9a-f]{2}/gi)!.map((h) => parseInt(h, 16)).join(", ");
          const shade = (v: number) => {
            if (v <= 0 || max <= 0) return { background: "transparent", color: "var(--text-muted)" };
            const a = 0.12 + 0.88 * (v / max);
            return { background: `rgba(${rgb}, ${a.toFixed(3)})`, color: a > 0.55 ? "#ffffff" : "var(--text-primary)" };
          };
          const fmt = (v: number) => (mode === "count" ? num(v) : pct(v));
          return (
            <ResponseMeta data={d}>
              {d.methods.length === 0 ? (
                <div className="card"><EmptyState title="No bouts match these filters" /></div>
              ) : (
                <Card
                  title="Finish method by round"
                  sub={`${num(total)} bouts · stronger colour = more`}
                  actions={<Segmented label="Cell values" value={mode} onChange={setMode} options={[{ key: "count", label: "Counts" }, { key: "row", label: "% of method" }, { key: "all", label: "% of all" }]} />}
                >
                  <div className="table-wrap">
                    <table className="table heat compact">
                      <caption className="sr-only">Bouts by method and round</caption>
                      <thead>
                        <tr>
                          <th scope="col">Method</th>
                          {d.rounds.map((r) => <th key={r} scope="col" className="center">{/^\d+$/.test(r) ? `R${r}` : r}</th>)}
                          <th scope="col" className="num">Total</th>
                        </tr>
                      </thead>
                      <tbody>
                        {d.methods.map((m, i) => (
                          <tr key={m}>
                            <th scope="row" style={{ textTransform: "none", fontSize: 13, color: "var(--text-primary)", letterSpacing: 0, position: "static" }}>{m}</th>
                            {d.rounds.map((r, j) => {
                              const v = value(i, j);
                              return (
                                <td key={r} className="cell" style={shade(v)} title={`${m}, round ${r}: ${num(d.counts[i]?.[j] ?? 0)} bouts`}>
                                  {fmt(v)}
                                </td>
                              );
                            })}
                            <td className="num strong">{num(rowTotals[i])}</td>
                          </tr>
                        ))}
                        <tr>
                          <th scope="row" style={{ position: "static" }}>Total</th>
                          {colTotals.map((t, j) => <td key={j} className="center strong">{num(t)}</td>)}
                          <td className="num strong">{num(total)}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </Card>
              )}
              {d.unknown !== null && d.unknown > 0 && <div className="small muted">{num(d.unknown)} bouts with unknown method or round are not shown.</div>}
              <FinishTiming d={d} />
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
