/**
 * Shared chart pieces for Recharts: themed tooltip, HTML legend, axis props.
 * Colours come from the validated categorical palette in fixed order (see lib/theme.tsx).
 */
import type { ReactNode } from "react";
import type { TooltipProps } from "recharts";
import { useChartColors } from "../lib/theme";

export interface SeriesSpec {
  key: string;
  label: string;
  color: string;
  dashed?: boolean;
}

/** Legend rendered as HTML above the plot (identity never by colour alone: it names every series). */
export function ChartLegend({ series, kind = "swatch" }: { series: SeriesSpec[]; kind?: "swatch" | "line" }) {
  if (series.length < 2) return null;
  return (
    <div className="legend">
      {series.map((s) => (
        <span key={s.key} className="legend-item">
          <span
            className={kind === "line" ? "legend-line" : "legend-swatch"}
            style={{ background: s.dashed ? `repeating-linear-gradient(90deg, ${s.color} 0 4px, transparent 4px 7px)` : s.color }}
          />
          {s.label}
        </span>
      ))}
    </div>
  );
}

type Fmt = (v: number, key: string) => string;

/** Tooltip content component; pass as <Tooltip content={<ThemedTooltip fmt={...} />} />. */
export function ThemedTooltip({
  active,
  payload,
  label,
  fmt,
  labelFmt,
  extra,
}: TooltipProps<number, string> & { fmt?: Fmt; labelFmt?: (l: unknown) => ReactNode; extra?: (row: Record<string, unknown>) => ReactNode }) {
  if (!active || !payload || payload.length === 0) return null;
  const row = (payload[0]?.payload ?? {}) as Record<string, unknown>;
  return (
    <div className="chart-tooltip">
      <div className="t-title">{labelFmt ? labelFmt(label) : String(label ?? "")}</div>
      {payload.map((p) => (
        <div key={String(p.dataKey)} className="t-row">
          <span className="row" style={{ gap: 6 }}>
            <span className="legend-swatch" style={{ background: p.color ?? (p.payload as { fill?: string })?.fill }} />
            {p.name}
          </span>
          <span>{typeof p.value === "number" ? (fmt ? fmt(p.value, String(p.dataKey)) : p.value.toLocaleString()) : String(p.value ?? "—")}</span>
        </div>
      ))}
      {extra && <div className="mt-8 secondary">{extra(row)}</div>}
    </div>
  );
}

/** Common axis props so every chart has the same recessive chrome. */
export function useAxisProps() {
  const c = useChartColors();
  return {
    tick: { fill: c.axis, fontSize: 11.5 },
    axisLine: { stroke: c.grid },
    tickLine: { stroke: c.grid },
  };
}

/** "YYYY-MM-DD" -> epoch ms (local), for numeric time axes. */
export const toTime = (d: string): number => {
  const m = /^(\d{4})-(\d{2})(?:-(\d{2}))?/.exec(d);
  return m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3] ?? 1)).getTime() : Date.parse(d);
};

/** January-1st ticks between two timestamps (thinned so at most ~8 are shown). */
export function yearTicks(min: number, max: number): number[] {
  const y0 = new Date(min).getFullYear() + (new Date(min).getMonth() === 0 && new Date(min).getDate() === 1 ? 0 : 1);
  const y1 = new Date(max).getFullYear();
  const years: number[] = [];
  for (let y = y0; y <= y1; y++) years.push(y);
  const step = Math.max(1, Math.ceil(years.length / 8));
  const ticks = years.filter((_, i) => i % step === 0).map((y) => new Date(y, 0, 1).getTime());
  return ticks.length ? ticks : [min];
}

/** Props for a numeric time X axis over rows that carry `t` (epoch ms). */
export function timeAxis(rows: { t: number }[]) {
  const ts = rows.map((r) => r.t).filter(Number.isFinite);
  const min = Math.min(...ts);
  const max = Math.max(...ts);
  const ticks = yearTicks(min, max);
  const sameYear = new Date(min).getFullYear() === new Date(max).getFullYear();
  return {
    dataKey: "t",
    type: "number" as const,
    scale: "time" as const,
    domain: [min, max] as [number, number],
    ticks: sameYear ? undefined : ticks,
    tickFormatter: (v: number) =>
      sameYear ? new Date(v).toLocaleDateString("en-US", { month: "short" }) : String(new Date(v).getFullYear()),
  };
}

/** Round an extent outward to a multiple of `step` (for readable Elo axes). */
export function niceDomain(values: number[], step = 50): [number, number] {
  const v = values.filter(Number.isFinite);
  if (v.length === 0) return [0, 1];
  return [Math.floor(Math.min(...v) / step) * step, Math.ceil(Math.max(...v) / step) * step];
}

/** Evenly spaced ticks across a nice domain (≤ ~6 ticks). */
export function niceTicks([lo, hi]: [number, number], step = 50): number[] {
  let s = step;
  while ((hi - lo) / s > 6) s *= 2;
  const out: number[] = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi; v += s) out.push(v);
  return out;
}
