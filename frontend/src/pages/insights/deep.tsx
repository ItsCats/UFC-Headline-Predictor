/**
 * Shared building blocks for the deep-dive Insights sections (stat leaders, geography, striking, grappling,
 * rounds, events, physical, judging): data hook + filters, number formats, auto-formatted sortable tables and
 * a few chart primitives that follow the existing chart conventions (palette order, recessive axes, HTML legends,
 * themed tooltips).
 */
import { useState, type ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import { useApi, type ApiState } from "../../api/hooks";
import type { InsightsBase } from "../../api/types";
import { ChartLegend, ThemedTooltip, useAxisProps, type SeriesSpec } from "../../components/charts";
import { FighterLink, Segmented, StatTile } from "../../components/Common";
import { DataTable, type Column } from "../../components/DataTable";
import { EmptyState } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { DivisionSelect, SinceYear, StaticFilterNote } from "./shared";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Row = Record<string, any>;
export type DeepKind = "fighter_stats" | "geography" | "striking" | "grappling" | "rounds" | "events" | "physical" | "judging" | "withdrawals";

/** Raw deep-insights payload: base fields + view-specific keys (read defensively). */
export type DeepPayload = InsightsBase & Row;

const asPayload = (raw: unknown): DeepPayload => (raw && typeof raw === "object" && !Array.isArray(raw) ? (raw as DeepPayload) : {});

/** Division + since-year filters shared by the deep sections (disabled in the static snapshot). */
export function useDeepFilters() {
  const [division, setDivision] = useState("");
  const [since, setSince] = useState<number | null>(null);
  const bar = (
    <div className="toolbar" style={{ marginBottom: 0 }}>
      <DivisionSelect value={division} onChange={setDivision} />
      <SinceYear value={since} onChange={setSince} />
      <StaticFilterNote />
    </div>
  );
  return { division, since, bar, query: { division: division || undefined, since_year: since } };
}

export function useDeep(kind: DeepKind, query: Record<string, string | number | null | undefined>): ApiState<DeepPayload> {
  return useApi((s) => api.insights(kind, query, s).then(asPayload), [kind, JSON.stringify(query)]);
}

/** Safe array accessor. */
export const arr = (v: unknown): Row[] => (Array.isArray(v) ? (v.filter((x) => x && typeof x === "object") as Row[]) : []);
export const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

// ------------------------------------------------------------------------------------------------ formats

export type Fmt = "pct" | "pct0" | "int" | "dec1" | "dec2" | "dec3" | "pp" | "chg" | "min" | "text" | "inch" | "age";

/** Signed percentage points: 0.0123 -> "+1.2 pp". */
export const pp = (v: number | null | undefined) => (isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v * 100).toFixed(1)} pp` : "—");

/** Signed relative change: 0.107 -> "+10.7%". */
export const chg = (v: number | null | undefined) => (isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v * 100).toFixed(1)}%` : "—");

export function fmtv(v: unknown, f: Fmt = "text"): string {
  if (f === "text") return v === null || v === undefined || v === "" ? "—" : String(v);
  if (!isNum(v)) return "—";
  switch (f) {
    case "pct":
      return pct(v);
    case "pct0":
      return pct(v, 0);
    case "int":
      return num(v);
    case "dec1":
      return num(v, 1);
    case "dec2":
      return num(v, 2);
    case "dec3":
      return num(v, 3);
    case "pp":
      return pp(v);
    case "chg":
      return chg(v);
    case "min":
      return `${num(v, 2)} min`;
    case "inch":
      return `${num(v, 1)}"`;
    case "age":
      return `${num(v, 1)} y`;
  }
  return String(v);
}

export interface Spec {
  key: string;
  header: string;
  fmt?: Fmt;
  title?: string;
  /** Custom cell; sorting still uses row[key]. */
  render?: (r: Row) => ReactNode;
  strong?: boolean;
}

/** Turn compact column specs into sortable DataTable columns (numbers right-aligned). */
export function autoCols(specs: Spec[]): Column<Row>[] {
  return specs.map((s) => {
    const numeric = s.fmt !== undefined && s.fmt !== "text";
    return {
      key: s.key,
      header: s.header,
      title: s.title,
      numeric,
      sortValue: (r: Row) => {
        const v = r[s.key];
        return isNum(v) || typeof v === "string" ? v : null;
      },
      render: (r: Row) => {
        if (s.render) return s.render(r);
        const txt = fmtv(r[s.key], s.fmt ?? "text");
        const signed = s.fmt === "pp" && isNum(r[s.key]);
        const cls = signed ? (r[s.key] > 0.005 ? "pos" : r[s.key] < -0.005 ? "neg" : undefined) : undefined;
        return <span className={[s.strong ? "strong" : "", "nowrap", cls ?? ""].join(" ").trim()}>{txt}</span>;
      },
    };
  });
}

export function Table({ rows, specs, rowKey, initialSort, maxHeight = 520, limit }: {
  rows: Row[]; specs: Spec[]; rowKey?: (r: Row, i: number) => string | number; initialSort?: { key: string; dir: "asc" | "desc" }; maxHeight?: number; limit?: number;
}) {
  if (rows.length === 0) return <EmptyState title="No rows for this selection" />;
  return (
    <DataTable compact rows={rows} columns={autoCols(specs)} rowKey={rowKey ?? ((_, i) => i)} initialSort={initialSort} maxHeight={maxHeight} limit={limit} />
  );
}

/** Standard win-loss columns produced by the backend's W-L summaries. */
export const WL_SPECS: Spec[] = [
  { key: "n", header: "Bouts", fmt: "int", title: "Decisive bouts in the group" },
  { key: "wins", header: "W-L", fmt: "int", render: (r) => <span className="nowrap">{isNum(r.wins) ? `${num(r.wins)}-${num(r.losses)}` : "—"}</span> },
  { key: "win_rate", header: "Win %", fmt: "pct", strong: true },
  { key: "elo_expected", header: "Elo exp.", fmt: "pct", title: "Mean pre-fight Elo win probability" },
  { key: "vs_elo", header: "vs Elo", fmt: "pp", title: "Win rate minus Elo-expected win rate (percentage points)" },
];

export const fighterCell = (idKey: string, nameKey: string, sub?: (r: Row) => string | null) => (r: Row) => (
  <span className="stack" style={{ gap: 0 }}>
    <span className="strong nowrap"><FighterLink id={r[idKey]} name={String(r[nameKey] ?? "—")} /></span>
    {sub && sub(r) && <span className="tiny muted">{sub(r)}</span>}
  </span>
);

// ------------------------------------------------------------------------------------------------ tiles

export function Kpis({ items }: { items: { label: string; value: ReactNode; note?: ReactNode; title?: string }[] }) {
  const shown = items.filter((i) => i.value !== null && i.value !== undefined && i.value !== "—");
  if (shown.length === 0) return null;
  return (
    <div className="grid kpi-grid">
      {shown.map((i) => <StatTile key={i.label} label={i.label} value={i.value} note={i.note} title={i.title} />)}
    </div>
  );
}

/** One-paragraph explanation under a card title. */
export function Explain({ children }: { children: ReactNode }) {
  return <p className="small secondary explain">{children}</p>;
}

const narrowScreen = () => typeof window !== "undefined" && window.innerWidth < 520;

// ------------------------------------------------------------------------------------------------ charts

type Dom = [number | "auto" | "dataMin", number | "auto" | "dataMax"];

/** Round axis bounds to a "nice" step (1, 2, 2.5, 5 x 10^k) so percentage ticks read 0%, 5%, 10% ... */
function niceAxis(values: number[], domain: Dom | undefined, fallbackLo: number | "auto"): { domain: [number, number]; ticks: number[] } | { domain: Dom; ticks?: undefined } {
  const v = values.filter(isNum);
  if (v.length === 0) return { domain: domain ?? [fallbackLo === "auto" ? "auto" : fallbackLo, "auto"] };
  const lo0 = domain && isNum(domain[0]) ? domain[0] : fallbackLo === "auto" ? Math.min(...v) : Math.min(fallbackLo, ...v);
  const hi0 = domain && isNum(domain[1]) ? domain[1] : Math.max(...v);
  const span = hi0 - lo0 || Math.abs(hi0) || 1;
  const raw = span / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => x >= raw) ?? 10 * mag;
  const lo = domain && isNum(domain[0]) ? domain[0] : Math.floor(lo0 / step + 1e-9) * step;
  const hi = domain && isNum(domain[1]) ? domain[1] : Math.ceil(hi0 / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-6; t += step) ticks.push(Number(t.toFixed(10)));
  return { domain: [lo, hi], ticks };
}

/** Horizontal bars (one series), sorted as given. `refValue` draws a dashed reference line (e.g. 50% or the median). */
export function HBars({ rows, labelKey, valueKey, valueLabel = "Value", fmt, refValue, refLabel, extra, height = 26, domain, labelWidth }: {
  rows: Row[]; labelKey: string; valueKey: string; valueLabel?: string; fmt: Fmt; refValue?: number | null; refLabel?: string; extra?: (r: Row) => ReactNode;
  height?: number; domain?: Dom; labelWidth?: number;
}) {
  const c = useChartColors();
  const axis = useAxisProps();
  const data = rows.filter((r) => isNum(r[valueKey]));
  if (data.length === 0) return <EmptyState title="No values to chart" />;
  const narrow = narrowScreen();
  const lw = labelWidth ?? (narrow ? 104 : 160);
  const ax = niceAxis([...data.map((r) => r[valueKey] as number), ...(isNum(refValue) ? [refValue] : [])], domain, 0);
  return (
    <div className="chart-box" style={{ height: data.length * height + 44 }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 18, left: 4, bottom: 4 }} barCategoryGap={4}>
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" tickFormatter={(v: number) => fmtv(v, fmt === "pct" ? "pct0" : fmt)} domain={ax.domain} ticks={ax.ticks} {...axis} />
          <YAxis type="category" dataKey={labelKey} width={lw} interval={0} {...axis} tick={{ ...axis.tick, fill: c.text }}
            tickFormatter={(v: string) => (narrow && v.length > 15 ? `${v.slice(0, 14)}…` : v)} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => fmtv(v, fmt)} extra={extra} />} />
          {isNum(refValue) && <ReferenceLine x={refValue} stroke={c.axis} strokeDasharray="4 4" label={refLabel ? { value: refLabel, position: "top", fill: c.axis, fontSize: 11 } : undefined} />}
          <Bar dataKey={valueKey} name={valueLabel} fill={c.series[0]} radius={[0, 4, 4, 0]} maxBarSize={18} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Vertical grouped bars over categories; `series` from the fixed palette order. */
export function VBars({ data, xKey, series, fmt, refValue, refLabel, height = 250, extra, domain, stacked }: {
  data: Row[]; xKey: string; series: SeriesSpec[]; fmt: Fmt; refValue?: number | null; refLabel?: string; height?: number;
  extra?: (r: Row) => ReactNode; domain?: Dom; stacked?: boolean;
}) {
  const c = useChartColors();
  const axis = useAxisProps();
  const present = series.filter((s) => data.some((r) => isNum(r[s.key])));
  if (present.length === 0) return <EmptyState title="No values to chart" />;
  const vals = stacked
    ? data.map((r) => present.reduce((a, s) => a + (isNum(r[s.key]) ? r[s.key] : 0), 0))
    : data.flatMap((r) => present.map((s) => r[s.key] as number));
  const ax = niceAxis([...vals, ...(isNum(refValue) ? [refValue] : [])], domain, 0);
  return (
    <>
      <ChartLegend series={present} />
      <div className="chart-box" style={{ height }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 10, right: 12, left: 0, bottom: 0 }} barCategoryGap="22%" barGap={2}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis dataKey={xKey} interval={data.length > 12 ? "preserveStartEnd" : 0} minTickGap={8} {...axis} tick={{ ...axis.tick, fontSize: narrowScreen() ? 10 : 11.5 }} />
            <YAxis width={52} tickFormatter={(v: number) => fmtv(v, fmt === "pct" ? "pct0" : fmt)} domain={ax.domain} ticks={ax.ticks} {...axis} />
            <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => fmtv(v, fmt)} extra={extra} />} />
            {isNum(refValue) && <ReferenceLine y={refValue} stroke={c.axis} strokeDasharray="4 4" label={refLabel ? { value: refLabel, position: "insideTopRight", fill: c.axis, fontSize: 11 } : undefined} />}
            {present.map((s, i) => (
              <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} stackId={stacked ? "s" : undefined} stroke={stacked ? c.surface : undefined}
                radius={stacked ? (i === present.length - 1 ? [4, 4, 0, 0] : 0) : [4, 4, 0, 0]} maxBarSize={44} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

/** Lines over an ordered x (years, rounds). */
export function Lines({ data, xKey, series, fmt, height = 250, domain, extra, refValue }: {
  data: Row[]; xKey: string; series: SeriesSpec[]; fmt: Fmt; height?: number; domain?: [number | "auto", number | "auto"]; extra?: (r: Row) => ReactNode; refValue?: number;
}) {
  const c = useChartColors();
  const axis = useAxisProps();
  const present = series.filter((s) => data.some((r) => isNum(r[s.key])));
  if (present.length === 0) return <EmptyState title="No values to chart" />;
  const ax = niceAxis(data.flatMap((r) => present.map((s) => r[s.key] as number)), domain as Dom | undefined, "auto");
  return (
    <>
      <ChartLegend series={present} kind="line" />
      <div className="chart-box" style={{ height }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 10, right: 14, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis dataKey={xKey} minTickGap={16} {...axis} />
            <YAxis width={52} domain={ax.domain} ticks={ax.ticks} tickFormatter={(v: number) => fmtv(v, fmt === "pct" ? "pct0" : fmt)} {...axis} />
            <Tooltip content={<ThemedTooltip fmt={(v) => fmtv(v, fmt)} extra={extra} />} />
            {isNum(refValue) && <ReferenceLine y={refValue} stroke={c.axis} strokeDasharray="4 4" />}
            {present.map((s) => (
              <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} dot={data.length <= 8 ? { r: 4, strokeWidth: 2, fill: c.surface } : false}
                strokeDasharray={s.dashed ? "5 4" : undefined} activeDot={{ r: 5 }} connectNulls />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

/** Row x column heat table (e.g. region vs region win rates). Cell colour: diverging around 50% for rates. */
export function HeatTable({ rows, cols, cell, rowLabel = "", colLabel }: {
  rows: string[]; cols: string[]; cell: (r: string, c: string) => { value: number | null; n: number } | null; rowLabel?: string; colLabel?: string;
}) {
  const c = useChartColors();
  const hex = (h: string) => h.match(/[0-9a-f]{2}/gi)!.map((x) => parseInt(x, 16)).join(", ");
  const pos = hex(c.good);
  const neg = hex(c.series[0]);
  const style = (v: number | null) => {
    if (!isNum(v)) return { color: "var(--text-muted)" };
    const d = Math.max(-1, Math.min(1, (v - 0.5) / 0.25));
    const a = 0.08 + 0.6 * Math.abs(d);
    return { background: `rgba(${d >= 0 ? pos : neg}, ${a.toFixed(3)})`, color: "var(--text-primary)" };
  };
  return (
    <div className="table-wrap">
      <table className="table heat compact">
        <caption className="sr-only">{rowLabel} vs {colLabel}</caption>
        <thead>
          <tr>
            <th scope="col">{rowLabel}</th>
            {cols.map((k) => <th key={k} scope="col" className="center" title={k}>{abbrev(k)}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r}>
              <th scope="row" style={{ textTransform: "none", fontSize: 13, letterSpacing: 0, position: "static", whiteSpace: "nowrap" }}>{r}</th>
              {cols.map((k) => {
                if (k === r) return <td key={k} className="cell" style={{ color: "var(--text-muted)" }}>·</td>;
                const x = cell(r, k);
                return (
                  <td key={k} className="cell" style={style(x?.value ?? null)} title={x ? `${r} vs ${k}: ${x.value === null ? "fewer than the minimum bouts" : pct(x.value)} (${x.n} bouts)` : `${r} vs ${k}: no bouts`}>
                    {x && isNum(x.value) ? pct(x.value, 0) : ""}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const ABBREV: Record<string, string> = {
  "North America": "N. Am.", "Latin America": "Lat. Am.", "CIS & Caucasus": "CIS & Cauc.", "Middle East & North Africa": "MENA",
  "United States": "USA", "United Kingdom": "UK", "South Korea": "S. Korea", "New Zealand": "NZ",
};
export const abbrev = (s: string) => ABBREV[s] ?? s;

/** Explicit list of what the public data cannot answer. */
export function NotAvailable({ items }: { items: string[] }) {
  if (items.length === 0) return null;
  return (
    <details className="disclosure card" open>
      <summary style={{ marginTop: 0, fontWeight: 650, color: "var(--text-primary)" }}>Not available from public data</summary>
      <ul className="secondary small mt-8" style={{ margin: 0, paddingLeft: 18 }}>
        {items.map((t) => <li key={t}>{t}</li>)}
      </ul>
    </details>
  );
}

/** Compact metric picker: segmented buttons for <= 4 options, a select for more (keeps phones from overflowing). */
export function Pick<K extends string>({ label, value, onChange, options }: { label: string; value: K; onChange: (k: K) => void; options: { key: K; label: string }[] }) {
  if (options.length <= 4 && !narrowScreen()) return <Segmented label={label} value={value} onChange={onChange} options={options} />;
  return (
    <label className="field" style={{ width: 220, maxWidth: "100%", marginBottom: 0 }}>
      <span className="sr-only">{label}</span>
      <select className="select" aria-label={label} value={value} onChange={(e) => onChange(e.target.value as K)}>
        {options.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
      </select>
    </label>
  );
}
