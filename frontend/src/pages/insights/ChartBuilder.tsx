/**
 * "Make Your Own Chart": pick a topic (fighters, fights, events, countries, divisions, years, rounds, cities &
 * venues, referees, withdrawals), then chart any field against any other as a bar, line, area, pie, histogram,
 * scatter or heatmap - with sorting, top-N, splitting, stacking and filters. Computed in the browser from one tidy
 * dataset file per topic (data/chart/<topic>.json).
 */
import { useMemo, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart, ReferenceLine, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { api } from "../../api/client";
import { useApi } from "../../api/hooks";
import type { ChartDataset, ChartField } from "../../api/types";
import { ChartLegend, useAxisProps } from "../../components/charts";
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { useChartColors } from "../../lib/theme";

// ================================================================================================ catalogue

const DATASETS: { key: string; label: string; covers: string }[] = [
  { key: "fighters", label: "Fighters", covers: "stat leaders, striking, grappling, physical & age, Elo, records" },
  { key: "fights", label: "Fights", covers: "methods, rounds & time, upsets, Elo gaps, matchups" },
  { key: "events", label: "Events", covers: "cards, knockouts, finishes and upsets per event" },
  { key: "countries", label: "Countries", covers: "country ranking, per-capita, title wins" },
  { key: "divisions", label: "Divisions", covers: "finishes, action and size by weight class" },
  { key: "years", label: "Years (trends)", covers: "how the sport changed over time" },
  { key: "rounds", label: "Rounds", covers: "round-by-round action and finishes" },
  { key: "venues", label: "Host cities & venues", covers: "knockouts, submissions, finishes, altitude by city" },
  { key: "referees", label: "Referees", covers: "stoppages and finish speed per referee" },
  { key: "withdrawals", label: "Withdrawals", covers: "when and why fighters pull out" },
];

type ChartType = "bar" | "line" | "area" | "pie" | "histogram" | "scatter" | "heatmap";
type Agg = "count" | "mean" | "median" | "sum" | "min" | "max";
type Sort = "natural" | "desc" | "asc";
type Stack = "group" | "stack" | "percent";

const CHART_TYPES: { key: ChartType; label: string; hint: string }[] = [
  { key: "bar", label: "Bar", hint: "Compare groups (e.g. knockouts by host city)" },
  { key: "line", label: "Line", hint: "Follow a value along an ordered axis (years, rounds, age)" },
  { key: "area", label: "Area", hint: "Like a line, filled - stack it to see the mix" },
  { key: "pie", label: "Pie", hint: "Shares of a whole (e.g. how fights end)" },
  { key: "histogram", label: "Histogram", hint: "How a number is spread out (e.g. fighter ages)" },
  { key: "scatter", label: "Scatter", hint: "One number against another, one dot per row" },
  { key: "heatmap", label: "Heatmap", hint: "Two categories at once (e.g. division x method)" },
];

interface Config {
  ds: string; type: ChartType; x: string; y: string; agg: Agg; split: string; stack: Stack; sort: Sort; top: number;
  bins: number; minGroup: number; trend: boolean;
  minFights: number; division: string; status: string; from: number | null; to: number | null; wf: string; wv: string;
}

const DEFAULTS: Config = {
  ds: "fighters", type: "scatter", x: "age", y: "slpm", agg: "count", split: "", stack: "group", sort: "desc", top: 25, bins: 0,
  minGroup: 5, trend: true, minFights: 5, division: "", status: "", from: null, to: null, wf: "", wv: "",
};

const PRESETS: { title: string; cfg: Partial<Config> & { ds: string } }[] = [
  { title: "Host cities with the most knockouts", cfg: { ds: "venues", type: "bar", x: "label", y: "ko_count", agg: "sum", top: 15 } },
  { title: "Host cities: KO vs submission share", cfg: { ds: "venues", type: "bar", x: "label", y: "ko_share", agg: "mean", top: 15 } },
  { title: "How UFC fights end (pie)", cfg: { ds: "fights", type: "pie", x: "method", agg: "count" } },
  { title: "Age vs strikes landed per minute", cfg: { ds: "fighters", type: "scatter", x: "age", y: "slpm", minFights: 5, status: "Active" } },
  { title: "Fighter ages (histogram)", cfg: { ds: "fighters", type: "histogram", x: "age", status: "Active", minFights: 1 } },
  { title: "Division x how fights end (heatmap)", cfg: { ds: "fights", type: "heatmap", x: "division", split: "method", agg: "count", stack: "percent" } },
  { title: "Host city x how fights end (heatmap)", cfg: { ds: "fights", type: "heatmap", x: "city", split: "method", agg: "count", stack: "percent", top: 20, sort: "desc" } },
  { title: "Finish methods over the years", cfg: { ds: "fights", type: "area", x: "year", split: "method", agg: "count", stack: "percent" } },
  { title: "Finish rate by division", cfg: { ds: "divisions", type: "bar", x: "label", y: "finish_rate", agg: "mean" } },
  { title: "Countries with the most UFC wins", cfg: { ds: "countries", type: "bar", x: "label", y: "wins", agg: "sum", top: 15 } },
  { title: "Fighters per capita by country", cfg: { ds: "countries", type: "bar", x: "label", y: "fighters_per_10m", agg: "mean", top: 20 } },
  { title: "Fight length over the years", cfg: { ds: "years", type: "line", x: "year", y: "avg_fight_min", agg: "mean", sort: "natural" } },
  { title: "Strikes per minute by round", cfg: { ds: "rounds", type: "line", x: "round", y: "sig_per_min", agg: "mean", sort: "natural" } },
  { title: "Round fights end in, by method", cfg: { ds: "fights", type: "bar", x: "end_round", split: "method", agg: "count", stack: "stack", sort: "natural" } },
  { title: "Upset rate vs Elo gap", cfg: { ds: "fights", type: "line", x: "elo_gap", y: "upset", agg: "mean", sort: "natural" } },
  { title: "Reach vs win rate", cfg: { ds: "fighters", type: "line", x: "reach", y: "win_rate", agg: "mean", minFights: 3, sort: "natural" } },
  { title: "Height vs reach by division", cfg: { ds: "fighters", type: "scatter", x: "height", y: "reach", split: "division", minFights: 1 } },
  { title: "When fighters withdraw", cfg: { ds: "withdrawals", type: "bar", x: "week_bucket", agg: "count", sort: "natural" } },
  { title: "Why fighters withdraw (pie)", cfg: { ds: "withdrawals", type: "pie", x: "reason", agg: "count" } },
  { title: "Referees with the most stoppages", cfg: { ds: "referees", type: "bar", x: "label", y: "finishes", agg: "sum", top: 15 } },
  { title: "Altitude vs finish rate", cfg: { ds: "venues", type: "scatter", x: "elevation", y: "finish_rate" } },
  { title: "Events with the most knockouts", cfg: { ds: "events", type: "bar", x: "label", y: "ko_count", agg: "sum", top: 15 } },
];

const AGG_LABEL: Record<Agg, string> = { count: "Count", mean: "Average", median: "Median", sum: "Total", min: "Lowest", max: "Highest" };
const MAX_POINTS = 4000;
const MAX_SERIES = 8;
const MAX_HEAT_COLS = 12;

// ================================================================================================ helpers

type Val = number | string | null;
const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function fmtVal(v: Val | undefined, fmt?: ChartField["fmt"] | "share"): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  switch (fmt) {
    case "pct":
    case "share": return `${(v * 100).toFixed(1)}%`;
    case "int": return Math.round(v).toLocaleString();
    case "year": return String(Math.round(v));
    case "dec1": return v.toFixed(1);
    default: return Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : v.toFixed(2);
  }
}
const tickFmt = (fmt?: ChartField["fmt"] | "share") => (v: number) =>
  fmt === "pct" || fmt === "share" ? `${Math.round(v * 100)}%` : fmt === "year" ? String(v) : Math.abs(v) >= 10000 ? `${(v / 1000).toFixed(0)}k` : Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : String(Math.round(v * 100) / 100);
const axisLabel = (f?: ChartField) => (f ? `${f.label}${f.unit ? ` (${f.unit})` : ""}` : "");

function aggregate(vals: number[], agg: Agg): number | null {
  if (agg === "count") return vals.length;
  if (!vals.length) return null;
  if (agg === "sum") return vals.reduce((a, b) => a + b, 0);
  if (agg === "min") return Math.min(...vals);
  if (agg === "max") return Math.max(...vals);
  if (agg === "median") {
    const s = [...vals].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

interface Bucket { key: string; sort: number; label: string }

/** x value -> bucket: categories as-is, small integer ranges exactly, other numbers in ~`bins` equal-width bins. */
function bucketer(values: Val[], f: ChartField, bins: number, forceBins = false): (v: Val) => Bucket | null {
  if (f.type === "category") {
    const order = f.order ?? [];
    return (v) => (typeof v === "string" ? { key: v, sort: order.includes(v) ? order.indexOf(v) : 1e6, label: v } : null);
  }
  const nums = values.filter(isNum);
  if (!nums.length) return () => null;
  const distinct = new Set(nums);
  const integer = nums.every((n) => Number.isInteger(n));
  if (!forceBins && !bins && distinct.size <= 40 && integer) {
    return (v) => (isNum(v) ? { key: String(v), sort: v, label: fmtVal(v, f.fmt === "year" ? "year" : "int") } : null);
  }
  const s = [...nums].sort((a, b) => a - b);
  const lo = s[Math.floor(s.length * 0.01)];
  const hi = s[Math.min(s.length - 1, Math.floor(s.length * 0.99))];
  const n = bins || (forceBins ? 20 : 12);
  const raw = (hi - lo) / n || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  let step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => x >= raw) ?? raw;
  if (integer && step < 1) step = 1;
  const start = Math.floor(lo / step) * step;
  const last = Math.max(0, Math.ceil((hi - start) / step) - 1);
  return (v) => {
    if (!isNum(v)) return null;
    const i = Math.max(0, Math.min(last, Math.floor((v - start) / step)));
    const a = start + i * step;
    const edge = (x: number) => (f.fmt === "pct" ? `${Math.round(x * 100)}%` : integer || f.fmt === "int" || f.fmt === "year" ? String(Math.round(x)) : String(Math.round(x * 100) / 100));
    const label = integer && step === 1 ? edge(a) : `${i === 0 && v < a ? "≤" : ""}${edge(a)}–${edge(a + step)}`;
    return { key: String(i), sort: a, label };
  };
}

function pearson(xs: number[], ys: number[]) {
  const n = xs.length;
  if (n < 3) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) ** 2;
    syy += (ys[i] - my) ** 2;
  }
  if (!sxx || !syy) return null;
  const slope = sxy / sxx;
  return { r: sxy / Math.sqrt(sxx * syy), slope, intercept: my - slope * mx };
}

function strength(r: number) {
  const a = Math.abs(r);
  const s = a < 0.1 ? "no real" : a < 0.3 ? "a weak" : a < 0.5 ? "a moderate" : "a strong";
  return `${s}${a >= 0.1 ? (r > 0 ? " positive" : " negative") : ""} relationship`;
}

// ================================================================================================ state (in the URL)

const NUM_KEYS: (keyof Config)[] = ["top", "bins", "minGroup", "minFights"];

function useConfig(): [Config, (patch: Partial<Config>) => void] {
  const [params, setParams] = useSearchParams();
  const cfg = { ...DEFAULTS } as Config;
  const map: Record<string, keyof Config> = {
    ds: "ds", ct: "type", x: "x", y: "y", agg: "agg", split: "split", stack: "stack", sort: "sort", top: "top", bins: "bins",
    mg: "minGroup", trend: "trend", mf: "minFights", div: "division", st: "status", from: "from", to: "to", wf: "wf", wv: "wv",
  };
  for (const [p, k] of Object.entries(map)) {
    const v = params.get(p);
    if (v === null) continue;
    if (k === "from" || k === "to") (cfg as unknown as Record<string, unknown>)[k] = Number(v);
    else if (k === "trend") cfg.trend = v !== "0";
    else if (NUM_KEYS.includes(k)) (cfg as unknown as Record<string, unknown>)[k] = Number(v);
    else (cfg as unknown as Record<string, unknown>)[k] = v;
  }
  const set = (patch: Partial<Config>) => {
    const c = { ...cfg, ...patch };
    const p: Record<string, string> = { tab: "chart" };
    for (const [q, k] of Object.entries(map)) {
      const v = c[k];
      if (v === null || v === "" || v === DEFAULTS[k]) continue;
      p[q] = k === "trend" ? (v ? "1" : "0") : String(v);
    }
    setParams(p, { replace: true });
  };
  return [cfg, set];
}

// ================================================================================================ small UI

function FieldSelect({ label, fields, value, onChange, allowNone, none = "None", width = 250 }: {
  label: string; fields: ChartField[]; value: string; onChange: (k: string) => void; allowNone?: boolean; none?: string; width?: number;
}) {
  const groups = [...new Set(fields.map((f) => f.group || "Fields"))];
  return (
    <label className="field" style={{ width, maxWidth: "100%" }}>
      <span>{label}</span>
      <select className="select" value={value} onChange={(e) => onChange(e.target.value)}>
        {allowNone && <option value="">{none}</option>}
        {groups.map((g) => (
          <optgroup key={g} label={g}>
            {fields.filter((f) => (f.group || "Fields") === g).map((f) => (
              <option key={f.key} value={f.key}>{f.label}{f.unit ? ` (${f.unit})` : ""}</option>
            ))}
          </optgroup>
        ))}
      </select>
    </label>
  );
}

function Select<T extends string | number>({ label, value, options, onChange, width = 150 }: {
  label: string; value: T; options: { v: T; l: string }[]; onChange: (v: T) => void; width?: number;
}) {
  return (
    <label className="field" style={{ width, maxWidth: "100%" }}>
      <span>{label}</span>
      <select className="select" value={String(value)} onChange={(e) => {
        const o = options.find((x) => String(x.v) === e.target.value);
        if (o) onChange(o.v);
      }}>
        {options.map((o) => <option key={String(o.v)} value={String(o.v)}>{o.l}</option>)}
      </select>
    </label>
  );
}

function ChartTip({ active, payload, render }: { active?: boolean; payload?: { payload: Record<string, unknown> }[]; render: (row: Record<string, unknown>) => ReactNode }) {
  if (!active || !payload?.length) return null;
  return <div className="chart-tooltip">{render(payload[0].payload)}</div>;
}

// ================================================================================================ page

export function ChartBuilder() {
  const [cfg, set] = useConfig();
  const st = useApi((s) => api.chartData(cfg.ds, s), [cfg.ds]);
  return (
    <div className="stack">
      <Card title="Make your own chart" sub="Pick a topic and a chart type, then choose what to compare. Every chart is built from the site's UFC data.">
        <div className="stack" style={{ gap: 14 }}>
          <div>
            <div className="field" style={{ marginBottom: 6 }}><span>Quick ideas - click one, then change anything</span></div>
            <div className="chip-row">
              {PRESETS.map((p) => (
                <button key={p.title} type="button" className="chip" onClick={() => set({ ...DEFAULTS, ...p.cfg })}>{p.title}</button>
              ))}
            </div>
          </div>
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <label className="field" style={{ width: 520, maxWidth: "100%" }}>
              <span>1. Topic</span>
              <select className="select" value={cfg.ds} onChange={(e) => set({ ...DEFAULTS, ds: e.target.value, type: cfg.type, x: "", y: "" })}>
                {DATASETS.map((d) => <option key={d.key} value={d.key}>{d.label} - {d.covers}</option>)}
              </select>
            </label>
          </div>
          <div>
            <div className="field" style={{ marginBottom: 6 }}><span>2. Chart type</span></div>
            <div className="chart-types" role="group" aria-label="Chart type">
              {CHART_TYPES.map((t) => (
                <button key={t.key} type="button" className="chart-type" aria-pressed={cfg.type === t.key} title={t.hint} onClick={() => set({ type: t.key })}>
                  <strong>{t.label}</strong>
                  <span>{t.hint}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </Card>
      <Async state={st} skeleton={<SkeletonCard height={520} />} errorTitle="Chart data unavailable">
        {(d) => (d.dataset === cfg.ds ? <Builder d={d} cfg={cfg} set={set} /> : <SkeletonCard height={520} />)}
      </Async>
    </div>
  );
}

// ================================================================================================ builder

function Builder({ d, cfg, set }: { d: ChartDataset; cfg: Config; set: (p: Partial<Config>) => void }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const fields = d.fields;
  const col = d.columns;
  const numeric = fields.filter((f) => f.type === "number");
  const cats = fields.filter((f) => f.type === "category");
  const byKey = Object.fromEntries(fields.map((f) => [f.key, f])) as Record<string, ChartField>;
  const t = cfg.type;

  // ---- what each chart type accepts
  const xPool = t === "scatter" || t === "histogram" ? numeric : t === "heatmap" ? fields : fields;
  const x = byKey[cfg.x] && xPool.includes(byKey[cfg.x]) ? byKey[cfg.x] : (t === "heatmap" || t === "pie" ? cats[0] ?? xPool[0] : xPool[0]);
  const aggPool: Agg[] = t === "pie" ? ["count", "sum"] : ["count", "mean", "median", "sum", "min", "max"];
  const agg: Agg = t === "scatter" || t === "histogram" ? "count" : aggPool.includes(cfg.agg) ? cfg.agg : aggPool[0];
  const needY = t === "scatter" || (agg !== "count" && t !== "histogram");
  const yPool = numeric.filter((f) => f.key !== x?.key);
  const yDefault = yPool.find((f) => f.fmt !== "year") ?? yPool[0];
  const y = needY ? (byKey[cfg.y] && yPool.includes(byKey[cfg.y]) ? byKey[cfg.y] : yDefault) : undefined;
  const splitPool = cats.filter((f) => f.key !== x?.key && f.key !== d.label_key);
  const split = t === "pie" ? undefined : byKey[cfg.split] && splitPool.includes(byKey[cfg.split]) ? byKey[cfg.split]
    : t === "heatmap" ? splitPool[0] : undefined;
  const yearField = byKey.year ? "year" : byKey.last_year ? "last_year" : null;
  const hasDivision = !!byKey.division && d.dataset !== "divisions";
  const hasFights = d.dataset === "fighters" && !!byKey.fights;
  const hasStatus = !!byKey.status;
  const where = cfg.wf && byKey[cfg.wf]?.type === "category" ? byKey[cfg.wf] : undefined;

  // ---- filtered rows
  const rows = useMemo(() => {
    const out: number[] = [];
    for (let i = 0; i < d.n; i++) {
      if (hasDivision && cfg.division && col.division[i] !== cfg.division) continue;
      if (hasStatus && cfg.status && col.status[i] !== cfg.status) continue;
      if (hasFights && cfg.minFights > 1 && !((col.fights[i] as number) >= cfg.minFights)) continue;
      if (where && cfg.wv && col[where.key][i] !== cfg.wv) continue;
      if (yearField) {
        const yv = col[yearField][i] as number | null;
        if (cfg.from !== null && !(isNum(yv) && yv >= cfg.from)) continue;
        if (cfg.to !== null && !(isNum(yv) && yv <= cfg.to)) continue;
      }
      out.push(i);
    }
    return out;
  }, [d, col, cfg.division, cfg.status, cfg.minFights, cfg.from, cfg.to, cfg.wv, where, hasDivision, hasStatus, hasFights, yearField]);

  const rowLabel = (i: number) => String(col[d.label_key]?.[i] ?? "");
  const values = (f: ChartField) => [...new Set(rows.map((i) => col[f.key][i]).filter((v): v is string => typeof v === "string"))];
  const divisions = hasDivision ? [...new Set(col.division.filter((v): v is string => typeof v === "string"))].sort() : [];
  const statuses = hasStatus ? [...new Set(col.status.filter((v): v is string => typeof v === "string"))].sort() : [];
  const years = yearField ? (col[yearField].filter(isNum) as number[]) : [];
  const yMin = years.length ? Math.min(...years) : 0;
  const yMax = years.length ? Math.max(...years) : 0;

  // ---- series of the split (most common first, or natural order)
  const seriesKeys = useMemo(() => {
    if (!split) return [] as string[];
    const counts = new Map<string, number>();
    for (const i of rows) {
      const v = col[split.key][i];
      if (typeof v === "string") counts.set(v, (counts.get(v) ?? 0) + 1);
    }
    let keys = [...counts.keys()].sort((a, b) => (counts.get(b) ?? 0) - (counts.get(a) ?? 0));
    keys = keys.slice(0, t === "heatmap" ? MAX_HEAT_COLS : MAX_SERIES);
    if (split.order) keys.sort((a, b) => split.order!.indexOf(a) - split.order!.indexOf(b));
    return keys;
  }, [split, rows, col, t]);
  const colorOf = (k: string) => c.series[Math.max(0, seriesKeys.indexOf(k)) % c.series.length];

  // ---- compute the chart
  const chart = useMemo(() => {
    if (!x) return null;
    if (t === "scatter") {
      if (!y) return null;
      const pts: { x: number; y: number; i: number; s: string }[] = [];
      for (const i of rows) {
        const xv = col[x.key][i], yv = col[y.key][i];
        if (!isNum(xv) || !isNum(yv)) continue;
        const s = split ? ((col[split.key][i] as string | null) ?? "") : "all";
        if (split && !seriesKeys.includes(s)) continue;
        pts.push({ x: xv, y: yv, i, s });
      }
      const fit = pearson(pts.map((p) => p.x), pts.map((p) => p.y));
      const stride = Math.max(1, Math.ceil(pts.length / MAX_POINTS));
      const xs = pts.map((p) => p.x);
      return { kind: "scatter" as const, pts: stride > 1 ? pts.filter((_, k) => k % stride === 0) : pts, total: pts.length, fit,
        xmin: Math.min(...xs), xmax: Math.max(...xs) };
    }
    const toBucket = bucketer(rows.map((i) => col[x.key][i]), x, cfg.bins, t === "histogram");
    const series = split ? seriesKeys : ["value"];
    const groups = new Map<string, { b: Bucket; all: number[]; by: Map<string, number[]> }>();
    for (const i of rows) {
      const b = toBucket(col[x.key][i]);
      if (!b) continue;
      let v = 1;
      if (agg !== "count") {
        const yv = col[y!.key][i];
        if (!isNum(yv)) continue;
        v = yv;
      }
      const s = split ? ((col[split.key][i] as string | null) ?? "") : "value";
      const g = groups.get(b.key) ?? { b, all: [] as number[], by: new Map<string, number[]>() };
      g.all.push(v);
      if (!split || seriesKeys.includes(s)) {
        const arr = g.by.get(s) ?? [];
        arr.push(v);
        g.by.set(s, arr);
      }
      groups.set(b.key, g);
    }
    // one row per group (cities, divisions, years...): the minimum-rows rule would hide everything
    const biggest = Math.max(0, ...[...groups.values()].map((g) => g.all.length));
    const small = (agg === "mean" || agg === "median") && biggest >= cfg.minGroup ? cfg.minGroup : 0;
    let data = [...groups.values()].map((g) => {
      const row: Record<string, unknown> = { name: g.b.label, sort: g.b.sort, n: g.all.length, _all: g.all.length >= small ? aggregate(g.all, agg) : null };
      for (const s of series) {
        const v = g.by.get(s) ?? [];
        row[`n_${s}`] = v.length;
        row[s] = v.length >= Math.max(1, small) || (agg === "count" && v.length === 0) ? aggregate(v, agg) : null;
      }
      return row;
    }).filter((r) => r._all !== null);
    const natural = (a: Record<string, unknown>, b: Record<string, unknown>) => (a.sort as number) - (b.sort as number) || String(a.name).localeCompare(String(b.name));
    const sort: Sort = t === "histogram" || x.type === "number" && (t === "line" || t === "area") ? "natural" : cfg.sort;
    if (sort === "natural") data.sort(natural);
    else data.sort((a, b) => (sort === "desc" ? 1 : -1) * (((b._all as number) ?? -Infinity) - ((a._all as number) ?? -Infinity)));
    const totalGroups = data.length;
    const ordered = x.type === "number" && (t === "line" || t === "area" || t === "bar") && sort === "natural";
    if (t !== "histogram" && !ordered && cfg.top > 0 && data.length > cfg.top) {
      if (t === "pie") {
        const rest = data.slice(cfg.top - 1);
        data = [...data.slice(0, cfg.top - 1), { name: `Other (${rest.length})`, n: rest.reduce((a, r) => a + (r.n as number), 0),
          _all: rest.reduce((a, r) => a + ((r._all as number) ?? 0), 0), value: rest.reduce((a, r) => a + ((r._all as number) ?? 0), 0) }];
      } else {
        data = data.slice(0, cfg.top);
        if (x.type === "number" && (t === "line" || t === "area")) data.sort(natural);
      }
    }
    // 100% stacking: each series as a share of its group
    const percent = !!split && cfg.stack === "percent" && (t === "bar" || t === "area" || t === "heatmap") && (agg === "count" || agg === "sum");
    if (percent) {
      for (const r of data) {
        const tot = series.reduce((a, s) => a + ((r[s] as number) ?? 0), 0);
        for (const s of series) r[s] = tot ? ((r[s] as number) ?? 0) / tot : null;
      }
    }
    return { kind: "groups" as const, data, series, totalGroups, percent };
  }, [x, y, split, seriesKeys, rows, col, t, agg, cfg.bins, cfg.minGroup, cfg.sort, cfg.top, cfg.stack]);

  // ---- labels
  const valueFmt: ChartField["fmt"] | "share" | undefined = chart?.kind === "groups" && chart.percent ? "share" : agg === "count" ? "int" : y?.fmt;
  const what = d.dataset === "fighters" ? "fighters" : d.label.toLowerCase();
  const yLabel = t === "histogram" ? `Number of ${what}` : agg === "count" ? `Number of ${what}` : `${AGG_LABEL[agg]} ${y?.label.toLowerCase() ?? ""}`;
  const title = !x ? "" : t === "scatter" ? `${y?.label} vs ${x.label.toLowerCase()}` : t === "histogram" ? `Spread of ${x.label.toLowerCase()}`
    : t === "heatmap" ? `${yLabel} by ${x.label.toLowerCase()} and ${split?.label.toLowerCase() ?? ""}` : t === "pie" ? `${yLabel} by ${x.label.toLowerCase()}`
    : `${yLabel} by ${x.label.toLowerCase()}${split ? `, split by ${split.label.toLowerCase()}` : ""}`;

  // ---- CSV of what is on screen
  const download = () => {
    if (!chart) return;
    const q = (v: unknown) => JSON.stringify(v ?? "");
    const lines = chart.kind === "scatter"
      ? [["name", x!.label, y!.label, split?.label ?? ""].map(q).join(","), ...chart.pts.map((p) => [q(rowLabel(p.i)), p.x, p.y, q(split ? p.s : "")].join(","))]
      : [[x!.label, ...chart.series.map((s) => (s === "value" ? yLabel : s)), "rows"].map(q).join(","),
        ...chart.data.map((r) => [q(r.name), ...chart.series.map((s) => r[s] ?? ""), r.n].join(","))];
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
    a.download = `${title.replace(/[^a-z0-9]+/gi, "-").toLowerCase() || "chart"}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const empty = !chart || (chart.kind === "scatter" ? chart.total === 0 : chart.data.length === 0);
  const tooltipFor = (rows: string[]) => (
    <ChartTip render={(r) => <GroupTip r={r} series={rows} x={x!} fmt={valueFmt} yLabel={yLabel} colorOf={colorOf} split={!!split} />} />
  );

  return (
    <Card title={title || "Choose what to chart"} sub={`${d.label}: ${d.description}`}
      actions={!empty ? <button type="button" className="btn btn-sm" onClick={download}>Download data (CSV)</button> : undefined}>
      <div className="stack" style={{ gap: 14 }}>
        {/* ---- 3. what to plot */}
        <div className="toolbar" style={{ marginBottom: 0 }}>
          <FieldSelect width={260}
            label={t === "scatter" ? "3. X axis" : t === "histogram" ? "3. Number to spread out" : t === "pie" ? "3. Slices" : t === "heatmap" ? "3. Rows" : "3. Group by (X axis)"}
            fields={xPool} value={x?.key ?? ""} onChange={(k) => set({ x: k })} />
          {t !== "scatter" && t !== "histogram" && (
            <Select label="Show" value={agg} width={140} onChange={(v) => set({ agg: v })}
              options={aggPool.map((a) => ({ v: a, l: a === "count" ? `Count of ${what}` : AGG_LABEL[a] }))} />
          )}
          {needY && (
            <FieldSelect label={t === "scatter" ? "Y axis" : "of"} fields={yPool} value={y?.key ?? ""} onChange={(k) => set({ y: k })} width={260} />
          )}
          {t === "scatter" && x && y && (
            <button type="button" className="btn btn-sm" style={{ height: 36 }} onClick={() => set({ x: y.key, y: x.key })} title="Swap the X and Y axes">⇄ Swap axes</button>
          )}
          {t !== "pie" && (
            <FieldSelect label={t === "scatter" ? "Color by" : t === "heatmap" ? "Columns" : "Split by"} fields={splitPool}
              value={split?.key ?? ""} onChange={(k) => set({ split: k })} allowNone={t !== "heatmap"} none="Nothing" width={210} />
          )}
        </div>

        {/* ---- 4. options */}
        <div className="toolbar" style={{ marginBottom: 0 }}>
          {(t === "bar" || t === "pie" || t === "heatmap" || ((t === "line" || t === "area") && x?.type === "category")) && (
            <Select label="Sort" value={cfg.sort} width={160} onChange={(v) => set({ sort: v })} options={[
              { v: "desc", l: "Highest first" }, { v: "asc", l: "Lowest first" }, { v: "natural", l: "A–Z / natural order" },
            ]} />
          )}
          {t !== "histogram" && t !== "scatter" && !(x?.type === "number" && (t === "line" || t === "area" || (t === "bar" && cfg.sort === "natural"))) && (
            <Select label={t === "pie" ? "Slices" : "Show top"} value={cfg.top} width={120} onChange={(v) => set({ top: v })}
              options={(t === "pie" ? [5, 6, 8, 10, 12] : [5, 10, 15, 20, 25, 50, 0]).map((n) => ({ v: n, l: n ? String(n) : "All" }))} />
          )}
          {split && t === "heatmap" && (agg === "count" || agg === "sum") && (
            <Select label="Cells show" value={cfg.stack === "percent" ? "percent" : "group"} width={170} onChange={(v) => set({ stack: v as Stack })} options={[
              { v: "group", l: "Numbers" }, { v: "percent", l: "% of each row" },
            ]} />
          )}
          {split && (t === "bar" || t === "area") && (
            <Select label="Split as" value={cfg.stack} width={160} onChange={(v) => set({ stack: v })} options={[
              { v: "group", l: t === "bar" ? "Side by side" : "Overlapping" }, { v: "stack", l: "Stacked" }, { v: "percent", l: "100% stacked" },
            ]} />
          )}
          {(t === "histogram" || x?.type === "number") && t !== "scatter" && (
            <Select label="Bins" value={cfg.bins} width={110} onChange={(v) => set({ bins: v })}
              options={[0, 5, 10, 15, 20, 30, 50].map((n) => ({ v: n, l: n ? String(n) : "Auto" }))} />
          )}
          {(agg === "mean" || agg === "median") && t !== "scatter" && t !== "histogram" && (
            <Select label="Min. rows per group" value={cfg.minGroup} width={160} onChange={(v) => set({ minGroup: v })}
              options={[1, 3, 5, 10, 20, 50].map((n) => ({ v: n, l: String(n) }))} />
          )}
          {t === "scatter" && (
            <label className="checkbox" style={{ height: 36 }}>
              <input type="checkbox" checked={cfg.trend} onChange={(e) => set({ trend: e.target.checked })} /> Trend line
            </label>
          )}
        </div>

        {/* ---- 5. filters */}
        <div className="toolbar chart-filters" style={{ marginBottom: 0 }}>
          {hasDivision && (
            <Select label="Division" value={cfg.division} width={200} onChange={(v) => set({ division: v })}
              options={[{ v: "", l: "All divisions" }, ...divisions.map((v) => ({ v, l: v }))]} />
          )}
          {hasStatus && (
            <Select label="Fighters" value={cfg.status} width={230} onChange={(v) => set({ status: v })}
              options={[{ v: "", l: "Everyone (all eras)" }, ...statuses.map((v) => ({ v, l: v }))]} />
          )}
          {hasFights && (
            <label className="field" style={{ width: 130 }}>
              <span>Min. UFC fights</span>
              <input className="input" type="number" min={1} max={40} value={cfg.minFights}
                onChange={(e) => set({ minFights: Math.max(1, Math.min(40, Number(e.target.value) || 1)) })} />
            </label>
          )}
          {yearField && years.length > 0 && (
            <>
              <label className="field" style={{ width: 110 }}>
                <span>{yearField === "last_year" ? "Active from" : "From year"}</span>
                <input className="input" type="number" min={yMin} max={yMax} placeholder={String(yMin)} value={cfg.from ?? ""}
                  onChange={(e) => set({ from: e.target.value ? Number(e.target.value) : null })} />
              </label>
              <label className="field" style={{ width: 110 }}>
                <span>To year</span>
                <input className="input" type="number" min={yMin} max={yMax} placeholder={String(yMax)} value={cfg.to ?? ""}
                  onChange={(e) => set({ to: e.target.value ? Number(e.target.value) : null })} />
              </label>
            </>
          )}
          <FieldSelect label="Only where" fields={cats.filter((f) => f.key !== "division" && f.key !== "status")} value={where?.key ?? ""}
            onChange={(k) => set({ wf: k, wv: "" })} allowNone none="(no extra filter)" width={200} />
          {where && (
            <Select label={`${where.label} is`} value={cfg.wv} width={210} onChange={(v) => set({ wv: v })}
              options={[{ v: "", l: "Any" }, ...values(where).sort().map((v) => ({ v, l: v }))]} />
          )}
        </div>

        {/* ---- chart */}
        {empty ? (
          <div className="muted small" style={{ padding: "40px 0", textAlign: "center" }}>No data for this selection - try fewer filters or other fields.</div>
        ) : chart!.kind === "scatter" ? (
          <ScatterView chart={chart!} x={x!} y={y!} split={split} seriesKeys={seriesKeys} colorOf={colorOf} trend={cfg.trend} rowLabel={rowLabel} what={what} />
        ) : t === "heatmap" ? (
          <Heatmap data={chart!.data} series={chart!.series} fmt={valueFmt} x={x!} split={split!} />
        ) : t === "pie" ? (
          <PieView data={chart!.data} fmt={valueFmt} yLabel={yLabel} />
        ) : (
          <>
            {split && <ChartLegend series={seriesKeys.map((k) => ({ key: k, label: k, color: colorOf(k) }))} kind={t === "line" ? "line" : "swatch"} />}
            <div style={{ width: "100%", height: t === "bar" && x?.type === "category" && chart!.data.length > 10 ? Math.min(1400, 60 + chart!.data.length * (split && cfg.stack === "group" ? 14 * seriesKeys.length + 8 : 28)) : 420 }}>
              <ResponsiveContainer>
                {t === "line" ? (
                  <LineChart data={chart!.data} margin={{ top: 10, right: 16, bottom: 30, left: 8 }}>
                    <CartesianGrid stroke={c.grid} vertical={false} />
                    <XAxis dataKey="name" {...axis} interval="preserveStartEnd" label={{ value: axisLabel(x), position: "insideBottom", offset: -18, fill: c.axis, fontSize: 12 }} />
                    <YAxis tickFormatter={tickFmt(valueFmt)} width={66} {...axis} label={{ value: yLabel, angle: -90, position: "insideLeft", fill: c.axis, fontSize: 12, style: { textAnchor: "middle" } }} />
                    <Tooltip content={tooltipFor(chart!.series)} />
                    {chart!.series.map((s) => <Line key={s} type="monotone" dataKey={s} stroke={split ? colorOf(s) : c.series[0]} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />)}
                  </LineChart>
                ) : t === "area" ? (
                  <AreaChart data={chart!.data} margin={{ top: 10, right: 16, bottom: 30, left: 8 }}>
                    <CartesianGrid stroke={c.grid} vertical={false} />
                    <XAxis dataKey="name" {...axis} interval="preserveStartEnd" label={{ value: axisLabel(x), position: "insideBottom", offset: -18, fill: c.axis, fontSize: 12 }} />
                    <YAxis tickFormatter={tickFmt(valueFmt)} width={66} {...axis} domain={chart!.percent ? [0, 1] : ["auto", "auto"]}
                      label={{ value: chart!.percent ? `Share of ${what}` : yLabel, angle: -90, position: "insideLeft", fill: c.axis, fontSize: 12, style: { textAnchor: "middle" } }} />
                    <Tooltip content={tooltipFor(chart!.series)} />
                    {chart!.series.map((s) => (
                      <Area key={s} type="monotone" dataKey={s} stackId={split && cfg.stack !== "group" ? "a" : undefined} stroke={split ? colorOf(s) : c.series[0]}
                        fill={split ? colorOf(s) : c.series[0]} fillOpacity={split && cfg.stack !== "group" ? 0.75 : 0.25} isAnimationActive={false} connectNulls />
                    ))}
                  </AreaChart>
                ) : x?.type === "category" && t === "bar" ? (
                  <BarChart data={chart!.data} layout="vertical" margin={{ top: 4, right: 16, bottom: 22, left: 8 }}>
                    <CartesianGrid stroke={c.grid} horizontal={false} />
                    <XAxis type="number" tickFormatter={tickFmt(valueFmt)} {...axis} domain={chart!.percent ? [0, 1] : [0, "auto"]}
                      label={{ value: chart!.percent ? `Share of ${what}` : yLabel, position: "insideBottom", offset: -12, fill: c.axis, fontSize: 12 }} />
                    <YAxis type="category" dataKey="name" width={190} {...axis} interval={0} />
                    <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={tooltipFor(chart!.series)} />
                    {chart!.series.map((s) => (
                      <Bar key={s} dataKey={s} fill={split ? colorOf(s) : c.series[0]} stackId={split && cfg.stack !== "group" ? "a" : undefined} isAnimationActive={false} maxBarSize={24} />
                    ))}
                  </BarChart>
                ) : (
                  <BarChart data={chart!.data} margin={{ top: 10, right: 16, bottom: 30, left: 8 }} barCategoryGap={t === "histogram" ? 1 : "15%"}>
                    <CartesianGrid stroke={c.grid} vertical={false} />
                    <XAxis dataKey="name" {...axis} interval="preserveStartEnd" label={{ value: axisLabel(x), position: "insideBottom", offset: -18, fill: c.axis, fontSize: 12 }} />
                    <YAxis tickFormatter={tickFmt(valueFmt)} width={66} {...axis} domain={chart!.percent ? [0, 1] : [0, "auto"]}
                      label={{ value: chart!.percent ? `Share of ${what}` : yLabel, angle: -90, position: "insideLeft", fill: c.axis, fontSize: 12, style: { textAnchor: "middle" } }} />
                    <Tooltip cursor={{ fill: c.grid, opacity: 0.4 }} content={tooltipFor(chart!.series)} />
                    {chart!.series.map((s) => (
                      <Bar key={s} dataKey={s} fill={split ? colorOf(s) : c.series[0]} stackId={split && (cfg.stack !== "group" || t === "histogram") ? "a" : undefined} isAnimationActive={false} />
                    ))}
                  </BarChart>
                )}
              </ResponsiveContainer>
            </div>
          </>
        )}

        {/* ---- summary + table */}
        {!empty && (
          <p className="small secondary" style={{ margin: 0 }}>
            {rows.length.toLocaleString()} {what} after filters.
            {chart!.kind === "groups" && chart!.totalGroups > chart!.data.length && t !== "pie" && ` Showing ${chart!.data.length} of ${chart!.totalGroups} groups.`}
            {chart!.kind === "groups" && (agg === "mean" || agg === "median") && cfg.minGroup > 1 && chart!.data.some((r) => (r.n as number) > 1) && ` Groups with fewer than ${cfg.minGroup} rows are left out.`}
            {split && seriesKeys.length >= (t === "heatmap" ? MAX_HEAT_COLS : MAX_SERIES) && ` Only the ${seriesKeys.length} most common ${split.label.toLowerCase()} values are shown.`}
          </p>
        )}
        {!empty && chart!.kind === "groups" && t !== "heatmap" && (
          <details className="disclosure">
            <summary>Show the numbers ({chart!.data.length} rows)</summary>
            <div className="table-wrap" style={{ maxHeight: 420, overflow: "auto", marginTop: 8 }}>
              <table className="table">
                <thead>
                  <tr><th>{x!.label}</th>{chart!.series.map((s) => <th key={s} className="num">{s === "value" ? yLabel : s}</th>)}<th className="num">Rows</th></tr>
                </thead>
                <tbody>
                  {chart!.data.map((r) => (
                    <tr key={String(r.name)}>
                      <td className="strong">{String(r.name)}</td>
                      {chart!.series.map((s) => <td key={s} className="num tabular">{fmtVal(r[s] as number | null, valueFmt)}</td>)}
                      <td className="num tabular muted">{(r.n as number).toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        )}
        <details className="disclosure">
          <summary>What these fields mean</summary>
          <dl className="kv small" style={{ marginTop: 8 }}>
            {[x, y, split, where].filter((f): f is ChartField => !!f).map((f) => (
              <span key={f.key} style={{ display: "contents" }}><dt>{f.label}</dt><dd>{f.description || "—"}</dd></span>
            ))}
          </dl>
          {d.notes.map((n) => <p key={n} className="tiny muted" style={{ margin: "6px 0 0" }}>{n}</p>)}
        </details>
      </div>
    </Card>
  );
}

// ================================================================================================ views

function GroupTip({ r, series, x, fmt, yLabel, colorOf, split }: {
  r: Record<string, unknown>; series: string[]; x: ChartField; fmt?: ChartField["fmt"] | "share"; yLabel: string; colorOf: (k: string) => string; split: boolean;
}) {
  return (
    <>
      <div className="t-title">{x.label}: {String(r.name)}</div>
      {series.map((s) => (
        <div key={s} className="t-row">
          <span className="row" style={{ gap: 6 }}>
            {split && <span className="legend-swatch" style={{ background: colorOf(s) }} />}
            {s === "value" ? yLabel : s}
          </span>
          <span>{fmtVal(r[s] as number | null, fmt)}{r[`n_${s}`] !== undefined && <span className="muted"> ({String(r[`n_${s}`])} rows)</span>}</span>
        </div>
      ))}
    </>
  );
}

function ScatterView({ chart, x, y, split, seriesKeys, colorOf, trend, rowLabel, what }: {
  chart: { pts: { x: number; y: number; i: number; s: string }[]; total: number; fit: ReturnType<typeof pearson>; xmin: number; xmax: number };
  x: ChartField; y: ChartField; split?: ChartField; seriesKeys: string[]; colorOf: (k: string) => string; trend: boolean; rowLabel: (i: number) => string; what: string;
}) {
  const c = useChartColors();
  const axis = useAxisProps();
  return (
    <>
      {split && <ChartLegend series={seriesKeys.map((k) => ({ key: k, label: k, color: colorOf(k) }))} />}
      <div style={{ width: "100%", height: 460 }}>
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 10, right: 16, bottom: 30, left: 8 }}>
            <CartesianGrid stroke={c.grid} vertical={false} />
            <XAxis type="number" dataKey="x" name={x.label} domain={["auto", "auto"]} tickFormatter={tickFmt(x.fmt)} {...axis}
              label={{ value: axisLabel(x), position: "insideBottom", offset: -18, fill: c.axis, fontSize: 12 }} />
            <YAxis type="number" dataKey="y" name={y.label} domain={["auto", "auto"]} tickFormatter={tickFmt(y.fmt)} width={66} {...axis}
              label={{ value: axisLabel(y), angle: -90, position: "insideLeft", fill: c.axis, fontSize: 12, style: { textAnchor: "middle" } }} />
            <Tooltip cursor={{ strokeDasharray: "3 3" }} content={<ChartTip render={(r) => (
              <>
                <div className="t-title">{rowLabel(r.i as number)}</div>
                <div className="t-row"><span>{x.label}</span><span>{fmtVal(r.x as number, x.fmt)}</span></div>
                <div className="t-row"><span>{y.label}</span><span>{fmtVal(r.y as number, y.fmt)}</span></div>
                {split && <div className="t-row"><span>{split.label}</span><span>{String(r.s)}</span></div>}
              </>
            )} />} />
            {(split ? seriesKeys : ["all"]).map((k) => (
              <Scatter key={k} name={k} data={chart.pts.filter((p) => p.s === k)} fill={split ? colorOf(k) : c.series[0]}
                fillOpacity={chart.pts.length > 800 ? 0.45 : 0.75} isAnimationActive={false} />
            ))}
            {trend && chart.fit && (
              <ReferenceLine ifOverflow="extendDomain" stroke={c.axis} strokeDasharray="5 4" strokeWidth={1.5} segment={[
                { x: chart.xmin, y: chart.fit.intercept + chart.fit.slope * chart.xmin },
                { x: chart.xmax, y: chart.fit.intercept + chart.fit.slope * chart.xmax },
              ]} />
            )}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="small secondary" style={{ margin: 0 }}>
        {chart.total.toLocaleString()} {what} plotted{chart.pts.length < chart.total ? ` (a sample of ${chart.pts.length.toLocaleString()} dots is drawn for speed; the trend uses all of them)` : ""}.
        {chart.fit && <> Correlation r = <strong>{chart.fit.r.toFixed(2)}</strong>: {strength(chart.fit.r)}{trend ? "; the dashed line is the overall trend" : ""}.</>}
      </p>
    </>
  );
}

function PieView({ data, fmt, yLabel }: { data: Record<string, unknown>[]; fmt?: ChartField["fmt"] | "share"; yLabel: string }) {
  const c = useChartColors();
  const total = data.reduce((a, r) => a + ((r._all as number) ?? 0), 0);
  const slices = data.map((r, i) => ({ name: String(r.name), value: (r._all as number) ?? 0, color: c.series[i % c.series.length], n: r.n }));
  return (
    <div className="pie-wrap">
      <div style={{ width: "100%", maxWidth: 420, height: 340 }}>
        <ResponsiveContainer>
          <PieChart>
            <Pie data={slices} dataKey="value" nameKey="name" innerRadius="48%" outerRadius="88%" paddingAngle={1} isAnimationActive={false} stroke="var(--surface-1)">
              {slices.map((s) => <Cell key={s.name} fill={s.color} />)}
            </Pie>
            <Tooltip content={<ChartTip render={(r) => (
              <>
                <div className="t-title">{String(r.name)}</div>
                <div className="t-row"><span>{yLabel}</span><span>{fmtVal(r.value as number, fmt)}</span></div>
                <div className="t-row"><span>Share</span><span>{fmtVal(total ? (r.value as number) / total : null, "share")}</span></div>
              </>
            )} />} />
          </PieChart>
        </ResponsiveContainer>
      </div>
      <ul className="pie-legend">
        {slices.map((s) => (
          <li key={s.name}>
            <span className="legend-swatch" style={{ background: s.color }} />
            <span className="pie-name">{s.name}</span>
            <span className="tabular strong">{fmtVal(total ? s.value / total : null, "share")}</span>
            <span className="tabular muted">{fmtVal(s.value, fmt)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Heatmap({ data, series, fmt, x, split }: { data: Record<string, unknown>[]; series: string[]; fmt?: ChartField["fmt"] | "share"; x: ChartField; split: ChartField }) {
  const c = useChartColors();
  const vals = data.flatMap((r) => series.map((s) => r[s])).filter(isNum);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const shade = (v: unknown) => (isNum(v) && hi > lo ? (v - lo) / (hi - lo) : isNum(v) ? 1 : 0);
  return (
    <div className="table-wrap" style={{ overflowX: "auto" }}>
      <table className="table heatmap">
        <thead>
          <tr><th>{x.label} \ {split.label}</th>{series.map((s) => <th key={s} className="num">{s}</th>)}</tr>
        </thead>
        <tbody>
          {data.map((r) => (
            <tr key={String(r.name)}>
              <td className="strong">{String(r.name)}</td>
              {series.map((s) => {
                const a = shade(r[s]);
                return (
                  <td key={s} className="num tabular heat-cell" title={`${r.name} · ${s}: ${fmtVal(r[s] as number | null, fmt)} (${String(r[`n_${s}`] ?? 0)} rows)`}
                    style={{ background: isNum(r[s]) ? `color-mix(in srgb, ${c.series[0]} ${Math.round(8 + a * 72)}%, transparent)` : undefined,
                      color: a > 0.6 ? "#fff" : undefined }}>
                    {fmtVal(r[s] as number | null, fmt)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="tiny muted" style={{ margin: "6px 0 0" }}>Darker cells = higher values ({fmtVal(lo, fmt)} to {fmtVal(hi, fmt)}).</p>
    </div>
  );
}
