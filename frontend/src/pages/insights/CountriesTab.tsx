/** Countries: which nations produce the best UFC fighters (score = mean Elo of the top-5 active fighters). */
import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api/client";
import { useApi } from "../../api/hooks";
import { normalizeCountries } from "../../api/insights";
import type { CountryRow } from "../../api/types";
import { useAxisProps } from "../../components/charts";
import { Card, FighterLink, Segmented } from "../../components/Common";
import { DataTable } from "../../components/DataTable";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { NumberSelect, ResponseMeta, SinceYear, StaticFilterNote } from "./shared";

type Metric = "score" | "win_rate" | "champions_ever" | "finish_rate" | "active_fighters";
const METRICS: { key: Metric; label: string }[] = [
  { key: "score", label: "Score" },
  { key: "win_rate", label: "Win rate" },
  { key: "finish_rate", label: "Finish rate" },
  { key: "champions_ever", label: "Champions" },
  { key: "active_fighters", label: "Active fighters" },
];
const ELO_BASE = 1500;
const isRate = (m: Metric) => m === "win_rate" || m === "finish_rate";

function CountryChart({ rows, metric }: { rows: CountryRow[]; metric: Metric }) {
  const c = useChartColors();
  const axis = useAxisProps();
  // Elo scores are meaningful relative to the 1500 starting rating, so the score bars measure "above 1500"
  // (bars always start at a true zero instead of a truncated axis).
  const base = metric === "score" ? ELO_BASE : 0;
  const data = rows
    .filter((r) => typeof r[metric] === "number")
    .sort((a, b) => (b[metric] as number) - (a[metric] as number))
    .slice(0, 15)
    .map((r) => ({ country: r.country, value: (r[metric] as number) - base, raw: r[metric] as number, row: r }));
  if (data.length === 0) return <EmptyState title="No values for this metric" />;
  const narrow = typeof window !== "undefined" && window.innerWidth < 520;
  const fmt = (v: number) => (isRate(metric) ? pct(v) : num(v));
  const tick = (v: number) => (isRate(metric) ? pct(v, 0) : metric === "score" ? `${v > 0 ? "+" : ""}${num(v)}` : num(v));
  return (
    <div className="chart-box" style={{ height: data.length * 28 + 40 }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }} barCategoryGap={5}>
          <CartesianGrid horizontal={false} stroke={c.grid} />
          <XAxis type="number" tickFormatter={tick} {...axis} />
          <YAxis type="category" dataKey="country" width={narrow ? 92 : 130} interval={0} {...axis} tick={{ ...axis.tick, fill: c.text }} />
          <Tooltip
            cursor={{ fill: c.grid, opacity: 0.5 }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const d = payload[0].payload as (typeof data)[number];
              return (
                <div className="chart-tooltip">
                  <div className="t-title">{d.country}</div>
                  <div className="t-row"><span>{METRICS.find((m) => m.key === metric)?.label}</span><span>{fmt(d.raw)}</span></div>
                  <div className="t-row"><span>Fighters (active)</span><span>{d.row.fighters} ({d.row.active_fighters})</span></div>
                  <div className="t-row"><span>Win rate</span><span>{pct(d.row.win_rate)}</span></div>
                  {d.row.top_fighters.length > 0 && <div className="tiny muted mt-8">Top: {d.row.top_fighters.map((t) => t.name).join(", ")}</div>}
                </div>
              );
            }}
          />
          <Bar dataKey="value" name={metric} fill={c.series[0]} radius={[0, 4, 4, 0]} maxBarSize={18} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CountriesTab() {
  const [since, setSince] = useState<number | null>(null);
  const [minFighters, setMinFighters] = useState(3);
  const [minFights, setMinFights] = useState(0);
  const [metric, setMetric] = useState<Metric>("score");
  const st = useApi(
    (s) => api.insights("countries", { since_year: since, min_fighters: minFighters, min_fights: minFights }, s).then(normalizeCountries),
    [since, minFighters, minFights],
  );
  const columns = useMemo(
    () => [
      { key: "country", header: "Country", sortValue: (r: CountryRow) => r.country, render: (r: CountryRow) => <span className="strong nowrap">{r.country}</span> },
      { key: "score", header: "Score", numeric: true, title: "Mean Elo of the country's top-5 active fighters", sortValue: (r: CountryRow) => r.score, render: (r: CountryRow) => <span className="strong">{num(r.score)}</span> },
      {
        key: "top",
        header: "Top fighters",
        render: (r: CountryRow) => (
          <span className="small" style={{ display: "inline-block", minWidth: 220, maxWidth: 320 }}>
            {r.top_fighters.length === 0
              ? "—"
              : r.top_fighters.map((t, i) => (
                  <span key={t.name}>
                    {i > 0 && ", "}
                    <FighterLink id={t.fighter_id} name={t.name} />
                    {t.elo ? <span className="muted"> ({num(t.elo)})</span> : null}
                  </span>
                ))}
          </span>
        ),
      },
      { key: "fighters", header: "Fighters", numeric: true, sortValue: (r: CountryRow) => r.fighters, render: (r: CountryRow) => num(r.fighters) },
      { key: "active", header: "Active", numeric: true, sortValue: (r: CountryRow) => r.active_fighters, render: (r: CountryRow) => num(r.active_fighters) },
      { key: "ranked", header: "Ranked now", numeric: true, sortValue: (r: CountryRow) => r.ranked_now, render: (r: CountryRow) => num(r.ranked_now) },
      { key: "bouts", header: "UFC bouts", numeric: true, sortValue: (r: CountryRow) => r.ufc_bouts, render: (r: CountryRow) => num(r.ufc_bouts) },
      { key: "wl", header: "W–L", numeric: true, sortValue: (r: CountryRow) => r.wins, render: (r: CountryRow) => <span className="nowrap">{r.wins}–{r.losses}</span> },
      { key: "win_rate", header: "Win %", numeric: true, sortValue: (r: CountryRow) => r.win_rate, render: (r: CountryRow) => pct(r.win_rate) },
      { key: "finish", header: "Finish %", numeric: true, sortValue: (r: CountryRow) => r.finish_rate, render: (r: CountryRow) => pct(r.finish_rate) },
      { key: "ko", header: "KO %", numeric: true, sortValue: (r: CountryRow) => r.ko_rate, render: (r: CountryRow) => pct(r.ko_rate) },
      { key: "sub", header: "Sub %", numeric: true, sortValue: (r: CountryRow) => r.sub_rate, render: (r: CountryRow) => pct(r.sub_rate) },
      { key: "champs", header: "Champions", numeric: true, title: "Fighters who won a UFC title bout", sortValue: (r: CountryRow) => r.champions_ever, render: (r: CountryRow) => num(r.champions_ever) },
      { key: "tfw", header: "Title wins", numeric: true, sortValue: (r: CountryRow) => r.title_fight_wins, render: (r: CountryRow) => num(r.title_fight_wins) },
      { key: "elo", header: "Mean Elo (active)", numeric: true, sortValue: (r: CountryRow) => r.mean_elo_active, render: (r: CountryRow) => num(r.mean_elo_active) },
    ],
    [],
  );

  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <SinceYear value={since} onChange={setSince} />
        <NumberSelect label="Min. fighters" value={minFighters} options={[1, 3, 5, 10, 20]} onChange={setMinFighters} />
        <NumberSelect label="Min. UFC fights" value={minFights} options={[0, 5, 10, 25, 50, 100]} onChange={setMinFights} />
        <StaticFilterNote />
      </div>
      <Async state={st} skeleton={<SkeletonCard height={360} />} errorTitle="Country stats unavailable">
        {(d) => (
          <ResponseMeta data={d}>
            {d.countries.length === 0 ? (
              <div className="card">
                <EmptyState title="No country statistics to show">
                  {d.note ? "See the note above." : "Lower the minimum sample sizes or widen the year range."}
                </EmptyState>
              </div>
            ) : (
              <>
                <Card
                  title="Which countries have the best fighters?"
                  sub={metric === "score" ? "Top 15 by score · bar length = score above the 1500 Elo starting rating" : "Top 15 by the selected metric"}
                  actions={<Segmented label="Chart metric" options={METRICS} value={metric} onChange={setMetric} />}
                >
                  <CountryChart rows={d.countries} metric={metric} />
                  {d.unknown_nationality !== null && d.unknown_nationality > 0 && (
                    <div className="small muted mt-8">{num(d.unknown_nationality)} fighters have an unknown nationality and are excluded.</div>
                  )}
                  {d.excluded.length > 0 && (
                    <div className="small muted mt-8">
                      Below the {minFighters}-fighter minimum ({d.excluded.length}): {d.excluded.slice(0, 12).map((e) => `${e.country} (${e.fighters})`).join(", ")}
                      {d.excluded.length > 12 ? ", …" : ""}
                    </div>
                  )}
                </Card>
                <Card title="All countries" sub={`${d.countries.length} countries · click a column header to sort`} flush>
                  <DataTable rows={d.countries} rowKey={(r) => r.country} columns={columns} initialSort={{ key: "score", dir: "desc" }} maxHeight={560} compact />
                </Card>
              </>
            )}
          </ResponseMeta>
        )}
      </Async>
    </div>
  );
}
