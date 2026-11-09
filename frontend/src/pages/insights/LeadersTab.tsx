/** Leaders: all-time / since-year leaderboards per category. */
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, isStaticMode } from "../../api/client";
import { useApi } from "../../api/hooks";
import { normalizeLeaders } from "../../api/insights";
import { LEADER_CATEGORIES } from "../../api/types";
import { ThemedTooltip, useAxisProps } from "../../components/charts";
import { Card, FighterLink } from "../../components/Common";
import { DataTable } from "../../components/DataTable";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { humanize, num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { NumberSelect, ResponseMeta, SinceYear, StaticFilterNote } from "./shared";

const CATEGORY_LABEL: Record<string, string> = {
  wins: "Most wins",
  ko_wins: "Most KO/TKO wins",
  sub_wins: "Most submission wins",
  title_fight_wins: "Most title-fight wins",
  main_events: "Most main events",
  fights: "Most UFC fights",
  win_streak: "Longest win streak (ever)",
  elo_peak: "Highest peak Elo",
  elo_current: "Highest current Elo (active)",
  finish_rate: "Best finish rate (min. 8 fights)",
  sig_strikes_landed: "Most significant strikes landed",
  takedowns_landed: "Most takedowns landed",
  knockdowns: "Most knockdowns",
};

const fmtValue = (cat: string, v: number | null) => (v === null ? "—" : cat === "finish_rate" ? pct(v) : num(v, Number.isInteger(v) ? 0 : 1));

export function LeadersTab() {
  const [category, setCategory] = useState<string>("wins");
  const [since, setSince] = useState<number | null>(null);
  const [limit, setLimit] = useState(20);
  const st = useApi(
    (s) => api.insights("leaders", { category, limit, since_year: since }, s).then((r) => normalizeLeaders(r, category)),
    [category, limit, since],
  );
  const c = useChartColors();
  const axis = useAxisProps();
  const cats = st.data?.categories?.length ? st.data.categories : [...LEADER_CATEGORIES];
  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <label className="field" style={{ width: 280 }}>
          <span>Category</span>
          <select className="select" value={category} onChange={(e) => setCategory(e.target.value)}>
            {cats.map((k) => <option key={k} value={k}>{CATEGORY_LABEL[k] ?? humanize(k)}</option>)}
          </select>
        </label>
        <SinceYear value={since} onChange={setSince} />
        {!isStaticMode() && <NumberSelect label="Show" value={limit} options={[10, 20, 50]} onChange={setLimit} width={90} />}
        <StaticFilterNote />
      </div>
      {st.data?.category_descriptions[category] && <div className="small secondary">{st.data.category_descriptions[category]}</div>}
      <Async state={st} skeleton={<SkeletonCard height={360} />} errorTitle="Leaderboard unavailable">
        {(d) => {
          const isElo = category.startsWith("elo");
          const chartRows = d.leaders.filter((l) => l.value !== null).slice(0, 15).map((l) => ({ ...l, plot: isElo ? (l.value as number) - 1500 : l.value }));
          const narrow = typeof window !== "undefined" && window.innerWidth < 520;
          return (
            <ResponseMeta data={d}>
              {d.leaders.length === 0 ? (
                <div className="card"><EmptyState title="No leaders for this category">The data needed for this category may not be ingested yet.</EmptyState></div>
              ) : (
                <div className="grid grid-2">
                  <Card title={CATEGORY_LABEL[category] ?? humanize(category)} sub={isElo ? "Bar = Elo above the 1500 starting rating" : since ? `Since ${since}` : "All time"}>
                    <div className="chart-box" style={{ height: chartRows.length * 26 + 40 }}>
                      <ResponsiveContainer>
                        <BarChart data={chartRows} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }} barCategoryGap={4}>
                          <CartesianGrid horizontal={false} stroke={c.grid} />
                          <XAxis type="number" tickFormatter={(v: number) => (category === "finish_rate" ? pct(v, 0) : isElo ? `+${num(v)}` : num(v))} {...axis} />
                          <YAxis type="category" dataKey="name" width={narrow ? 104 : 150} interval={0} {...axis} tick={{ ...axis.tick, fill: c.text }} />
                          <Tooltip
                            cursor={{ fill: c.grid, opacity: 0.5 }}
                            content={<ThemedTooltip fmt={(v) => fmtValue(category, isElo ? v + 1500 : v)} extra={(r) => (r.detail as string) ?? null} />}
                          />
                          <Bar dataKey="plot" name={CATEGORY_LABEL[category] ?? humanize(category)} fill={c.series[0]} radius={[0, 4, 4, 0]} maxBarSize={16} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </Card>
                  <Card title="Leaderboard" flush>
                    <DataTable
                      compact
                      rows={d.leaders}
                      rowKey={(r) => `${r.rank}-${r.name}`}
                      maxHeight={640}
                      columns={[
                        { key: "rank", header: "#", numeric: true, sortValue: (r) => r.rank, render: (r) => r.rank },
                        {
                          key: "name",
                          header: "Fighter",
                          sortValue: (r) => r.name,
                          render: (r) => (
                            <span className="stack" style={{ gap: 0 }}>
                              <span className="strong"><FighterLink id={r.fighter_id} name={r.name} /></span>
                              <span className="tiny muted">{[r.division, r.nationality].filter(Boolean).join(" · ") || "—"}</span>
                            </span>
                          ),
                        },
                        { key: "value", header: "Value", numeric: true, sortValue: (r) => r.value, render: (r) => <span className="strong">{fmtValue(category, r.value)}</span> },
                        { key: "detail", header: "Detail", render: (r) => <span className="small secondary">{r.detail ?? ""}</span> },
                      ]}
                    />
                  </Card>
                </div>
              )}
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
