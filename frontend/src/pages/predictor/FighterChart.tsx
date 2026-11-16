/** Event Predictor: P(fighter headlines) bar chart (split out so the chart library loads only when needed). */
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FighterProbability } from "../../api/types";
import { useAxisProps } from "../../components/charts";
import { FighterLink } from "../../components/Common";
import { DataTable } from "../../components/DataTable";
import { EmptyState } from "../../components/States";
import { pct, prob } from "../../lib/format";
import { useChartColors } from "../../lib/theme";

export function FighterChart({ fighters }: { fighters: FighterProbability[] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const data = fighters.slice(0, 14).map((f) => ({
    name: f.fighter.name,
    probability: f.probability,
    opponents: f.most_likely_opponents,
    id: f.fighter.fighter_id,
  }));
  if (data.length === 0) return <EmptyState title="No fighter probabilities" />;
  const narrow = typeof window !== "undefined" && window.innerWidth < 520;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="chart-box" style={{ height: data.length * 30 + 40 }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }} barCategoryGap={6}>
            <CartesianGrid horizontal={false} stroke={c.grid} />
            <XAxis type="number" domain={[0, (max: number) => Math.min(1, Math.max(0.05, Math.ceil(max * 10) / 10))]} tickFormatter={(v: number) => pct(v, 0)} {...axis} />
            <YAxis type="category" dataKey="name" width={narrow ? 104 : 150} {...axis} tick={{ ...axis.tick, fill: c.text }} interval={0} />
            <Tooltip
              cursor={{ fill: c.grid, opacity: 0.5 }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const row = payload[0].payload as (typeof data)[number];
                return (
                  <div className="chart-tooltip">
                    <div className="t-title">{row.name}</div>
                    <div className="t-row"><span>P(headlines)</span><span>{prob(row.probability)}</span></div>
                    {row.opponents.length > 0 && (
                      <>
                        <div className="tiny muted mt-8">Most likely opponents</div>
                        {row.opponents.slice(0, 4).map((o) => (
                          <div className="t-row" key={o.name}><span>{o.name}</span><span>{prob(o.probability)}</span></div>
                        ))}
                      </>
                    )}
                  </div>
                );
              }}
            />
            <Bar dataKey="probability" name="P(headlines)" fill={c.series[0]} radius={[0, 4, 4, 0]} maxBarSize={18} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <DataTable
        compact
        caption="Fighter headline probabilities"
        rows={fighters}
        rowKey={(f) => f.fighter.fighter_id}
        columns={[
          { key: "name", header: "Fighter", render: (f) => <FighterLink id={f.fighter.fighter_id} name={f.fighter.name} />, sortValue: (f) => f.fighter.name },
          { key: "p", header: "P(headlines)", numeric: true, render: (f) => prob(f.probability), sortValue: (f) => f.probability },
          {
            key: "opp",
            header: "Most likely opponents",
            render: (f) => (
              <span className="small secondary">
                {f.most_likely_opponents.slice(0, 3).map((o) => `${o.name} (${prob(o.probability)})`).join(", ") || "—"}
              </span>
            ),
          },
        ]}
        maxHeight={320}
      />
    </div>
  );
}
