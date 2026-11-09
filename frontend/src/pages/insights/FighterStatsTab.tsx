/** Stat leaders: per-fighter career-rate leaderboards (striking, grappling, pace) with minimum-sample rules. */
import { useState } from "react";
import { Card } from "../../components/Common";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { num } from "../../lib/format";
import { ResponseMeta } from "./shared";
import { arr, fighterCell, fmtv, HBars, Kpis, Pick, Table, useDeep, useDeepFilters, type Fmt, type Row } from "./deep";

const fmtOf = (m: Row): Fmt => (m.format === "pct" ? "pct" : m.format === "min" ? "dec2" : "dec2");

export function FighterStatsTab() {
  const f = useDeepFilters();
  const st = useDeep("fighter_stats", f.query);
  const [group, setGroup] = useState<string>("Striking");
  const [metric, setMetric] = useState<string>("slpm");
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Stat leaders unavailable">
        {(d) => {
          const metrics = arr(d.metrics);
          const groups = (Array.isArray(d.groups) ? d.groups : ["Striking", "Grappling", "Pace & finishing"]) as string[];
          const inGroup = metrics.filter((m) => m.group === group);
          const m = metrics.find((x) => x.key === metric && x.group === group) ?? inGroup[0];
          const fmt = m ? fmtOf(m) : "dec2";
          const leaders = m ? arr(m.leaders) : [];
          const unit = m?.format === "min" ? " min" : "";
          return (
            <ResponseMeta data={d}>
              <Card
                title="Fighter stat leaders"
                sub="Career rates over UFC bouts with UFCStats totals · minimum samples stated under each board"
                actions={<Pick label="Metric group" value={group} onChange={(g) => { setGroup(g); setMetric(metrics.find((x) => x.group === g)?.key ?? ""); }} options={groups.map((g) => ({ key: g, label: g }))} />}
              >
                <div className="toolbar" style={{ marginBottom: 8 }}>
                  <label className="field" style={{ width: 340, maxWidth: "100%" }}>
                    <span>Leaderboard</span>
                    <select className="select" value={m?.key ?? ""} onChange={(e) => setMetric(e.target.value)}>
                      {inGroup.map((x) => <option key={x.key} value={x.key}>{x.label}</option>)}
                    </select>
                  </label>
                </div>
                {!m || leaders.length === 0 ? (
                  <EmptyState title="Nobody qualifies for this leaderboard">Lower the minimum or widen the filters.</EmptyState>
                ) : (
                  <>
                    <p className="small secondary explain">
                      {m.description} Rule: {m.rule}. {num(m.qualified)} fighters qualify; median {fmtv(m.median, fmt)}{unit}.
                      {m.higher_is_better ? "" : " Lower values rank first."}
                    </p>
                    <Kpis items={[
                      { label: "Leader", value: leaders[0]?.name ?? "—", note: `${fmtv(leaders[0]?.value, fmt)}${unit}` },
                      { label: "Qualified fighters", value: num(m.qualified) },
                      { label: "Median fighter", value: `${fmtv(m.median, fmt)}${unit}` },
                    ]} />
                    <div className="stack mt-8" style={{ gap: 12 }}>
                      <HBars rows={leaders.slice(0, 15)} labelKey="name" valueKey="value" valueLabel={m.label} fmt={fmt} refValue={m.median} refLabel="median"
                        domain={m.format === "pct" ? [0, 1] : [0, "auto"]} extra={(r) => `${r.detail} · ${r.record}`} />
                      <Table
                        rows={leaders}
                        maxHeight={560}
                        specs={[
                          { key: "rank", header: "#", fmt: "int" },
                          { key: "name", header: "Fighter", render: fighterCell("fighter_id", "name", (r) => [r.division, r.nationality].filter(Boolean).join(" · ") || null) },
                          { key: "value", header: m.label.length > 22 ? "Value" : m.label, fmt, strong: true },
                          { key: "stat_bouts", header: "Bouts", fmt: "int", title: "Bouts with statistics" },
                          { key: "record", header: "Record" },
                          { key: "minutes", header: "Minutes", fmt: "int" },
                          { key: "detail", header: "Sample", render: (r) => <span className="small secondary" style={{ display: "inline-block", minWidth: 260 }}>{r.detail}</span> },
                        ]}
                      />
                    </div>
                  </>
                )}
              </Card>
              <Card title="Fastest finishes" sub="KO/TKO and submission wins by total fight time" flush>
                <Table
                  rows={arr(d.fastest_finishes)}
                  maxHeight={460}
                  specs={[
                    { key: "seconds", header: "Time", fmt: "int", strong: true, render: (r) => <span className="strong nowrap">{Math.floor(r.seconds / 60)}:{String(r.seconds % 60).padStart(2, "0")}</span> },
                    { key: "winner", header: "Winner", render: fighterCell("winner_id", "winner") },
                    { key: "loser", header: "Opponent", render: fighterCell("loser_id", "loser") },
                    { key: "technique", header: "Technique", render: (r) => <span className="small">{r.technique ?? r.method}</span> },
                    { key: "division", header: "Division" },
                    { key: "date", header: "Date", render: (r) => <span className="nowrap small">{r.date}</span> },
                  ]}
                />
              </Card>
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
