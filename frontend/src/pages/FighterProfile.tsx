/** Fighter profile: bio, summary cards, Elo / rank / performance charts, fight log, headlining history, pageviews. */
import { useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { FighterDetail, FighterFight } from "../api/types";
import { Badge, RankBadge, ResultBadge, RosterBadge } from "../components/Badges";
import { ChartLegend, ThemedTooltip, niceDomain, niceTicks, timeAxis, toTime, useAxisProps, type SeriesSpec } from "../components/charts";
import { Card, FighterLink, PageHeader, StatTile, initials } from "../components/Common";
import { DataTable } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { EmptyState, SkeletonCard, Warnings } from "../components/States";
import { compact, date, inches, month, num, pct, rankLabel } from "../lib/format";
import { useChartColors } from "../lib/theme";

const dateLabel = (l: unknown) =>
  typeof l === "number" ? new Date(l).toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" }) : String(l);

function EloChart({ data }: { data: FighterDetail["elo_history"] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  if (data.length < 2) return <EmptyState title="Not enough fights for an Elo history" />;
  const rows = data.map((d) => ({ ...d, t: toTime(d.date) }));
  const yDomain = niceDomain(rows.map((r) => r.elo));
  return (
    <div className="chart-box" style={{ height: 240 }}>
      <ResponsiveContainer>
        <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis {...axis} {...timeAxis(rows)} />
          <YAxis domain={yDomain} ticks={niceTicks(yDomain)} tickFormatter={(v: number) => Math.round(v).toString()} width={44} {...axis} />
          <Tooltip content={<ThemedTooltip fmt={(v) => num(v)} labelFmt={dateLabel} />} />
          <Line type="monotone" dataKey="elo" name="Elo" stroke={c.series[0]} strokeWidth={2} dot={{ r: 3, strokeWidth: 0, fill: c.series[0] }} activeDot={{ r: 5 }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function RankChart({ data }: { data: FighterDetail["rank_history"] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const { rows, series } = useMemo(() => {
    const divs = [...new Set(data.map((r) => r.division))];
    const byDate = new Map<string, Record<string, number | string>>();
    for (const r of data) {
      const row = byDate.get(r.date) ?? { date: r.date, t: toTime(r.date) };
      row[r.division] = r.rank;
      byDate.set(r.date, row);
    }
    const rows = [...byDate.values()].sort((a, b) => Number(a.t) - Number(b.t)) as ({ t: number } & Record<string, number | string>)[];
    const series: SeriesSpec[] = divs.slice(0, 3).map((d, i) => ({ key: d, label: d, color: c.series[i] }));
    return { rows, series };
  }, [data, c]);
  if (data.length === 0) return <EmptyState title="No ranking history">This fighter has not appeared in a stored rankings snapshot.</EmptyState>;
  return (
    <>
      <ChartLegend series={series} kind="line" />
      <div className="chart-box" style={{ height: 220 }}>
        <ResponsiveContainer>
          <LineChart data={rows} margin={{ top: 14, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis {...axis} {...timeAxis(rows)} />
            <YAxis reversed domain={[0, 15]} ticks={[0, 5, 10, 15]} tickFormatter={(v: number) => rankLabel(v)} width={36} {...axis} />
            <Tooltip content={<ThemedTooltip fmt={(v) => rankLabel(v)} labelFmt={dateLabel} />} />
            {series.map((s) => (
              <Line key={s.key} type="stepAfter" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} dot={false} connectNulls />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function TrendChart({ data }: { data: FighterDetail["trend"] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const series: SeriesSpec[] = [
    { key: "slpm", label: "Sig. strikes landed / min (rolling 3)", color: c.series[0] },
    { key: "sapm", label: "Sig. strikes absorbed / min (rolling 3)", color: c.series[1] },
  ];
  if (data.filter((d) => d.slpm !== null || d.sapm !== null).length < 2) {
    return <EmptyState title="No per-fight striking stats">Round-by-round statistics are not available for enough of this fighter's bouts.</EmptyState>;
  }
  const rows = data.map((d) => ({ ...d, t: toTime(d.date) }));
  return (
    <>
      <ChartLegend series={series} kind="line" />
      <div className="chart-box" style={{ height: 220 }}>
        <ResponsiveContainer>
          <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis {...axis} {...timeAxis(rows)} />
            <YAxis width={36} {...axis} />
            <Tooltip content={<ThemedTooltip fmt={(v) => v.toFixed(2)} labelFmt={dateLabel} />} />
            {series.map((s) => (
              <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} dot={false} connectNulls />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function PageviewsChart({ data }: { data: FighterDetail["pageviews"] }) {
  const c = useChartColors();
  const axis = useAxisProps();
  if (data.length === 0) return <EmptyState title="No pageview data">Wikipedia pageviews are unavailable for this fighter.</EmptyState>;
  return (
    <div className="chart-box" style={{ height: 200 }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }} barCategoryGap={2}>
          <CartesianGrid vertical={false} stroke={c.grid} />
          <XAxis dataKey="month" ticks={data.filter((d) => d.month.endsWith("-01")).map((d) => d.month)} tickFormatter={(m: string) => m.slice(0, 4)} interval={0} {...axis} />
          <YAxis tickFormatter={(v: number) => compact(v)} width={44} {...axis} />
          <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => num(v)} labelFmt={(l) => month(String(l))} />} />
          <Bar dataKey="views" name="Monthly views" fill={c.series[0]} radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function StatsGrid({ s }: { s: FighterDetail["stats"] }) {
  const items: [string, string, string?][] = [
    ["SLpM", s.slpm !== null ? s.slpm.toFixed(2) : "—", "Significant strikes landed per minute"],
    ["SApM", s.sapm !== null ? s.sapm.toFixed(2) : "—", "Significant strikes absorbed per minute"],
    ["Str. accuracy", pct(s.sig_acc, 0)],
    ["Str. defence", pct(s.sig_def, 0)],
    ["TD / 15 min", s.td_avg !== null ? s.td_avg.toFixed(2) : "—", "Takedowns landed per 15 minutes"],
    ["TD accuracy", pct(s.td_acc, 0)],
    ["TD defence", pct(s.td_def, 0)],
    ["Sub. att / 15", s.sub_avg !== null ? s.sub_avg.toFixed(2) : "—", "Submission attempts per 15 minutes"],
    ["KD / fight", s.kd_per_fight !== null ? s.kd_per_fight.toFixed(2) : "—", "Knockdowns per fight"],
    ["Finish rate", pct(s.finish_rate, 0), "Share of wins by KO/TKO or submission"],
    ["Wins KO / Sub / Dec", `${s.ko_wins} / ${s.sub_wins} / ${s.dec_wins}`],
  ];
  return (
    <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(130px, 1fr))", gap: 8 }}>
      {items.map(([k, v, t]) => (
        <div key={k} className="champ" title={t}>
          <span className="div">{k}</span>
          <span className="strong tabular" style={{ fontSize: 17 }}>{v}</span>
        </div>
      ))}
    </div>
  );
}

function FightLog({ fights }: { fights: FighterFight[] }) {
  return (
    <DataTable<FighterFight>
      compact
      rows={fights}
      rowKey={(f, i) => `${f.event_id}-${i}`}
      maxHeight={520}
      empty={<EmptyState title="No UFC fights recorded" />}
      columns={[
        { key: "date", header: "Date", sortValue: (f) => f.date, render: (f) => <span className="nowrap">{date(f.date)}</span> },
        { key: "res", header: "Result", render: (f) => <ResultBadge result={f.result} /> },
        { key: "opp", header: "Opponent", sortValue: (f) => f.opponent, render: (f) => <FighterLink id={f.opponent_id} name={f.opponent} /> },
        {
          key: "event",
          header: "Event",
          render: (f) => (
            <span className="stack" style={{ gap: 2 }}>
              <span className="nowrap">{f.event}</span>
              <span className="row" style={{ gap: 4 }}>
                {f.is_main_event && <Badge tone="accent">main event</Badge>}
                {f.is_title_bout && <Badge tone="gold">title</Badge>}
              </span>
            </span>
          ),
        },
        { key: "method", header: "Method", render: (f) => <span className="small">{f.method ?? "—"}</span> },
        { key: "rd", header: "Rd", numeric: true, render: (f) => f.round ?? "—" },
        { key: "time", header: "Time", render: (f) => f.time ?? "—" },
        { key: "wc", header: "Division", render: (f) => <span className="small nowrap">{f.weight_class ?? "—"}</span> },
        {
          key: "elo",
          header: "Elo before → after",
          numeric: true,
          render: (f) => {
            if (f.elo_before === null || f.elo_after === null) return "—";
            const d = f.elo_after - f.elo_before;
            return (
              <span className="nowrap">
                {num(f.elo_before)} → {num(f.elo_after)}{" "}
                <span style={{ color: d >= 0 ? "var(--good-text)" : "var(--critical-text)" }}>
                  ({d >= 0 ? "+" : "−"}{Math.abs(Math.round(d))})
                </span>
              </span>
            );
          },
        },
      ]}
    />
  );
}

export function FighterProfile() {
  const { id = "" } = useParams();
  const st = useApi((s) => api.fighter(id, s), [id]);

  if (st.error) {
    return (
      <>
        <PageHeader title="Fighter" />
        <ErrorPanel error={st.error} onRetry={st.reload} title="Could not load fighter" />
        <p className="small"><Link to="/fighters">← Back to search</Link></p>
      </>
    );
  }
  if (!st.data) {
    return (
      <div className="stack">
        <SkeletonCard height={60} />
        <div className="grid grid-4">{[0, 1, 2, 3].map((i) => <SkeletonCard key={i} height={30} />)}</div>
        <div className="grid grid-2"><SkeletonCard height={220} /><SkeletonCard height={220} /></div>
      </div>
    );
  }

  const d = st.data;
  const f = d.summary;
  const h = d.headlining;
  return (
    <>
      <header className="page-header">
        <div style={{ minWidth: 0 }}>
        <p className="crumb"><Link to="/fighters">← Fighters</Link></p>
        <div className="profile-head">
          <div className="avatar" aria-hidden="true">{initials(f.name)}</div>
          <div>
            <div className="row">
              <h1>{f.name}</h1>
              <RankBadge rank={f.rank} champion={f.is_champion || f.is_interim_champion} interim={f.is_interim_champion} />
              {f.is_champion && <Badge tone="gold">Champion</Badge>}
              {f.is_interim_champion && <Badge tone="gold">Interim champion</Badge>}
              <RosterBadge status={f.roster_status} />
            </div>
            <div className="secondary">
              {d.bio.nickname && <>“{d.bio.nickname}” · </>}
              {[f.division, f.nationality, f.age !== null ? `${f.age} years` : null].filter(Boolean).join(" · ")}
            </div>
            {f.rank_source && <div className="tiny muted">Rank source: {f.rank_source}</div>}
            {f.roster_status && f.roster_status.code !== "active" && (
              <div className="small secondary">
                {f.roster_status.label}
                {f.roster_status.date && f.roster_status.code !== "suspended" ? ` · noted ${date(f.roster_status.date)}` : ""}
                {f.roster_status.code === "suspended" ? "" : " · left out of predictions and the champion forecast"}
              </div>
            )}
          </div>
        </div>
        </div>
      </header>

      <div className="stack">
        <Warnings items={d.warnings} />
        <div className="grid grid-4">
          <StatTile label="UFC record" value={<span style={{ fontSize: 22 }}>{f.ufc_record}</span>} note={f.win_streak > 0 ? `${f.win_streak}-fight win streak` : f.loss_streak > 0 ? `${f.loss_streak}-fight losing streak` : "No active streak"} />
          <StatTile label="Elo" value={num(f.elo)} note={f.elo_rank_division !== null ? `#${f.elo_rank_division} by Elo in division` : "—"} />
          <StatTile label="Main events" value={f.main_events} note={`${h.numbered_main_events} on numbered cards`} />
          <StatTile label="Title fights" value={f.title_fights} note={`${f.title_fight_wins} won · ${f.title_defenses} defenses`} />
        </div>

        <div className="grid grid-3">
          <Card title="Bio">
            <dl className="kv" style={{ marginTop: 0 }}>
              <dt>Born</dt>
              <dd>{d.bio.dob ? `${date(d.bio.dob)}${f.age !== null ? ` (${f.age})` : ""}` : "—"}</dd>
              <dt>Nationality</dt>
              <dd>{f.nationality ?? "—"} {d.bio.nationality_source && <span className="tiny muted">[{d.bio.nationality_source}]</span>}</dd>
              <dt>Height</dt>
              <dd>{inches(d.bio.height_in)}</dd>
              <dt>Reach</dt>
              <dd>{d.bio.reach_in !== null ? `${d.bio.reach_in}″ (${Math.round(d.bio.reach_in * 2.54)} cm)` : "—"}</dd>
              <dt>Stance</dt>
              <dd>{d.bio.stance ?? "—"}</dd>
              <dt>Last fight</dt>
              <dd>
                {f.last_fight ? `${f.last_fight.result} vs ${f.last_fight.opponent}, ${date(f.last_fight.date)}` : "—"}
                {f.days_since_last_fight !== null && <div className="tiny muted">{f.days_since_last_fight} days ago</div>}
              </dd>
              <dt>Next booking</dt>
              <dd>
                {f.booked ? (
                  <>
                    {f.booked.event}
                    {f.booked.opponent ? ` vs ${f.booked.opponent}` : ""}
                    {f.booked.date ? ` · ${date(f.booked.date)}` : ""} <span className="tiny muted">[{f.booked.source}]</span>
                  </>
                ) : (
                  <span className="muted">None known</span>
                )}
              </dd>
              <dt>Popularity</dt>
              <dd>{f.pageviews_monthly !== null ? `${num(f.pageviews_monthly)} views / month` : "—"}</dd>
            </dl>
          </Card>
          <div className="span-2">
            <Card title="Career statistics" sub="UFC bouts">
              <StatsGrid s={d.stats} />
            </Card>
          </div>
        </div>

        <div className="grid grid-2">
          <Card title="Elo rating history" sub="After each UFC bout">
            <EloChart data={d.elo_history} />
          </Card>
          <Card title="Rank history" sub="Official rankings snapshots (C = champion)">
            <RankChart data={d.rank_history} />
          </Card>
          <Card title="Performance trend" sub="Rolling average over the last 3 fights">
            <TrendChart data={d.trend} />
          </Card>
          <Card title="Wikipedia pageviews" sub="Monthly user views (popularity proxy)">
            <PageviewsChart data={d.pageviews} />
          </Card>
        </div>

        <Card title="Headlining & championship history">
          <div className="grid grid-4" style={{ gap: 8, marginBottom: 14 }}>
            <div className="champ"><span className="div">Main events</span><span className="strong" style={{ fontSize: 18 }}>{h.main_events}</span></div>
            <div className="champ"><span className="div">Numbered main events</span><span className="strong" style={{ fontSize: 18 }}>{h.numbered_main_events}</span></div>
            <div className="champ"><span className="div">Title fights (won)</span><span className="strong" style={{ fontSize: 18 }}>{h.title_fights} ({h.title_fight_wins})</span></div>
            <div className="champ"><span className="div">Title defenses</span><span className="strong" style={{ fontSize: 18 }}>{h.title_defenses}</span></div>
          </div>
          {h.reigns.length === 0 ? (
            <div className="small muted">No UFC title reigns.</div>
          ) : (
            <DataTable
              compact
              rows={h.reigns}
              rowKey={(r, i) => `${r.division}-${r.start}-${i}`}
              columns={[
                { key: "division", header: "Division", render: (r) => r.division },
                { key: "type", header: "Type", render: (r) => (r.interim ? <Badge tone="gold">interim</Badge> : <Badge tone="gold">undisputed</Badge>) },
                { key: "start", header: "Won", render: (r) => date(r.start) },
                { key: "end", header: "Ended", render: (r) => (r.end ? date(r.end) : <Badge tone="good">current</Badge>) },
                { key: "def", header: "Defenses", numeric: true, render: (r) => r.defenses },
              ]}
            />
          )}
        </Card>

        <Card title="Fight history" sub="UFC bouts, newest first" flush>
          <FightLog fights={d.fights} />
        </Card>
      </div>
    </>
  );
}
