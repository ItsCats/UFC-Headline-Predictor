/** Fighter profile: bio, summary cards, Elo / rank / performance charts, fight log, headlining history, pageviews. */
import { useEffect, useMemo } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, isStaticMode } from "../api/client";
import { useApi } from "../api/hooks";
import type { FighterDetail, FighterFight } from "../api/types";
import { Badge, RankBadge, ResultBadge, RosterBadge } from "../components/Badges";
import { ChartLegend, ThemedTooltip, niceDomain, niceTicks, timeAxis, toTime, useAxisProps, type SeriesSpec } from "../components/charts";
import { Card, FighterLink, PageHeader, StatTile, initials } from "../components/Common";
import { DataTable } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { EmptyState, SkeletonCard, Warnings } from "../components/States";
import { compact, date, inches, month, num, pct, rankLabel } from "../lib/format";
import { LazyMount } from "../components/LazyMount";
import { useChartColors } from "../lib/theme";
import { setJsonLd, usePageMeta } from "../lib/pageMeta";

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
    { key: "slpm", label: "Strikes landed per minute (avg. of last 3 fights)", color: c.series[0] },
    { key: "sapm", label: "Strikes absorbed per minute (avg. of last 3 fights)", color: c.series[1] },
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

type StatKey = Exclude<keyof FighterDetail["stats"], "ko_wins" | "sub_wins" | "dec_wins">;

/** Plain-English career stat definitions: label, the common abbreviation, what it means, how to read it. */
const STAT_DEFS: { key: StatKey; label: string; abbr?: string; desc: string; kind: "rate" | "pct"; higherBetter: boolean }[] = [
  { key: "slpm", label: "Strikes landed per minute", abbr: "SLpM", desc: "Significant strikes landed per minute of fighting", kind: "rate", higherBetter: true },
  { key: "sapm", label: "Strikes absorbed per minute", abbr: "SApM", desc: "Significant strikes taken per minute - lower is better", kind: "rate", higherBetter: false },
  { key: "sig_acc", label: "Striking accuracy", abbr: "Str. Acc", desc: "Share of significant strikes thrown that land", kind: "pct", higherBetter: true },
  { key: "sig_def", label: "Striking defence", abbr: "Str. Def", desc: "Share of opponents' significant strikes avoided", kind: "pct", higherBetter: true },
  { key: "td_avg", label: "Takedowns per 15 min", abbr: "TD Avg", desc: "Takedowns landed per 15 minutes (one 3-round fight)", kind: "rate", higherBetter: true },
  { key: "td_acc", label: "Takedown accuracy", abbr: "TD Acc", desc: "Share of takedown attempts that succeed", kind: "pct", higherBetter: true },
  { key: "td_def", label: "Takedown defence", abbr: "TD Def", desc: "Share of opponents' takedown attempts stopped", kind: "pct", higherBetter: true },
  { key: "sub_avg", label: "Submission attempts per 15 min", abbr: "Sub. Avg", desc: "How often the fighter goes for a submission", kind: "rate", higherBetter: true },
  { key: "kd_per_fight", label: "Knockdowns per fight", abbr: "KD", desc: "Times an opponent is knocked down, per UFC fight", kind: "rate", higherBetter: true },
  { key: "finish_rate", label: "Finish rate", desc: "Share of wins by KO/TKO or submission (not a decision)", kind: "pct", higherBetter: true },
];

function StatsGrid({ s, bench }: { s: FighterDetail["stats"]; bench?: FighterDetail["stat_benchmarks"] }) {
  const fmt = (v: number | null | undefined, kind: "rate" | "pct") =>
    v === null || v === undefined ? "—" : kind === "pct" ? pct(v, 0) : v.toFixed(2);
  return (
    <>
      <div className="stat-grid">
        {STAT_DEFS.map((d) => {
          const v = s[d.key];
          const m = bench?.median?.[d.key];
          const cmp = v === null || v === undefined || m === null || m === undefined || v === m ? null
            : (v > m) === d.higherBetter ? "better" : "worse";
          return (
            <div key={d.key} className="stat-tile" title={`${d.label}${d.abbr ? ` (${d.abbr})` : ""}: ${d.desc}`}>
              <div className="stat-label">{d.label}{d.abbr && <span className="stat-abbr">{d.abbr}</span>}</div>
              <div className="stat-value tabular">{fmt(v, d.kind)}</div>
              <div className="stat-desc">{d.desc}</div>
              {m !== null && m !== undefined && (
                <div className={`stat-bench ${cmp ?? ""}`}>
                  UFC median {fmt(m, d.kind)}
                  {cmp === "better" && " · better than typical"}
                  {cmp === "worse" && " · below typical"}
                </div>
              )}
            </div>
          );
        })}
        <div className="stat-tile">
          <div className="stat-label">Wins by method</div>
          <div className="stat-value tabular">{s.ko_wins} / {s.sub_wins} / {s.dec_wins}</div>
          <div className="stat-desc">KO/TKO / submission / decision</div>
        </div>
      </div>
      <p className="tiny muted" style={{ margin: "10px 0 0" }}>
        <strong>Significant strikes</strong> (UFCStats definition): every strike thrown at distance plus the power strikes
        in the clinch and on the ground - light pitter-patter shots are not counted.
        {bench ? ` "UFC median" is the middle value of the ${bench.n_fighters.toLocaleString()} fighters with at least ${bench.min_fights} UFC fights.` : ""}
      </p>
    </>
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

const FIGHTER_ID = /^([0-9a-f]{16}|prov:.+)$/;

export function FighterProfile() {
  const { id: param = "" } = useParams();
  const navigate = useNavigate();
  // the online site's fighter pages are /fighters/<name>; older links use /fighters/<id>
  const isId = !isStaticMode() || FIGHTER_ID.test(param);
  const slugs = useApi((s) => api.fighterSlugs(s), [], !isId);
  const id = isId ? param : slugs.data ? (slugs.data[param] ?? param) : slugs.error ? param : "";
  const st = useApi((s) => api.fighter(id, s), [id], !!id);
  const seoPath = st.data?.seo?.path;
  useEffect(() => {
    if (isStaticMode() && seoPath && seoPath !== window.location.pathname) navigate(seoPath, { replace: true });
  }, [seoPath, navigate]);
  const fs = st.data?.summary;
  useEffect(() => {
    if (!fs || isStaticMode()) return;   // the online site's page HTML already carries this (seo.py)
    const bio = st.data?.bio;
    setJsonLd({
      "@type": "WebPage",
      about: {
        "@type": "Person", name: fs.name, ...(bio?.nickname ? { alternateName: bio.nickname } : {}),
        jobTitle: "Mixed martial artist",
        ...(fs.nationality ? { nationality: { "@type": "Country", name: fs.nationality } } : {}),
        ...(bio?.dob ? { birthDate: bio.dob } : {}),
        ...(bio?.height_in ? { height: { "@type": "QuantitativeValue", value: bio.height_in, unitCode: "INH" } } : {}),
        description: `${fs.name}: UFC record ${fs.ufc_record ?? ""}${fs.division ? `, ${fs.division}` : ""}.`,
      },
    });
    return () => setJsonLd(null);
  }, [fs, st.data?.bio]);
  const seoSummary = st.data?.seo?.summary;
  usePageMeta(fs ? `${fs.name}: UFC Record, Stats & Next Fight` : null,
    seoSummary ? (seoSummary.length > 158 ? `${seoSummary.slice(0, 155).replace(/\s+\S*$/, "")}...` : seoSummary) :
    fs ? `${fs.name}: UFC record ${fs.ufc_record ?? ""}${fs.division ? `, ${fs.division}` : ""}. Career striking and grappling stats, Elo rating history, fight history and headliner chances.` : undefined);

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
        {(d.seo?.summary || d.seo?.next_fight || d.model_record) && (
          <div className="card fighter-summary">
            {d.seo?.summary && <p style={{ margin: 0 }}>{d.seo.summary}</p>}
            {d.model_record && (d.model_record.tested.n > 0 || d.model_record.live.n > 0) && (
              <p className="small" style={{ margin: "8px 0 0" }}>
                <strong>Model record on {f.name}'s fights:</strong>{" "}
                {d.model_record.tested.n > 0 && <>{d.model_record.tested.hits}-{d.model_record.tested.n - d.model_record.tested.hits} tested since 2015</>}
                {d.model_record.tested.n > 0 && d.model_record.live.n > 0 && " · "}
                {d.model_record.live.n > 0 && <>{d.model_record.live.hits}-{d.model_record.live.n - d.model_record.live.hits} live</>}
                {" "}<Link className="tiny" to="/predictable-fighters">Most / least predictable fighters</Link>
                {isStaticMode() && d.seo?.path && f.roster_status?.code === "active" && (
                  <>{" · "}<Link className="tiny" to={d.seo.path.replace("/fighters/", "/next-fight/")}>Who will {f.name.split(" ").slice(-1)[0]} fight next?</Link></>
                )}
              </p>
            )}
            {d.seo?.next_fight && (
              <p className="small" style={{ margin: "8px 0 0" }}>
                <strong>Next fight:</strong> <Link to={d.seo.next_fight.fight_path}>{f.name} vs. {d.seo.next_fight.opponent} prediction</Link>
                {" · "}<Link to={d.seo.next_fight.event_path}>{d.seo.next_fight.event}</Link>
                {d.seo.next_fight.date ? ` · ${date(d.seo.next_fight.date)}` : ""}
              </p>
            )}
          </div>
        )}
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
              <StatsGrid s={d.stats} bench={d.stat_benchmarks} />
            </Card>
          </div>
        </div>

        <div className="grid grid-2">
          <Card title="Elo rating history" sub="After each UFC bout">
            <LazyMount height={240}><EloChart data={d.elo_history} /></LazyMount>
          </Card>
          <Card title="Rank history" sub="Official rankings snapshots (C = champion)">
            <LazyMount height={250}><RankChart data={d.rank_history} /></LazyMount>
          </Card>
          <Card title="Performance trend" sub="Rolling average over the last 3 fights">
            <LazyMount height={250}><TrendChart data={d.trend} /></LazyMount>
          </Card>
          <Card title="Wikipedia pageviews" sub="Monthly user views (popularity proxy)">
            <LazyMount height={200}><PageviewsChart data={d.pageviews} /></LazyMount>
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
