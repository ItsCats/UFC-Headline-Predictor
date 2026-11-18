/**
 * Future Champions: who will win a UFC title in the next 1-10 years, and when (GET /api/forecast/champions;
 * static: data/forecast_champions.json). Every number comes from the backend forecast; the page only filters,
 * sorts and formats it. Also exports the small Dashboard teaser card.
 */
import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, foldText } from "../api/client";
import { useApi } from "../api/hooks";
import type { BookedTitleFight, ChampionForecastResponse, DivisionRace, ExcludedFighter, ForecastEvaluation, ForecastFighter, ForecastOrigin } from "../api/types";
import { Badge, RankBadge, RosterBadge } from "../components/Badges";
import { ThemedTooltip, useAxisProps } from "../components/charts";
import { Card, FighterLink, PageHeader, Tabs } from "../components/Common";
import { DataTable, type Column } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { IconAlert, IconBelt, IconChevron, IconCrown, IconSearch } from "../components/Icons";
import { ProbBar } from "../components/ProbBar";
import { EmptyState, SkeletonCard } from "../components/States";
import { DIVISIONS } from "../lib/constants";
import { date, dateTime, fixed, num, pct, prob } from "../lib/format";
import { useChartColors } from "../lib/theme";
import { ModelName } from "../components/ModelName";

const TABS = [
  { key: "races", label: "Division races" },
  { key: "prospects", label: "Prospects (DWCS / TUF / new)" },
  { key: "ranked", label: "Top-ranked contenders" },
  { key: "all", label: "All fighters" },
] as const;
type TabKey = (typeof TABS)[number]["key"];

/** Horizons shown in the reliability strip. */
const STRIP_HORIZONS = [1, 3, 5, 10];
/** Rows shown before "Show all". */
const PAGE_ROWS = 100;
/** Colour of the 10-year bar (the 3-year bar uses the accent). */
const LONG_BAR = "var(--text-primary)";

/** P(title within `h` years) or null when the forecast has no value for that horizon. */
export function pWithin(x: { p_within: Record<string, number> }, h: number): number | null {
  const v = x.p_within?.[String(h)];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

const yearsLabel = (h: number) => `${h} year${h === 1 ? "" : "s"}`;

/** The date a horizon ends: forecast date + h years, e.g. "Nov 2029" (short: "Nov '29"). */
function byDate(asOf: string | null | undefined, h: number, short = false): string {
  const base = asOf ? new Date(`${asOf.slice(0, 10)}T00:00:00`) : new Date();
  if (Number.isNaN(base.getTime())) return `${h} yr${h === 1 ? "" : "s"}`;
  base.setFullYear(base.getFullYear() + h);
  const m = base.toLocaleString("en-US", { month: "short" });
  return short ? `${m} '${String(base.getFullYear()).slice(2)}` : `${m} ${base.getFullYear()}`;
}

const P_MEANING = "chance of winning a UFC title (undisputed or interim) at least once between now and that date - not the chance of holding it for that long";

/** Bar scale shared by every bar on the page: the largest 10-year probability, rounded up to 5 points. */
function barScale(d: ChampionForecastResponse): number {
  const all = [
    ...d.fighters.map((f) => pWithin(f, 10)),
    ...d.division_races.flatMap((r) => r.contenders.map((c) => pWithin(c, 10))),
  ].filter((v): v is number => v !== null);
  const max = Math.max(0, ...all);
  return Math.min(1, Math.max(0.05, Math.ceil(max * 20) / 20));
}

/** Canonical division order first, then anything else alphabetically. */
function divisionOrder(a: string, b: string): number {
  const ia = (DIVISIONS as readonly string[]).indexOf(a);
  const ib = (DIVISIONS as readonly string[]).indexOf(b);
  if (ia !== -1 || ib !== -1) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  return a.localeCompare(b);
}

// ------------------------------------------------------------------------------------------------ small pieces

const ORIGIN_BADGE: Record<ForecastOrigin, { label: string; title: string; tone: string }> = {
  dwcs_winner: { label: "DWCS win", title: "Won a UFC contract on Dana White's Contender Series", tone: "dark" },
  dwcs: { label: "DWCS", title: "Appeared on Dana White's Contender Series", tone: "outline" },
  tuf_winner: { label: "TUF winner", title: "Won The Ultimate Fighter", tone: "dark" },
  tuf_finalist: { label: "TUF finalist", title: "Reached The Ultimate Fighter finale", tone: "outline" },
};
const ORIGIN_ORDER: ForecastOrigin[] = ["dwcs_winner", "dwcs", "tuf_winner", "tuf_finalist"];

function OriginBadges({ origin }: { origin: ForecastOrigin[] }) {
  // a Contender Series winner also appeared on the show - one badge is enough
  const shown = ORIGIN_ORDER.filter((o) => origin.includes(o) && !(o === "dwcs" && origin.includes("dwcs_winner")));
  if (shown.length === 0) return <span className="muted">—</span>;
  return (
    <span className="row nowrap" style={{ gap: 4, flexWrap: "nowrap" }}>
      {shown.map((o) => <Badge key={o} tone={ORIGIN_BADGE[o].tone} title={ORIGIN_BADGE[o].title}>{ORIGIN_BADGE[o].label}</Badge>)}
    </span>
  );
}

function PCell({ p, scale, color }: { p: number | null; scale: number; color?: string }) {
  if (p === null) return <span className="muted">—</span>;
  return (
    <span className="pcell">
      <ProbBar p={p} scaleMax={scale} color={color} />
      <span className="tabular">{prob(p)}</span>
    </span>
  );
}

function BarLegend({ scale, asOf }: { scale: number; asOf?: string | null }) {
  return (
    <div className="legend" style={{ marginBottom: 0 }}>
      <span className="legend-item" title={`Red bar: ${P_MEANING}`}><span className="legend-swatch" style={{ background: "var(--accent)" }} /> Wins a title by {byDate(asOf, 3)}</span>
      <span className="legend-item" title={`Black bar: ${P_MEANING}`}><span className="legend-swatch" style={{ background: LONG_BAR }} /> Wins a title by {byDate(asOf, 10)}</span>
      <span className="legend-item muted">Full bar = {pct(scale, 0)}</span>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ reliability

/** Plain-language explanation of what a percentage means, with a worked example from the data. */
function ReadingGuide({ d }: { d: ChampionForecastResponse }) {
  const ex = [...d.fighters].filter((f) => pWithin(f, 3) !== null).sort((a, b) => (pWithin(b, 3) ?? 0) - (pWithin(a, 3) ?? 0))[0];
  return (
    <div className="card reading-guide">
      <div className="eyebrow">How to read the percentages</div>
      <p style={{ margin: "6px 0 0" }}>
        Every number is the <strong>chance that the fighter wins a UFC title at least once</strong> (undisputed or interim)
        at any point <strong>between today and the date shown</strong>.
        {ex && (
          <> For example, <strong>{ex.name} {prob(pWithin(ex, 3))} by {byDate(d.as_of, 3)}</strong> means: a {prob(pWithin(ex, 3))} chance
          that {ex.name} becomes champion at some point in the next 3 years.</>
        )}
      </p>
      <ul className="small secondary" style={{ margin: "8px 0 0", paddingLeft: 18 }}>
        <li>It is <strong>not</strong> the chance of holding the belt for that long, and <strong>not</strong> the chance of winning it exactly in that year.</li>
        <li>The later date always shows a higher or equal number, because it includes everything in the earlier one plus more time.</li>
        <li><strong>Most likely year</strong> is the single year in which the first title win is most likely; click a fighter in the tables for the year-by-year chances.</li>
      </ul>
    </div>
  );
}

function ReliabilityStrip({ d }: { d: ChampionForecastResponse }) {
  const byH = new Map(d.evaluation.map((e) => [e.horizon_years, e]));
  const rows = STRIP_HORIZONS.map((h) => byH.get(h)).filter((e): e is ForecastEvaluation => !!e);
  const first = d.evaluation.reduce<ForecastEvaluation | null>((a, e) => (!a || e.horizon_years < a.horizon_years ? e : a), null);
  const last = d.evaluation.reduce<ForecastEvaluation | null>((a, e) => (!a || e.horizon_years > a.horizon_years ? e : a), null);
  return (
    <Card
      className="card-feature"
      title="How reliable is it?"
      sub="Scored on forecasts made in past years with models trained only on what was known at the time"
    >
      {rows.length === 0 ? (
        <div className="small muted">No historical evaluation is available for this forecast.</div>
      ) : (
        <>
          <div
            className={`acc-grid${rows.length === 4 ? " four" : ""}`}
            style={rows.length < 3 ? { gridTemplateColumns: `repeat(${rows.length}, minmax(0, 1fr))` } : undefined}
          >
            {rows.map((e) => (
              <div className="acc-tile" key={e.horizon_years}>
                <div className="acc-label">Title within {yearsLabel(e.horizon_years)}</div>
                <div className="acc-value" aria-label={`Top-10 hit rate ${pct(e.top10_hit_rate, 0)}`}>{pct(e.top10_hit_rate, 0)}</div>
                <div className="acc-ci">of the model's top-10 picks won a title <span className="muted">(top-10 hit rate)</span></div>
                <div className="acc-sub tabular">
                  Base rate {pct(e.base_rate)} · AUC <strong>{fixed(e.auc, 2)}</strong> · {num(e.n_snapshots)} past years
                </div>
              </div>
            ))}
          </div>
          <div className="acc-foot">
            <span>
              <strong>Top-10 hit rate</strong>: share of the model's ten highest-rated fighters each year who really won a title within that time.{" "}
              <strong>Base rate</strong>: share of all fighters who did. <strong>AUC</strong>: chance the model rates a future champion above a
              fighter who did not win one (0.5 = coin flip, 1 = perfect).
            </span>
          </div>
        </>
      )}
      <div className="alert alert-warning mt-16" role="note">
        <IconAlert />
        <div className="alert-body">
          <div className="alert-title">Forecasts are uncertain</div>
          <div>
            {d.caveat ? `${d.caveat} ` : ""}
            Beyond about 5 years the model mostly cannot separate fighters
            {first && last && first.auc !== null && last.auc !== null && first !== last
              ? ` (AUC ${fixed(first.auc, 2)} at ${yearsLabel(first.horizon_years)}, ${fixed(last.auc, 2)} at ${yearsLabel(last.horizon_years)})`
              : ""}
            , so the long-range numbers flatten out.
          </div>
        </div>
      </div>
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ division races

/** Contenders shown per division card on phones before "Show all". */
const RACE_ROWS_NARROW = 3;

/** "Title fight vs X · UFC 336, Jan 30, 2027 · 30% to win" */
function TitleFightNote({ t }: { t?: BookedTitleFight | null }) {
  if (!t) return null;
  return (
    <span className="tiny title-fight-note" title="Booked title fight. Win chance from Elo ratings, recalibrated on past UFC title fights (challengers won 31% of them).">
      <IconBelt size={12} /> {t.vacant ? "Vacant title fight" : "Title fight"} vs{" "}
      <FighterLink id={t.opponent_id} name={t.opponent} /> · {t.event.split(":")[0]}, {date(t.date)} ·{" "}
      <strong>{pct(t.p_win, 0)} to win</strong>
    </span>
  );
}

function RaceCard({ race, champId, scale, asOf }: { race: DivisionRace; champId: string | null; scale: number; asOf?: string | null }) {
  const [all, setAll] = useState(() => typeof window === "undefined" || window.innerWidth >= 760);
  const shown = all ? race.contenders : race.contenders.slice(0, RACE_ROWS_NARROW);
  return (
    <section className="card race" aria-label={`${race.division} title race`}>
      <div className="race-head">
        <h3>{race.division}</h3>
        <div className="race-champ">
          <IconBelt size={15} />
          <span className="eyebrow">Champion</span>
          {race.current_champion ? (
            <span className="strong ellipsis"><FighterLink id={champId} name={race.current_champion} /></span>
          ) : (
            <span className="muted">Vacant / unknown</span>
          )}
        </div>
      </div>
      {race.contenders.length === 0 ? (
        <div className="small muted" style={{ padding: "14px 18px" }}>No contenders in the forecast.</div>
      ) : (
        <ol className="race-list">
          {shown.map((c, i) => {
            const p3 = pWithin(c, 3);
            const p10 = pWithin(c, 10);
            return (
              <li className="race-row" key={c.fighter_id}>
                <span className="race-pos">{i + 1}</span>
                <div style={{ minWidth: 0 }}>
                  <div className="race-name">
                    <span className="row" style={{ gap: 6, minWidth: 0, flexWrap: "nowrap" }}>
                      <span className="strong ellipsis"><FighterLink id={c.fighter_id} name={c.name} /></span>
                      {c.group === "prospect" && <Badge tone="outline" title="Five or fewer UFC fights">Prospect</Badge>}
                    </span>
                    <span className="tiny secondary nowrap" title="The single most likely year of the first title win">
                      {c.most_likely_year ? <>most likely <strong>{c.most_likely_year}</strong></> : "—"}
                    </span>
                  </div>
                  <TitleFightNote t={c.title_fight} />
                  <div className="race-bars">
                    <span className="lbl" title={`By ${byDate(asOf, 3)}: ${P_MEANING}`}>by {byDate(asOf, 3, true)}</span>
                    {p3 === null ? <span /> : <ProbBar p={p3} scaleMax={scale} />}
                    <span className="val">{prob(p3)}</span>
                    <span className="lbl" title={`By ${byDate(asOf, 10)}: ${P_MEANING}`}>by {byDate(asOf, 10, true)}</span>
                    {p10 === null ? <span /> : <ProbBar p={p10} scaleMax={scale} color={LONG_BAR} />}
                    <span className="val">{prob(p10)}</span>
                  </div>
                </div>
              </li>
            );
          })}
        </ol>
      )}
      {shown.length < race.contenders.length && (
        <button type="button" className="btn btn-ghost btn-sm race-more" onClick={() => setAll(true)}>
          Show all {race.contenders.length} contenders
        </button>
      )}
    </section>
  );
}

function RacesTab({ d, scale }: { d: ChampionForecastResponse; scale: number }) {
  const champIds = new Map(d.current_champions.map((c) => [c.division, c]));
  const races = [...d.division_races].sort((a, b) => divisionOrder(a.division, b.division));
  if (races.length === 0) return <div className="card"><EmptyState title="No division races in this forecast" /></div>;
  return (
    <div className="stack" style={{ gap: 14 }}>
      <div className="spread small secondary">
        <span>Each division's current champion and the fighters most likely to win its title next.</span>
        <BarLegend scale={scale} asOf={d.as_of} />
      </div>
      <div className="race-grid">
        {races.map((r) => {
          // current_champions carries the ids; link only when it names the same fighter as the race
          const champ = champIds.get(r.division);
          const name = r.current_champion ?? champ?.name ?? null;
          const id = champ && name && foldText(champ.name) === foldText(name) ? champ.fighter_id : null;
          return <RaceCard key={r.division} race={{ ...r, current_champion: name }} champId={id} scale={scale} asOf={d.as_of} />;
        })}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ fighter tables

function YearChart({ f, years, horizons, asOf }: { f: ForecastFighter; years: number[]; horizons: number[]; asOf?: string | null }) {
  const c = useChartColors();
  const axis = useAxisProps();
  const data = years.map((y) => ({ year: String(y), p: f.p_by_year[String(y)] ?? null }));
  const max = Math.max(0, ...data.map((r) => r.p ?? 0));
  // even ticks on a rounded top (1/2/5 steps), so small yearly chances stay readable
  const step = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25].find((s) => max / s <= 4) ?? 0.25;
  const top = Math.max(step, Math.ceil((max * 1.05) / step) * step);
  const ticks = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => Math.round(i * step * 1e6) / 1e6);
  const fmtTick = (v: number) => pct(v, step < 0.01 ? 1 : 0);
  const narrow = typeof window !== "undefined" && window.innerWidth < 640;
  return (
    <div className="fc-detail">
      <div style={{ minWidth: 0 }}>
        <div className="eyebrow" style={{ marginBottom: 6 }}>Chance the first title win comes in each year</div>
        {data.every((r) => r.p === null) ? (
          <div className="small muted">No year-by-year forecast for this fighter.</div>
        ) : (
          <div className="chart-box" style={{ height: 190 }}>
            <ResponsiveContainer>
              <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barCategoryGap="18%">
                <CartesianGrid vertical={false} stroke={c.grid} />
                <XAxis dataKey="year" {...axis} interval={0} tick={{ ...axis.tick, fontSize: 10.5 }} tickFormatter={(y: string) => (narrow ? `'${y.slice(2)}` : y)} />
                <YAxis width={44} tickFormatter={fmtTick} domain={[0, top]} ticks={ticks} {...axis} />
                <Tooltip cursor={{ fill: c.grid, opacity: 0.5 }} content={<ThemedTooltip fmt={(v) => prob(v)} />} />
                <Bar dataKey="p" name="P(title win this year)" radius={[2, 2, 0, 0]} maxBarSize={34} isAnimationActive={false}>
                  {data.map((r) => (
                    <Cell key={r.year} fill={String(f.most_likely_year) === r.year ? c.series[0] : c.series[2]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
        <div className="tiny muted">
          {f.most_likely_year ? <>Red bar = most likely year ({f.most_likely_year}). </> : null}The yearly chances add up to the 10-year figure.
        </div>
      </div>
      <div style={{ minWidth: 0 }}>
        <div className="eyebrow" style={{ marginBottom: 6 }}>Wins a title at least once by</div>
        <dl className="kv" style={{ marginTop: 0 }}>
          {horizons.map((h) => (
            <div key={h} style={{ display: "contents" }}>
              <dt>{byDate(asOf, h)} <span className="muted">({yearsLabel(h)})</span></dt>
              <dd className="tabular strong">{prob(pWithin(f, h))}</dd>
            </div>
          ))}
        </dl>
        {f.title_shot_rate && f.division ? (
          <div className="tiny secondary mt-8" title="In-house base rate from the rankings and title-fight history (recent years count more)">
            Title-shot history: fighters ranked {f.title_shot_rate.ranks} at {f.division} got a title shot within a year{" "}
            {prob(f.title_shot_rate.p_shot_12m)} of the time and won a belt within a year {prob(f.title_shot_rate.p_win_12m)}.
          </div>
        ) : null}
        <div className="tiny muted mt-8">
          {[f.nationality, f.elo !== null ? `Elo ${num(f.elo)}` : null, f.win_streak > 0 ? `${f.win_streak}-fight win streak` : null, `${num(f.ufc_fights)} UFC fights`]
            .filter(Boolean)
            .join(" · ")}
        </div>
      </div>
    </div>
  );
}

function FighterTable({ rows, d, scale, q, division, empty }: {
  rows: ForecastFighter[]; d: ChampionForecastResponse; scale: number; q: string; division: string; empty: string;
}) {
  const [open, setOpen] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const filtered = useMemo(() => {
    const tokens = foldText(q).split(" ").filter(Boolean);
    return rows.filter((f) => {
      if (division && f.division !== division) return false;
      if (tokens.length === 0) return true;
      const name = foldText(f.name);
      return tokens.every((t) => name.includes(t));
    });
  }, [rows, q, division]);
  const toggle = (id: string) => setOpen((o) => (o === id ? null : id));

  const columns: Column<ForecastFighter>[] = [
    {
      key: "name",
      header: "Fighter",
      sortValue: (f) => f.name,
      render: (f) => (
        <span className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
          <button
            type="button"
            className="btn btn-ghost icon-btn chev-btn"
            aria-expanded={open === f.fighter_id}
            aria-label={`${open === f.fighter_id ? "Hide" : "Show"} year-by-year forecast for ${f.name}`}
            onClick={(e) => {
              e.stopPropagation();
              toggle(f.fighter_id);
            }}
          >
            <IconChevron size={14} open={open === f.fighter_id} />
          </button>
          <span className="stack" style={{ gap: 0, minWidth: 0 }}>
            <span className="strong"><FighterLink id={f.fighter_id} name={f.name} /></span>
            <TitleFightNote t={f.title_fight} />
            <span className="tiny muted">
              {f.nationality ?? "nationality unknown"}
              {f.former_champion && f.rank !== 0 && <> · <span className="badge badge-gold" title="Former UFC champion">Ex-champ</span></>}
            </span>
          </span>
        </span>
      ),
    },
    { key: "division", header: "Division", sortValue: (f) => f.division, render: (f) => <span className="small">{f.division ?? "—"}</span> },
    { key: "age", header: "Age", numeric: true, sortValue: (f) => f.age, render: (f) => (f.age === null ? "—" : Math.floor(f.age)) },
    { key: "record", header: "Record", title: "UFC record: wins-losses(-draws)", sortValue: (f) => f.ufc_fights, render: (f) => <span className="tabular nowrap">{f.ufc_record}</span> },
    {
      key: "rank",
      header: "Rank",
      sortValue: (f) => f.rank,
      render: (f) => <RankBadge rank={f.rank} />,
    },
    { key: "origin", header: "Origin", title: "Dana White's Contender Series / The Ultimate Fighter", render: (f) => <OriginBadges origin={f.origin} /> },
    { key: "p3", header: `Title by ${byDate(d.as_of, 3, true)}`, numeric: true, title: `By ${byDate(d.as_of, 3)} (3 years): ${P_MEANING}`, sortValue: (f) => pWithin(f, 3), render: (f) => <PCell p={pWithin(f, 3)} scale={scale} /> },
    { key: "p5", header: `Title by ${byDate(d.as_of, 5, true)}`, numeric: true, title: `By ${byDate(d.as_of, 5)} (5 years): ${P_MEANING}`, sortValue: (f) => pWithin(f, 5), render: (f) => <PCell p={pWithin(f, 5)} scale={scale} color={LONG_BAR} /> },
    { key: "p10", header: `Title by ${byDate(d.as_of, 10, true)}`, numeric: true, title: `By ${byDate(d.as_of, 10)} (10 years): ${P_MEANING}`, sortValue: (f) => pWithin(f, 10), render: (f) => <PCell p={pWithin(f, 10)} scale={scale} color={LONG_BAR} /> },
    {
      key: "year",
      header: "Most likely year",
      numeric: true,
      title: "The single most likely year of the first title win (blank when the 10-year chance is small)",
      sortValue: (f) => f.most_likely_year,
      render: (f) => (f.most_likely_year ? <span className="strong">{f.most_likely_year}</span> : <span className="muted">—</span>),
    },
  ];

  return (
    <>
      <div className="small muted" style={{ padding: "0 16px 10px" }}>
        {filtered.length === rows.length ? `${num(rows.length)} fighters` : `${num(filtered.length)} of ${num(rows.length)} fighters`} · click a row for the
        year-by-year forecast · full bar = {pct(scale, 0)}
      </div>
      <div className="fc-table">
      <DataTable<ForecastFighter>
        rows={filtered}
        compact
        rowKey={(f) => f.fighter_id}
        initialSort={{ key: "p10", dir: "desc" }}
        onRowClick={(f) => toggle(f.fighter_id)}
        rowClassName={(f) => (open === f.fighter_id ? "selected" : undefined)}
        expandedRow={(f) => (open === f.fighter_id ? <YearChart f={f} years={d.years} horizons={d.horizons} asOf={d.as_of} /> : null)}
        limit={showAll ? undefined : PAGE_ROWS}
        empty={<EmptyState title="No fighters match">{empty}</EmptyState>}
        columns={columns}
      />
      </div>
      {!showAll && filtered.length > PAGE_ROWS && (
        <div style={{ padding: "12px 16px", borderTop: "1px solid var(--border)" }}>
          <button type="button" className="btn btn-sm" onClick={() => setShowAll(true)}>
            Show all {num(filtered.length)}
          </button>
        </div>
      )}
    </>
  );
}

function TableTab({ tab, d, scale }: { tab: Exclude<TabKey, "races">; d: ChampionForecastResponse; scale: number }) {
  const [q, setQ] = useState("");
  const [division, setDivision] = useState("");
  const rows = tab === "prospects" ? d.prospects : tab === "ranked" ? d.ranked : d.fighters;
  const divisions = useMemo(
    () => [...new Set(d.fighters.concat(d.prospects, d.ranked).map((f) => f.division).filter((x): x is string => !!x))].sort(divisionOrder),
    [d],
  );
  const intro =
    tab === "prospects"
      ? "Fighters early in their UFC career (five or fewer UFC fights, at most three years in the UFC) - Contender Series and TUF signings and other newcomers."
      : tab === "ranked"
        ? "Established fighters currently in their division's official top 15 (current champions are not forecast)."
        : "Every fighter in the forecast, highest 10-year chance first.";
  return (
    <Card flush>
      <div style={{ padding: "14px 16px 0" }}>
        <p className="small secondary" style={{ margin: "0 0 12px" }}>{intro}</p>
        <div className="toolbar">
          <label className="field" style={{ flex: "1 1 220px" }}>
            <span>Search</span>
            <span style={{ position: "relative", display: "flex" }}>
              <IconSearch size={15} style={{ position: "absolute", left: 10, top: 11, color: "var(--text-muted)" }} />
              <input className="input" style={{ paddingLeft: 32, width: "100%" }} placeholder="Fighter name" value={q} onChange={(e) => setQ(e.target.value)} />
            </span>
          </label>
          <label className="field" style={{ flex: "0 1 220px" }}>
            <span>Division</span>
            <select className="select" value={division} onChange={(e) => setDivision(e.target.value)}>
              <option value="">All divisions</option>
              {divisions.map((x) => <option key={x} value={x}>{x}</option>)}
            </select>
          </label>
        </div>
      </div>
      <FighterTable
        key={tab}
        rows={rows}
        d={d}
        scale={scale}
        q={q}
        division={division}
        empty={tab === "all" ? "Try another spelling or division." : "Try another spelling or division, or look in All fighters."}
      />
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ method

const EXCLUDED_ROWS = 12;

/** Fighters the model rated but who can no longer win a UFC title (retired / released). */
function ExcludedBox({ d }: { d: ChampionForecastResponse }) {
  const rows = d.excluded ?? [];
  if (!rows.length) return null;
  const shown = rows.slice(0, EXCLUDED_ROWS);
  return (
    <details className="disclosure card">
      <summary style={{ marginTop: 0, fontWeight: 650, color: "var(--text-primary)" }}>
        Left out: no longer on the UFC roster ({rows.length}{rows.length >= 25 ? "+" : ""})
      </summary>
      <div className="stack mt-16" style={{ gap: 10 }}>
        <p className="secondary small" style={{ margin: 0 }}>
          Retired or released fighters cannot win a UFC title, so they are removed before each division's probabilities
          are capped. Status comes from Wikipedia's <em>List of current UFC fighters</em>
          {d.roster_as_of ? ` (revision of ${date(d.roster_as_of)})` : ""}, checked on every data update. The last column
          is what the model would have given them over 10 years had they still been under contract.
        </p>
        <div className="card card-flush">
          <DataTable<ExcludedFighter>
            compact
            rows={shown}
            rowKey={(e) => e.fighter_id}
            columns={[
              { key: "name", header: "Fighter", render: (e) => <span className="strong"><FighterLink id={e.fighter_id} name={e.name} /></span> },
              { key: "div", header: "Division", render: (e) => <span className="small">{e.division ?? "—"}</span> },
              { key: "st", header: "Status", render: (e) => <RosterBadge status={{ code: e.status, label: e.status_label, date: e.status_date }} /> },
              { key: "p", header: "10 yrs if active", numeric: true, render: (e) => pct(e.p10_if_active) },
            ]}
          />
        </div>
      </div>
    </details>
  );
}

function MethodBox({ d }: { d: ChampionForecastResponse }) {
  const evals = [...d.evaluation].sort((a, b) => a.horizon_years - b.horizon_years);
  return (
    <details className="disclosure card">
      <summary style={{ marginTop: 0, fontWeight: 650, color: "var(--text-primary)" }}>How the forecast works</summary>
      <div className="stack mt-16" style={{ gap: 14 }}>
        {d.method && <p className="secondary" style={{ margin: 0 }}>{d.method}</p>}
        {d.adjustments && <p className="secondary" style={{ margin: 0 }}><strong>Adjustments.</strong> {d.adjustments}</p>}
        {evals.length > 0 && (
          <div className="card card-flush">
            <DataTable<ForecastEvaluation>
              compact
              rows={evals}
              rowKey={(e) => e.horizon_years}
              columns={[
                { key: "h", header: "Title within", render: (e) => yearsLabel(e.horizon_years) },
                { key: "n", header: "Forecasts", numeric: true, render: (e) => num(e.n_forecasts) },
                { key: "s", header: "Past years", numeric: true, render: (e) => num(e.n_snapshots) },
                { key: "br", header: "Base rate", numeric: true, title: "Share of all fighters who won a title", render: (e) => pct(e.base_rate) },
                { key: "mp", header: "Mean predicted", numeric: true, render: (e) => pct(e.mean_predicted) },
                { key: "auc", header: "AUC", numeric: true, render: (e) => fixed(e.auc, 3) },
                { key: "brier", header: "Brier", numeric: true, title: "Lower is better", render: (e) => fixed(e.brier, 4) },
                { key: "top10", header: "Top-10 hit rate", numeric: true, render: (e) => pct(e.top10_hit_rate) },
              ]}
            />
          </div>
        )}
        <div className="tiny muted">
          Forecast generated {dateTime(d.generated_at)}{d.as_of ? ` · data as of ${date(d.as_of)}` : ""}.
        </div>
      </div>
    </details>
  );
}

// ------------------------------------------------------------------------------------------------ page

export function FutureChampions() {
  const st = useApi((s) => api.championForecast(s), []);
  const [params, setParams] = useSearchParams();
  const raw = params.get("tab");
  const tab: TabKey = TABS.some((t) => t.key === raw) ? (raw as TabKey) : "races";
  const d = st.data;
  const scale = useMemo(() => (d && d.available ? barScale(d) : 1), [d]);

  return (
    <>
      <PageHeader title="Future UFC champions">
        Who will win a UFC title in the next 10 years - and when. Forecasts by <ModelName kind="champions" />, learned from every UFC fighter's path since 2002.
      </PageHeader>
      {st.error && <ErrorPanel error={st.error} onRetry={st.reload} title="Could not load the champion forecast" />}
      {!d && !st.error && (
        <div className="stack">
          <SkeletonCard height={150} />
          <div className="race-grid">{[0, 1, 2].map((i) => <SkeletonCard key={i} height={260} />)}</div>
        </div>
      )}
      {d && !d.available && (
        <div className="card">
          <EmptyState title="No champion forecast yet" icon={<IconCrown size={28} />}>
            {d.message || "The future-champions forecast has not been computed yet."}
          </EmptyState>
        </div>
      )}
      {d && d.available && (
        <div className="stack">
          {(d.as_of || d.generated_at) && (
            <div className="small secondary" style={{ marginTop: -8 }}>
              Forecast as of <strong>{d.as_of ? date(d.as_of) : dateTime(d.generated_at)}</strong>
              {d.years.length > 0 && <> · covers {d.years[0]}–{d.years[d.years.length - 1]}</>}
            </div>
          )}
          <ReadingGuide d={d} />
          <ReliabilityStrip d={d} />
          <div>
            <Tabs label="Forecast views" tabs={[...TABS]} value={tab} onChange={(k) => setParams(k === "races" ? {} : { tab: k }, { replace: true })} />
            {tab === "races" ? <RacesTab d={d} scale={scale} /> : <TableTab key={tab} tab={tab} d={d} scale={scale} />}
          </div>
          <ExcludedBox d={d} />
          <MethodBox d={d} />
        </div>
      )}
    </>
  );
}

// ------------------------------------------------------------------------------------------------ dashboard teaser

/** Dashboard card: the three division favourites with the highest 3-year title chance. Renders nothing without data. */
export function FutureChampionsTeaser() {
  const st = useApi((s) => api.championForecast(s), []);
  const d = st.data;
  if (!d || !d.available) return null;
  const favs = d.division_races
    .map((r) => {
      const best = r.contenders
        .map((c) => ({ c, p: pWithin(c, 3) }))
        .filter((x): x is { c: (typeof r.contenders)[number]; p: number } => x.p !== null)
        .sort((a, b) => b.p - a.p)[0];
      return best ? { division: r.division, ...best } : null;
    })
    .filter((x): x is NonNullable<typeof x> => x !== null)
    .sort((a, b) => b.p - a.p)
    .slice(0, 3);
  if (favs.length === 0) return null;
  return (
    <Card
      title={<span className="row"><IconCrown size={16} /> Future champions</span>}
      sub="Division favourites with the best chance of winning the title within 3 years"
      actions={<Link className="small" to="/champions">All division races →</Link>}
    >
      <div className="grid grid-3" style={{ gap: 10 }}>
        {favs.map((x) => (
          <div className="champ" key={x.division}>
            <span className="div">{x.division}</span>
            <span className="name" title={x.c.name}><FighterLink id={x.c.fighter_id} name={x.c.name} /></span>
            <span className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
              <span style={{ flex: 1, minWidth: 0 }}><ProbBar p={x.p} /></span>
              <span className="tabular strong small">{prob(x.p)}</span>
            </span>
            <span className="tiny secondary">
              within 3 years{x.c.most_likely_year ? ` · most likely ${x.c.most_likely_year}` : ""}
            </span>
          </div>
        ))}
      </div>
    </Card>
  );
}
