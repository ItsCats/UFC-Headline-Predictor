/** Dashboard: upcoming events with the model's top pick, champions, model/backtest summary, data freshness. */
import { Suspense, lazy } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { BoutPick, ChampionEntry, DashboardResponse, FighterSummary, UpcomingEvent } from "../api/types";
import { AccuracyCard } from "../components/Accuracy";
import { ConfidenceBadge, EventTypeBadge, StatusPill } from "../components/Badges";
import { Card, FighterLink, PageHeader, StatTile } from "../components/Common";
import { IconBelt, IconRefresh, IconTarget } from "../components/Icons";
import { ErrorPanel } from "../components/ErrorPanel";
import { EmptyState, SkeletonCard, Warnings } from "../components/States";
import { date, dateTime, daysUntil, fixed, pct, prob, relative } from "../lib/format";
import { ModelName } from "../components/ModelName";

// loads after the dashboard itself (the Future Champions module brings the chart library)
const FutureChampionsTeaser = lazy(() => import("./FutureChampions").then((m) => ({ default: m.FutureChampionsTeaser })));

function DateBlock({ d }: { d: string | null }) {
  if (!d) {
    return (
      <div className="event-date" aria-label="Date to be announced">
        <span className="m">TBD</span>
        <span className="d">—</span>
      </div>
    );
  }
  const [y, m, day] = d.split("-").map(Number);
  const dt = new Date(y, m - 1, day);
  return (
    <div className="event-date" aria-label={date(d, { weekday: true })}>
      <span className="m">{dt.toLocaleDateString("en-US", { month: "short" })}</span>
      <span className="d">{day}</span>
      <span className="w">{dt.toLocaleDateString("en-US", { weekday: "short" })}</span>
    </div>
  );
}

const norm = (s: string) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z]/g, "");

/** The fight pick for the announced main event: winner, method and (for finishes) the round. */
function MainEventPick({ e, to }: { e: UpcomingEvent; to: string }) {
  const st = useApi((s) => api.fightPicks(e.event_id, s), [e.event_id]);
  const bouts = st.data?.available ? st.data.bouts ?? [] : [];
  const a = e.announced_main_event;
  const want = a ? [norm(a.fighter1), norm(a.fighter2)].sort().join("|") : null;
  const b: BoutPick | undefined =
    bouts.find((x) => want && [norm(x.fighter1.name), norm(x.fighter2.name)].sort().join("|") === want) ??
    bouts.find((x) => x.is_main_event);
  if (!b) return null;
  const pk = b.pick;
  const how = pk.method === "Decision" ? "decision" : pk.method === "Submission" ? "submission" : "KO/TKO";
  // show the names as the announcement spells them (accents etc.)
  const shown = (n: string) => (a ? [a.fighter1, a.fighter2].find((x) => norm(x) === norm(n)) : undefined) ?? n;
  const winner = shown(pk.winner);
  const loser = shown(pk.winner === b.fighter1.name ? b.fighter2.name : b.fighter1.name);
  return (
    <Link to={to} className="main-pick" title="Open the fight-by-fight picks for this card">
      <span className="main-pick-label">Predicted result</span>
      <span className="main-pick-call">
        <strong>{winner}</strong> beats {loser} by <strong>{how}</strong>
        {pk.method !== "Decision" && pk.round ? <> in <strong>round {pk.round.round}</strong></> : null}
      </span>
      <span className="tiny secondary">
        {pct(pk.p_win, 0)} to win · ends by decision {pct(b.p_decision, 0)}, KO/TKO {pct(b.p_ko, 0)}, submission {pct(b.p_sub, 0)} · just a prediction
      </span>
      {b.why?.summary && <span className="tiny secondary">Why: {b.why.summary.replace(/^The model leans to [^,]+? mainly on /, "")}</span>}
    </Link>
  );
}

function EventRow({ e }: { e: UpcomingEvent }) {
  const picksLink = e.slug ? `/predictions/${e.slug}#fight-picks` : `/predict?event=${encodeURIComponent(e.name)}&view=picks`;
  return (
    <div className="event-row">
      <DateBlock d={e.date} />
      <div style={{ minWidth: 0 }}>
        <Link className="event-name event-link" to={picksLink} title="See the predictions for every fight on this card">
          {e.name} <span className="event-link-arrow" aria-hidden="true">›</span>
        </Link>
        <div className="row small secondary mt-8" style={{ gap: 6 }}>
          <EventTypeBadge type={e.event_type} />
          <span className="badge badge-outline">{daysUntil(e.days_until)}</span>
          <span className="ellipsis" title={e.location ?? undefined}>{e.location ?? "Location TBA"}</span>
        </div>
        <div className="small mt-8">
          {e.announced_main_event ? (
            <span>
              <span className="muted">Announced main event: </span>
              <strong>{e.announced_main_event.fighter1}</strong>
              <span className="vs">vs</span>
              <strong>{e.announced_main_event.fighter2}</strong>
              <span className="muted tiny"> ({e.announced_main_event.source})</span>
            </span>
          ) : (
            <span className="muted">Main event not announced</span>
          )}
        </div>
        {e.announced_main_event && <MainEventPick e={e} to={picksLink} />}
      </div>
      <div className="event-pick">
        <span className="pick-label">Model top pick</span>
        {e.top_prediction ? (
          <>
            <span className="pick-pair">{e.top_prediction.label}</span>
            <span className="row" style={{ gap: 6 }}>
              <span className="badge badge-accent tabular" title="P(this exact pairing headlines)">{prob(e.top_prediction.probability)}</span>
              <ConfidenceBadge confidence={e.confidence} />
            </span>
          </>
        ) : (
          <span className="small muted">No cached prediction yet.</span>
        )}
        <Link className="small strong" to={picksLink}>
          Fight-by-fight picks →
        </Link>
      </div>
    </div>
  );
}

function ChampName({ f }: { f: FighterSummary }) {
  return (
    <span className="name" title={f.name}>
      <FighterLink id={f.fighter_id} name={f.name} />
    </span>
  );
}

function Champions({ champions }: { champions: ChampionEntry[] }) {
  if (champions.length === 0) {
    return <EmptyState title="No champion data">Rankings have not been ingested yet. Run "Update data" on the Data Sources page.</EmptyState>;
  }
  return (
    <div className="grid grid-auto" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: 10 }}>
      {champions.map((c) => (
        <div className="champ" key={c.division}>
          <span className="div">{c.division}</span>
          {c.fighter ? (
            <>
              <ChampName f={c.fighter} />
              <span className="tiny secondary">
                {c.fighter.ufc_record}
                {c.fighter.nationality ? ` · ${c.fighter.nationality}` : ""}
              </span>
            </>
          ) : (
            <span className="name muted">{c.vacant ? "Vacant" : "Unknown"}</span>
          )}
          {c.interim && (
            <span className="tiny">
              <span className="badge badge-gold" style={{ marginRight: 4 }}>IC</span>
              <FighterLink id={c.interim.fighter_id} name={c.interim.name} />
            </span>
          )}
          <span className="tiny muted">{c.source}</span>
        </div>
      ))}
    </div>
  );
}

function ModelCard({ m }: { m: DashboardResponse["model"] }) {
  if (!m.trained) {
    return (
      <EmptyState title="Model not trained" icon={<IconTarget size={28} />}>
        No trained model is available, so predictions cannot be made yet. Start a <Link to="/sources">Train</Link> job after the data update has finished.
      </EmptyState>
    );
  }
  const b = m.backtest;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <dl className="kv" style={{ marginTop: 0 }}>
        <dt>Model</dt>
        <dd><ModelName kind="headliner" /> <span className="muted small">{m.model_name ?? ""}</span></dd>
        <dt>Version</dt>
        <dd className="mono">{m.version ?? "—"}</dd>
        <dt>Trained</dt>
        <dd>{dateTime(m.trained_at)} <span className="muted">({relative(m.trained_at)})</span></dd>
      </dl>
      {b ? (
        <div className="grid" style={{ gap: 8, gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
          <div className="champ"><span className="div">Top-1</span><span className="stat-value" style={{ fontSize: 20 }}>{pct(b.top1)}</span></div>
          <div className="champ"><span className="div">Top-3</span><span className="stat-value" style={{ fontSize: 20 }}>{pct(b.top3)}</span></div>
          <div className="champ"><span className="div">Top-5</span><span className="stat-value" style={{ fontSize: 20 }}>{pct(b.top5)}</span></div>
        </div>
      ) : (
        <span className="muted small">No backtest results yet.</span>
      )}
      {b && (
        <span className="small secondary">
          Walk-forward backtest over {b.n_events} events, predicting {b.horizon_days} days ahead. Log loss {fixed(b.log_loss)}.{" "}
          <Link to="/model">Details →</Link>
        </span>
      )}
    </div>
  );
}

function Freshness({ rows }: { rows: DashboardResponse["freshness"] }) {
  if (rows.length === 0) return <EmptyState title="No source status yet">Sources are checked during the first data update.</EmptyState>;
  return (
    <div className="stack" style={{ gap: 0 }}>
      {rows.map((f) => (
        <div
          key={f.source}
          className="spread"
          style={{
            padding: "9px 10px",
            flexWrap: "nowrap",
            alignItems: "flex-start",
            background: f.stale ? "var(--warning-soft)" : undefined,
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div style={{ minWidth: 0 }}>
            <div className="strong">{f.source}</div>
            <div className="tiny secondary">
              data as of {f.data_as_of ? date(f.data_as_of) : "unknown"} · last success {relative(f.last_success_at)}
            </div>
            {f.message && <div className="tiny muted">{f.message}</div>}
          </div>
          <StatusPill status={f.status} stale={f.stale} />
        </div>
      ))}
    </div>
  );
}

/** For the three days after a fight night: a banner linking to how the picks did on that card. */
export function ResultsBanner() {
  const st = useApi((s) => api.results(s), []);
  const e = st.data?.events?.[0];
  if (!e || !e.summary.scored) return null;
  const [y, m, d] = e.date.split("-").map(Number);
  const now = new Date();
  const days = Math.round((new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() - new Date(y, m - 1, d).getTime()) / 86400000);
  if (days < 0 || days > 3) return null;
  // the published picks, and next to them the other version's record on the same card
  const [other, otherName] = e.published_version === "stats" ? [e.summary_with_odds, "with betting odds"] : [e.summary_stats_only, "stats only"];
  const so = e.odds_version ? other : null;
  const name = e.name.replace(/^UFC Fight Night: /, "UFC Fight Night ");
  return (
    <Link to={e.path} className="results-banner">
      <span className="results-banner-label">Results are in</span>
      <span className="results-banner-text">
        <strong>{name}</strong>: the model picked <strong>{e.summary.winner_hits} of {e.summary.scored}</strong> winners
        {so && so.scored ? <> ({otherName}: <strong>{so.winner_hits} of {so.scored}</strong>)</> : null}.
        {e.headline ? <span className="results-banner-sub"> {e.headline}</span> : null}
      </span>
      <span className="results-banner-cta">See every fight →</span>
    </Link>
  );
}

export function Dashboard() {
  const st = useApi((s) => api.dashboard(s), []);
  const d = st.data;

  return (
    <>
      <PageHeader
        title="UFC predictions, fight picks & headliner forecasts"
        actions={
          <button type="button" className="btn btn-sm" onClick={st.reload} disabled={st.loading}>
            <IconRefresh size={14} /> Refresh
          </button>
        }
      >
        Upcoming UFC events with the model's picks for every fight, the most likely headliners for cards not yet announced, current
        champions and the health of the data behind them. Just predictions - often wrong, never betting advice.
      </PageHeader>

      <ResultsBanner />

      {st.error && <ErrorPanel error={st.error} onRetry={st.reload} title="Could not load the dashboard" />}

      {!d && !st.error && (
        <div className="stack">
          <div className="grid grid-4">{[0, 1, 2, 3].map((i) => <SkeletonCard key={i} height={36} />)}</div>
          <div className="grid grid-3"><div className="span-2"><SkeletonCard height={320} /></div><SkeletonCard height={320} /></div>
        </div>
      )}

      {d && (
        <div className="stack">
          <Warnings items={d.warnings} title="Warnings" />

          <div className="grid grid-4">
            <StatTile label="Upcoming events" value={d.upcoming_events.length} note={d.upcoming_events[0] ? `Next: ${d.upcoming_events[0].name}` : "None scheduled"} />
            <StatTile
              label="Backtest top-1"
              value={d.model.backtest ? pct(d.model.backtest.top1) : "—"}
              note={d.model.backtest ? `${d.model.backtest.n_events} events, ${d.model.backtest.horizon_days} d ahead` : "No backtest yet"}
              title="Share of past events where the model's #1 pairing was the actual main event"
            />
            <StatTile
              label="Backtest top-3"
              value={d.model.backtest ? pct(d.model.backtest.top3) : "—"}
              note={d.model.model_name ? <ModelName kind="headliner" strong={false} /> : "Model not trained"}
            />
            <StatTile
              label="Latest data update"
              value={<span style={{ fontSize: 18 }}>{d.last_update.finished_at ? relative(d.last_update.finished_at) : "Never"}</span>}
              note={
                d.last_update.finished_at ? (
                  <span className="row" style={{ gap: 6 }}>
                    {dateTime(d.last_update.finished_at)} <StatusPill status={d.last_update.status} />
                  </span>
                ) : (
                  <Link to="/sources">Run a data update</Link>
                )
              }
            />
          </div>

          <div className="grid grid-3">
            <div className="span-2">
              <Card title="Upcoming events" sub="Announced main events and the model's top pick" flush>
                {d.upcoming_events.length === 0 ? (
                  <EmptyState title="No upcoming events">
                    No scheduled events are in the database. Run "Update data" on the <Link to="/sources">Data Sources</Link> page, or predict a
                    hypothetical event in the <Link to="/predict">Event Predictor</Link>.
                  </EmptyState>
                ) : (
                  <div className="event-list">
                    {d.upcoming_events.map((e) => <EventRow key={e.event_id} e={e} />)}
                  </div>
                )}
              </Card>
            </div>
            <div className="stack">
              <Card title="Model status">
                <ModelCard m={d.model} />
              </Card>
              <Card title="Data freshness" sub="Stale sources are highlighted">
                <Freshness rows={d.freshness} />
              </Card>
            </div>
          </div>

          {/* the headliner model's hit rates, next to Model status (below the upcoming events) */}
          <AccuracyCard />

          <Card title={<span className="row"><IconBelt size={16} /> Current champions</span>} sub="From the latest rankings snapshot">
            <Champions champions={d.champions} />
          </Card>

          <Suspense fallback={null}><FutureChampionsTeaser /></Suspense>
        </div>
      )}
      {st.loading && d && <div className="sr-only" aria-live="polite">Refreshing…</div>}
    </>
  );
}
