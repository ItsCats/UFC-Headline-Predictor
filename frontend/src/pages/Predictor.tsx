/**
 * Event Predictor: choose an upcoming event (or type any name, e.g. "UFC 337", with optional overrides for
 * hypothetical events), POST /api/predict, and show the ranked matchups with explanations.
 * Probabilities are rendered exactly as returned - never re-normalised on the client.
 */
import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, findPrecomputed, isStaticMode, toApiError, type ApiError } from "../api/client";
import { useApi, useDebounced } from "../api/hooks";
import type { FighterProbability, FighterSummary, Matchup, PredictionIndexEntry, PredictionResult, PredictRequest } from "../api/types";
import { Badge, EventTypeBadge, RankBadge } from "../components/Badges";
import { useAxisProps } from "../components/charts";
import { Card, FighterLink, PageHeader } from "../components/Common";
import { DataTable } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { FightPicks } from "../components/FightPicks";
import { PastPredictions } from "./EventPages";
import { setJsonLd, usePageMeta } from "../lib/pageMeta";
import { IconAlert, IconChevron, IconInfo, IconTarget } from "../components/Icons";
import { ImpactBar, ProbBar } from "../components/ProbBar";
import { EmptyState, SkeletonCard, Warnings } from "../components/States";
import { date, dateTime, daysUntil, num, pct, prob, probRange, rankLabel } from "../lib/format";
import { useChartColors } from "../lib/theme";

const EVENT_TYPES = [
  { value: "", label: "Auto-detect" },
  { value: "numbered", label: "Numbered (UFC ###)" },
  { value: "fight_night", label: "Fight Night" },
  { value: "tuf_finale", label: "TUF Finale" },
  { value: "special", label: "Special" },
];

// ------------------------------------------------------------------------------------------------ form

/** Static snapshot: one-click buttons for every precomputed prediction. */
function PrecomputedPicker({ events, onPick, busy, current }: { events: PredictionIndexEntry[]; onPick: (name: string) => void; busy: boolean; current?: string }) {
  if (events.length === 0) return <span className="small muted">This snapshot contains no precomputed predictions.</span>;
  return (
    <div className="row chips" style={{ gap: 6 }}>
      {events.map((e) => e.slug ? (
        <Link
          key={e.key}
          to={`/predictions/${e.slug}`}
          className={`btn btn-sm${current === e.name || current === e.key ? " btn-primary" : ""}`}
          title={e.hypothetical ? "Not on the official schedule yet - predicted as a hypothetical event" : undefined}
        >
          {e.name}
          <span className="muted tiny">{e.date ? date(e.date) : "date TBD"}</span>
          {e.hypothetical && <Badge tone="violet">hypothetical</Badge>}
        </Link>
      ) : (
        <button
          key={e.key}
          type="button"
          className={`btn btn-sm${current === e.name ? " btn-primary" : ""}`}
          onClick={() => onPick(e.name)}
          disabled={busy}
          title={e.hypothetical ? "Not on the official schedule yet - predicted as a hypothetical event" : undefined}
        >
          {e.name}
          <span className="muted tiny">{e.date ? date(e.date) : "date TBD"}</span>
          {e.hypothetical && <Badge tone="violet">hypothetical</Badge>}
        </button>
      ))}
    </div>
  );
}

function PredictForm({ onSubmit, busy, initialEvent, currentName }: { onSubmit: (r: PredictRequest) => void; busy: boolean; initialEvent: string; currentName?: string }) {
  const staticMode = isStaticMode();
  const upcoming = useApi((s) => api.upcomingEvents(s), [], !staticMode);
  const index = useApi((s) => api.predictionIndex(s), [], staticMode);
  const [event, setEvent] = useState(initialEvent);
  const [showOverrides, setShowOverrides] = useState(false);
  const [dateOv, setDateOv] = useState("");
  const [country, setCountry] = useState("");
  const [eventType, setEventType] = useState("");
  const [topN, setTopN] = useState(15);

  useEffect(() => setEvent(initialEvent), [initialEvent]);

  const q = useDebounced(event.trim(), 350);
  const knownNames = useMemo(() => new Set((upcoming.data?.events ?? []).map((e) => e.name)), [upcoming.data]);
  const resolve = useApi((s) => api.resolveEvent(q, s), [q], !staticMode && q.length >= 3 && !knownNames.has(q));

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!event.trim()) return;
    const body: PredictRequest = { event: event.trim(), top_n: topN };
    if (dateOv) body.date = dateOv;
    if (country.trim()) body.country = country.trim();
    if (eventType) body.event_type = eventType;
    onSubmit(body);
  };

  const events = upcoming.data?.events ?? [];
  if (staticMode) {
    const pre = index.data?.events ?? [];
    return (
      <Card title="Choose an event" sub="Predictions in this online snapshot are precomputed for the events below">
        <form onSubmit={submit} className="stack" style={{ gap: 14 }}>
          {index.error ? (
            <ErrorPanel error={index.error} onRetry={index.reload} title="Precomputed predictions unavailable" />
          ) : !index.data ? (
            <SkeletonCard height={30} />
          ) : (
            <PrecomputedPicker events={pre} busy={busy} current={currentName ?? initialEvent} onPick={(name) => { setEvent(name); onSubmit({ event: name, top_n: 15 }); }} />
          )}
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <label className="field" style={{ flex: "1 1 280px" }}>
              <span>Or type an event</span>
              <input className="input" list="precomputed-events" placeholder="e.g. UFC 330" value={event} onChange={(e) => setEvent(e.target.value)} />
              <datalist id="precomputed-events">
                {pre.map((e) => <option key={e.key} value={e.name}>{e.date ? date(e.date) : "date TBD"}</option>)}
              </datalist>
            </label>
            <button type="submit" className="btn btn-primary" disabled={busy || !event.trim()}>
              <IconTarget size={15} /> {busy ? "Loading…" : "Show prediction"}
            </button>
          </div>
          <div className="small muted">Predictions are available for every scheduled event and are recomputed every day.</div>
        </form>
      </Card>
    );
  }
  return (
    <Card title="Choose an event" sub="Pick an upcoming event or type any event name, e.g. “UFC 337” (future events can be hypothetical)">
      <form onSubmit={submit} className="stack" style={{ gap: 12 }}>
        <div className="toolbar" style={{ marginBottom: 0 }}>
          <label className="field" style={{ flex: "1 1 280px" }}>
            <span>Event</span>
            <input
              className="input"
              list="upcoming-events"
              placeholder="e.g. UFC 337 or UFC Fight Night"
              value={event}
              onChange={(e) => setEvent(e.target.value)}
              aria-describedby="resolve-hint"
            />
            <datalist id="upcoming-events">
              {events.map((e) => (
                <option key={e.event_id} value={e.name}>
                  {e.date ? date(e.date) : "date TBD"}
                </option>
              ))}
            </datalist>
          </label>
          <label className="field" style={{ width: 110 }}>
            <span>Matchups</span>
            <select className="select" value={topN} onChange={(e) => setTopN(Number(e.target.value))}>
              {[5, 10, 15, 20, 30].map((n) => <option key={n} value={n}>Top {n}</option>)}
            </select>
          </label>
          <button type="button" className="btn btn-ghost" onClick={() => setShowOverrides((v) => !v)} aria-expanded={showOverrides}>
            <IconChevron size={14} open={showOverrides} /> Overrides
          </button>
          <button type="submit" className="btn btn-primary" disabled={busy || !event.trim()}>
            <IconTarget size={15} /> {busy ? "Predicting…" : "Predict"}
          </button>
        </div>

        {showOverrides && (
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <label className="field" style={{ width: 170 }}>
              <span>Date</span>
              <input className="input" type="date" value={dateOv} onChange={(e) => setDateOv(e.target.value)} />
            </label>
            <label className="field" style={{ flex: "1 1 160px", maxWidth: 240 }}>
              <span>Country</span>
              <input className="input" placeholder="e.g. Brazil" value={country} onChange={(e) => setCountry(e.target.value)} />
            </label>
            <label className="field" style={{ width: 200 }}>
              <span>Event type</span>
              <select className="select" value={eventType} onChange={(e) => setEventType(e.target.value)}>
                {EVENT_TYPES.map((t) => <option key={t.value} value={t.value}>{t.label}</option>)}
              </select>
            </label>
            <span className="small muted" style={{ flex: "1 1 220px" }}>
              Overrides are for hypothetical events; for known events the backend uses the scheduled date and location.
            </span>
          </div>
        )}

        <div id="resolve-hint" className="small">
          {resolve.data && resolve.data.matches.length > 0 && (
            <div className="row chips" style={{ gap: 6 }}>
              <span className="muted">Matches:</span>
              {resolve.data.matches.slice(0, 5).map((m) => (
                <button
                  key={`${m.name}-${m.date}`}
                  type="button"
                  className="btn btn-sm"
                  title={m.note}
                  onClick={() => setEvent(m.name)}
                >
                  {m.name}
                  <span className="muted tiny">{m.date ? date(m.date) : "date TBD"}</span>
                  {m.hypothetical && <Badge tone="violet">hypothetical</Badge>}
                </button>
              ))}
            </div>
          )}
          {resolve.data && resolve.data.matches[0]?.note && <div className="muted tiny mt-8">{resolve.data.matches[0].note}</div>}
        </div>

        {events.length > 0 && (
          <div className="row chips" style={{ gap: 6 }}>
            <span className="small muted">Upcoming:</span>
            {events.slice(0, 6).map((e) => (
              <button key={e.event_id} type="button" className="btn btn-sm" onClick={() => onSubmit({ event: e.name, top_n: topN })} disabled={busy}>
                {e.name}
                <span className="muted tiny">{daysUntil(e.days_until)}</span>
              </button>
            ))}
          </div>
        )}
        {upcoming.error && <span className="small muted">Upcoming events unavailable: {upcoming.error.message}</span>}
      </form>
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ result pieces

function Disclaimer({ text }: { text: string }) {
  return (
    <div className="disclaimer" role="note">
      <IconAlert />
      <div>
        <div className="strong">Model estimates, not guarantees</div>
        <div className="small secondary">
          {text ||
            "These probabilities are statistical estimates from historical patterns. Bookings change, injuries happen and the UFC decides its own main events."}
        </div>
      </div>
    </div>
  );
}

function EventHeader({ r }: { r: PredictionResult }) {
  const ev = r.event;
  return (
    <Card>
      <div className="spread" style={{ alignItems: "flex-start" }}>
        <div className="stack" style={{ gap: 6, minWidth: 0 }}>
          <div className="row">
            <h2 style={{ fontSize: 26, fontWeight: 900, letterSpacing: "0.02em" }}>{ev.name}</h2>
            <EventTypeBadge type={ev.event_type} />
            {ev.hypothetical && <Badge tone="violet" title="Not (yet) on the official schedule">hypothetical</Badge>}
            {ev.date_estimated && <Badge tone="warning" title="Date not announced; estimated by the backend">date estimated</Badge>}
          </div>
          <div className="secondary">
            {date(ev.date, { weekday: true })} · {ev.location ?? ev.country ?? "Location TBA"}
          </div>
          {ev.notes.length > 0 && (
            <ul className="small secondary" style={{ margin: 0, paddingLeft: 18 }}>
              {ev.notes.map((n, i) => <li key={i}>{n}</li>)}
            </ul>
          )}
        </div>
        <dl className="kv small" style={{ marginTop: 0 }}>
          <dt>Prediction as of</dt>
          <dd>{dateTime(r.as_of)}</dd>
          <dt>Horizon</dt>
          <dd>{r.days_ahead} days ahead</dd>
          <dt>Model</dt>
          <dd>
            {r.model.name} <span className="muted mono">{r.model.version}</span>
          </dd>
          <dt>Backtest</dt>
          <dd>
            top-1 {pct(r.model.backtest_top1)} · top-3 {pct(r.model.backtest_top3)}
          </dd>
        </dl>
      </div>
    </Card>
  );
}

function AnnouncedMainEvent({ a }: { a: NonNullable<PredictionResult["announced_main_event"]> }) {
  return (
    <div className="alert alert-info">
      <IconTarget />
      <div className="alert-body">
        <div className="alert-title">
          Announced main event: {a.fighter1} <span className="vs">vs</span> {a.fighter2}
        </div>
        <div className="small secondary">
          Source: {a.source}.{" "}
          {a.model_rank !== null ? (
            <>
              The model ranks this pairing <strong>#{a.model_rank}</strong> with probability <strong>{prob(a.model_probability)}</strong>.
            </>
          ) : (
            "This pairing is not among the model's candidate matchups."
          )}
        </div>
      </div>
    </div>
  );
}

function FighterCard({ f }: { f: FighterSummary }) {
  return (
    <div className="fighter-card">
      <div className="spread">
        <div className="strong">
          <FighterLink id={f.fighter_id} name={f.name} />
        </div>
        <RankBadge rank={f.rank} champion={f.is_champion || f.is_interim_champion} interim={f.is_interim_champion} />
      </div>
      <div className="tiny muted">
        {[f.division, f.nationality, f.age !== null ? `${f.age} y` : null].filter(Boolean).join(" · ") || "—"}
      </div>
      <dl className="kv">
        <dt>Rank</dt>
        <dd>
          {rankLabel(f.rank, f.is_interim_champion)} {f.rank_source && <span className="muted tiny">({f.rank_source})</span>}
        </dd>
        <dt>UFC record</dt>
        <dd className="tabular">{f.ufc_record}</dd>
        <dt>Streak</dt>
        <dd>{f.win_streak > 0 ? `${f.win_streak} W` : f.loss_streak > 0 ? `${f.loss_streak} L` : "—"}</dd>
        <dt>Elo</dt>
        <dd className="tabular">
          {num(f.elo)} {f.elo_rank_division !== null && <span className="muted tiny">(#{f.elo_rank_division} in division)</span>}
        </dd>
        <dt>Last fight</dt>
        <dd>
          {f.last_fight ? (
            <>
              {f.last_fight.result} vs {f.last_fight.opponent}
              {f.last_fight.method ? `, ${f.last_fight.method}` : ""}
              {f.last_fight.round ? ` R${f.last_fight.round}` : ""}
              <div className="tiny muted">
                {date(f.last_fight.date)} · {f.last_fight.event}
                {f.days_since_last_fight !== null ? ` · ${f.days_since_last_fight} days ago` : ""}
              </div>
            </>
          ) : (
            "—"
          )}
        </dd>
        <dt>Headlining</dt>
        <dd>
          {f.main_events} main events · {f.title_fights} title fights ({f.title_fight_wins} won, {f.title_defenses} defenses)
        </dd>
        <dt>Booking</dt>
        <dd>
          {f.booked ? (
            <>
              Booked: {f.booked.event}
              {f.booked.opponent ? ` vs ${f.booked.opponent}` : ""}
              {f.booked.date ? ` (${date(f.booked.date)})` : ""} <span className="muted tiny">[{f.booked.source}]</span>
            </>
          ) : (
            <span className="muted">No known booking</span>
          )}
        </dd>
        <dt>Popularity</dt>
        <dd>{f.pageviews_monthly !== null ? `${num(f.pageviews_monthly)} Wikipedia views / month` : "—"}</dd>
      </dl>
    </div>
  );
}

function Factors({ title, items, direction }: { title: string; items: Matchup["explanation"]["factors_up"]; direction: "up" | "down" }) {
  const max = Math.max(0.0001, ...items.map((f) => Math.abs(f.impact)));
  return (
    <div>
      <h3 className="row" style={{ gap: 6, marginBottom: 6 }}>
        <span aria-hidden="true" style={{ color: direction === "up" ? "var(--up)" : "var(--down)" }}>
          {direction === "up" ? "▲" : "▼"}
        </span>
        {title}
      </h3>
      {items.length === 0 ? (
        <div className="small muted">None.</div>
      ) : (
        items.map((f, i) => (
          <div key={i} className="factor">
            <div className="f-text">
              <div className="f-label">{f.label}</div>
              <div className="f-detail">{f.detail}</div>
            </div>
            <ImpactBar impact={f.impact} max={max} direction={direction} />
          </div>
        ))
      )}
    </div>
  );
}

function Explanation({ m }: { m: Matchup }) {
  const e = m.explanation;
  return (
    <div className="expl">
      <div className="full">
        <p style={{ margin: 0 }}>{e.summary}</p>
      </div>
      <Factors title="Increases probability" items={e.factors_up} direction="up" />
      <Factors title="Decreases probability" items={e.factors_down} direction="down" />
      <div>
        <h3 style={{ marginBottom: 4 }}>Championship implications</h3>
        <div className="small secondary">{e.championship || "—"}</div>
      </div>
      <div>
        <h3 style={{ marginBottom: 4 }}>Availability</h3>
        <div className="small secondary">{e.availability || "—"}</div>
      </div>
      <FighterCard f={m.fighter1} />
      <FighterCard f={m.fighter2} />
    </div>
  );
}

function MatchupRow({ m, isOpen, onToggle }: { m: Matchup; isOpen: boolean; onToggle: () => void }) {
  return (
    <div className={`mu${isOpen ? " open" : ""}`}>
      <div
        className="mu-row"
        role="button"
        tabIndex={0}
        aria-expanded={isOpen}
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onToggle();
          }
        }}
      >
        <span className="mu-rank strong tabular">{m.rank}</span>
        <span className="mu-names">
          <span className="strong">
            {m.fighter1.name}
            <span className="vs">vs</span>
            {m.fighter2.name}
          </span>
          <span className="row" style={{ gap: 4 }}>
            <RankBadge rank={m.fighter1.rank} champion={m.fighter1.is_champion || m.fighter1.is_interim_champion} interim={m.fighter1.is_interim_champion} />
            <RankBadge rank={m.fighter2.rank} champion={m.fighter2.is_champion || m.fighter2.is_interim_champion} interim={m.fighter2.is_interim_champion} />
            {m.is_title_fight && <Badge tone="gold">title fight</Badge>}
            {m.is_rematch && <Badge tone="violet">rematch</Badge>}
            <span className="mu-div-inline tiny muted">{m.division ?? ""}</span>
          </span>
        </span>
        <span className="mu-div small secondary">{m.division ?? "—"}</span>
        <span className="mu-prob">
          <span className="strong tabular" style={{ width: 54, flex: "none" }}>{prob(m.probability)}</span>
          <span style={{ flex: 1, minWidth: 0 }}>
            <ProbBar p={m.probability} range={m.probability_range} />
          </span>
        </span>
        <span className="mu-range small secondary tabular" title="Spread across component models / posterior interval">
          {probRange(m.probability_range)}
        </span>
        <span className="mu-chev"><IconChevron size={14} open={isOpen} /></span>
      </div>
      {isOpen && (
        <div className="mu-expl">
          <Explanation m={m} />
        </div>
      )}
    </div>
  );
}

function MatchupTable({ r }: { r: PredictionResult }) {
  const [open, setOpen] = useState<number | null>(r.matchups[0]?.rank ?? null);
  useEffect(() => setOpen(r.matchups[0]?.rank ?? null), [r]);
  if (r.matchups.length === 0) {
    return (
      <EmptyState title="No candidate matchups">
        The model produced no candidate pairings for this event. Other / not listed: {prob(r.other_probability)}.
      </EmptyState>
    );
  }
  return (
    <div className="mu-list" role="list" aria-label="Ranked candidate main-event matchups">
      <div className="mu-row mu-head" aria-hidden="true">
        <span className="mu-rank">#</span>
        <span className="mu-names">Matchup</span>
        <span className="mu-div">Division</span>
        <span className="mu-prob">Probability</span>
        <span className="mu-range">Range</span>
        <span className="mu-chev" />
      </div>
      {r.matchups.map((m) => (
        <MatchupRow key={m.rank} m={m} isOpen={open === m.rank} onToggle={() => setOpen(open === m.rank ? null : m.rank)} />
      ))}
      <div className="mu">
        <div className="mu-row mu-other">
          <span className="mu-rank muted">—</span>
          <span className="mu-names">
            <span className="strong">Other / not listed</span>
            <span className="tiny muted">Any pairing outside the candidates above (incl. late replacements)</span>
          </span>
          <span className="mu-div muted">—</span>
          <span className="mu-prob">
            <span className="strong tabular" style={{ width: 54, flex: "none" }}>{prob(r.other_probability)}</span>
            <span style={{ flex: 1, minWidth: 0 }}>
              <ProbBar p={r.other_probability} color="var(--text-muted)" />
            </span>
          </span>
          <span className="mu-range" />
          <span className="mu-chev" />
        </div>
      </div>
      <div className="tiny muted" style={{ padding: "8px 16px 12px" }}>
        Click a row for the explanation. Bars use an absolute 0–100% scale; the translucent overlay marks the probability range.
      </div>
    </div>
  );
}

function FighterChart({ fighters }: { fighters: FighterProbability[] }) {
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

function History() {
  const h = useApi((s) => api.predictionHistory(s), []);
  if (h.error) return <ErrorPanel error={h.error} onRetry={h.reload} title="Prediction history unavailable" />;
  if (!h.data) return null;
  const { predictions, summary } = h.data;
  return (
    <Card
      title="Prediction history"
      sub={
        summary.n_scored > 0
          ? `${summary.n_scored} scored predictions · top-1 ${pct(summary.top1)} · top-3 ${pct(summary.top3)}`
          : "Saved predictions are scored once the real main event is known"
      }
      flush
    >
      {predictions.length === 0 ? (
        <EmptyState title="No saved predictions yet" />
      ) : (
        <DataTable
          compact
          rows={predictions}
          rowKey={(p) => p.id}
          initialSort={{ key: "created", dir: "desc" }}
          maxHeight={360}
          columns={[
            { key: "created", header: "Made", render: (p) => <span className="nowrap">{dateTime(p.created_at)}</span>, sortValue: (p) => p.created_at },
            { key: "event", header: "Event", render: (p) => <span className="nowrap">{p.event_name}</span>, sortValue: (p) => p.event_name },
            { key: "date", header: "Event date", render: (p) => <span className="nowrap">{date(p.event_date)}</span>, sortValue: (p) => p.event_date },
            { key: "top", header: "Top pick", render: (p) => p.top_pair },
            { key: "tp", header: "P", numeric: true, render: (p) => prob(p.top_prob), sortValue: (p) => p.top_prob },
            {
              key: "out",
              header: "Actual",
              render: (p) =>
                p.outcome_pair ? (
                  <span>
                    {p.outcome_pair}{" "}
                    <span className="muted tiny">
                      (rank {p.outcome_rank ?? "not listed"}, {prob(p.outcome_prob)})
                    </span>
                  </span>
                ) : (
                  <span className="muted">pending</span>
                ),
            },
          ]}
        />
      )}
    </Card>
  );
}

/** Static snapshot: the requested event has no precomputed prediction - list the ones that do. */
function NotPrecomputed({ error, onPick }: { error: ApiError; onPick: (name: string) => void }) {
  const available = ((error.details as { available?: PredictionIndexEntry[] } | null)?.available ?? []).filter((e) => e && e.name);
  return (
    <div className="alert alert-info" role="status">
      <IconInfo />
      <div className="alert-body stack" style={{ gap: 10 }}>
        <div>
          <div className="alert-title">{error.message}</div>
          <div className="small secondary">
            Predictions are available for the scheduled events below and are recomputed every day.
          </div>
        </div>
        {available.length > 0 && (
          <div className="stack" style={{ gap: 6 }}>
            <span className="eyebrow">Available precomputed events</span>
            <PrecomputedPicker events={available} busy={false} onPick={onPick} />
          </div>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ page

/** The event page (/predictions/<slug>) for an event name or key, when the snapshot has one. */
async function pageSlugFor(event: string): Promise<string | null> {
  if (!isStaticMode() || !event) return null;
  try {
    const ix = await api.predictionIndex();
    return findPrecomputed(ix.events, event)?.slug ?? null;
  } catch {
    return null;
  }
}

/**
 * The Event Predictor. Standalone (/predictions, legacy /predict?event=...) it is the event chooser and sends the
 * visitor to the event's own page; embedded in an event page it shows that event (`eventName`) under `header`.
 */
export function Predictor({ eventName, slug, header, fightLinks, focus }: {
  eventName?: string; slug?: string; header?: ReactNode; fightLinks?: Record<string, string>; focus?: boolean;
} = {}) {
  const embedded = !!eventName;
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const initialEvent = eventName ?? params.get("event") ?? "";
  const [focusPicks] = useState(() => focus || params.get("view") === "picks");   // from the dashboard's event links
  const [result, setResult] = useState<PredictionResult | null>(null);
  useEffect(() => {
    const ev = result?.event;
    if (embedded || isStaticMode() || !ev || ev.hypothetical || !ev.date) return;
    const loc = result.event.location ?? null;
    setJsonLd({
      "@type": "SportsEvent", name: ev.name, startDate: ev.date, sport: "Mixed martial arts",
      eventStatus: "https://schema.org/EventScheduled",
      ...(loc ? { location: { "@type": "Place", name: loc, address: loc } } : {}),
      ...(result.announced_main_event ? { competitor: [result.announced_main_event.fighter1, result.announced_main_event.fighter2].map((n) => ({ "@type": "Person", name: n })) } : {}),
      description: `Predicted main event and fight-by-fight picks for ${ev.name}.`,
    });
    return () => setJsonLd(null);
  }, [result]);
  usePageMeta(!embedded && result ? `${result.event.name} predictions - main event & fight picks` : null,
    result ? `Who will headline ${result.event.name}, and winner, method and round picks for every announced fight.` : undefined);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [lastReq, setLastReq] = useState<PredictRequest | null>(null);
  const ctrl = useRef<AbortController | null>(null);
  const autoRan = useRef(false);

  const run = (req: PredictRequest) => {
    // an event with its own page: go there (one URL per event for sharing and search engines)
    const plain = !req.date && !req.country && !req.event_type;
    if (plain && isStaticMode()) {
      void pageSlugFor(req.event).then((s) => {
        if (s && s !== slug) navigate(`/predictions/${s}`, { replace: !embedded && !!params.get("event") });
        else execute(req);
      });
      return;
    }
    execute(req);
  };

  const execute = (req: PredictRequest) => {
    ctrl.current?.abort();
    const c = new AbortController();
    ctrl.current = c;
    setBusy(true);
    setError(null);
    setLastReq(req);
    if (!embedded && params.get("event") !== req.event) setParams({ event: req.event }, { replace: true });
    api
      .predict(req, c.signal)
      .then((r) => !c.signal.aborted && setResult(r))
      .catch((e: unknown) => {
        if (c.signal.aborted) return;
        setResult(null);
        setError(toApiError(e));
      })
      .finally(() => !c.signal.aborted && setBusy(false));
  };

  useEffect(() => {
    if (!autoRan.current && initialEvent) {
      autoRan.current = true;
      run({ event: initialEvent, top_n: 15 });
    }
    return () => {
      // abort on unmount; also lets React StrictMode's mount/unmount/mount cycle re-run the auto prediction
      ctrl.current?.abort();
      autoRan.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <>
      {header ?? (
        <PageHeader title="UFC predictions & picks">
          Choose an upcoming UFC event: who will headline it, and winner, method and round picks for every announced fight.
        </PageHeader>
      )}
      <div className="stack">
        {!embedded && <PredictForm onSubmit={run} busy={busy} initialEvent={initialEvent} currentName={result?.event.name} />}

        {error && error.type === "NotPrecomputed" ? (
          <NotPrecomputed error={error} onPick={(name) => run({ event: name, top_n: 15 })} />
        ) : (
          error && <ErrorPanel error={error} title="Prediction failed" onRetry={lastReq ? () => run(lastReq) : undefined} />
        )}

        {busy && !result && (
          <div className="stack">
            <SkeletonCard height={60} />
            <SkeletonCard height={300} />
          </div>
        )}

        {!busy && !result && !error && (
          <div className="card">
            <EmptyState title="No prediction yet" icon={<IconTarget size={28} />}>
              {isStaticMode() ? (
                "Choose one of the precomputed events above."
              ) : (
                <>Choose an event above. Predictions need a trained model - see <Link to="/model">Model Performance</Link>.</>
              )}
            </EmptyState>
          </div>
        )}

        {result && (
          <div className="stack" style={{ opacity: busy ? 0.6 : 1, transition: "opacity .15s" }} aria-busy={busy}>
            <Disclaimer text={result.disclaimer} />
            <EventHeader r={result} />
            {result.announced_main_event && <AnnouncedMainEvent a={result.announced_main_event} />}
            {result.event.event_id && <FightPicks eventId={result.event.event_id} autoScroll={focusPicks} fightLinks={fightLinks} />}
            <Warnings items={result.data_warnings} />
            <Card title="Most likely main events" sub={`P(this exact pairing headlines) · ${result.matchups.length} candidates shown + other`} flush>
              <MatchupTable r={result} />
            </Card>
            <Card title="Fighter headline probability" sub="P(fighter is in the main event), summed over pairings">
              <FighterChart fighters={result.fighters} />
            </Card>
          </div>
        )}

        {!embedded && <PastPredictions />}
        <History />
      </div>
    </>
  );
}
