/**
 * UFC schedule, head-to-head stat comparisons, rankings by Elo vs the official ones, and next-fight predictions
 * (MatchCast). Text and tables come from data/pages/... and data/nextfight/... written by ufcpredictor/seo_extra.py
 * and the MatchCast export; the same text is prerendered into each page's HTML for search engines.
 */
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import { Card, FighterLink, PageHeader } from "../components/Common";
import { ErrorPanel } from "../components/ErrorPanel";
import { SubscribeCalendar } from "../components/AddToCalendar";
import { SkeletonCard } from "../components/States";
import { date, pct } from "../lib/format";
import { setPageMeta } from "../lib/pageMeta";
import { NotFound } from "./NotFound";
import { METHOD_SHORT, PickMark, summaryText } from "../components/ResultMarks";
import type { ResultsHubEvent } from "../api/types";

const localTime = (s: string | null | undefined) =>
  s ? new Date(s).toLocaleString(undefined, { weekday: "short", hour: "numeric", minute: "2-digit", timeZoneName: "short" }) : "TBA";

// --------------------------------------------------------------------------- schedule
export function SchedulePage() {
  const st = useApi((s) => api.schedule(s), []);
  const evs = st.data?.events ?? [];
  const years = [...new Set(evs.map((e) => e.date.slice(0, 4)))];
  const yr = years.length > 1 ? `${years[0]}-${years[years.length - 1].slice(2)}` : years[0] ?? "";
  useEffect(() => {
    if (yr) setPageMeta(`UFC Schedule ${yr}: Upcoming Events, Dates & Start Times | MMA Predictor`,
      `UFC schedule ${yr}: every upcoming UFC event with date, location, main event and start time, plus predictions for every fight.`);
  }, [yr]);
  return (
    <>
      <PageHeader title={`UFC schedule ${yr}`}>Every upcoming UFC event - dates, locations, main events and start times in your time zone, with picks for every fight.</PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={400} /> : (
        <><Card flush>
          <div className="table-scroll">
            <table className="table">
              <thead><tr><th>Date</th><th>Event</th><th>Main event</th><th>Location</th><th>Main card (your time)</th><th /></tr></thead>
              <tbody>
                {evs.map((e) => (
                  <tr key={e.slug}>
                    <td className="tabular">{date(e.date)}</td>
                    <td><Link to={`/predictions/${e.slug}`} className="strong">{e.name}</Link></td>
                    <td>{e.main_event ?? <span className="muted">TBA</span>}</td>
                    <td className="small secondary">{e.location ?? "TBA"}</td>
                    <td className="small">{localTime(e.start?.main_card_utc)}</td>
                    <td className="small"><Link to={`/predictions/${e.slug}#fight-picks`}>{e.n_fights ? `${e.n_fights} picks ›` : "Forecast ›"}</Link></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <div style={{ marginTop: 16 }}><SubscribeCalendar cal={st.data.calendar} /></div>
        <p className="small" style={{ marginTop: 16 }}>Looking for past events? <Link to="/ufc-results">Latest UFC results</Link></p></>
      )}
    </>
  );
}

// --------------------------------------------------------------------------- results hub
export function ResultsHub() {
  const st = useApi((s) => api.results(s), []);
  const evs = st.data?.events ?? [];
  const yr = evs[0]?.date.slice(0, 4) ?? "";
  useEffect(() => {
    if (yr) setPageMeta(`UFC Results ${yr}: Latest Event Results & How the Picks Did | MMA Predictor`,
      `UFC results ${yr}: every fight night the model has picked, with which picks were right and wrong - stats only and with betting odds.`);
  }, [yr]);
  // totals over the events that have both versions (the version with betting odds started on Nov 17, 2026)
  const tot = (key: "summary_with_odds" | "summary_stats_only") => evs
    .filter((e) => e.odds_version)
    .reduce((a, e) => {
      const s = e[key];
      return s ? { scored: a.scored + s.scored, winner_hits: a.winner_hits + s.winner_hits, method_hits: a.method_hits + s.method_hits } : a;
    }, { scored: 0, winner_hits: 0, method_hits: 0 });
  const nBoth = evs.filter((e) => e.odds_version && e.summary.scored).length;
  const ver = st.data?.version;
  const now = (v: "market" | "stats") => (ver?.default === v ? <span className="badge badge-accent" style={{ marginLeft: 6 }}>default now</span> : null);
  return (
    <>
      <PageHeader title={`UFC results ${yr}`}>
        Every fight night the model has picked so far, newest first: who won, and which picks were right or wrong - for the
        stats-only version and the version with betting odds. Just predictions, never betting advice.
      </PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={400} /> : (
        <>
          {nBoth > 0 && (
            <Card title="Stats only vs with betting odds" sub={`All ${nBoth} event${nBoth === 1 ? "" : "s"} with both versions`}>
              <div className="variant-summary">
                <div><span className="muted small">With betting odds{now("market")}</span><strong>{summaryText(tot("summary_with_odds"))}</strong></div>
                <div><span className="muted small">Stats only{now("stats")}</span><strong>{summaryText(tot("summary_stats_only"))}</strong></div>
              </div>
              <p className="tiny muted" style={{ marginBottom: 0 }}>
                {ver?.rule ? `${ver.rule} ` : ""}The version with betting odds also uses who the market favours when a fight has a line. The
                stats-only version never sees the odds of the fight it picks; since KnockoutCast 5.0, one of its ratings looks at who was
                favoured in each fighter's earlier fights. A few cards is a small sample - one card can swing either way by two or three fights. Draws, no
                contests and cancelled bouts are left out.
              </p>
            </Card>
          )}
          <div className="stack" style={{ marginTop: 16 }}>
            {evs.map((e, i) => <ResultsEvent key={e.slug} e={e} open={i === 0} />)}
          </div>
        </>
      )}
      <p className="small" style={{ marginTop: 16 }}><Link to="/ufc-schedule">UFC schedule</Link> · <Link to="/predictions">Upcoming UFC predictions</Link> · <Link to="/model">Model accuracy</Link></p>
    </>
  );
}

function ResultsEvent({ e, open }: { e: ResultsHubEvent; open: boolean }) {
  const fights = (e.fights ?? []).filter((f) => f.outcome === "correct" || f.outcome === "wrong");
  const both = !!e.odds_version;
  return (
    <Card flush>
      <div className="results-event-head">
        <div>
          <Link to={e.path} className="strong">{e.name}</Link>
          <div className="tiny muted">{date(e.date)}{e.location ? ` · ${e.location}` : ""}</div>
          {e.headline && <div className="small" style={{ marginTop: 4 }}>{e.headline.replace(/^In the main event, /, "")}</div>}
        </div>
        <div className="variant-summary compact">
          {both ? (
            <>
              <div><span className="muted tiny">With betting odds{e.published_version === "market" ? " (published)" : ""}</span><strong className="small">{summaryText(e.summary_with_odds)}</strong></div>
              <div><span className="muted tiny">Stats only{e.published_version === "stats" ? " (published)" : ""}</span><strong className="small">{summaryText(e.summary_stats_only)}</strong></div>
            </>
          ) : (
            <div><span className="muted tiny">Stats only (odds version not out yet)</span><strong className="small">{summaryText(e.summary)}</strong></div>
          )}
        </div>
      </div>
      {fights.length > 0 && (
        <details open={open} className="results-details">
          <summary className="small">Fight by fight: what it got right and wrong</summary>
          <div className="table-scroll">
            <table className="table">
              <thead>
                <tr><th>Fight &amp; winner</th>{both ? <><th>With betting odds</th><th>Stats only</th></> : <th>Stats-only pick</th>}</tr>
              </thead>
              <tbody>
                {fights.map((f) => (
                  <tr key={f.fight}>
                    <td className="small">
                      <div>{f.fight}{f.main && <span className="muted tiny"> · main event</span>}</div>
                      <div className="tiny muted">Won: <strong>{f.actual_winner ?? "—"}</strong>{f.actual_method ? ` · ${METHOD_SHORT[f.actual_method] ?? f.actual_method}` : ""}</div>
                    </td>
                    {(both ? [f.with_odds, f.stats_only] : [f.stats_only]).map((x, i) => (
                      <td key={i} className="small">
                        {x ? (
                          <>
                            <div>{x.pick} <span className="muted tiny">({x.method})</span></div>
                            <PickMark outcome={x.outcome} methodHit={x.method_hit} />
                          </>
                        ) : "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </Card>
  );
}

// --------------------------------------------------------------------------- head-to-head
export function CompareHub() {
  const st = useApi((s) => api.compareIndex(s), []);
  useEffect(() => setPageMeta("UFC Fighter Stats Comparisons: Every Upcoming Fight | MMA Predictor",
    "Side-by-side stats for every announced UFC fight: records, reach, striking, takedowns and Elo."), []);
  return (
    <>
      <PageHeader title="UFC fighter stats comparisons">Side-by-side statistics for every announced fight.</PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={300} /> : (
        <Card>
          <ul className="link-list">
            {st.data.comparisons.map((c) => (
              <li key={c.slug}><Link to={`/compare/${c.slug}`}>{c.label}</Link> <span className="muted small">· {c.event} · {date(c.date)}</span></li>
            ))}
          </ul>
        </Card>
      )}
    </>
  );
}

export function ComparePageView() {
  const { slug = "" } = useParams();
  const st = useApi((s) => api.comparePage(slug, s), [slug]);
  const p = st.data;
  useEffect(() => {
    if (p) setPageMeta(`${p.a.name} vs. ${p.b.name} Stats Comparison: Record, Reach & Striking | MMA Predictor`, p.intro.slice(0, 155));
  }, [p]);
  if (st.loading && !p) return <SkeletonCard height={400} />;
  if (st.error?.type === "NotInSnapshot") return <NotFound />;
  if (st.error || !p) return st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : null;
  return (
    <>
      <nav className="crumbs small"><Link to="/compare">Compare</Link> › <span>{p.a.name} vs. {p.b.name}</span></nav>
      <PageHeader title={`${p.a.name} vs. ${p.b.name}: stats comparison`}>{p.intro}</PageHeader>
      <div className="stack">
        <Card flush>
          <div className="table-scroll">
            <table className="table compare-table">
              <thead><tr><th>Stat</th><th><Link to={p.a.path}>{p.a.name}</Link></th><th><Link to={p.b.path}>{p.b.name}</Link></th></tr></thead>
              <tbody>
                {p.rows.map((r) => (
                  <tr key={r.label}>
                    <th scope="row" className="small secondary">{r.label}</th>
                    <td className={r.edge === "a" ? "strong edge" : ""}>{r.a}</td>
                    <td className={r.edge === "b" ? "strong edge" : ""}>{r.b}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <p className="small">
          <Link className="strong" to={p.fight_path}>{p.a.name} vs. {p.b.name} prediction ›</Link> · <Link to={p.event_path}>{p.event}</Link> ·{" "}
          <Link to={`/simulator?a=${encodeURIComponent(p.a.id)}&b=${encodeURIComponent(p.b.id)}`}>Simulate it</Link>
        </p>
      </div>
    </>
  );
}

// --------------------------------------------------------------------------- rankings
export function RankingsHub() {
  const st = useApi((s) => api.rankingsIndex(s), []);
  useEffect(() => setPageMeta("UFC Rankings by the Numbers: Elo vs Official, Every Division | MMA Predictor",
    "UFC rankings for every division by Elo rating next to the official rankings - who is over- and underrated by the numbers."), []);
  return (
    <>
      <PageHeader title="UFC rankings by the numbers">Each division's top 15 by Elo rating next to the official UFC rankings. <Link to="/rankings/all-time-elo">All-time Elo ›</Link></PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={300} /> : (
        <div className="grid grid-2">
          {st.data.divisions.map((d) => (
            <Card key={d.slug} title={<Link to={`/rankings/${d.slug}`}>{d.division}</Link>} sub={d.leader ? `#1 by Elo: ${d.leader}` : undefined}>
              {d.notes.map((n) => <p key={n} className="small secondary" style={{ margin: "0 0 4px" }}>{n}</p>)}
              <Link className="small strong" to={`/rankings/${d.slug}`}>Top 15 ›</Link>
            </Card>
          ))}
        </div>
      )}
    </>
  );
}

export function RankingsDivisionPage() {
  const { division = "" } = useParams();
  const st = useApi((s) => api.rankings(division, s), [division]);
  const d = st.data;
  useEffect(() => {
    if (d) setPageMeta(`UFC ${d.division} Rankings by Elo vs Official Rankings | MMA Predictor`, d.intro.slice(0, 155));
  }, [d]);
  if (st.loading && !d) return <SkeletonCard height={400} />;
  if (st.error?.type === "NotInSnapshot") return <NotFound />;
  if (st.error || !d) return st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : null;
  return (
    <>
      <nav className="crumbs small"><Link to="/rankings">Rankings</Link> › <span>{d.division}</span></nav>
      <PageHeader title={`UFC ${d.division.toLowerCase()} rankings by the numbers`}>{d.intro}</PageHeader>
      <Card flush>
        <div className="table-scroll">
          <table className="table">
            <thead><tr><th>#</th><th>Fighter</th><th className="num">Elo</th><th>Official</th><th>UFC record</th><th>By the numbers</th></tr></thead>
            <tbody>
              {d.rows.map((r) => (
                <tr key={r.fighter_id}>
                  <td className="tabular">{r.elo_rank}</td>
                  <td><FighterLink id={r.fighter_id} name={r.name} /></td>
                  <td className="num strong">{r.elo}</td>
                  <td>{r.official}</td>
                  <td className="tabular small">{r.record ?? "—"}</td>
                  <td className="small">
                    {r.gap === null ? "" : r.gap > 0 ? <span className="up">underrated by {r.gap}</span> : r.gap < 0 ? <span className="down">overrated by {-r.gap}</span> : "about right"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}

// --------------------------------------------------------------------------- next fight (MatchCast)
export function NextFightHub() {
  const st = useApi((s) => api.nextFightIndex(s), []);
  const slugs = useApi((s) => api.fighterSlugs(s), []);
  const navigate = useNavigate();
  const [q, setQ] = useState("");
  const label = st.data?.model.label ?? "MatchCast";
  useEffect(() => setPageMeta("Who Will They Fight Next? UFC Next Fight Predictions | MMA Predictor",
    `Every UFC fighter's most likely next opponent from ${label}, with the chance of each matchup and why.`), [label]);
  const byId = useMemo(() => {
    const m: Record<string, string> = {};
    for (const [slug, id] of Object.entries(slugs.data ?? {})) m[id] = slug;
    return m;
  }, [slugs.data]);
  const list = (st.data?.fighters ?? []).filter((f) => !q || f.name.toLowerCase().includes(q.toLowerCase())).slice(0, q ? 40 : 60);
  const go = (id: string) => navigate(`/next-fight/${byId[id] ?? id}`);
  return (
    <>
      <PageHeader title="Who will they fight next?">
        Pick a fighter to see {label}'s most likely next opponent, how likely each matchup is and why. Champions first, then the most-followed
        fighters - search to find anyone else. Forecasts, not news - booked fights show as booked.
      </PageHeader>
      {st.error?.type === "NotInSnapshot" ? (
        <Card><p style={{ margin: 0 }}>Next-fight predictions are being added - check back after the next daily update.</p></Card>
      ) : st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={400} /> : (
        <Card>
          <input className="input" type="search" placeholder="Search a fighter…" value={q} onChange={(e) => setQ(e.target.value)}
            aria-label="Search a fighter" style={{ width: "100%", marginBottom: 12 }} />
          <div className="table-scroll">
            <table className="table">
              <thead><tr><th>Fighter</th><th>Division</th><th>Most likely next opponent</th><th className="num">Chance</th></tr></thead>
              <tbody>
                {list.map((f) => (
                  <tr key={f.fighter_id} className="clickable" onClick={() => go(f.fighter_id)}>
                    <td>
                      <Link to={`/next-fight/${byId[f.fighter_id] ?? f.fighter_id}`} className="strong" onClick={(e) => e.stopPropagation()}>{f.name}</Link>
                      {f.rank === 0 && <span className="badge badge-accent" style={{ marginLeft: 6 }}>Champion</span>}
                    </td>
                    <td className="small secondary">{f.division ?? "—"}</td>
                    <td>{f.booked ? <span className="badge badge-good">booked</span> : f.top?.name ?? "—"}</td>
                    <td className="num">{!f.booked && f.top ? pct(f.top.p, 1) : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {st.data.evaluation && (
            <p className="tiny muted" style={{ margin: "10px 0 0" }}>
              Tested on {st.data.evaluation.n.toLocaleString()} past UFC fights, {st.data.evaluation.horizon_days} days before they were announced:
              the real opponent was {label}'s #1 pick {pct(st.data.evaluation.top1, 0)} of the time and in its top 5 {pct(st.data.evaluation.top5, 0)}.
            </p>
          )}
        </Card>
      )}
    </>
  );
}

export function NextFightPageView() {
  const { slug = "" } = useParams();
  const slugs = useApi((s) => api.fighterSlugs(s), []);
  const id = slugs.data ? slugs.data[slug] ?? slug : slugs.error ? slug : "";
  const st = useApi((s) => api.nextFight(id, s), [id], !!id);
  const d = st.data;
  useEffect(() => {
    if (d) setPageMeta(`${d.fighter.name} Next Fight: Who Will ${d.fighter.name.split(" ").slice(-1)[0]} Fight Next? | MMA Predictor`,
      d.booked ? `${d.fighter.name}'s next fight: vs. ${d.booked.opponent} at ${d.booked.event}.`
        : `Who will ${d.fighter.name} fight next? ${d.model.label}'s most likely next opponents, with the chance of each and why.`);
  }, [d]);
  if ((st.loading || !id) && !d && !slugs.error) return <SkeletonCard height={400} />;
  if (st.error?.type === "NotInSnapshot") return <NotFound />;
  if (st.error || !d) return st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : null;
  const top = d.candidates[0];
  return (
    <>
      <nav className="crumbs small"><Link to="/next-fight">Next fights</Link> › <span>{d.fighter.name}</span></nav>
      <PageHeader title={`${d.fighter.name}: next fight prediction`}>
        {d.booked
          ? <>Booked: vs. <strong>{d.booked.opponent}</strong>{d.booked.event ? <> at {d.booked.event_path ? <Link to={d.booked.event_path}>{d.booked.event}</Link> : d.booked.event}</> : " (event to be announced)"}{d.booked.date ? ` (${date(d.booked.date)})` : ""}.</>
          : top ? <>{d.model.label} rates <strong>{top.name}</strong> as the most likely next opponent ({pct(top.p, 1)}). A forecast until a bout is announced.</>
            : "No prediction yet."}
      </PageHeader>
      {d.booked && (
        <div className="stack">
          {d.booked.pick && (
            <Card title="Fight prediction" sub={`${d.fighter.name} vs. ${d.booked.opponent} - a prediction, not betting advice`}>
              <p style={{ margin: 0 }}>
                The model picks <strong>{d.booked.pick}</strong> to win{d.booked.p_win != null ? ` (${pct(d.booked.p_win, 0)})` : ""}
                {d.booked.method ? <>, most likely by <strong>{d.booked.method === "Decision" ? "decision" : d.booked.method === "Submission" ? "submission" : "KO/TKO"}</strong></> : null}.
              </p>
              {d.booked.fight_path && <p className="small" style={{ marginBottom: 0 }}><Link to={d.booked.fight_path}>Full fight prediction: method, round and why →</Link></p>}
            </Card>
          )}
          {d.tape && d.tape.length === 2 && (
            <Card title="Tale of the tape">
              <div className="grid grid-2">
                {d.tape.map((x) => (
                  <div key={x.name}>
                    <h3 style={{ margin: "0 0 4px" }}>{x.fighter_id ? <FighterLink id={x.fighter_id} name={x.name} /> : x.name}</h3>
                    <p className="small secondary" style={{ margin: "0 0 6px" }}>
                      {[x.division, x.rank === 0 ? "Champion" : x.rank != null ? `#${x.rank} ranked` : null, x.ufc_record ? `UFC record ${x.ufc_record}` : null].filter(Boolean).join(" · ")}
                    </p>
                    {x.last_fight && <p className="small" style={{ margin: 0 }}>Last fight: {x.last_fight}</p>}
                  </div>
                ))}
              </div>
            </Card>
          )}
          <p className="small muted" style={{ margin: 0 }}>Once this fight is over, {d.model.label} will forecast {d.fighter.name}'s next opponent here.</p>
        </div>
      )}
      {!d.booked && d.candidates.length > 0 && (
        <div className="stack">
          <Card title="Most likely next opponents" sub={`${d.model.label} · updated ${date(d.as_of)} · anyone else: ${pct(d.p_other, 0)}`} flush>
            <div className="nf-list">
              {d.candidates.map((c, i) => (
                <div key={c.opponent_id} className="nf-row">
                  <div className="nf-head">
                    <span className="nf-rank tabular">#{i + 1}</span>
                    <FighterLink id={c.opponent_id} name={c.name} />
                    <span className="tiny muted">{[c.division, c.rank ? `#${c.rank}` : null, c.ufc_record].filter(Boolean).join(" · ")}</span>
                    <span className="nf-p strong tabular">{pct(c.p, 1)}</span>
                  </div>
                  <div className="nf-bar"><span style={{ width: `${Math.min(100, (c.p / Math.max(d.candidates[0].p, 0.0001)) * 100)}%` }} /></div>
                  {c.summary && <p className="small" style={{ margin: "6px 0 0" }}>{c.summary}</p>}
                  {(c.factors_for?.length || c.factors_against?.length) ? (
                    <ul className="nf-factors small">
                      {(c.factors_for ?? []).map((f) => <li key={f.label} className="up">▲ <strong>{f.label}</strong>: {f.detail}</li>)}
                      {(c.factors_against ?? []).map((f) => <li key={f.label} className="down">▼ <strong>{f.label}</strong>: {f.detail}</li>)}
                    </ul>
                  ) : null}
                </div>
              ))}
            </div>
          </Card>
          {d.evaluation && (
            <p className="tiny muted" style={{ margin: 0 }}>
              Tested on {d.evaluation.n.toLocaleString()} past fights {d.evaluation.horizon_days} days before the announcement: #1 pick right {pct(d.evaluation.top1, 0)},
              top 3 {pct(d.evaluation.top3, 0)}, top 5 {pct(d.evaluation.top5, 0)}. {d.disclaimer}
            </p>
          )}
        </div>
      )}
      <p className="small" style={{ marginTop: 16 }}>
        <FighterLink id={d.fighter.fighter_id} name={`${d.fighter.name} stats & record`} /> · <Link to="/next-fight">Other fighters</Link>
      </p>
    </>
  );
}
