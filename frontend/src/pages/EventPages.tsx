/**
 * One page per event (/predictions/<slug>) and per announced fight (/fights/<slug>), plus the About page.
 *
 * The headline, intro and FAQ text come from data/pages/... written by ufcpredictor/seo.py, which also prerenders
 * the same text into each page's HTML for search engines - so what crawlers read and what visitors see match.
 */
import { useEffect, useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { BonusBout, BonusSection, RoundHistory, EventPage as EventPageData, FaqItem } from "../api/types";
import { Card, PageHeader } from "../components/Common";
import { ErrorPanel } from "../components/ErrorPanel";
import { BoutRow, VariantToggle, pairKey } from "../components/FightPicks";
import { SkeletonCard } from "../components/States";
import { date, pct } from "../lib/format";
import { setPageMeta } from "../lib/pageMeta";
import { Countdown } from "../components/Countdown";
import { AddEventToCalendar } from "../components/AddToCalendar";
import { ModelName } from "../components/ModelName";
import { PickMark, summaryText } from "../components/ResultMarks";
import { DreamFightList } from "../components/DreamFightList";
import { PickGame } from "../components/PickGame";
import { NotFound } from "./NotFound";
import { Predictor } from "./Predictor";

function Faq({ items }: { items: FaqItem[] }) {
  if (!items.length) return null;
  return (
    <Card title="Frequently asked questions">
      <div className="faq">
        {items.map((f) => (
          <div key={f.q} className="faq-item">
            <h3>{f.q}</h3>
            <p>{f.a}</p>
          </div>
        ))}
      </div>
    </Card>
  );
}

function OtherEvents({ items }: { items: { slug: string; name: string; date: string | null }[] }) {
  if (!items.length) return null;
  return (
    <Card title="Other upcoming UFC predictions">
      <ul className="link-list">
        {items.map((o) => (
          <li key={o.slug}>
            <Link to={`/predictions/${o.slug}`}>{o.name}</Link> <span className="muted small">{o.date ? date(o.date) : "date TBD"}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

const METHOD_NAMES: Record<string, string> = {
  DEC_U: "Unanimous decision", DEC_S: "Split decision", DEC_M: "Majority decision", SUB: "Submission",
};

function Recap({ p }: { p: EventPageData }) {
  const winners = (p.results ?? []).filter((r) => r.result_text);
  const ups = p.upsets ?? [];
  const nx = p.next ?? [];
  if (!winners.length) return null;
  return (
    <>
      <Card title={`${p.short_name} results: every winner`} sub="Main event first">
        <ul className="recap-list">
          {winners.map((r) => (
            <li key={r.fight}>
              {r.result_text}
              {r.main && <span className="badge badge-accent" style={{ marginLeft: 8 }}>Main event</span>}
              {r.title && r.weight_class && <span className="muted small"> · {r.weight_class} title</span>}
            </li>
          ))}
        </ul>
      </Card>
      {(ups.length > 0 || nx.length > 0) && (
        <div className="grid-2">
          {ups.length > 0 && (
            <Card title="Biggest upsets of the night" sub="By the model's pre-fight numbers">
              <ul className="link-list small">{ups.map((u) => <li key={u.fight}>{u.text}</li>)}</ul>
            </Card>
          )}
          {nx.length > 0 && (
            <Card title="What's next for the winners" sub="MatchCast's next-opponent forecasts">
              <ul className="link-list small">{nx.map((n) => <li key={n.path}><Link to={n.path}>Who will {n.name} fight next?</Link></li>)}</ul>
            </Card>
          )}
        </div>
      )}
    </>
  );
}

function Results({ p }: { p: EventPageData }) {
  const rows = p.results ?? [];
  const both = !!p.odds_version;
  const res = (r: (typeof rows)[number]) =>
    `${r.actual_winner ?? (r.actual_method ? "Draw" : "—")}${r.actual_method ? ` - ${METHOD_NAMES[r.actual_method] ?? r.actual_method}` : ""}`;
  return (
    <Card title={`${p.short_name} predictions vs results`}
      sub={both ? `The last picks before fight night, both versions. The published picks were the ${p.published_version === "stats" ? "stats-only" : "with-betting-odds"} ones.`
        : "The last pick made before fight night for every bout"} flush>
      {both && p.summary && (
        <div className="variant-summary">
          <div><span className="muted small">With betting odds{p.published_version === "market" ? " (published)" : ""}</span><strong>{summaryText(p.summary_with_odds)}</strong></div>
          <div><span className="muted small">Stats only{p.published_version === "stats" ? " (published)" : ""}</span><strong>{summaryText(p.summary_stats_only)}</strong></div>
        </div>
      )}
      <div className="table-scroll">
        <table className="table">
          <thead>
            {both
              ? <tr><th>Fight</th><th>Result</th><th>With betting odds</th><th>Stats only</th></tr>
              : <tr><th>Fight</th><th>Model pick</th><th>Result</th><th>Pick was</th></tr>}
          </thead>
          <tbody>
            {rows.map((r) => both ? (
              <tr key={r.fight}>
                <td>{r.fight}{r.main && <span className="muted tiny"> · main event</span>}</td>
                <td className="small">{res(r)}</td>
                {[r.with_odds, r.stats_only].map((x, i) => (
                  <td key={i}>
                    {x ? (
                      <>
                        <div>{x.pick} <span className="muted small">({pct(x.p_win, 0)}, {x.method})</span></div>
                        {x.outcome ? <PickMark outcome={x.outcome} methodHit={x.method_hit} /> : <span className="badge badge-outline">{r.outcome}</span>}
                        {i === 0 && r.line === false && <div className="tiny muted">no betting line - same as stats only</div>}
                      </>
                    ) : "—"}
                  </td>
                ))}
              </tr>
            ) : (
              <tr key={r.fight}>
                <td>{r.fight}{r.main && <span className="muted tiny"> · main event</span>}</td>
                <td>{r.pick} <span className="muted small">({pct(r.p_win, 0)}, {r.method})</span></td>
                <td>{res(r)}</td>
                <td>
                  {r.outcome === "correct" || r.outcome === "wrong" ? <PickMark outcome={r.outcome} methodHit={r.method_hit} /> : <span className="badge badge-outline">{r.outcome}</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!both && rows.length > 0 && (
        <p className="tiny muted" style={{ margin: "8px 16px 12px" }}>These picks came from the stats-only model: the version with betting odds started on Nov 17, 2026.</p>
      )}
    </Card>
  );
}

/** BonusCast: the fights most likely to earn Fight of the Night / Performance of the Night (same text as the
 * prerendered page, seo.py bonus_section). */
function BonusPicks({ b }: { b: BonusSection }) {
  return (
    <Card title="Bonus picks" sub="Fight of the Night and Performance of the Night chances - predictions, not betting advice">
      <p className="small" style={{ marginTop: 0 }}><ModelName kind="bonus" strong={false} /> {b.intro}</p>
      <div className="bonus-picks">
        <div>
          <h3>Fight of the Night</h3>
          <ul className="link-list small">{b.fotn.map((x) => <li key={x.fight}>{x.line}</li>)}</ul>
        </div>
        <div>
          <h3>Performance of the Night</h3>
          <ul className="link-list small">{b.potn.map((x) => <li key={x.fight}>{x.line}</li>)}</ul>
        </div>
      </div>
    </Card>
  );
}

/** Each fighter's UFC finishes by round (context; the round pick comes from the round model). */
function RoundHistoryCard({ rows, rounds }: { rows: RoundHistory[]; rounds: number }) {
  const n = Math.max(rounds, ...rows.flatMap((r) =>
    [...Object.values(r.won), ...Object.values(r.lost)].flatMap((d) => Object.keys(d).map(Number))));
  const cols = Array.from({ length: n }, (_, i) => String(i + 1));
  const lines: [string, (r: RoundHistory) => Record<string, number>][] = [
    ["Won by KO/TKO", (r) => r.won["KO/TKO"] ?? {}], ["Won by submission", (r) => r.won["SUB"] ?? {}],
    ["Stopped by KO/TKO", (r) => r.lost["KO/TKO"] ?? {}], ["Stopped by submission", (r) => r.lost["SUB"] ?? {}],
  ];
  return (
    <Card title="Finish history by round"
          sub="How each fighter's UFC fights have ended. About half of all UFC finishes come in round 1, so a fighter's few past finishes are context, not a forecast">
      {rows.map((r) => (
        <div key={r.name} className="table-wrap" style={{ marginBottom: 12 }}>
          <table className="small">
            <caption style={{ textAlign: "left", fontWeight: 600 }}>
              {r.name} <span className="muted">({r.fights} UFC fights; decisions: {r.dec_won} won, {r.dec_lost} lost)</span>
            </caption>
            <thead><tr><th scope="col"></th>{cols.map((c) => <th scope="col" key={c}>R{c}</th>)}</tr></thead>
            <tbody>
              {lines.map(([label, get]) => (
                <tr key={label}><th scope="row">{label}</th>
                  {cols.map((c) => <td key={c}>{get(r)[c] ?? 0}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </Card>
  );
}

function BonusChances({ b }: { b: BonusBout }) {
  return (
    <Card title="Bonus chances" sub="Fight of the Night and Performance of the Night - predictions, not betting advice">
      <p style={{ marginTop: 0 }}><ModelName kind="bonus" /> - {b.line}</p>
      {b.reasons.length > 0 && <ul className="link-list small">{b.reasons.map((r) => <li key={r}>{r}</li>)}</ul>}
    </Card>
  );
}

function EventExtras({ p }: { p: EventPageData }) {
  const changes = p.pick_changes ?? [];
  const dis = p.disagreements ?? [];
  const vf = p.vs_favourites;
  if (!changes.length && !(p.facts ?? []).length && !p.lock && !dis.length && !vf) return null;
  return (
    <>
      {vf && vf.n > 0 && (
        <Card title="Model vs the betting favourites" sub="Same fights - who the favourite was, never odds">
          <p style={{ margin: 0 }}>
            Model <strong>{vf.model}/{vf.n}</strong> · Favourites <strong>{vf.favourites}/{vf.n}</strong>
            {vf.disagreements.length > 0 && <> · When they disagreed, the model was right <strong>{vf.model_right_when_disagree} of {vf.disagreements.length}</strong></>}
          </p>
          {vf.disagreements.length > 0 && (
            <ul className="link-list small" style={{ marginTop: 8 }}>
              {vf.disagreements.map((d) => (
                <li key={d.fight}>{d.fight}: model picked {d.model_pick} - {d.model_right ? "✓ model right" : "✗ favourite right"}</li>
              ))}
            </ul>
          )}
        </Card>
      )}
      {dis.length > 0 && (
        <Card title="Where the model disagrees with the betting favourite"
          sub="Its boldest calls. Historically the favourite wins most of these - just predictions, not betting advice">
          <ul className="link-list small">
            {dis.map((d) => (
              <li key={d.fight}><strong>{d.fight}</strong>: model picks {d.model_pick} ({pct(d.p_win, 0)}) · favourite {d.favourite}</li>
            ))}
          </ul>
        </Card>
      )}
      {(p.facts ?? []).length > 0 && (
        <Card title="By the numbers" sub="Generated from the results">
          <ul className="link-list">{(p.facts ?? []).map((f) => <li key={f}>{f}</li>)}</ul>
        </Card>
      )}
      {changes.length > 0 && (
        <Card title="Pick changes" sub="Picks are recomputed every day; these changed since they were first published">
          <ul className="link-list small">
            {changes.map((c) => (
              <li key={c.fight}>
                <strong>{c.fight}</strong>: first {c.first_pick} ({pct(c.first_p, 0)}, {date(c.first_at)}) → now {c.last_pick} ({pct(c.last_p, 0)})
              </li>
            ))}
          </ul>
        </Card>
      )}
      {p.lock && (
        <p className="tiny muted" style={{ margin: 0 }}>
          Final picks frozen {p.lock.locked_at.replace("T", " ").replace("Z", " UTC")} · SHA-256 fingerprint of the {p.lock.n} picks:{" "}
          <code style={{ wordBreak: "break-all" }}>{p.lock.sha256}</code>
        </p>
      )}
    </>
  );
}

export function EventPage() {
  const { slug = "" } = useParams();
  const st = useApi((s) => api.eventPage(slug, s), [slug]);
  const p = st.data;
  useEffect(() => {
    if (p) setPageMeta(p.title, p.intro.length > 158 ? `${p.intro.slice(0, 155).replace(/\s+\S*$/, "")}...` : p.intro);
  }, [p]);
  const links = useMemo(() => {
    const out: Record<string, string> = {};
    for (const f of p?.fights ?? []) out[pairKey(f.fighter1_id, f.fighter2_id)] = f.slug;
    return out;
  }, [p]);
  if (st.loading && !p) return <SkeletonCard height={300} />;
  if (st.error?.type === "NotInSnapshot") return <NotFound />;
  if (st.error || !p) return st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : null;
  const header = (
    <PageHeader title={p.h1}>
      {p.intro}
    </PageHeader>
  );
  const crumbs = (
    <nav className="crumbs small" aria-label="Breadcrumb">
      <Link to="/predictions">UFC predictions</Link> › <span>{p.short_name}</span>
    </nav>
  );
  if (p.status === "past") {
    return (
      <>
        {crumbs}
        {header}
        <div className="stack">
          <Recap p={p} />
          <Results p={p} />
          <PickGame page={p} eventId={p.event_id} />
          <EventExtras p={p} />
          <Faq items={p.faq} />
          <p className="small"><Link to="/predictions">Upcoming UFC predictions</Link> · <Link to="/ufc-results">All UFC results</Link> · <Link to="/model">Model accuracy & live record</Link></p>
        </div>
      </>
    );
  }
  return (
    <>
      {crumbs}
      <Predictor key={slug} eventName={p.name} slug={slug} header={<>{header}{p.start && <div style={{ marginBottom: 16 }}><Countdown start={p.start} /></div>}<AddEventToCalendar cal={p.calendar} /></>} fightLinks={links}
        focus={window.location.hash === "#fight-picks"} />
      <div className="stack" style={{ marginTop: 16 }}>
        <PickGame page={p} eventId={p.event_id} />
        {p.bonuses && <BonusPicks b={p.bonuses} />}
        <EventExtras p={p} />
        <Faq items={p.faq} />
        <OtherEvents items={p.others ?? []} />
      </div>
    </>
  );
}

export function FightPage() {
  const { slug = "" } = useParams();
  const st = useApi((s) => api.fightPage(slug, s), [slug]);
  const p = st.data;
  useEffect(() => {
    if (p) setPageMeta(p.title, p.description);
  }, [p]);
  if (st.loading && !p) return <SkeletonCard height={300} />;
  if (st.error?.type === "NotInSnapshot") return <NotFound />;
  if (st.error || !p) return st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : null;
  const b = p.bout;
  const sim = `/simulator?a=${encodeURIComponent(b.fighter1.fighter_id ?? "")}&b=${encodeURIComponent(b.fighter2.fighter_id ?? "")}` +
    `&r=${b.scheduled_rounds >= 5 ? 5 : 3}`;
  return (
    <>
      <nav className="crumbs small" aria-label="Breadcrumb">
        <Link to="/predictions">UFC predictions</Link> › <Link to={p.event.path}>{p.event.short_name}</Link> ›{" "}
        <span>{b.fighter1.name} vs. {b.fighter2.name}</span>
      </nav>
      <PageHeader title={p.h1}>{p.intro}</PageHeader>
      <div className="stack">
        <Card title="Fight prediction" sub={`${p.event.name} · ${p.event.date ? date(p.event.date) : "date TBD"} · just a prediction, not betting advice`}>
          <VariantToggle show={!!b.stats_only} def={b.default_version ?? b.variant ?? "market"} />
          <div className="pick-list">
            <BoutRow b={b} defaultOpen />
          </div>
        </Card>
        {p.round_history && p.round_history.length > 0 && (
          <RoundHistoryCard rows={p.round_history} rounds={b.scheduled_rounds >= 5 ? 5 : 3} />
        )}
        {p.bonus && <BonusChances b={p.bonus} />}
        <Faq items={p.faq} />
        <Card title="More">
          <ul className="link-list">
            <li><Link to={p.event.path}>All {p.event.short_name} predictions</Link></li>
            {b.fighter1.fighter_id && <li><Link to={`/fighters/${b.fighter1.fighter_id}`}>{b.fighter1.name} stats & record</Link></li>}
            {b.fighter2.fighter_id && <li><Link to={`/fighters/${b.fighter2.fighter_id}`}>{b.fighter2.name} stats & record</Link></li>}
            {p.compare_path && <li><Link to={p.compare_path}>{b.fighter1.name} vs. {b.fighter2.name}: stats side by side</Link></li>}
            <li><Link to={sim}>Run this fight in the Fight Simulator</Link></li>
          </ul>
        </Card>
        <Card title="Embed this pick" sub="For blogs, forums and fan sites - free to use with the credit link">
          <pre className="embed-code">{`<iframe src="https://mmapredictor.net/embed/fights/${p.slug}" width="100%" height="170" style="border:0;max-width:520px" loading="lazy" title="${b.fighter1.name} vs. ${b.fighter2.name} prediction"></iframe>`}</pre>
        </Card>
      </div>
    </>
  );
}

export function About() {
  useEffect(() => {
    setPageMeta("About MMA Predictor: How the UFC Predictions Are Made | MMA Predictor",
      "Who runs MMA Predictor, how its UFC models work, where the data comes from, and how every pick is logged before fight night and scored afterwards.");
  }, []);
  return (
    <>
      <PageHeader title="About MMA Predictor">
        A free, independent hobby project by Jack Anderson that forecasts UFC events with statistical models. Not affiliated with the UFC.
      </PageHeader>
      <Card>
        <div className="legal">
          <section className="legal-section">
            <h2>What it does</h2>
            <p>
              MMA Predictor forecasts who will headline upcoming UFC events (often before the main event is announced), picks the winner,
              method and round of every announced fight, estimates each fighter's chances of becoming a champion, and lets you simulate
              a fight between any two fighters as they were in any year. Everything is rebuilt automatically every day from public data.
            </p>
          </section>
          <section className="legal-section">
            <h2>How the predictions are made</h2>
            <p>
              Fight picks come from a gradient-boosted decision-tree model blended with a logistic regression. It is trained on every UFC
              fight using only information available before each fight - career striking and grappling stats, Elo ratings, age, reach,
              activity, record before the UFC, home crowd and more - and tested on thousands of past fights it never saw. Headliner
              forecasts rank every plausible pairing for an event using rankings, recent results, booking patterns, media coverage and
              how likely the two fighters are to meet next.
            </p>
            <p>
              Fight picks come in two versions. The stats-only version never sees the odds of the fight it picks. One of its ratings does
              look at each fighter's earlier fights: who won, how one-sided they were and who was favoured going into them. The version
              with betting odds uses the same rating, plus who is favoured in the fight itself. The site never shows odds.
              The full details are on the <Link to="/model">Model Performance</Link> page.
            </p>
          </section>
          <section className="legal-section">
            <h2>The models</h2>
            <ul>
              <li><ModelName kind="fight" /> - fight picks: winner, method and round of every fight. Uses the stats and ratings described above.</li>
              <li><ModelName kind="headliner" /> - who will headline each UFC event. Also uses MatchCast's chance that two fighters meet next.</li>
              <li>
                <ModelName kind="matchcast" /> - each fighter's most likely next opponent. Uses how close two fighters are in ratings that count all
                of MMA, official rankings since 2013, and booking headlines (only the address and date of each article).
              </li>
              <li><ModelName kind="champions" /> - each fighter's chance of winning a UFC title. Uses record, age, official rankings since 2013 and a rating that counts all of MMA.</li>
              <li><ModelName kind="simulator" /> - any two fighters, as they were in any year. Uses no betting data.</li>
              <li><ModelName kind="bonus" /> - Fight of the Night and Performance of the Night chances for every fight</li>
            </ul>
            <p>Version numbers go up by 0.5 each time a model gets a real upgrade.</p>
          </section>
          <section className="legal-section">
            <h2>An honest track record</h2>
            <p>
              Every fight pick is logged before fight night and scored automatically afterwards, and misses stay on the record - see each
              past event's "predictions vs results" page and the live record on <Link to="/model">Model Performance</Link>. The model is
              often wrong: MMA is unpredictable, and these are estimates for information and entertainment, not betting advice.
            </p>
          </section>
          <section className="legal-section">
            <h2>Data</h2>
            <p>
              UFCStats, ESPN, Wikipedia, the World Bank, open datasets of past closing odds (Noah Bair) and official rankings (Kaggle), and
              headlines from MMA News and Sherdog - credits and licences are on <Link to="/sources">Data Sources</Link>.
            </p>
          </section>
          <section className="legal-section">
            <h2>Who runs it</h2>
            <p>
              MMA Predictor is built and run by Jack Anderson as an independent, non-commercial project. Questions, corrections or ideas:
              use the contact link at the bottom of every page.
            </p>
          </section>
        </div>
      </Card>
    </>
  );
}

/** One curated dream fight (/dream-fights/<slug>), simulated by the export with the Fight Simulator's model. */
export function DreamFightPage() {
  const { slug = "" } = useParams();
  const st = useApi((s) => api.dreamFight(slug, s), [slug]);
  const p = st.data;
  useEffect(() => {
    if (p) setPageMeta(p.title, `${p.intro.slice(0, 155).replace(/\s+\S*$/, "")}...`);
  }, [p]);
  if (st.loading && !p) return <SkeletonCard height={300} />;
  if (st.error?.type === "NotInSnapshot") return <NotFound />;
  if (st.error || !p) return st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : null;
  const s = p.summary;
  const pa = s.p_a;
  return (
    <>
      <nav className="crumbs small" aria-label="Breadcrumb">
        <Link to="/dream-fights">Dream fights</Link> › <span>{p.label}</span>
      </nav>
      <PageHeader title={p.h1}>{p.intro}</PageHeader>
      <div className="stack">
        <Card title="Simulated result" sub={`${p.division} · ${p.rounds} rounds · ${p.venue} · just for fun`}>
          <div className="pick-row">
            <div className="pick-fighters">
              <div className={`pick-name${pa >= 0.5 ? " win" : ""}`}>
                <Link className="flink" to={`/fighters/${p.a.id}`}>{p.a.name}</Link>
                <span className="tiny muted">{p.a.year}{p.a.record ? ` · UFC ${p.a.record}` : ""}</span>
              </div>
              <div className="pick-bar">
                <span className="pick-pct">{pct(pa, 0)}</span>
                <span className="pick-track">
                  <span className={`pick-fill a${pa >= 0.5 ? " lead" : ""}`} style={{ width: `${pa * 100}%` }} />
                  <span className={`pick-fill b${pa < 0.5 ? " lead" : ""}`} style={{ width: `${(1 - pa) * 100}%` }} />
                </span>
                <span className="pick-pct">{pct(1 - pa, 0)}</span>
              </div>
              <div className={`pick-name right${pa < 0.5 ? " win" : ""}`}>
                <Link className="flink" to={`/fighters/${p.b.id}`}>{p.b.name}</Link>
                <span className="tiny muted">{p.b.year}{p.b.record ? ` · UFC ${p.b.record}` : ""}</span>
              </div>
            </div>
            <div className="pick-call">
              <span className="pick-label">Sim says</span>{" "}
              <strong>{s.winner} by {s.winner_method}{s.winner_round ? ` in round ${s.winner_round}` : ""}</strong>
              <span className="small secondary"> · {pct(s.p_win, 0)} to win</span>
            </div>
            <div className="pick-split small secondary">
              How it ends: Decision <strong>{pct(s.p_decision, 0)}</strong> · KO/TKO <strong>{pct(s.p_ko, 0)}</strong> · Submission{" "}
              <strong>{pct(s.p_sub, 0)}</strong>
            </div>
          </div>
          <p style={{ margin: "12px 0 0" }}>
            <Link className="btn btn-primary btn-sm" to={p.simulator}>Change years, venue or rounds in the Fight Simulator</Link>
          </p>
        </Card>
        <Faq items={p.faq} />
        <DreamFightList exclude={p.slug} />
      </div>
    </>
  );
}

export function DreamFightsHub() {
  useEffect(() => {
    setPageMeta("UFC Dream Fights: Who Would Win? Simulated Superfights | MMA Predictor",
      "Prime McGregor vs Holloway, Khabib vs Makhachev, Jones vs Pereira and more - famous UFC dream fights simulated with each fighter as they were in their best years.");
  }, []);
  return (
    <>
      <PageHeader title="UFC dream fights: who would win?">
        Famous match-ups that never happened, simulated by the <Link to="/simulator">Fight Simulator</Link> with each fighter as they were at
        the end of a chosen year. Just for fun - not predictions of real fights.
      </PageHeader>
      <DreamFightList title="Dream fights" />
    </>
  );
}

/** Hub of past "predictions vs results" pages (shown on /predictions). */
export function PastPredictions() {
  const st = useApi((s) => api.eventPages(s), []);
  const past = st.data?.past ?? [];
  if (!past.length) return null;
  return (
    <Card title="Past predictions vs results">
      <ul className="link-list">
        {past.slice(0, 12).map((p) => (
          <li key={p.slug}>
            <Link to={`/predictions/${p.slug}`}>{p.name}</Link>{" "}
            <span className="muted small">
              {p.date ? date(p.date) : ""}
              {p.summary.scored ? ` · ${p.summary.winner_hits}/${p.summary.scored} winners` : " · results pending"}
            </span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

