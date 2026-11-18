import { Link } from "react-router-dom";
/** Live track record: headliner calls made before announcements ("Called it") and scored fight picks. */
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { CalledIt, LivePick, PickSummary } from "../api/types";
import { date, num, pct } from "../lib/format";
import { Badge } from "./Badges";
import { Card, DefinitionsBlock } from "./Common";
import { EmptyState, SkeletonCard } from "./States";

const mark = (hit: number | null | undefined) =>
  hit === null || hit === undefined ? <span className="muted">—</span> : hit ? <span className="hit">✓</span> : <span className="miss">✗</span>;

function pickText(p: LivePick | null) {
  if (!p) return "—";
  return `${p.winner} by ${p.method}${p.round ? `, round ${p.round}` : ""}`;
}

function SummaryTiles({ all, main, pending }: { all: PickSummary; main: PickSummary; pending: number }) {
  return (
    <div className="picks-acc">
      <div>
        <span className="picks-acc-num">{all.n ? `${all.winner_hits}/${all.n}` : "—"}</span>
        <span className="picks-acc-lbl">winners picked correctly{all.n ? ` (${pct(all.winner_rate, 0)})` : ""}</span>
        <span className="picks-acc-sub">every scored bout since live tracking started</span>
      </div>
      <div>
        <span className="picks-acc-num">{all.n ? `${all.method_hits}/${all.n}` : "—"}</span>
        <span className="picks-acc-lbl">winner and method right{all.n ? ` (${pct(all.method_rate, 0)})` : ""}</span>
        <span className="picks-acc-sub">KO/TKO, submission or decision</span>
      </div>
      <div>
        <span className="picks-acc-num">{all.n ? num(all.round_hits) : "—"}</span>
        <span className="picks-acc-lbl">finishes called to the exact round</span>
        <span className="picks-acc-sub">winner, method and round all right</span>
      </div>
      <div>
        <span className="picks-acc-num">{main.n ? `${main.winner_hits}/${main.n}` : "—"}</span>
        <span className="picks-acc-lbl">main-event winners right</span>
        <span className="picks-acc-sub">{pending ? `${pending} upcoming event${pending === 1 ? "" : "s"} waiting to be scored` : "headliners only"}</span>
      </div>
    </div>
  );
}

function CalledRow({ c }: { c: CalledIt }) {
  const p = c.last_pick;
  return (
    <div className={`called-row${c.perfect_call ? " perfect" : ""}`}>
      <div className="called-head">
        <div>
          <div className="called-event">{c.event_name} <span className="muted small">· {date(c.event_date)}</span></div>
          <div className="called-main">{c.main_event}</div>
        </div>
        <div className="row" style={{ gap: 6 }}>
          {c.perfect_call && <Badge tone="accent">{c.perfect_with_round ? "Perfect call + round" : "Perfect call"}</Badge>}
          <Badge tone={c.best_rank === 1 ? "good" : "outline"}>{c.best_rank === 1 ? "Headliner #1 pick" : `Headliner ranked #${c.best_rank}`}</Badge>
        </div>
      </div>
      <div className="small secondary">
        Called on <strong>{date(c.called_on)}</strong> - <strong>{num(c.days_before_event)} days</strong> before fight night, before the main
        event was announced{c.probability !== null ? ` (${pct(c.probability, 1)} for this exact pairing)` : ""}.
      </div>
      <div className="small">
        Fight pick: <strong>{pickText(p)}</strong>
        {p && p.status === "scored" && (
          <> · winner {mark(p.winner_hit)} · method {mark(p.method_hit)}{p.round ? <> · round {mark(p.round_hit)}</> : null}
            <span className="muted"> (actual: {p.actual_method}{p.actual_method !== "Decision" && p.actual_round ? `, round ${p.actual_round}` : ""})</span></>
        )}
        {p && p.status === null && <span className="muted"> · fight not yet scored</span>}
        {!p && <span className="muted"> · no fight pick was logged for this bout</span>}
      </div>
    </div>
  );
}

export function LiveRecord() {
  const st = useApi((s) => api.liveRecord(s), []);
  if (st.loading && !st.data) return <SkeletonCard height={200} />;
  const d = st.data;
  if (st.error || !d) return null;
  const fp = d.fight_picks;
  return (
    <Card title="Live track record - called it" sub="Real predictions made before the events, scored after them. No backtests here.">
      <p className="small secondary" style={{ marginTop: 0 }}>{d.disclaimer}</p>
      <div className="eyebrow" style={{ margin: "6px 0 8px" }}>Headliners called before they were announced</div>
      {d.called_it.length === 0 ? (
        <EmptyState title="No headliner called yet">
          Every upcoming event gets a logged headliner prediction each day until its main event is announced. Hits show up here
          automatically - with the fighters, how many days early it was, and what the fight pick said about the result.
        </EmptyState>
      ) : (
        <>
          <div className="small secondary" style={{ marginBottom: 8 }}>
            <strong>{d.called_it.filter((c) => c.best_rank === 1).length}</strong> headliner{d.called_it.filter((c) => c.best_rank === 1).length === 1 ? "" : "s"} called
            as the #1 pick · <strong>{d.perfect_calls}</strong> perfect call{d.perfect_calls === 1 ? "" : "s"} (headliner + winner + method)
          </div>
          <div className="called-list">{d.called_it.map((c) => <CalledRow key={`${c.event_name}-${c.event_date}`} c={c} />)}</div>
        </>
      )}
      <div className="eyebrow" style={{ margin: "18px 0 8px" }}>Next fights called 60+ days before they were announced (MatchCast)</div>
      {(d.nextfight_calls ?? []).length === 0 ? (
        <div className="small muted">
          MatchCast logs every fighter's most likely next opponent each day. When a bout is announced that it had as the #1 pick at least 60 days
          earlier, it shows up here. <Link to="/next-fight">See the current predictions ›</Link>
        </div>
      ) : (
        <ul className="link-list small">
          {(d.nextfight_calls ?? []).map((c) => (
            <li key={`${c.fighter_id}-${c.opponent_id}-${c.announced_at}`}>
              <strong>{c.fighter} vs. {c.opponent}</strong> - called {c.days_early} days before it was announced
              {c.event ? ` (${c.event})` : ""} · predicted {c.predicted_at.slice(0, 10)}, {pct(c.p, 0)} at the time
            </li>
          ))}
        </ul>
      )}
      <div className="eyebrow" style={{ margin: "18px 0 8px" }}>Fight picks - live results</div>
      <SummaryTiles all={fp.all} main={fp.main_events} pending={fp.pending_events} />
      {fp.recent_events.length === 0 ? (
        <div className="small muted">No finished events scored yet - picks are logged daily and scored the day after each event.</div>
      ) : (
        fp.recent_events.map((e) => (
          <details key={e.event_name} className="disclosure">
            <summary>
              <strong>{e.event_name}</strong> <span className="muted small">· {date(e.event_date)} · winners {e.summary.winner_hits}/{e.summary.n} ·
                method {e.summary.method_hits}/{e.summary.n}</span>
            </summary>
            <table className="table compact" style={{ marginTop: 8 }}>
              <thead><tr><th>Bout</th><th>Pick</th><th>Winner</th><th>Method</th><th>Round</th></tr></thead>
              <tbody>
                {e.bouts.map((b) => (
                  <tr key={`${b.fighter1}-${b.fighter2}`}>
                    <td>{b.fighter1} vs {b.fighter2}</td>
                    <td>{pickText(b)}</td>
                    <td>{mark(b.winner_hit)}</td>
                    <td>{mark(b.method_hit)}</td>
                    <td>{b.round ? mark(b.round_hit) : <span className="muted">dec.</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        ))
      )}
      <DefinitionsBlock defs={d.definitions} />
    </Card>
  );
}
