/** Fight-by-fight picks (winner, method, round) for an event's announced card. */
import { useEffect, useRef } from "react";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { BoutPick, FightPicksResponse } from "../api/types";
import { date, num, pct } from "../lib/format";
import { Card, FighterLink } from "./Common";
import { IconAlert } from "./Icons";
import { SkeletonCard } from "./States";

function Accuracy({ ev }: { ev: NonNullable<FightPicksResponse["evaluation"]> }) {
  if (!ev.available) return null;
  return (
    <div className="picks-acc">
      <div>
        <span className="picks-acc-num">{pct(ev.winner_accuracy, 0)}</span>
        <span className="picks-acc-lbl">winner picked correctly</span>
        <span className="picks-acc-sub">picking the higher-Elo fighter: {pct(ev.elo_winner_accuracy, 0)}</span>
      </div>
      <div>
        <span className="picks-acc-num">{pct(ev.method_accuracy_given_winner, 0)}</span>
        <span className="picks-acc-lbl">method right (KO / sub / decision)</span>
        <span className="picks-acc-sub">when the winner was right; {pct(ev.share_decisions, 0)} of fights go to decision</span>
      </div>
      <div>
        <span className="picks-acc-num">{pct(ev.exact_outcome_accuracy, 0)}</span>
        <span className="picks-acc-lbl">exact winner + method</span>
        <span className="picks-acc-sub">out of six possible outcomes</span>
      </div>
      <div>
        <span className="picks-acc-num">{pct(ev.round_accuracy_finishes ?? null, 0)}</span>
        <span className="picks-acc-lbl">round right, for fights that ended early</span>
        <span className="picks-acc-sub">tested on {num(ev.n_bouts)} past fights ({ev.years?.[0]}–{ev.years?.[1]})</span>
      </div>
    </div>
  );
}

function sideNote(f: BoutPick["fighter1"]) {
  if (f.ufc_fights) return `Elo ${num(f.elo)}`;
  return f.pre_ufc ? `UFC debut · ${f.pre_ufc.record} before the UFC` : "UFC debut";
}

function BoutRow({ b }: { b: BoutPick }) {
  const pa = b.p_fighter1_wins;
  const aWins = pa >= 0.5;
  const meta = [b.weight_class, b.is_main_event ? "Main event" : null, b.title_fight ? "Title fight" : null,
    `${b.scheduled_rounds} rounds`].filter(Boolean).join(" · ");
  const call = `${b.pick.winner} by ${b.pick.method}${b.pick.round ? ` in round ${b.pick.round.round}` : ""}`;
  const rounds = Object.entries(b.finish_by_round);
  return (
    <div className="pick-row">
      <div className="pick-meta">{meta}</div>
      <div className="pick-fighters">
        <div className={`pick-name${aWins ? " win" : ""}`}>
          <FighterLink id={b.fighter1.fighter_id} name={b.fighter1.name} />
          <span className="tiny muted">{sideNote(b.fighter1)}</span>
        </div>
        <div className="pick-bar" aria-label={`${b.fighter1.name} ${pct(pa, 0)}, ${b.fighter2.name} ${pct(1 - pa, 0)}`}>
          <span className="pick-pct">{pct(pa, 0)}</span>
          <span className="pick-track">
            <span className={`pick-fill a${aWins ? " lead" : ""}`} style={{ width: `${pa * 100}%` }} />
            <span className={`pick-fill b${!aWins ? " lead" : ""}`} style={{ width: `${(1 - pa) * 100}%` }} />
          </span>
          <span className="pick-pct">{pct(1 - pa, 0)}</span>
        </div>
        <div className={`pick-name right${!aWins ? " win" : ""}`}>
          <FighterLink id={b.fighter2.fighter_id} name={b.fighter2.name} />
          <span className="tiny muted">{sideNote(b.fighter2)}</span>
        </div>
      </div>
      <div className="pick-call">
        <span className="pick-label">Pick</span> <strong>{call}</strong>
        <span className="small secondary"> · {pct(b.pick.p_win, 0)} to win · {pct(b.pick.p_method, 0)} by {b.pick.method.toLowerCase()}
          {b.pick.round ? ` · round ${b.pick.round.round} is ${pct(b.pick.round.p_given_method, 0)} likely if it ends that way` : ""}</span>
      </div>
      <div className="pick-split small secondary">
        How it ends: Decision <strong>{pct(b.p_decision, 0)}</strong> · KO/TKO <strong>{pct(b.p_ko, 0)}</strong> · Submission{" "}
        <strong>{pct(b.p_sub, 0)}</strong>
        {rounds.length > 0 && (
          <> · Finished in {rounds.map(([r, p], i) => <span key={r}>{i ? ", " : ""}R{r} {pct(p, 0)}</span>)}</>
        )}
      </div>
      {b.debut.length > 0 && (
        <div className="tiny muted">{b.debut.join(" and ")} {b.debut.length > 1 ? "have" : "has"} no UFC fights yet - this pick relies on
          {[b.fighter1, b.fighter2].some((f) => !f.ufc_fights && f.pre_ufc) ? " the pre-UFC record and very little else." : " very little data."}</div>
      )}
    </div>
  );
}

export function FightPicks({ eventId, autoScroll = false }: { eventId: string; autoScroll?: boolean }) {
  const st = useApi((s) => api.fightPicks(eventId, s), [eventId]);
  const ref = useRef<HTMLDivElement>(null);
  const scrolled = useRef(false);
  const ready = !!st.data?.available && !!st.data.bouts?.length;
  useEffect(() => {
    if (autoScroll && ready && !scrolled.current && ref.current) {
      scrolled.current = true;
      ref.current.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [autoScroll, ready]);
  if (st.loading && !st.data) return <SkeletonCard height={240} />;
  const d = st.data;
  if (st.error || !d || !d.available || !d.bouts?.length) return null;   // no card announced: nothing to show
  return (
    <div ref={ref} id="fight-picks" style={{ scrollMarginTop: 80 }}>
    <Card title="Fight-by-fight picks" sub={`${d.bouts.length} announced bouts · winner, method and round for every fight`}>
      <div className="alert alert-warning" role="note" style={{ marginBottom: 14 }}>
        <IconAlert />
        <div className="alert-body">
          <div className="alert-title">Just predictions - not accurate enough to bet on</div>
          {d.disclaimer}
        </div>
      </div>
      {d.evaluation && <Accuracy ev={d.evaluation} />}
      <div className="pick-list">
        {d.bouts.map((b) => <BoutRow key={`${b.bout_order}-${b.fighter1.name}`} b={b} />)}
      </div>
      <p className="tiny muted" style={{ margin: "10px 0 0" }}>
        {d.method} Model trained {d.model ? date(d.model.trained_at) : "—"} on {num(d.model?.n_bouts)} UFC bouts; updated every day.
      </p>
    </Card>
    </div>
  );
}
