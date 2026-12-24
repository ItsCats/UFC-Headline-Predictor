/** Fight-by-fight picks (winner, method, round) for an event's announced card. */
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { BoutPick, Factor, FightPicksResponse, VersionState } from "../api/types";
import { date, num, pct } from "../lib/format";
import { applyVariant, shownVariant, usePickVariant, type PickVariant } from "../lib/pickVariant";
import { factorPoints, tierOf } from "../lib/tiers";
import { Card, FighterLink, Segmented } from "./Common";
import { ImpactBar } from "./ProbBar";
import { IconAlert } from "./Icons";
import { SkeletonCard } from "./States";
import { ModelName } from "./ModelName";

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

function FactorList({ title, items, direction, max, pWin }: {
  title: string; items: Factor[]; direction: "up" | "down"; max: number; pWin: number;
}) {
  return (
    <div>
      <h3 className="row" style={{ gap: 6, margin: "0 0 6px", fontSize: 13 }}>
        <span aria-hidden="true" style={{ color: direction === "up" ? "var(--up)" : "var(--down)" }}>{direction === "up" ? "▲" : "▼"}</span>
        {title}
      </h3>
      {items.length === 0 ? <div className="small muted">Nothing notable.</div> : items.map((f) => (
        <div key={f.label} className="factor">
          <div className="f-text">
            <div className="f-label">
              {f.label}{" "}
              <span className="tiny muted tabular" title="Approximate change in the pick's win chance from this factor">
                {factorPoints(f.impact, pWin) >= 0 ? "+" : ""}{factorPoints(f.impact, pWin)} pts
              </span>
            </div>
            <div className="f-detail">{f.detail}</div>
          </div>
          <ImpactBar impact={f.impact} max={max} direction={direction} />
        </div>
      ))}
    </div>
  );
}

function WhyPick({ b }: { b: BoutPick }) {
  const w = b.why;
  if (!w) return null;
  const loser = b.pick.winner === b.fighter1.name ? b.fighter2.name : b.fighter1.name;
  const max = Math.max(0.0001, ...[...w.factors_for, ...w.factors_against].map((f) => Math.abs(f.impact)));
  return (
    <div className="pick-why">
      <p className="small" style={{ margin: "0 0 10px" }}>{w.summary}</p>
      <div className="pick-why-grid">
        <FactorList title={`Favours ${b.pick.winner}`} items={w.factors_for} direction="up" max={max} pWin={b.pick.p_win} />
        <FactorList title={`Favours ${loser}`} items={w.factors_against} direction="down" max={max} pWin={b.pick.p_win} />
      </div>
      <p className="tiny muted" style={{ margin: "8px 0 0" }}>
        Bars and points show how strongly each factor moved this pick (approximate percentage points of win chance), measured
        from the model itself (SHAP values). Factors combine - a big edge in one can be outweighed by several smaller ones.
      </p>
    </div>
  );
}

/** "With betting odds" / "Stats only" switch for KnockoutCast's picks. ``def`` = the version the site publishes. */
export function VariantToggle({ show = true, def, live }: { show?: boolean; def: PickVariant; live?: VersionState["live"] }) {
  const [choice, setV] = usePickVariant();
  if (!show) return null;
  const v = choice ?? def;
  const other: PickVariant = def === "stats" ? "market" : "stats";
  const nm = { stats: "stats only", market: "with betting odds" };
  return (
    <div className="row variant-toggle" style={{ gap: 8, flexWrap: "wrap" }}>
      <Segmented label="Which KnockoutCast picks to show" value={v} onChange={setV}
        options={[{ key: "market", label: "With betting odds" }, { key: "stats", label: "Stats only" }]} />
      <span className="tiny muted">
        {v === "market"
          ? "Uses the same stats and ratings, plus who the betting favourite is (when a line exists). No odds shown, not betting advice."
          : "Never sees the odds of the fight it picks. One of its ratings looks at who was favoured in each fighter's earlier fights."}
        {live && live.n > 0 && (
          <> Default: <strong>{nm[def]}</strong>, {live[def].winner_hits} of {live.n} winners right live ({nm[other]}: {live[other].winner_hits}). It
            switches by itself if the other version takes the lead.</>
        )}
      </span>
    </div>
  );
}

/** Key of a bout's own page in `fightLinks`: the two fighter ids, sorted. */
export const pairKey = (a: string | null | undefined, b: string | null | undefined) => [a ?? "", b ?? ""].sort().join("|");

export function BoutRow({ b: raw, defaultOpen = false, page }: { b: BoutPick; defaultOpen?: boolean; page?: string }) {
  const [choice] = usePickVariant();
  const b = applyVariant(raw, choice);
  const variant = shownVariant(raw, choice);
  const [open, setOpen] = useState(defaultOpen);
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
        <span className="pick-label">Pick</span> <strong>{call}</strong>{" "}
        {tierOf(b.pick.p_win) && (
          <Link to="/model#confidence" className={`badge tier-badge tier-${tierOf(b.pick.p_win)!.toLowerCase().replace(/[^a-z]/g, "")}`}
            title="Confidence label - see how often each label is right">
            {tierOf(b.pick.p_win)}
          </Link>
        )}
        <span className="small secondary"> · {pct(b.pick.p_win, 0)} to win · {pct(b.pick.p_method, 0)} by {b.pick.method.toLowerCase()}
          {b.pick.round ? ` · round ${b.pick.round.round} is ${pct(b.pick.round.p_given_method, 0)} likely if it ends that way` : ""}</span>
      </div>
      {variant === "market" && raw.market && (
        <div className="tiny muted">
          {raw.market.available && raw.market.favourite
            ? `Betting favourite: ${raw.market.favourite}${b.variant === "market" ? "" : " (not used for this pick)"}`
            : "No betting line yet - this is the stats-only pick until one is posted."}
        </div>
      )}
      <div className="pick-split small secondary">
        How it ends: Decision <strong>{pct(b.p_decision, 0)}</strong> · KO/TKO <strong>{pct(b.p_ko, 0)}</strong> · Submission{" "}
        <strong>{pct(b.p_sub, 0)}</strong>
        {rounds.length > 0 && (
          <> · Finished in {rounds.map(([r, p], i) => <span key={r}>{i ? ", " : ""}R{r} {pct(p, 0)}</span>)}</>
        )}
      </div>
      {b.why && (
        <button type="button" className="link-btn small" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          {open ? "Hide the reasons ▴" : `Why ${b.pick.winner}? ▾`}
        </button>
      )}
      {open && <WhyPick b={b} />}
      {page && (
        <Link className="small strong" to={page}>
          {b.fighter1.name} vs. {b.fighter2.name} prediction ›
        </Link>
      )}
      {b.debut.length > 0 && (
        <div className="tiny muted">{b.debut.join(" and ")} {b.debut.length > 1 ? "have" : "has"} no UFC fights yet - this pick relies on
          {[b.fighter1, b.fighter2].some((f) => !f.ufc_fights && f.pre_ufc) ? " the pre-UFC record and very little else." : " very little data."}</div>
      )}
    </div>
  );
}

export function FightPicks({ eventId, autoScroll = false, fightLinks }: {
  eventId: string; autoScroll?: boolean; fightLinks?: Record<string, string>;
}) {
  const st = useApi((s) => api.fightPicks(eventId, s), [eventId]);
  const [choice] = usePickVariant();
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
  const def: PickVariant = d.variants?.default ?? "market";
  const variant = choice ?? def;
  return (
    <div ref={ref} id="fight-picks" style={{ scrollMarginTop: 80 }}>
    <Card title="Fight-by-fight picks" sub={`${d.bouts.length} announced bouts · winner, method and round for every fight`}>
      <div className="alert alert-warning" role="note" style={{ marginBottom: 14 }}>
        <IconAlert />
        <div className="alert-body">
          <div className="alert-title">Just predictions - not accurate enough to bet on</div>
          {d.disclaimer}
          <div className="tiny" style={{ marginTop: 6 }}>
            Not betting advice. If you gamble, only where legal and if you are of age; problem gambling help: 1-800-GAMBLER. See the{" "}
            <Link to="/terms">Terms</Link>.
          </div>
        </div>
      </div>
      <VariantToggle show={!!d.bouts?.some((x) => x.stats_only)} def={def} live={d.variants?.live} />
      {(variant === "market" && d.evaluation_market ? d.evaluation_market : d.evaluation) && (
        <Accuracy ev={(variant === "market" && d.evaluation_market ? d.evaluation_market : d.evaluation)!} />
      )}
      <div className="pick-list">
        {d.bouts.map((b) => {
          const slug = fightLinks?.[pairKey(b.fighter1.fighter_id, b.fighter2.fighter_id)];
          return <BoutRow key={`${b.bout_order}-${b.fighter1.name}`} b={b} page={slug ? `/fights/${slug}` : undefined} />;
        })}
      </div>
      <p className="tiny muted" style={{ margin: "10px 0 0" }}>
        Picks by {d.variants ? <strong>{variant === "stats" ? d.variants.stats_name : d.variants.market_name}</strong> : <ModelName kind="fight" />}. {d.method} Trained {d.model ? date(d.model.trained_at) : "—"} on {num(d.model?.n_bouts)} UFC bouts; updated every day.
      </p>
    </Card>
    </div>
  );
}
