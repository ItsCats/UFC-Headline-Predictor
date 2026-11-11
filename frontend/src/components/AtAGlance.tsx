/** Model Performance: the headline numbers of every model at a glance (headliners, fight picks, Future Champions). */
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { ModelPerformanceResponse } from "../api/types";
import { num, pct } from "../lib/format";
import { Card } from "./Common";

type Row = { label: string; top1: number | null | undefined; top5: number | null | undefined; n?: number | null; strong?: boolean; note?: string };

function HeadlinerBlock({ d }: { d: ModelPerformanceResponse }) {
  const h = d.primary_horizon ?? 60;
  const sel = d.selected_model;
  const all = d.comparison.find((r) => r.model === sel);
  const et = (t: string, m?: string | null) => d.by_event_type.find((r) => r.event_type === t && r.model === (m ?? sel));
  const ann = (a: boolean) => (d.by_announcement ?? []).find((r) => r.event_type === "all" && r.announced === a && r.horizon_days === h);
  const numbered = et("numbered", d.numbered_model ?? sel);
  const fn = et("fight_night");
  const pub = ann(true);
  const hidden = ann(false);
  const rows: Row[] = [
    { label: "All events", top1: all?.top1, top5: all?.top5, n: all?.n_events, strong: true },
    { label: "Numbered (PPV) events", top1: numbered?.top1, top5: numbered?.top5, n: numbered?.n_events, strong: true },
    { label: "Fight Nights", top1: fn?.top1, top5: fn?.top5, n: fn?.n_events },
    { label: "Booking already public", top1: pub?.top1, top5: pub?.top5, n: pub?.n_events, note: "rankings list the pairing or the event article names it" },
    { label: "Not yet public anywhere", top1: hidden?.top1, top5: hidden?.top5, n: hidden?.n_events, note: "the hardest case - what the live track record scores" },
  ];
  return (
    <div className="glance-block">
      <h3>Headliner predictions</h3>
      <div className="tiny muted">Backtest, {h} days before each event · ~1,200 possible pairings per event</div>
      <div className="glance-scroll"><table className="table glance-table">
        <thead>
          <tr><th /><th className="num">#1 pick right</th><th className="num">In top 5</th></tr>
        </thead>
        <tbody>
          {rows.filter((r) => r.top1 !== undefined && r.top1 !== null).map((r) => (
            <tr key={r.label} title={r.n ? `${num(r.n)} events` : undefined}>
              <td>
                <span className={r.strong ? "strong" : undefined}>{r.label}</span>
                {r.note && <div className="tiny muted">{r.note}</div>}
              </td>
              <td className={`num tabular${r.strong ? " strong accent" : ""}`}>{pct(r.top1, 1)}</td>
              <td className="num tabular">{pct(r.top5, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
    </div>
  );
}

function FightPicksBlock({ d }: { d: ModelPerformanceResponse }) {
  const f = d.fight_picks;
  if (!f) return null;
  const items: [string, string, string | undefined][] = [
    ["Winner picked correctly", pct(f.winner_accuracy, 1), `higher-Elo fighter: ${pct(f.elo_winner_accuracy, 1)}`],
    ["Method right (KO / sub / decision)", pct(f.method_accuracy_given_winner, 1), "when the winner was right"],
    ["Exact winner + method", pct(f.exact_outcome_accuracy, 1), "out of six possible outcomes"],
    ["Round right", pct(f.round_accuracy_finishes, 1), "for fights that ended early"],
  ];
  if (f.debut_winner_accuracy !== undefined && f.debut_winner_accuracy !== null) {
    items.push(["Winner, fights with a UFC debutant", pct(f.debut_winner_accuracy, 1), `${num(f.debut_bouts)} fights`]);
  }
  return (
    <div className="glance-block">
      <h3>Fight-by-fight picks</h3>
      <div className="tiny muted">Backtest on {num(f.n_bouts)} UFC fights, {f.years?.[0]}–{f.years?.[1]}</div>
      <dl className="glance-list">
        {items.map(([k, v, note]) => (
          <div key={k}>
            <dt>{k}{note && <span className="tiny muted"> · {note}</span>}</dt>
            <dd className="tabular strong">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function ChampionsBlock() {
  const st = useApi((s) => api.championForecast(s), []);
  const ev = (st.data as unknown as { evaluation?: { horizon_years: number; auc: number | null; top10_hit_rate: number | null; base_rate: number | null }[] } | null)?.evaluation;
  if (!ev?.length) return null;
  const pick = ev.filter((e) => [1, 3, 5, 10].includes(e.horizon_years));
  return (
    <div className="glance-block">
      <h3>Future Champions</h3>
      <div className="tiny muted">Backtest: forecasts made from past snapshots, checked against who really won a title</div>
      <div className="glance-scroll"><table className="table glance-table">
        <thead>
          <tr><th>Within</th><th className="num" title="Ranking quality: how well it ranks future champions above everyone else (0.5 = random, 1 = perfect)">AUC</th><th className="num">Top-10 hits</th></tr>
        </thead>
        <tbody>
          {pick.map((e) => (
            <tr key={e.horizon_years} title={`Base rate: ${pct(e.base_rate, 1)} of fighters won a title within ${e.horizon_years} year(s)`}>
              <td className="strong">{e.horizon_years} year{e.horizon_years > 1 ? "s" : ""}</td>
              <td className="num tabular strong accent">{e.auc !== null ? e.auc.toFixed(2) : "—"}</td>
              <td className="num tabular">{pct(e.top10_hit_rate, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
      <div className="tiny muted" style={{ marginTop: 6 }}>AUC: ranking quality (0.5 = random, 1 = perfect). Top-10 hits: share of the 10 highest forecasts that won a title within that time (a random fighter: about 1-4%).</div>
    </div>
  );
}

export function AtAGlance({ d }: { d: ModelPerformanceResponse }) {
  return (
    <Card className="card-feature" title="Accuracy at a glance" sub="Out-of-sample backtests: every prediction made using only data available at the time">
      <div className="glance-grid">
        <HeadlinerBlock d={d} />
        <FightPicksBlock d={d} />
        <ChampionsBlock />
      </div>
    </Card>
  );
}
