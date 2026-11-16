/** Evergreen lists from the site's own numbers: biggest upsets, most / least predictable fighters, all-time Elo. */
import { useEffect } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { PredictableFighter } from "../api/types";
import { Card, FighterLink, PageHeader } from "../components/Common";
import { ErrorPanel } from "../components/ErrorPanel";
import { SkeletonCard } from "../components/States";
import { date, num, pct } from "../lib/format";
import { setPageMeta } from "../lib/pageMeta";

const METHOD: Record<string, string> = { "KO/TKO": "KO/TKO", SUB: "Submission", DEC_U: "Unanimous decision", DEC_S: "Split decision", DEC_M: "Majority decision" };

export function UpsetsPage() {
  const st = useApi((s) => api.upsets(s), []);
  useEffect(() => setPageMeta("Biggest UFC Upsets Since 2015, by the Numbers | MMA Predictor",
    "The biggest UFC upsets since 2015 measured by a statistical model's pre-fight win chance for the eventual winner - who beat the longest odds by the stats."), []);
  return (
    <>
      <PageHeader title="Biggest UFC upsets since 2015, by the numbers">
        Every UFC fight since 2015 was predicted by a model trained only on earlier fights, so these are honest pre-fight numbers. The lower the
        winner's chance, the bigger the upset. Statistical probabilities, not betting odds.
      </PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={400} /> : (
        <Card flush>
          <div className="table-scroll">
            <table className="table">
              <thead><tr><th>#</th><th>Date</th><th>Fight</th><th className="num">Winner's chance</th><th>Method</th><th>Event</th></tr></thead>
              <tbody>
                {st.data.upsets.map((u, i) => (
                  <tr key={u.bout_id}>
                    <td className="tabular">{i + 1}</td>
                    <td className="tabular">{date(u.date)}</td>
                    <td><FighterLink id={u.winner_id} name={u.winner} /> beat <FighterLink id={u.loser_id} name={u.loser} />
                      {u.title && <span className="tiny muted"> · title fight</span>}</td>
                    <td className="num strong">{pct(u.p_winner, 1)}</td>
                    <td className="small">{u.method ? (METHOD[u.method] ?? u.method) : "—"}{u.round ? ` · R${u.round}` : ""}</td>
                    <td className="small secondary">{u.event}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}

function PredTable({ rows }: { rows: PredictableFighter[] }) {
  return (
    <div className="table-scroll">
      <table className="table">
        <thead><tr><th>Fighter</th><th className="num">Fights</th><th className="num">Model right</th></tr></thead>
        <tbody>
          {rows.map((f) => (
            <tr key={f.fighter_id}>
              <td><FighterLink id={f.fighter_id} name={f.name} /></td>
              <td className="num">{f.n}</td>
              <td className="num strong">{f.hits} ({pct(f.rate, 0)})</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function PredictablePage() {
  const st = useApi((s) => api.predictable(s), []);
  useEffect(() => setPageMeta("Most and Least Predictable UFC Fighters | MMA Predictor",
    "Which UFC fighters are easiest and hardest to predict? How often a statistical model picked the winner of each fighter's UFC fights since 2015."), []);
  const d = st.data;
  return (
    <>
      <PageHeader title="Most and least predictable UFC fighters">
        How often the model picked the winner of each fighter's UFC fights since 2015 (tested on past results{d ? `, at least ${d.min_fights} fights` : ""}).
      </PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !d ? <SkeletonCard height={400} /> : (
        <div className="grid grid-2">
          <Card title="Most predictable" sub="The model almost always gets their fights right"><PredTable rows={d.most} /></Card>
          <Card title="Least predictable" sub="They win when the numbers say lose - or lose when they should win"><PredTable rows={d.least} /></Card>
        </div>
      )}
    </>
  );
}

export function AllTimeEloPage() {
  const st = useApi((s) => api.insights("leaders", { category: "elo_peak" }, s), []);
  useEffect(() => setPageMeta("Greatest UFC Fighters of All Time by Elo Rating | MMA Predictor",
    "The highest Elo ratings ever reached in the UFC - an all-time ranking from every UFC fight result."), []);
  const rows = ((st.data as { leaders?: { rank: number; fighter_id: string; name: string; value: number; record?: string; division?: string; info?: { peak_date?: string } }[] } | null)?.leaders ?? []).slice(0, 25);
  return (
    <>
      <PageHeader title="Greatest UFC fighters of all time by Elo rating">
        Elo rates every fighter from the result of every UFC fight - beating strong opponents counts for more. This is each fighter's peak rating;
        ratings from different eras are not perfectly comparable. More leaders on the <Link to="/insights">Insights</Link> page.
      </PageHeader>
      {st.error ? <ErrorPanel error={st.error} onRetry={st.reload} /> : !st.data ? <SkeletonCard height={400} /> : (
        <Card flush>
          <div className="table-scroll">
            <table className="table">
              <thead><tr><th>#</th><th>Fighter</th><th className="num">Peak Elo</th><th>Peak date</th><th>UFC record</th><th>Division</th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.fighter_id}>
                    <td className="tabular">{r.rank}</td>
                    <td><FighterLink id={r.fighter_id} name={r.name} /></td>
                    <td className="num strong">{num(r.value)}</td>
                    <td className="tabular small">{r.info?.peak_date ? date(r.info.peak_date) : "—"}</td>
                    <td className="tabular small">{r.record ?? "—"}</td>
                    <td className="small secondary">{r.division ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
