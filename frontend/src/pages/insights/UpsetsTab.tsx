/** Biggest upsets: wins where the winner's pre-fight Elo win probability was lowest. */
import { useState } from "react";
import { api, isStaticMode } from "../../api/client";
import { useApi } from "../../api/hooks";
import { normalizeUpsets } from "../../api/insights";
import { Badge } from "../../components/Badges";
import { Card, FighterLink } from "../../components/Common";
import { DataTable } from "../../components/DataTable";
import { ProbBar } from "../../components/ProbBar";
import { Async, EmptyState, SkeletonCard } from "../../components/States";
import { date, num, pct, prob } from "../../lib/format";
import { NumberSelect, ResponseMeta, SinceYear, StaticFilterNote } from "./shared";

export function UpsetsTab() {
  const [since, setSince] = useState<number | null>(null);
  const [limit, setLimit] = useState(20);
  const st = useApi((s) => api.insights("upsets", { limit, since_year: since }, s).then(normalizeUpsets), [limit, since]);
  return (
    <div className="stack">
      <div className="toolbar" style={{ marginBottom: 0 }}>
        <SinceYear value={since} onChange={setSince} />
        {!isStaticMode() && <NumberSelect label="Show" value={limit} options={[10, 20, 50]} onChange={setLimit} width={90} />}
        <StaticFilterNote />
      </div>
      <Async state={st} skeleton={<SkeletonCard height={360} />} errorTitle="Upset data unavailable">
        {(d) => (
          <ResponseMeta data={d}>
            {d.summary && d.summary.underdog_win_rate !== null && (
              <div className="small secondary">
                Across {num(d.summary.eligible_bouts)} rated bouts, the lower-rated fighter won {num(d.summary.underdog_wins)} times (
                <strong>{pct(d.summary.underdog_win_rate)}</strong>).
              </div>
            )}
            <Card title="Biggest upsets" sub="Ranked by the winner's pre-fight Elo win probability (lowest first)" flush>
              <DataTable
                rows={d.upsets}
                rowKey={(r, i) => `${r.date}-${r.winner}-${i}`}
                empty={<EmptyState title="No upsets found">Elo ratings need completed bouts in the database.</EmptyState>}
                columns={[
                  { key: "date", header: "Date", sortValue: (r) => r.date, render: (r) => <span className="nowrap">{date(r.date)}</span> },
                  {
                    key: "fight",
                    header: "Winner def. loser",
                    render: (r) => (
                      <span className="stack" style={{ gap: 2 }}>
                        <span>
                          <span className="strong"><FighterLink id={r.winner_id} name={r.winner} /></span>
                          <span className="vs">def.</span>
                          <FighterLink id={r.loser_id} name={r.loser} />
                        </span>
                        <span className="tiny muted">
                          {[r.event, r.division].filter(Boolean).join(" · ")} {r.is_title_bout && <Badge tone="gold">title</Badge>}{" "}
                          {r.is_main_event && <Badge tone="accent">main event</Badge>}
                        </span>
                      </span>
                    ),
                  },
                  {
                    key: "p",
                    header: "Winner's pre-fight P(win)",
                    sortValue: (r) => r.winner_prob,
                    render: (r) =>
                      r.winner_prob === null ? "—" : (
                        <span className="row" style={{ flexWrap: "nowrap", minWidth: 150 }}>
                          <span className="strong tabular" style={{ width: 48 }}>{prob(r.winner_prob)}</span>
                          <span style={{ flex: 1 }}><ProbBar p={r.winner_prob} /></span>
                        </span>
                      ),
                  },
                  { key: "elo", header: "Elo (W vs L)", numeric: true, render: (r) => <span className="nowrap">{num(r.winner_elo)} vs {num(r.loser_elo)}</span> },
                  {
                    key: "method",
                    header: "Method",
                    render: (r) => (
                      <span className="nowrap">
                        {r.method ?? "—"} {r.round ? <Badge tone="outline">R{r.round}</Badge> : null}
                      </span>
                    ),
                  },
                ]}
              />
            </Card>
          </ResponseMeta>
        )}
      </Async>
    </div>
  );
}
