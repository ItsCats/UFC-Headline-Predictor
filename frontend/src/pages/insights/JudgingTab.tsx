/** Judging & Elo: decision types and split decisions, Elo favourites vs underdogs, home fighters in decisions, referees. */
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, Explain, HBars, Kpis, Lines, NotAvailable, pp, Table, useDeep, useDeepFilters, VBars, WL_SPECS, type Row, type Spec } from "./deep";

const DEC_SPECS: Spec[] = [
  { key: "bouts", header: "Bouts", fmt: "int" },
  { key: "decisions", header: "Decisions", fmt: "int" },
  { key: "decision_share", header: "Go to judges", fmt: "pct" },
  { key: "unanimous", header: "Unanimous", fmt: "int" },
  { key: "split", header: "Split", fmt: "int" },
  { key: "majority", header: "Majority", fmt: "int" },
  { key: "drawn_decisions", header: "Draws", fmt: "int" },
  { key: "split_share", header: "Split share", fmt: "pct", strong: true },
];

export function JudgingTab() {
  const f = useDeepFilters();
  const st = useDeep("judging", f.query);
  const c = useChartColors();
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Judging analysis unavailable">
        {(d) => {
          const divs = arr(d.decisions_by_division);
          const all = divs.find((r) => r.division === "All");
          const elo = d.elo as Row | null;
          const home = arr(d.home_decisions);
          const split = home.find((r) => r.result === "Split decisions");
          const splitKind = arr(elo?.by_kind).find((r) => r.kind === "Split decisions");
          const years = arr(d.decisions_by_year).filter((r) => r.decisions >= 20);
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Split-decision share", value: pct(all?.split_share), note: `${num(all?.split)} of ${num(all?.decisions)} decisions` },
                { label: "Elo-underdog win rate", value: pct(elo?.overall?.underdog_win_rate), note: `${num(elo?.overall?.n)} bouts` },
                { label: "Underdogs in split decisions", value: pct(splitKind?.underdog_win_rate), note: splitKind ? `${num(splitKind.n)} bouts` : undefined },
                { label: "Home fighter, split decisions", value: pct(split?.win_rate), note: split ? `${num(split.n)} bouts · ${pp(split.vs_elo)} vs Elo` : undefined },
              ]} />
              <div className="grid grid-2">
                <Card title="Split decisions by division" sub="Split decisions / all decisions">
                  <HBars rows={divs.filter((r) => r.division !== "All" && r.decisions >= 30).sort((a, b) => b.split_share - a.split_share)} labelKey="division" valueKey="split_share" valueLabel="Split share" fmt="pct"
                    refValue={all?.split_share} refLabel="all" extra={(r) => `${num(r.split)} of ${num(r.decisions)} decisions`} />
                </Card>
                <Card title="Close decisions over time" sub="Years with ≥ 20 decisions">
                  <Lines data={years} xKey="year" fmt="pct" domain={[0, "auto"]} series={[{ key: "split_share", label: "Split share", color: c.series[0] }, { key: "decision_share", label: "Bouts going to the judges", color: c.series[1] }]}
                    extra={(r) => `${num(r.decisions)} decisions`} />
                </Card>
              </div>
              <Card title="Decisions by division" flush>
                <Table rows={divs} specs={[{ key: "division", header: "Division", strong: true }, ...DEC_SPECS]} />
              </Card>
              <Card title="Decisions by era" flush>
                <Table rows={arr(d.decisions_by_era)} specs={[{ key: "era", header: "Era", strong: true }, ...DEC_SPECS]} />
              </Card>
              {elo && (
                <>
                  <div className="grid grid-2">
                    <Card title="Elo calibration" sub="Favourite's Elo win probability vs how often favourites actually won">
                      <VBars data={arr(elo.calibration)} xKey="bucket" fmt="pct"
                        series={[{ key: "expected", label: "Expected", color: c.series[2] }, { key: "actual", label: "Actual", color: c.series[0] }]}
                        extra={(r) => `${num(r.n)} bouts`} />
                      <Explain>The favourite here is the fighter with the higher Elo rating, not the betting favourite. Both fighters need at least one earlier UFC bout.</Explain>
                    </Card>
                    <Card title="Underdog win rate by division" sub="Lower-rated fighter wins (divisions with ≥ 30 bouts)">
                      <HBars rows={arr(elo.by_division).sort((a, b) => b.underdog_win_rate - a.underdog_win_rate)} labelKey="division" valueKey="underdog_win_rate" valueLabel="Underdog wins" fmt="pct"
                        domain={[0, 0.6]} refValue={elo.overall?.underdog_win_rate} refLabel="all" extra={(r) => `${num(r.underdog_wins)} of ${num(r.n)} bouts`} />
                    </Card>
                  </div>
                  <div className="grid grid-2">
                    <Card title="Upsets by bout type" flush>
                      <Table rows={[...arr(elo.by_kind), ...arr(elo.by_era).map((r) => ({ ...r, kind: `Era ${r.era}` }))]} specs={[
                        { key: "kind", header: "Bouts", strong: true },
                        { key: "n", header: "n", fmt: "int" },
                        { key: "underdog_win_rate", header: "Underdog wins", fmt: "pct" },
                        { key: "favourite_expected", header: "Fav. expected", fmt: "pct" },
                      ]} />
                    </Card>
                    <Card title="How underdogs win" flush>
                      <Table rows={arr(elo.methods)} specs={[
                        { key: "winner", header: "", strong: true },
                        { key: "n", header: "Wins", fmt: "int" },
                        { key: "ko_share", header: "KO/TKO", fmt: "pct" },
                        { key: "sub_share", header: "Sub", fmt: "pct" },
                        { key: "decision_share", header: "Decision", fmt: "pct" },
                        { key: "split_share", header: "Split dec.", fmt: "pct" },
                      ]} />
                    </Card>
                  </div>
                </>
              )}
              <Card title="Home fighters and the judges" sub="Fighter from the host country vs a foreign opponent, by how the bout ended">
                <Table rows={home} specs={[{ key: "result", header: "Result", strong: true }, ...WL_SPECS]} />
                <Explain>If judging favoured locals, home fighters would beat their Elo expectation by more in decisions (especially split ones) than in finishes. Individual scorecards are not stored.</Explain>
              </Card>
              <Card title="Referees" sub="Referees with ≥ 75 bouts in the selection" flush>
                <Table rows={arr(d.referees)} maxHeight={480} specs={[
                  { key: "referee", header: "Referee", strong: true },
                  { key: "bouts", header: "Bouts", fmt: "int" },
                  { key: "finish_rate", header: "Finish", fmt: "pct" },
                  { key: "ko_tko_rate", header: "KO/TKO", fmt: "pct" },
                  { key: "sub_rate", header: "Sub", fmt: "pct" },
                  { key: "first_round_finish_rate", header: "R1 finish", fmt: "pct" },
                  { key: "avg_fight_minutes", header: "Avg min", fmt: "dec2" },
                  { key: "avg_ko_round_seconds", header: "KO time in round (s)", fmt: "int" },
                  { key: "title_bouts", header: "Title bouts", fmt: "int" },
                  { key: "dq", header: "DQ", fmt: "int" },
                  { key: "no_contests", header: "NC", fmt: "int" },
                  { key: "first", header: "Years", render: (r) => <span className="small nowrap">{String(r.first).slice(0, 4)}–{String(r.last).slice(0, 4)}</span> },
                ]} />
              </Card>
              <NotAvailable items={Array.isArray(d.not_available) ? (d.not_available as string[]) : []} />
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
