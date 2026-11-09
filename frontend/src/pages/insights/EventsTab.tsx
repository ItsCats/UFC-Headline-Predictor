/** Events & venues: card position, event type, UFC Apex vs arenas, altitude, turnaround / ring rust, rematches. */
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, Explain, fighterCell, Kpis, pp, Table, useDeep, useDeepFilters, VBars, WL_SPECS, type Row, type Spec } from "./deep";

const GROUP_SPECS: Spec[] = [
  { key: "bouts", header: "Bouts", fmt: "int" },
  { key: "events", header: "Events", fmt: "int" },
  { key: "finish_rate", header: "Finish", fmt: "pct", strong: true },
  { key: "finish_rate_3rd", header: "Finish (3-rd)", fmt: "pct", title: "Finish rate of scheduled 3-round bouts only" },
  { key: "ko_tko_rate", header: "KO/TKO", fmt: "pct" },
  { key: "sub_rate", header: "Sub", fmt: "pct" },
  { key: "first_round_finish_rate", header: "R1 finish", fmt: "pct" },
  { key: "avg_fight_minutes", header: "Avg min", fmt: "dec2" },
  { key: "sig_strikes_landed_per_min", header: "Sig/min", fmt: "dec2" },
  { key: "sig_accuracy", header: "Accuracy", fmt: "pct" },
  { key: "takedowns_per_15", header: "TD/15", fmt: "dec2" },
  { key: "ctrl_share", header: "Control", fmt: "pct" },
  { key: "underdog_win_rate", header: "Underdog wins", fmt: "pct", title: "Lower pre-fight Elo wins" },
  { key: "mean_elo", header: "Mean Elo", fmt: "dec1" },
];
const R3_SPECS: Spec[] = [
  { key: "r3_vs_r1", header: "R3 vs R1 output", fmt: "chg", title: "Sig. strikes per minute in round 3 vs round 1 (bouts reaching R3)" },
  { key: "r3_bouts", header: "R3 bouts", fmt: "int" },
];

export function EventsTab() {
  const f = useDeepFilters();
  const st = useDeep("events", f.query);
  const c = useChartColors();
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Event analysis unavailable">
        {(d) => {
          const card = arr(d.card_position);
          const apex = arr(d.apex);
          const alt = arr(d.altitude);
          const rust = arr(d.ring_rust);
          const rm = d.rematches as Row | null;
          const ax = apex.find((r) => r.group?.startsWith("UFC Apex"));
          const oth = apex.find((r) => r.group?.startsWith("Other venues"));
          const hi = alt.find((r) => r.group?.startsWith("High"));
          const lo = alt.find((r) => r.group?.startsWith("Lower"));
          const r24 = rust.find((r) => r.layoff === "18+ months");
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Main-event finish rate", value: pct(card[0]?.finish_rate), note: `vs ${pct(card[3]?.finish_rate)} for bouts 6+` },
                { label: "UFC Apex finish rate", value: pct(ax?.finish_rate), note: oth ? `other venues: ${pct(oth.finish_rate)}` : undefined },
                { label: "High-altitude finish rate", value: pct(hi?.finish_rate), note: lo ? `${num(hi?.bouts)} bouts · lower: ${pct(lo.finish_rate)}` : undefined },
                { label: "After 18+ month layoff", value: pct(r24?.win_rate), note: r24 ? `${pp(r24.vs_elo)} vs Elo · ${num(r24.n)} bouts` : undefined },
                { label: "Rematch: previous winner wins", value: pct(rm?.summary?.prev_winner_win_rate), note: rm?.summary ? `${num(rm.summary.n)} rematches` : undefined },
              ]} />
              <Card title="Card position" sub="Main event → lower bouts (bout order on the card)">
                <VBars data={card} xKey="group" fmt="pct" domain={[0, 1]} series={[{ key: "finish_rate", label: "Finish rate", color: c.series[0] }, { key: "underdog_win_rate", label: "Elo-underdog win rate", color: c.series[1] }]}
                  extra={(r) => `${num(r.bouts)} bouts · mean Elo ${num(r.mean_elo)}`} />
                <Table rows={card} specs={[{ key: "group", header: "Position", strong: true }, ...GROUP_SPECS]} />
                <Explain>Main events include most title fights and 5-round bouts; "Finish (3-rd)" compares scheduled 3-round bouts only. Bouts 3-5 vs 6+ approximates main card vs prelims (card length varies).</Explain>
              </Card>
              <Card title="UFC Apex vs arenas" sub="Las Vegas Fight Nights since mid-2020 (smaller cage, no or small crowd) vs everything else" flush>
                <Table rows={apex} specs={[{ key: "group", header: "Venue group", strong: true }, ...GROUP_SPECS, ...R3_SPECS]} />
              </Card>
              <div className="stack">
                <Card title="Altitude" sub="Host-city elevation tiers" flush>
                  <Table rows={alt} specs={[{ key: "group", header: "Elevation", strong: true }, ...GROUP_SPECS.filter((s) => ["bouts", "events", "finish_rate", "ko_tko_rate", "avg_fight_minutes", "sig_strikes_landed_per_min", "underdog_win_rate"].includes(s.key)), ...R3_SPECS]} />
                </Card>
                <Card title="High-altitude host cities" sub="≥ 1,000 m; elevations from the cities' Wikipedia articles" flush>
                  <Table rows={arr(d.altitude_cities)} specs={[
                    { key: "city", header: "City", strong: true },
                    { key: "elevation_m", header: "Elevation (m)", fmt: "int" },
                    { key: "events", header: "Events", fmt: "int" },
                    { key: "bouts", header: "Bouts", fmt: "int" },
                    { key: "finish_rate", header: "Finish", fmt: "pct" },
                    { key: "avg_fight_minutes", header: "Avg min", fmt: "dec2" },
                  ]} />
                </Card>
              </div>
              <div className="grid grid-2">
                <Card title="Turnaround time" sub="Days since the fighter's previous UFC bout">
                  <VBars data={arr(d.turnaround).map((r) => ({ ...r, gap: String(r.gap).replace(" months", " mo") }))} xKey="gap" fmt="pct" refValue={0.5}
                    series={[{ key: "win_rate", label: "Win %", color: c.series[0] }, { key: "elo_expected", label: "Elo-expected", color: c.series[2] }]}
                    extra={(r) => `${num(r.n)} bouts · ${pp(r.vs_elo)} vs Elo · median ${num(r.median_days)} days`} />
                </Card>
                <Card title="Ring rust" sub="Win rate after long layoffs vs returning within a year">
                  <Table rows={rust} specs={[{ key: "layoff", header: "Layoff" }, ...WL_SPECS]} />
                  <Explain>vs Elo compares with the win probability the ratings gave before the bout, so a returning fighter's strength is accounted for.</Explain>
                </Card>
              </div>
              <Card title="Event types" flush>
                <Table rows={arr(d.event_types)} specs={[{ key: "group", header: "Type", strong: true }, ...GROUP_SPECS]} />
              </Card>
              {rm && rm.summary && (
                <div className="stack">
                  <Card title="Rematches" sub={`${num(rm.rematch_bouts)} rematch bouts · finish rate ${pct(rm.rematch_finish_rate)} (all bouts ${pct(rm.overall_finish_rate)})`}>
                    <Table rows={[
                      { k: rm.summary.label, ...rm.summary },
                      ...arr(rm.by_meeting).map((r) => ({ k: r.meeting, ...r })),
                      ...arr(rm.by_prev_method).map((r) => ({ k: r.previous, ...r })),
                      ...arr(rm.by_timing).map((r) => ({ k: r.timing, ...r })),
                      ...arr(rm.by_title).map((r) => ({ k: r.kind, ...r })),
                    ]} specs={[
                      { key: "k", header: "" },
                      { key: "n", header: "Bouts", fmt: "int" },
                      { key: "prev_winner_win_rate", header: "Prev. winner wins", fmt: "pct", strong: true },
                      { key: "finish_rate", header: "Finish", fmt: "pct" },
                    ]} />
                  </Card>
                  <Card title="Trilogies and longer series" sub="Pairs who met three or more times" flush>
                    <Table rows={arr(rm.series)} maxHeight={420} specs={[
                      { key: "fighter_a", header: "Fighter", render: fighterCell("fighter_a_id", "fighter_a") },
                      { key: "fighter_b", header: "Opponent", render: fighterCell("fighter_b_id", "fighter_b") },
                      { key: "meetings", header: "Bouts", fmt: "int" },
                      { key: "a_wins", header: "Score", render: (r) => <span className="nowrap strong">{r.a_wins}-{r.b_wins}{r.other ? ` (${r.other} NC/D)` : ""}</span> },
                      { key: "last", header: "Last", render: (r) => <span className="small nowrap">{r.first?.slice(0, 4)}–{r.last?.slice(0, 4)}</span> },
                    ]} />
                  </Card>
                </div>
              )}
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
