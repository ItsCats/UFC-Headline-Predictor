/** Grappling: takedowns, control time vs decisions, submissions (techniques, chokes vs joint locks), reversals. */
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, Explain, HBars, Kpis, Lines, pp, Table, useDeep, useDeepFilters, VBars, WL_SPECS, type Row, type Spec } from "./deep";

const GRAPPLING_SPECS: Spec[] = [
  { key: "bouts", header: "Bouts", fmt: "int" },
  { key: "td_per_15", header: "TD/15", fmt: "dec2", title: "Takedowns landed per fighter per 15 minutes" },
  { key: "td_attempts_per_15", header: "TD att/15", fmt: "dec2" },
  { key: "td_accuracy", header: "TD acc.", fmt: "pct" },
  { key: "ctrl_share", header: "Control", fmt: "pct", title: "Share of fight time one fighter spends in control" },
  { key: "sub_att_per_15", header: "Sub att/15", fmt: "dec2" },
  { key: "sub_conversion", header: "Sub conv.", fmt: "pct", title: "Submission wins / submission attempts" },
  { key: "rev_per_15", header: "Rev/15", fmt: "dec2" },
  { key: "ground_per_min", header: "Ground str/min", fmt: "dec2" },
];

export function GrapplingTab() {
  const f = useDeepFilters();
  const st = useDeep("grappling", f.query);
  const c = useChartColors();
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Grappling analysis unavailable">
        {(d) => {
          const o = (d.overall ?? {}) as Row;
          const cd = (d.control_decisions ?? {}) as Row;
          const subs = d.submissions as Row | null;
          const fam = arr(subs?.family);
          const chokes = fam.find((r) => r.label === "Choke");
          const years = arr(d.by_year);
          const subYears = arr(subs?.by_year).filter((r) => r.n >= 10);
          const ctrlRows = [
            { label: "More control, more strikes", ...(cd.more_control_more_strikes ?? {}) },
            { label: "More control, fewer strikes", ...(cd.more_control_fewer_strikes ?? {}) },
            { label: "More control (any)", ...(cd.more_control ?? {}) },
          ];
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Takedown accuracy", value: pct(o.td_accuracy), note: `${num(o.td_per_15, 2)} TDs per 15 min` },
                { label: "Control share", value: pct(o.ctrl_share), note: "of fight time, per fighter" },
                { label: "Submission conversion", value: pct(o.sub_conversion), note: `${num(o.sub_wins)} subs / ${num(o.sub_attempts)} attempts` },
                { label: "Chokes", value: pct(chokes?.share), note: "of submission wins" },
                { label: "Control w/o strikes wins", value: pct(cd.more_control_fewer_strikes?.win_rate), note: `${num(cd.more_control_fewer_strikes?.n)} decisions` },
                { label: "Reversals / 15 min", value: num(o.rev_per_15, 2), note: `${num(o.bouts_with_reversal)} bouts with a reversal` },
              ]} />
              <div className="grid grid-2">
                <Card title="Does control win decisions?" sub={`${num(cd.decisions_with_control_data)} decisions with control-time data`}>
                  <HBars rows={ctrlRows} labelKey="label" valueKey="win_rate" valueLabel="Win %" fmt="pct" domain={[0, 1]} refValue={0.5} labelWidth={170}
                    extra={(r) => `${num(r.n)} bouts · ${pp(r.vs_elo)} vs Elo`} />
                  <Explain>The fighter with more control time who was out-struck on significant strikes wins only {pct(cd.more_control_fewer_strikes?.win_rate, 0)} of decisions; with more strikes as well, {pct(cd.more_control_more_strikes?.win_rate, 0)}.</Explain>
                </Card>
                <Card title="Control margin × striking" sub="Decision win % by how much more control time, split by the strike differential" flush>
                  <Table rows={arr(d.control_margin)} specs={[
                    { key: "margin", header: "Extra control" },
                    { key: "n", header: "Bouts", fmt: "int" },
                    { key: "win_rate", header: "Win %", fmt: "pct", strong: true },
                    { key: "outlanded_win_rate", header: "…and out-landed", fmt: "pct" },
                    { key: "outlanded_n", header: "n", fmt: "int" },
                    { key: "outstruck_win_rate", header: "…but out-struck", fmt: "pct" },
                    { key: "outstruck_n", header: "n", fmt: "int" },
                  ]} />
                </Card>
              </div>
              <div className="grid grid-2">
                <Card title="Takedowns in decisions" sub="Fighter with more takedowns, by margin">
                  <Table rows={arr(d.takedown_decisions)} specs={[{ key: "margin", header: "TD edge" }, ...WL_SPECS]} />
                </Card>
                {subs && (
                  <Card title="Submission families" sub={`${num(subs.n)} submission wins`}>
                    <HBars rows={fam.filter((r) => r.label !== "Unknown")} labelKey="label" valueKey="share" valueLabel="Share" fmt="pct" labelWidth={110} extra={(r) => `${num(r.count)} wins`} />
                    <HBars rows={arr(subs.position).filter((r) => r.label !== "Unknown" && r.label !== "Unspecified")} labelKey="label" valueKey="share" valueLabel="Share" fmt="pct" labelWidth={160} extra={(r) => `${num(r.count)} wins`} />
                    <Explain>Position as written in the finish description; {pct(arr(subs.position).find((r) => r.label === "Unspecified")?.share, 0)} of descriptions name no position.</Explain>
                  </Card>
                )}
              </div>
              {subs && (
                <div className="grid grid-2">
                  <Card title="Submission techniques" sub="Top 20 finishing holds" flush>
                    <Table rows={arr(subs.techniques)} specs={[
                      { key: "technique", header: "Technique", strong: true },
                      { key: "family", header: "Family" },
                      { key: "count", header: "Wins", fmt: "int" },
                      { key: "share", header: "Share", fmt: "pct" },
                      { key: "avg_round", header: "Avg round", fmt: "dec2" },
                      { key: "avg_minutes", header: "Avg min", fmt: "dec2" },
                    ]} maxHeight={460} />
                  </Card>
                  <Card title="Chokes vs joint locks over time" sub="Submission wins per year (years with ≥ 10)">
                    <VBars data={subYears} xKey="year" fmt="int" stacked height={260}
                      series={[{ key: "Choke", label: "Chokes", color: c.series[0] }, { key: "Joint lock", label: "Joint locks", color: c.series[1] }, { key: "Other", label: "Other", color: c.series[2] }]}
                      extra={(r) => `Choke share ${pct(r.choke_share)} of chokes + joint locks`} />
                    <Table rows={arr(subs.by_era)} specs={[{ key: "era", header: "Era" }, { key: "n", header: "Subs", fmt: "int" }, { key: "choke_share", header: "Chokes", fmt: "pct" }, { key: "joint_share", header: "Joint locks", fmt: "pct" }]} />
                  </Card>
                </div>
              )}
              <Card title="Grappling by division" sub="Per-fighter rates; divisions with ≥ 20 bouts with statistics" flush>
                <Table rows={arr(d.by_division)} specs={[{ key: "division", header: "Division", strong: true }, ...GRAPPLING_SPECS]} />
              </Card>
              {years.length > 1 && (
                <div className="grid grid-2">
                  <Card title="Takedown accuracy by year">
                    <Lines data={years} xKey="year" fmt="pct" domain={[0, 0.7]} series={[{ key: "td_accuracy", label: "TD accuracy", color: c.series[0] }, { key: "ctrl_share", label: "Control share", color: c.series[1] }]} />
                  </Card>
                  <Card title="Grappling volume by year" sub="Per fighter per 15 minutes">
                    <Lines data={years} xKey="year" fmt="dec2" domain={[0, "auto"]} series={[{ key: "td_attempts_per_15", label: "TD attempts", color: c.series[0] }, { key: "sub_att_per_15", label: "Sub attempts", color: c.series[1] }, { key: "rev_per_15", label: "Reversals", color: c.series[3] }]} />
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
