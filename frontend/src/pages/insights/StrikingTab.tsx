/** Striking: pace and accuracy by division / year, differential and knockdowns vs winning, targets, leg kicks, KO techniques. */
import { useState } from "react";
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, chg, Explain, HBars, Kpis, Lines, Pick, pp, Table, useDeep, useDeepFilters, VBars, WL_SPECS, type Row, type Spec } from "./deep";

export const STAT_SPECS: Spec[] = [
  { key: "bouts", header: "Bouts", fmt: "int" },
  { key: "sig_per_min", header: "Sig/min", fmt: "dec2", title: "Significant strikes landed per fighter per minute" },
  { key: "sig_accuracy", header: "Accuracy", fmt: "pct" },
  { key: "head_share", header: "Head", fmt: "pct" },
  { key: "body_share", header: "Body", fmt: "pct" },
  { key: "leg_share", header: "Leg", fmt: "pct" },
  { key: "distance_share", header: "Distance", fmt: "pct" },
  { key: "clinch_share", header: "Clinch", fmt: "pct" },
  { key: "ground_share", header: "Ground", fmt: "pct" },
  { key: "clinch_per_min", header: "Clinch/min", fmt: "dec2" },
  { key: "kd_per_100_sig", header: "KD/100 sig", fmt: "dec2" },
  { key: "kd_per_15", header: "KD/15", fmt: "dec2" },
];

type Dim = "head" | "body" | "leg" | "distance" | "clinch" | "ground";
const DIMS: { key: Dim; label: string }[] = [
  { key: "leg", label: "Leg-strike share" },
  { key: "body", label: "Body-strike share" },
  { key: "head", label: "Head-strike share" },
  { key: "distance", label: "Distance share" },
  { key: "clinch", label: "Clinch share" },
  { key: "ground", label: "Ground share" },
];

export function StrikingTab() {
  const f = useDeepFilters();
  const st = useDeep("striking", f.query);
  const c = useChartColors();
  const [dim, setDim] = useState<Dim>("leg");
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Striking analysis unavailable">
        {(d) => {
          const o = (d.overall ?? {}) as Row;
          const kd = (d.knockdowns ?? {}) as Row;
          const diff = arr(d.differential);
          const anyDiff = diff.find((r) => r.margin === "Any");
          const leg = d.leg_kicks as Row | null;
          const ko = d.ko_techniques as Row | null;
          const years = arr(d.by_year);
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Sig. strikes / min", value: num(o.sig_per_min, 2), note: `${num(o.bouts)} bouts with stats` },
                { label: "Striking accuracy", value: pct(o.sig_accuracy) },
                { label: "Head / body / leg", value: `${pct(o.head_share, 0)} / ${pct(o.body_share, 0)} / ${pct(o.leg_share, 0)}`, note: "of landed sig. strikes" },
                { label: "Knockdowns per 100 sig.", value: num(o.kd_per_100_sig, 2) },
                { label: "Out-landed → won", value: pct(anyDiff?.win_rate), note: `decisions: ${pct(anyDiff?.decision_win_rate)}` },
                { label: "1st-round knockdown → won", value: pct(kd.first_round_knockdown?.win_rate), note: `${num(kd.first_round_knockdown?.n)} fighters · ${pct(kd.first_round_knockdown_ko_r1)} won by R1 KO` },
              ]} />
              <div className="grid grid-2">
                <Card title="Does out-landing win?" sub="Win % of the fighter who landed more significant strikes, by margin">
                  <VBars data={diff.filter((r) => r.margin !== "Any")} xKey="margin" fmt="pct" refValue={0.5} domain={[0, 1]}
                    series={[{ key: "win_rate", label: "All decisive bouts", color: c.series[0] }, { key: "decision_win_rate", label: "Decisions only", color: c.series[1] }]}
                    extra={(r) => `${num(r.n)} bouts (${num(r.decision_n)} decisions) · ${pp(r.vs_elo)} vs Elo`} />
                  <Explain>A 1-9 strike edge wins {pct(diff.find((r) => r.margin === "1-9")?.decision_win_rate, 0)} of decisions; a 40+ edge wins {pct(diff.find((r) => r.margin === "40+")?.decision_win_rate, 0)}.</Explain>
                </Card>
                <Card title="Knockdowns and winning" sub="Fighter with more knockdowns in the bout">
                  <Table rows={[{ margin: "Any edge", ...(kd.more_knockdowns ?? {}) }, ...arr(kd.by_margin).map((r) => ({ ...r, margin: `+${r.margin}` })),
                    { margin: "R1 knockdown (none suffered)", ...(kd.first_round_knockdown ?? {}) }]}
                    specs={[{ key: "margin", header: "Knockdown edge" }, ...WL_SPECS]} />
                  <Explain>{num(kd.scored_knockdown_but_lost)} fighters scored a knockdown and still lost ({num(kd.bouts_with_knockdown_data)} bouts with knockdown data).</Explain>
                </Card>
              </div>
              <Card title="Where strikes land vs results" sub="Appearances with ≥ 20 sig. strikes landed, grouped by the share at a target / position"
                actions={<Pick label="Dimension" value={dim} onChange={setDim} options={DIMS} />}>
                <VBars data={arr((d.allocation ?? {})[dim])} xKey="bucket" fmt="pct" refValue={0.5} domain={[0, 1]}
                  series={[{ key: "win_rate", label: "Win %", color: c.series[0] }, { key: "ko_win_rate", label: "KO/TKO-win %", color: c.series[1] }]}
                  extra={(r) => `${num(r.n)} appearances · ${pp(r.vs_elo)} vs Elo`} />
                <Explain>Correlation, not causation: the mix reflects how a bout is going as much as a plan - e.g. a fighter on top in a winning position lands many ground strikes.</Explain>
              </Card>
              {leg && (
                <Card title="Leg-kick accumulation" sub="Leg strikes landed in rounds 1-2 vs the opponent's round-3 output (bouts reaching round 3)">
                  <div className="stack" style={{ gap: 12 }}>
                    <VBars data={arr(leg.buckets)} xKey="bucket" fmt="chg" refValue={leg.baseline?.opp_r3_vs_r1} refLabel="all bouts"
                      domain={[Math.min(0, ...arr(leg.buckets).map((r) => (typeof r.opp_r3_vs_r1 === "number" ? r.opp_r3_vs_r1 : 0))), "auto"]}
                      series={[{ key: "opp_r3_vs_r1", label: "Opponent R3 vs R1 output", color: c.series[0] }]}
                      extra={(r) => `${num(r.n)} fighters · opp. ${num(r.opp_r1_per_min, 2)} → ${num(r.opp_r3_per_min, 2)} sig/min · win ${pct(r.win_rate)}`} />
                    <Table rows={[...arr(leg.buckets), leg.baseline].filter(Boolean)} specs={[
                      { key: "bucket", header: "Leg strikes R1-2" },
                      { key: "n", header: "Fighters", fmt: "int" },
                      { key: "opp_r1_per_min", header: "Opp R1/min", fmt: "dec2" },
                      { key: "opp_r3_per_min", header: "Opp R3/min", fmt: "dec2" },
                      { key: "opp_r3_vs_r1", header: "Change", fmt: "chg", strong: true },
                      { key: "win_rate", header: "Win %", fmt: "pct" },
                    ]} />
                  </div>
                  <Explain>Change = the opponent's round-3 sig. strikes per minute vs their round-1 rate. The dashed line is the same change over all bouts ({chg(leg.baseline?.opp_r3_vs_r1)}); bars below it mean the kicked opponent picked up their pace less than usual.</Explain>
                </Card>
              )}
              {ko && (
                <div className="grid grid-3">
                  <Card title="KO/TKO: strike"><HBars rows={arr(ko.strike).filter((r) => r.label !== "Unknown")} labelKey="label" valueKey="share" valueLabel="Share" fmt="pct" labelWidth={120} extra={(r) => `${num(r.count)} KOs`} /></Card>
                  <Card title="KO/TKO: target"><HBars rows={arr(ko.target).filter((r) => r.label !== "Unknown")} labelKey="label" valueKey="share" valueLabel="Share" fmt="pct" labelWidth={120} extra={(r) => `${num(r.count)} KOs`} /></Card>
                  <Card title="KO/TKO: position"><HBars rows={arr(ko.position).filter((r) => r.label !== "Unknown")} labelKey="label" valueKey="share" valueLabel="Share" fmt="pct" labelWidth={120} extra={(r) => `${num(r.count)} KOs`} /></Card>
                </div>
              )}
              {ko && (
                <Card title="KO/TKO weapons by era" sub={`${num(ko.n)} KO/TKO wins · classified from the UFCStats finish description`} flush>
                  <Table rows={arr(ko.by_era)} specs={[{ key: "era", header: "Era" }, { key: "n", header: "KOs", fmt: "int" },
                    ...((ko.strike_labels ?? []) as string[]).map((l): Spec => ({ key: l, header: l.startsWith("Stoppage") ? "Doctor/corner" : l, fmt: "pct" }))]} />
                </Card>
              )}
              <Card title="Striking by division" sub="Per-fighter rates; divisions with ≥ 20 bouts with statistics" flush>
                <Table rows={arr(d.by_division)} specs={[{ key: "division", header: "Division", strong: true }, ...STAT_SPECS]} />
              </Card>
              {years.length > 1 && (
                <div className="grid grid-2">
                  <Card title="Accuracy and pace by year">
                    <Lines data={years} xKey="year" fmt="pct" domain={[0.3, 0.7]} series={[{ key: "sig_accuracy", label: "Sig. strike accuracy", color: c.series[0] }]} extra={(r) => `${num(r.sig_per_min, 2)} sig/min · ${num(r.bouts)} bouts`} />
                  </Card>
                  <Card title="Target mix by year" sub="Share of landed significant strikes">
                    <Lines data={years} xKey="year" fmt="pct" domain={[0, 1]} series={[{ key: "head_share", label: "Head", color: c.series[0] }, { key: "body_share", label: "Body", color: c.series[1] }, { key: "leg_share", label: "Leg", color: c.series[3] }]} />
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
