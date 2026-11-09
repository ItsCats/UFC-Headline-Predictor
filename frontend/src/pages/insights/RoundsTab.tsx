/** Rounds & time: fight length by division, round-by-round output (fatigue), championship rounds, late finishes, coasting. */
import { useState } from "react";
import { Card, Segmented } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, chg, Explain, fmtv, HBars, Kpis, Lines, Pick, pp, Table, useDeep, useDeepFilters, VBars, type Fmt, type Row } from "./deep";

type M = "sig_per_min" | "sig_accuracy" | "td_accuracy" | "td_attempts_per_15" | "kd_per_15" | "ctrl_share" | "head_share" | "leg_share";
const METRICS: { key: M; label: string; fmt: Fmt }[] = [
  { key: "sig_per_min", label: "Sig. strikes / min", fmt: "dec2" },
  { key: "sig_accuracy", label: "Striking accuracy", fmt: "pct" },
  { key: "td_accuracy", label: "Takedown accuracy", fmt: "pct" },
  { key: "td_attempts_per_15", label: "TD attempts / 15", fmt: "dec2" },
  { key: "kd_per_15", label: "Knockdowns / 15", fmt: "dec3" },
  { key: "ctrl_share", label: "Control share", fmt: "pct" },
  { key: "head_share", label: "Head-strike share", fmt: "pct" },
  { key: "leg_share", label: "Leg-strike share", fmt: "pct" },
];

const rel = (a: unknown, b: unknown) => (typeof a === "number" && typeof b === "number" && b > 0 ? a / b - 1 : null);

export function RoundsTab() {
  const f = useDeepFilters();
  const st = useDeep("rounds", f.query);
  const c = useChartColors();
  const [fmt, setFmt] = useState<"3" | "5">("5");
  const [sample, setSample] = useState<"decisions" | "all">("decisions");
  const [metric, setMetric] = useState<M>("sig_per_min");
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Round analysis unavailable">
        {(d) => {
          const prof = ((d.round_profile ?? {})[fmt] ?? {})[sample] as Row[] | undefined;
          const rows = arr(prof).map((r) => ({ ...r, label: `R${r.round}` }));
          const m = METRICS.find((x) => x.key === metric)!;
          const champ = d.championship_rounds as Row | null;
          const late = d.late_finishes as Row | null;
          const coast = d.coasting as Row | null;
          const ft = arr(d.fight_time_by_division);
          const all = ft.find((r) => r.division === "All");
          const hz = arr(champ?.finish_hazard);
          const hzRows = [1, 2, 3, 4, 5].map((r) => ({
            label: `R${r}`,
            three: hz.find((x) => x.format === 3 && x.round === r)?.finish_hazard ?? null,
            five: hz.find((x) => x.format === 5 && x.round === r)?.finish_hazard ?? null,
            n3: hz.find((x) => x.format === 3 && x.round === r)?.bouts_reaching ?? null,
            n5: hz.find((x) => x.format === 5 && x.round === r)?.bouts_reaching ?? null,
          }));
          const e = champ?.early as Row | undefined;
          const l = champ?.late as Row | undefined;
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Average fight", value: all ? `${num(all.avg_minutes, 1)} min` : "—", note: all ? `${pct(all.distance_share, 0)} go the distance` : undefined },
                { label: "Finishes in a round's last minute", value: pct(late?.last_minute_share), note: `uniform would be 20% · ${num(late?.last_10_seconds)} in the last 10 s` },
                { label: "Won R1 on strikes → won", value: pct(coast?.round1_winner?.win_rate), note: `${num(coast?.round1_winner?.n)} fighters` },
                { label: "Up 2 rounds → won", value: pct(coast?.leaders?.win_rate), note: `${num(coast?.leaders?.n)} fighters · comeback ${pct(coast?.trailing?.win_rate)}` },
                { label: "Champ. rounds vs R1-3", value: e && l ? chg(rel(l.sig_per_min, e.sig_per_min)) : "—", note: "sig. strike output, 5-round decisions" },
              ]} />
              <Card title="Round-by-round profile" sub={`${fmt}-round bouts · ${sample === "decisions" ? "bouts that went the distance" : "every round fought"} · per fighter`}
                actions={<>
                  <Segmented label="Format" value={fmt} onChange={setFmt} options={[{ key: "3", label: "3 rounds" }, { key: "5", label: "5 rounds" }]} />
                  <Segmented label="Sample" value={sample} onChange={setSample} options={[{ key: "decisions", label: "Decisions" }, { key: "all", label: "All" }]} />
                  <Pick label="Metric" value={metric} onChange={setMetric} options={METRICS} />
                </>}>
                <Lines data={rows} xKey="label" fmt={m.fmt} domain={[0, "auto"]} series={[{ key: metric, label: m.label, color: c.series[0] }]}
                  extra={(r) => `${num(r.bouts)} bouts · ${num(r.fighter_rounds)} fighter-rounds`} />
                <Table rows={rows} specs={[
                  { key: "label", header: "Round" },
                  { key: "bouts", header: "Bouts", fmt: "int" },
                  { key: "sig_per_min", header: "Sig/min", fmt: "dec2" },
                  { key: "sig_accuracy", header: "Accuracy", fmt: "pct" },
                  { key: "head_share", header: "Head", fmt: "pct" },
                  { key: "leg_share", header: "Leg", fmt: "pct" },
                  { key: "td_attempts_per_15", header: "TD att/15", fmt: "dec2" },
                  { key: "td_accuracy", header: "TD acc.", fmt: "pct" },
                  { key: "kd_per_15", header: "KD/15", fmt: "dec3" },
                  { key: "ctrl_share", header: "Control", fmt: "pct" },
                ]} />
                <Explain>"Decisions" compares the same bouts in every round, so finishes cannot bias the later rounds; "All" includes every round fought, with rates over the actual round time.</Explain>
              </Card>
              <div className="grid grid-2">
                <Card title="Finish hazard by round" sub="Finishes in the round / bouts that reached it">
                  <VBars data={hzRows} xKey="label" fmt="pct" series={[{ key: "three", label: "3-round bouts", color: c.series[0] }, { key: "five", label: "5-round bouts", color: c.series[1] }]}
                    extra={(r) => `Reached: ${num(r.n3)} (3-rd) · ${num(r.n5)} (5-rd)`} />
                </Card>
                {e && l && (
                  <Card title="Championship rounds" sub="5-round decisions: rounds 4-5 vs rounds 1-3 (per fighter)">
                    <Table rows={([["sig_per_min", "Sig. strikes / min", "dec2"], ["sig_attempted_per_min", "Sig. attempts / min", "dec2"], ["sig_accuracy", "Accuracy", "pct"],
                      ["head_share", "Head-strike share", "pct"], ["td_attempts_per_15", "TD attempts / 15", "dec2"], ["td_accuracy", "TD accuracy", "pct"],
                      ["kd_per_15", "Knockdowns / 15", "dec3"], ["ctrl_share", "Control share", "pct"]] as [string, string, Fmt][]).map(([k, label, fm]) => ({
                      metric: label, early: fmtv(e[k], fm), late: fmtv(l[k], fm), change: rel(l[k], e[k]),
                    }))} specs={[
                      { key: "metric", header: "Per fighter" },
                      { key: "early", header: "Rounds 1-3" },
                      { key: "late", header: "Rounds 4-5", strong: true },
                      { key: "change", header: "Change", fmt: "chg" },
                    ]} />
                    <Explain>{num(e.bouts)} five-round decisions with round data. Rounds 4-5 vs 1-3: sig. strike output {chg(rel(l.sig_per_min, e.sig_per_min))}, knockdown rate {chg(rel(l.kd_per_15, e.kd_per_15))}, takedown accuracy {pp(l.td_accuracy - e.td_accuracy)}.</Explain>
                  </Card>
                )}
              </div>
              <div className="grid grid-2">
                {late && (
                  <Card title="Late finishes" sub={`${num(late.n)} finishes by minute of the round · dashed line = uniform spread (20%)`}>
                    <VBars data={arr(late.by_minute).map((r) => ({ ...r, label: `Min ${r.minute}` }))} xKey="label" fmt="pct" refValue={0.2}
                      series={[{ key: "share", label: "Share of finishes", color: c.series[0] }]} extra={(r) => `${num(r.finishes)} finishes`} />
                    <Explain>{num(late.last_10_seconds)} finishes ({pct(late.last_10_seconds_share)}) came in the last 10 seconds of a round (uniform: 3.3%); {num(late.at_bell)} were recorded at exactly 5:00 (mostly stoppages between rounds).</Explain>
                  </Card>
                )}
                {coast && (
                  <Card title="Coasting and comebacks" sub="Bouts reaching round 3: who led rounds 1 and 2 on significant strikes">
                    <Table rows={[{ k: "Led R1 + R2", ...coast.leaders }, { k: "Trailed R1 + R2", ...coast.trailing }, { k: "All fighters", ...coast.all }]} specs={[
                      { key: "k", header: "" },
                      { key: "n", header: "Fighters", fmt: "int" },
                      { key: "r12_per_min", header: "R1-2/min", fmt: "dec2" },
                      { key: "r3_per_min", header: "R3/min", fmt: "dec2" },
                      { key: "r3_output_change", header: "R3 change", fmt: "chg" },
                      { key: "won_r3", header: "Won R3", fmt: "pct" },
                      { key: "win_rate", header: "Won bout", fmt: "pct", strong: true },
                    ]} />
                    <Explain>R3 change = round-3 output vs the fighter's own round 1-2 rate: {chg(coast.leaders?.r3_output_change)} for leaders vs {chg(coast.trailing?.r3_output_change)} for the fighters trailing them.</Explain>
                  </Card>
                )}
              </div>
              <Card title="Fight time by division">
                <div className="stack" style={{ gap: 12 }}>
                  <HBars rows={ft.filter((r) => r.division !== "All").sort((a, b) => a.avg_minutes - b.avg_minutes)} labelKey="division" valueKey="avg_minutes" valueLabel="Avg minutes" fmt="dec2"
                    refValue={all?.avg_minutes} refLabel="all" extra={(r) => `${num(r.bouts)} bouts · ${pct(r.distance_share)} went the distance`} />
                  <Table rows={ft} specs={[
                    { key: "division", header: "Division", strong: true },
                    { key: "bouts", header: "Bouts", fmt: "int" },
                    { key: "avg_minutes", header: "Avg min", fmt: "dec2" },
                    { key: "avg_minutes_3rd", header: "Avg min (3-rd)", fmt: "dec2" },
                    { key: "distance_share", header: "Distance", fmt: "pct" },
                    { key: "avg_finish_minutes", header: "Avg finish min", fmt: "dec2" },
                    { key: "r1_finish_share", header: "R1 finish", fmt: "pct" },
                  ]} />
                </div>
              </Card>
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
