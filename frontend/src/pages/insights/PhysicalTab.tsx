/** Physical & age: reach / height advantages, stance match-ups, age curve, age gaps, champions' age, body measurements. */
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, Explain, fighterCell, HeatTable, Kpis, Lines, pp, Table, useDeep, useDeepFilters, VBars, WL_SPECS, type Row } from "./deep";

export function PhysicalTab() {
  const f = useDeepFilters();
  const st = useDeep("physical", f.query);
  const c = useChartColors();
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Physical analysis unavailable">
        {(d) => {
          const reach = (d.reach ?? {}) as Row;
          const height = (d.height ?? {}) as Row;
          const stance = (d.stance ?? {}) as Row;
          const curve = arr(d.age_curve);
          const gap = arr(d.age_gap);
          const champs = (d.champions ?? {}) as Row;
          const champAll = arr(champs.by_division).find((r) => r.division === "All");
          const bins = ['1-2"', '3-4"', '5-6"', '7"+'].map((b) => ({
            advantage: b,
            reach: arr(reach.bins).find((r) => r.advantage === b)?.win_rate ?? null,
            height: arr(height.bins).find((r) => r.advantage === b)?.win_rate ?? null,
            reach_n: arr(reach.bins).find((r) => r.advantage === b)?.n ?? null,
            height_n: arr(height.bins).find((r) => r.advantage === b)?.n ?? null,
          }));
          const sp = arr(stance.matchups).find((r) => r.stance === "Southpaw");
          const old = curve.find((r) => r.age === "39+");
          const brackets = (Array.isArray(d.age_brackets) ? d.age_brackets : []) as string[];
          const byDiv = arr(d.age_by_division).filter((r) => !/Catch|Open/.test(r.division) && Object.values(r.cells ?? {}).some((x) => (x as Row)?.win_rate != null));
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Longer reach wins", value: pct(arr(reach.bins)[0]?.win_rate), note: `${num(arr(reach.bins)[0]?.n)} bouts · r = ${num(reach.corr_win, 3)}` },
                { label: "Taller fighter wins", value: pct(arr(height.bins)[0]?.win_rate), note: `${num(arr(height.bins)[0]?.n)} bouts · r = ${num(height.corr_win, 3)}` },
                { label: "Southpaw vs orthodox", value: pct(sp?.win_rate), note: sp ? `${num(sp.n)} bouts · ${pp(sp.vs_elo)} vs Elo` : undefined },
                { label: "Younger fighter wins", value: pct(gap[0]?.win_rate), note: gap[0] ? `${pp(gap[0].vs_elo)} vs Elo` : undefined },
                { label: "Age 39+ win rate", value: pct(old?.win_rate), note: old ? `${pp(old.vs_elo)} vs Elo · ${num(old.n)} bouts` : undefined },
                { label: "Avg. age of title winners", value: champAll ? `${num(champAll.mean_age, 1)}` : "—", note: champAll ? `first title at ${num(champAll.first_title_age, 1)}` : undefined },
              ]} />
              <div className="grid grid-2">
                <Card title="Reach vs height advantage" sub="Win % of the fighter with the advantage, by size">
                  <VBars data={bins} xKey="advantage" fmt="pct" refValue={0.5}
                    series={[{ key: "reach", label: "Longer reach", color: c.series[0] }, { key: "height", label: "Taller", color: c.series[1] }]}
                    extra={(r) => `${num(r.reach_n)} reach bouts · ${num(r.height_n)} height bouts`} />
                  <Table rows={[
                    { k: "Reach", corr_win: reach.corr_win, corr_sig_diff: reach.corr_sig_diff, controlled: reach.controlled?.win_rate, cn: reach.controlled?.n, bouts: reach.bouts },
                    { k: "Height", corr_win: height.corr_win, corr_sig_diff: height.corr_sig_diff, controlled: height.controlled?.win_rate, cn: height.controlled?.n, bouts: height.bouts },
                  ]} specs={[
                    { key: "k", header: "" },
                    { key: "corr_win", header: "r with winning", fmt: "dec3" },
                    { key: "corr_sig_diff", header: "r with strike diff/min", fmt: "dec3" },
                    { key: "controlled", header: "Win % (other equal)", fmt: "pct", title: "Advantage when the other measurement differs by ≤ 1 inch" },
                    { key: "cn", header: "n", fmt: "int" },
                  ]} />
                  <Explain>r = Pearson correlation of the inch difference with winning (1/0) and with the strike differential per minute (0 = no relation). "Other equal" isolates each measurement: reach advantage with heights within an inch, and vice versa.</Explain>
                </Card>
                <Card title="Age curve" sub="Win % by age at the bout vs what Elo expected">
                  <VBars data={curve} xKey="age" fmt="pct" refValue={0.5}
                    series={[{ key: "win_rate", label: "Win %", color: c.series[0] }, { key: "elo_expected", label: "Elo-expected", color: c.series[2] }]}
                    extra={(r) => `${num(r.n)} bouts · ${pp(r.vs_elo)} vs Elo`} />
                  <Table rows={curve} specs={[{ key: "age", header: "Age" }, ...WL_SPECS]} />
                </Card>
              </div>
              {byDiv.length > 0 && (
                <Card title="Age curve by division" sub="Win % per age bracket (cells need ≥ 30 bouts)">
                  <HeatTable rows={byDiv.map((r) => r.division)} cols={brackets} rowLabel="Division" colLabel="Age"
                    cell={(r, col) => {
                      const x = byDiv.find((k) => k.division === r)?.cells?.[col];
                      return x ? { value: x.win_rate ?? null, n: x.n } : null;
                    }} />
                </Card>
              )}
              <div className="grid grid-2">
                <Card title="Age gap" sub="Win % of the younger fighter">
                  <Table rows={gap} specs={[{ key: "gap", header: "Gap" }, ...WL_SPECS]} />
                </Card>
                <Card title="Stance match-ups" sub="Win % of the first-named stance">
                  <Table rows={arr(stance.matchups)} specs={[{ key: "matchup", header: "Match-up", strong: true }, ...WL_SPECS]} />
                  <Table rows={arr(stance.by_era)} specs={[
                    { key: "era", header: "Era" },
                    { key: "southpaw_share", header: "Southpaw share", fmt: "pct" },
                    { key: "switch_share", header: "Switch share", fmt: "pct" },
                    { key: "southpaw_vs_orthodox_win_rate", header: "Southpaw vs orth.", fmt: "pct" },
                    { key: "southpaw_vs_orthodox_n", header: "n", fmt: "int" },
                  ]} />
                </Card>
              </div>
              <div className="grid grid-2">
                <Card title="Age of title-fight winners" sub="Undisputed or interim title-bout wins" flush>
                  <Table rows={arr(champs.by_division)} specs={[
                    { key: "division", header: "Division", strong: true },
                    { key: "title_wins", header: "Title wins", fmt: "int" },
                    { key: "mean_age", header: "Mean age", fmt: "dec1" },
                    { key: "median_age", header: "Median", fmt: "dec1" },
                    { key: "first_title_age", header: "First title", fmt: "dec1" },
                    { key: "first_title_n", header: "n", fmt: "int" },
                  ]} />
                </Card>
                <Card title="Youngest and oldest title-fight winners" flush>
                  <Table rows={[...arr(champs.youngest).slice(0, 5).map((r) => ({ ...r, k: "Youngest" })), ...arr(champs.oldest).slice(0, 5).map((r) => ({ ...r, k: "Oldest" }))]} specs={[
                    { key: "k", header: "" },
                    { key: "name", header: "Fighter", render: fighterCell("fighter_id", "name", (r) => r.division) },
                    { key: "age", header: "Age", fmt: "dec1", strong: true },
                    { key: "date", header: "Date", render: (r) => <span className="small nowrap">{r.date}</span> },
                  ]} />
                </Card>
              </div>
              <div className="grid grid-2">
                <Card title="Body measurements by division" sub="Fighters with known height and reach" flush>
                  <Table rows={arr(d.measurements)} specs={[
                    { key: "division", header: "Division", strong: true },
                    { key: "fighters", header: "Fighters", fmt: "int" },
                    { key: "height_in", header: "Height", fmt: "inch" },
                    { key: "reach_in", header: "Reach", fmt: "inch" },
                    { key: "ape_index_in", header: "Reach − height", fmt: "inch" },
                    { key: "mean_age", header: "Mean age", fmt: "dec1" },
                  ]} />
                </Card>
                <Card title="Average age by year" sub="Mean age of the fighters in each year's bouts">
                  <Lines data={arr(d.age_by_year)} xKey="year" fmt="dec1" series={[{ key: "mean_age", label: "Mean age", color: c.series[0] }]} extra={(r) => `${num(r.appearances)} appearances`} />
                </Card>
              </div>
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
