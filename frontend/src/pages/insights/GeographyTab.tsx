/** Geography: countries and regions - style, foreign record, home vs away, debuts, titles, per-capita, head-to-head. */
import { useState } from "react";
import { Card } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { num, pct } from "../../lib/format";
import { ResponseMeta } from "./shared";
import { abbrev, arr, Explain, HBars, HeatTable, isNum, Kpis, Pick, pp, Table, useDeep, useDeepFilters, WL_SPECS, type Fmt, type Row, type Spec } from "./deep";

type Metric = "foreign_win_rate" | "ko_share" | "sub_share" | "avg_fight_minutes" | "fighters_per_million" | "debut_win_rate" | "home_gap" | "title_win_rate";
const METRICS: { key: Metric; label: string; fmt: Fmt; asc?: boolean; min?: (r: Row) => boolean; note: string }[] = [
  { key: "foreign_win_rate", label: "Win % vs foreigners", fmt: "pct", min: (r) => r.foreign_n >= 40, note: "Record against opponents of another nationality (min. 40 bouts)." },
  { key: "ko_share", label: "KO share", fmt: "pct", min: (r) => r.wins >= 25, note: "Share of wins by KO/TKO (min. 25 wins)." },
  { key: "sub_share", label: "Submission capital", fmt: "pct", min: (r) => r.wins >= 25, note: "Share of wins by submission (min. 25 wins)." },
  { key: "avg_fight_minutes", label: "Shortest fights", fmt: "dec2", asc: true, min: (r) => r.bouts >= 40, note: "Mean fight minutes, shortest first (min. 40 bouts)." },
  { key: "fighters_per_million", label: "Fighters / million", fmt: "dec2", note: "Distinct UFC fighters per million inhabitants (World Bank population)." },
  { key: "debut_win_rate", label: "Debut win %", fmt: "pct", min: (r) => r.debut_wins + r.debut_losses >= 10, note: "Result of the fighters' first UFC bout (min. 10 debuts)." },
  { key: "home_gap", label: "Home − away", fmt: "pp", min: (r) => r.home_wins + r.home_losses >= 15 && r.away_wins + r.away_losses >= 15, note: "Win % at home minus win % abroad, foreign opponents only (min. 15 bouts each)." },
  { key: "title_win_rate", label: "Title-fight win %", fmt: "pct", min: (r) => r.title_wins + r.title_losses >= 5, note: "Record in UFC title bouts (min. 5 title bouts)." },
];

const COUNTRY_SPECS: Spec[] = [
  { key: "country", header: "Country", render: (r) => (
    <span className="stack" style={{ gap: 0 }}><span className="strong nowrap">{r.country}</span><span className="tiny muted nowrap">{r.region ?? ""}</span></span>
  ) },
  { key: "fighters", header: "Fighters", fmt: "int" },
  { key: "bouts", header: "Bouts", fmt: "int" },
  { key: "win_rate", header: "Win %", fmt: "pct" },
  { key: "foreign_win_rate", header: "Win % vs foreign", fmt: "pct", strong: true },
  { key: "vs_elo", header: "vs Elo", fmt: "pp" },
  { key: "ko_share", header: "KO share", fmt: "pct" },
  { key: "sub_share", header: "Sub share", fmt: "pct" },
  { key: "finish_share", header: "Finish share", fmt: "pct" },
  { key: "avg_fight_minutes", header: "Avg min", fmt: "dec2" },
  { key: "home_win_rate", header: "Home win %", fmt: "pct" },
  { key: "away_win_rate", header: "Away win %", fmt: "pct" },
  { key: "debut_win_rate", header: "Debut win %", fmt: "pct" },
  { key: "title_wins", header: "Title W", fmt: "int" },
  { key: "title_losses", header: "Title L", fmt: "int" },
  { key: "title_win_rate", header: "Title win %", fmt: "pct" },
  { key: "champions", header: "Champions", fmt: "int" },
  { key: "champion_age", header: "Champ. age", fmt: "dec1", title: "Mean age at first title-bout win" },
  { key: "fighters_per_million", header: "Per million", fmt: "dec2" },
];

export function GeographyTab() {
  const f = useDeepFilters();
  const st = useDeep("geography", f.query);
  const [metric, setMetric] = useState<Metric>("foreign_win_rate");
  return (
    <div className="stack">
      {f.bar}
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Geography unavailable">
        {(d) => {
          const countries = arr(d.countries).map((r): Row => ({
            ...r,
            home_gap: isNum(r.home_win_rate) && isNum(r.away_win_rate) ? r.home_win_rate - r.away_win_rate : null,
          }));
          const regions = arr(d.regions);
          const spec = METRICS.find((m) => m.key === metric)!;
          const chartRows = countries
            .filter((r) => isNum(r[metric]) && (!spec.min || spec.min(r)))
            .sort((a, b) => (spec.asc ? a[metric] - b[metric] : b[metric] - a[metric]))
            .slice(0, 15);
          const home = d.home_advantage as Row | null;
          const travel = d.travel as Row | null;
          const cis = regions.find((r) => r.region === "CIS & Caucasus");
          const subCap = [...countries].filter((r) => r.wins >= 25 && isNum(r.sub_share)).sort((a, b) => b.sub_share - a.sub_share)[0];
          const rh = d.region_h2h as Row;
          const ch = d.country_h2h as Row;
          const cellOf = (cells: Row[]) => (r: string, c: string) => {
            const x = cells.find((k) => k.row === r && k.col === c);
            return x ? { value: isNum(x.win_rate) ? x.win_rate : null, n: x.n } : null;
          };
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Home advantage", value: home ? pct(home.overall?.win_rate) : "—", note: home ? `${num(home.overall?.n)} bouts · ${pp(home.overall?.vs_elo)} vs Elo` : undefined, title: "Fighter from the host country vs a foreign opponent" },
                { label: "Local region vs visitors", value: travel ? pct(travel.overall?.win_rate) : "—", note: travel ? `${num(travel.overall?.n)} bouts · ${pp(travel.overall?.vs_elo)} vs Elo` : undefined },
                { label: "CIS & Caucasus vs others", value: cis ? pct(cis.foreign_win_rate) : "—", note: cis ? `${num(cis.foreign_n)} bouts · ${pp(cis.vs_elo)} vs Elo` : undefined },
                { label: "Submission capital", value: subCap?.country ?? "—", note: subCap ? `${pct(subCap.sub_share)} of ${subCap.wins} wins` : undefined },
              ]} />
              <Card title="Country comparison" sub={spec.note} actions={<Pick label="Metric" value={metric} onChange={setMetric} options={METRICS.map((m) => ({ key: m.key, label: m.label }))} />}>
                <HBars rows={chartRows} labelKey="country" valueKey={metric} valueLabel={spec.label} fmt={spec.fmt} domain={spec.fmt === "pp" ? ["auto", "auto"] : [0, "auto"]}
                  refValue={spec.fmt === "pct" && metric !== "ko_share" && metric !== "sub_share" ? 0.5 : spec.fmt === "pp" ? 0 : undefined}
                  extra={(r) => `${num(r.fighters)} fighters · ${num(r.bouts)} bouts · W-L ${r.wins}-${r.losses}`} />
              </Card>
              <Card title="All countries" sub={`${countries.length} countries with ≥ ${d.filters?.min_fighters ?? 5} fighters · click a header to sort · ${d.population_source ?? "population unavailable"}`} flush>
                <Table rows={countries} specs={COUNTRY_SPECS} initialSort={{ key: "bouts", dir: "desc" }} maxHeight={560} />
              </Card>
              <Card title="Regions" sub="Same metrics per region (country grouping used across the app)" flush>
                <Table rows={regions} specs={[{ key: "region", header: "Region", strong: true }, ...COUNTRY_SPECS.slice(1).filter((s) => s.key !== "fighters_per_million")]} initialSort={{ key: "bouts", dir: "desc" }} />
              </Card>
              <div className="stack">
                <Card title="Region vs region" sub="Row region's win % against the column region (green = row wins more)">
                  <HeatTable rows={rh?.regions ?? []} cols={rh?.regions ?? []} cell={cellOf(arr(rh?.cells))} rowLabel="Region" colLabel="Opponent region" />
                  <Explain>Cells need ≥ 15 bouts. Hover a cell for the sample size.</Explain>
                </Card>
                <Card title="Country vs country" sub="The 10 countries with the most UFC bouts">
                  <HeatTable rows={ch?.countries ?? []} cols={ch?.countries ?? []} cell={cellOf(arr(ch?.cells))} rowLabel="Country" colLabel="Opponent country" />
                  <Explain>Abbreviated column headers: {(ch?.countries ?? []).filter((c: string) => abbrev(c) !== c).map((c: string) => `${abbrev(c)} = ${c}`).join(", ") || "none"}.</Explain>
                </Card>
              </div>
              {home && (
                <div className="grid grid-2">
                  <Card title="Home advantage by result" sub="Host-country fighter vs a foreign opponent">
                    <Table rows={arr(home.by_method)} specs={[{ key: "method", header: "Result" }, ...WL_SPECS]} />
                    <Explain>Elo-expected rates show whether home fighters were simply better rated.</Explain>
                  </Card>
                  <Card title="Home advantage by host country" sub="Hosts with ≥ 15 such bouts" flush>
                    <Table rows={arr(home.by_host)} specs={[{ key: "host", header: "Host", strong: true }, ...WL_SPECS]} maxHeight={420} />
                  </Card>
                </div>
              )}
              {(home || travel) && (
                <div className="grid grid-2">
                  {home && (
                    <Card title="Home advantage by era">
                      <Table rows={arr(home.by_era)} specs={[{ key: "era", header: "Era" }, ...WL_SPECS]} />
                    </Card>
                  )}
                  {travel && (
                    <Card title="Travel: local region vs visitors" sub="Fighter in their own region vs an opponent from another region">
                      <Table rows={arr(travel.by_visitor_region)} specs={[{ key: "region", header: "Visitors from" }, ...WL_SPECS]} />
                      <Explain>Win % is the local fighter's; a continent-level proxy for travel (no travel distances are stored).</Explain>
                    </Card>
                  )}
                </div>
              )}
              {arr(d.excluded).length > 0 && (
                <div className="small muted">
                  Below the fighter minimum ({arr(d.excluded).length}): {arr(d.excluded).slice(0, 20).map((e) => `${e.country} (${e.fighters})`).join(", ")}
                  {arr(d.excluded).length > 20 ? ", …" : ""}
                </div>
              )}
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}

