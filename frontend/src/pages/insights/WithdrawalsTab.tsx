/** Withdrawals & late changes: how many days before an event fighters pull out, and why. */
import { Card, FighterLink } from "../../components/Common";
import { Async, SkeletonCard } from "../../components/States";
import { date, num, pct } from "../../lib/format";
import { useChartColors } from "../../lib/theme";
import { ResponseMeta } from "./shared";
import { arr, Explain, HBars, Kpis, Table, useDeep, VBars, type Row } from "./deep";

export function WithdrawalsTab() {
  const st = useDeep("withdrawals", {});
  const c = useChartColors();
  return (
    <div className="stack">
      <Async state={st} skeleton={<SkeletonCard height={420} />} errorTitle="Withdrawal analysis unavailable">
        {(d) => {
          const k = (d.kpis ?? {}) as Row;
          const byDay = arr(d.by_day).map((r) => ({ ...r, day: r.days_before === 0 ? "Fight day" : String(r.days_before) }));
          const buckets = arr(d.buckets);
          const peak = [...buckets].sort((a, b) => b.per_day - a.per_day)[0];
          return (
            <ResponseMeta data={d}>
              <Kpis items={[
                { label: "Bout changes analysed", value: num(d.n), note: k.first_date ? `reported since ${date(k.first_date)}` : undefined },
                { label: "In the final week", value: pct(k.within_7_days), note: "of all withdrawals (7 days or less before the event)" },
                { label: "In the last 2 days", value: pct(k.within_2_days), note: "fight day or the day before (weigh-ins)" },
                { label: "Median", value: k.median_days !== undefined ? `${num(k.median_days)} days` : "—", note: "before the event" },
                { label: "Riskiest window", value: peak?.window ?? "—", note: peak ? `${peak.per_day.toFixed(1)} withdrawals per day` : undefined },
              ]} />
              <Card title="Withdrawals by days before the event" sub="Last 30 days before the fight, one bar per day">
                <VBars data={byDay} xKey="day" fmt="int" series={[{ key: "withdrawals", label: "Withdrawals", color: c.series[0] }]}
                  extra={(r) => `${r.days_before} day${r.days_before === 1 ? "" : "s"} before the event`} />
                <Explain>
                  Day 0 is fight day. The tallest bars sit in the last few days: weigh-in problems, illness and late injuries
                  hit fight week hardest, which is why the predictions update every day.
                </Explain>
              </Card>
              <Card title="Risk per day, by time window" sub="Withdrawals per day in each window - comparable across windows of different length">
                <HBars rows={buckets} labelKey="window" valueKey="per_day" valueLabel="Per day" fmt="dec1"
                  extra={(r) => `${num(r.withdrawals)} withdrawals (${pct(r.share)} of all)`} />
                <Table rows={buckets} specs={[
                  { key: "window", header: "Days before the event", strong: true },
                  { key: "withdrawals", header: "Withdrawals", fmt: "int" },
                  { key: "share", header: "Share", fmt: "pct" },
                  { key: "per_day", header: "Per day", fmt: "dec1", title: "Withdrawals divided by the number of days in the window" },
                ]} />
              </Card>
              <div className="grid grid-2">
                <Card title="Why fighters pull out" sub="Reason given in the report (grouped)" flush>
                  <Table rows={arr(d.reasons)} specs={[
                    { key: "reason", header: "Reason", strong: true },
                    { key: "withdrawals", header: "Count", fmt: "int" },
                    { key: "share", header: "Share", fmt: "pct" },
                    { key: "median_days", header: "Median days before", fmt: "int" },
                    { key: "within_7_days", header: "In final week", fmt: "pct" },
                  ]} />
                </Card>
                <Card title="By event type and year" sub="Numbered (pay-per-view) cards vs Fight Nights" flush>
                  <Table rows={arr(d.by_event_type)} specs={[
                    { key: "event_type", header: "Event type", strong: true, render: (r) => <span className="strong">{r.event_type === "numbered" ? "Numbered (PPV)" : r.event_type === "fight_night" ? "Fight Night" : r.event_type}</span> },
                    { key: "withdrawals", header: "Count", fmt: "int" },
                    { key: "median_days", header: "Median days", fmt: "int" },
                    { key: "within_7_days", header: "In final week", fmt: "pct" },
                  ]} />
                  <Table rows={arr(d.by_year)} specs={[
                    { key: "year", header: "Year", strong: true },
                    { key: "withdrawals", header: "Count", fmt: "int" },
                    { key: "median_days", header: "Median days", fmt: "int" },
                    { key: "within_7_days", header: "In final week", fmt: "pct" },
                  ]} />
                </Card>
              </div>
              <Card title="Latest reported withdrawals" sub="Newest first" flush>
                <Table rows={arr(d.recent)} maxHeight={480} specs={[
                  { key: "note_date", header: "Reported", render: (r) => <span className="nowrap">{date(r.note_date)}</span> },
                  { key: "fighter", header: "Fighter", strong: true, render: (r) => <span className="strong"><FighterLink id={r.fighter_id} name={r.fighter} /></span> },
                  { key: "opponent", header: "Was facing" },
                  { key: "event", header: "Event" },
                  { key: "days_before", header: "Days before", fmt: "int" },
                  { key: "reason", header: "Reason", render: (r) => <span title={r.reason_text ?? undefined}>{r.reason}</span> },
                ]} />
              </Card>
            </ResponseMeta>
          );
        }}
      </Async>
    </div>
  );
}
