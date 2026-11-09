/**
 * Insights - the stats explorer: countries, divisions, trends, leaders, methods by round, upsets.
 * Every tab shows the backend's `definitions` so each number is explained.
 */
import { useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import { normalizeOverview } from "../api/insights";
import { PageHeader, StatTile, Tabs } from "../components/Common";
import { ErrorPanel } from "../components/ErrorPanel";
import { SkeletonCard } from "../components/States";
import { date, humanize, num, pct } from "../lib/format";
import { CountriesTab } from "./insights/CountriesTab";
import { DivisionsTab } from "./insights/DivisionsTab";
import { LeadersTab } from "./insights/LeadersTab";
import { MethodsTab } from "./insights/MethodsTab";
import { TrendsTab } from "./insights/TrendsTab";
import { UpsetsTab } from "./insights/UpsetsTab";
import { Highlights } from "./insights/shared";

const TABS = [
  { key: "countries", label: "Countries" },
  { key: "divisions", label: "Divisions" },
  { key: "trends", label: "Trends" },
  { key: "leaders", label: "Leaders" },
  { key: "methods", label: "Methods by round" },
  { key: "upsets", label: "Biggest upsets" },
] as const;
type TabKey = (typeof TABS)[number]["key"];

const PREFERRED_TOTALS = ["events", "bouts", "fighters", "countries"];

function Overview() {
  const st = useApi((s) => api.insights("overview", {}, s).then(normalizeOverview), []);
  if (st.error) return <ErrorPanel error={st.error} onRetry={st.reload} title="Overview unavailable" />;
  if (!st.data) return <div className="grid grid-4">{[0, 1, 2, 3].map((i) => <SkeletonCard key={i} height={30} />)}</div>;
  const d = st.data;
  const keys = [...PREFERRED_TOTALS.filter((k) => k in d.totals), ...Object.keys(d.totals).filter((k) => !PREFERRED_TOTALS.includes(k) && typeof d.totals[k] === "number")].slice(0, 4);
  const topMethods = [...d.method_split].sort((a, b) => b.count - a.count).slice(0, 3);
  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="grid grid-4">
        {keys.map((k) => (
          <StatTile key={k} label={humanize(k)} value={typeof d.totals[k] === "number" ? num(d.totals[k] as number) : String(d.totals[k] ?? "—")} />
        ))}
      </div>
      <div className="small secondary">
        {d.date_range && (d.date_range.start || d.date_range.end) && (
          <>Data from {date(d.date_range.start)} to {date(d.date_range.end)}. </>
        )}
        {d.finish_rate !== null && <>Overall finish rate {pct(d.finish_rate)}. </>}
        {topMethods.length > 0 && <>Methods: {topMethods.map((m) => `${m.method} ${pct(m.share)}`).join(" · ")}.</>}
        {d.note && <span className="muted"> {d.note}</span>}
      </div>
      <Highlights items={d.highlights} />
    </div>
  );
}

export function Insights() {
  const [params, setParams] = useSearchParams();
  const raw = params.get("tab");
  const tab: TabKey = TABS.some((t) => t.key === raw) ? (raw as TabKey) : "countries";
  return (
    <>
      <PageHeader title="Insights">
        Explore the history of the UFC: which countries produce the best fighters, which divisions get the most knockouts, how the sport has
        changed, and who leads the record books.
      </PageHeader>
      <div className="stack">
        <Overview />
        <div>
          <Tabs label="Insights sections" tabs={[...TABS]} value={tab} onChange={(k) => setParams({ tab: k }, { replace: true })} />
          {tab === "countries" && <CountriesTab />}
          {tab === "divisions" && <DivisionsTab />}
          {tab === "trends" && <TrendsTab />}
          {tab === "leaders" && <LeadersTab />}
          {tab === "methods" && <MethodsTab />}
          {tab === "upsets" && <UpsetsTab />}
        </div>
      </div>
    </>
  );
}
