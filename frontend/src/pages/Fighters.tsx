/** Fighter search: debounced name search over every UFC fighter, division and status filters. */
import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, type FighterStatusGroup } from "../api/client";
import { useApi, useDebounced } from "../api/hooks";
import type { FighterSummary } from "../api/types";
import { RankBadge, ResultBadge, RosterBadge } from "../components/Badges";
import { Card, FighterLink, PageHeader } from "../components/Common";
import { DataTable } from "../components/DataTable";
import { ErrorPanel } from "../components/ErrorPanel";
import { IconSearch } from "../components/Icons";
import { EmptyState, SkeletonLines, Warnings } from "../components/States";
import { DIVISIONS } from "../lib/constants";
import { date, num } from "../lib/format";

type StatusChoice = "" | "active" | "any" | "departed" | "inactive";

export function Fighters() {
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState(params.get("q") ?? "");
  const [division, setDivision] = useState(params.get("division") ?? "");
  // "" = automatic: the active roster when browsing, every fighter when searching by name
  const [statusSel, setStatusSel] = useState<StatusChoice>((params.get("status") as StatusChoice) ?? "");
  const dq = useDebounced(q.trim(), 300);
  const navigate = useNavigate();
  const status: Exclude<StatusChoice, ""> = statusSel || (dq ? "any" : "active");

  // keep the filters in the URL so searches can be bookmarked / shared
  useEffect(() => {
    const next: Record<string, string> = {};
    if (dq) next.q = dq;
    if (division) next.division = division;
    if (statusSel) next.status = statusSel;
    setParams(next, { replace: true });
  }, [dq, division, statusSel, setParams]);

  const st = useApi(
    (s) => api.fighters({
      q: dq, division: division || undefined, active_only: status === "active",
      status: status === "departed" || status === "inactive" ? (status as FighterStatusGroup) : undefined, limit: 100,
    }, s),
    [dq, division, status],
  );

  const rows = st.data?.fighters ?? [];
  return (
    <>
      <PageHeader title="UFC fighter stats & records">Search every UFC fighter - active, retired, released or inactive. Click a fighter for Elo history, fight log, headlining record and more.</PageHeader>
      <Card flush>
        <div style={{ padding: "14px 16px 0" }}>
          <div className="toolbar">
            <label className="field" style={{ flex: "1 1 240px" }}>
              <span>Search</span>
              <span style={{ position: "relative", display: "flex" }}>
                <IconSearch size={15} style={{ position: "absolute", left: 10, top: 11, color: "var(--text-muted)" }} />
                <input className="input" style={{ paddingLeft: 32, width: "100%" }} placeholder="Fighter name" value={q} onChange={(e) => setQ(e.target.value)} autoFocus />
              </span>
            </label>
            <label className="field" style={{ width: 210 }}>
              <span>Division</span>
              <select className="select" value={division} onChange={(e) => setDivision(e.target.value)}>
                <option value="">All divisions</option>
                {DIVISIONS.map((d) => <option key={d} value={d}>{d}</option>)}
              </select>
            </label>
            <label className="field" style={{ width: 230 }}>
              <span>Status</span>
              <select className="select" value={statusSel} onChange={(e) => setStatusSel(e.target.value as StatusChoice)}>
                <option value="">{dq ? "Any status" : "Active roster"}</option>
                <option value="active">Active roster</option>
                <option value="any">Any status (all UFC fighters)</option>
                <option value="departed">Retired / released</option>
                <option value="inactive">Inactive (no UFC fight in 3+ years)</option>
              </select>
            </label>
            <span className="small muted" style={{ marginLeft: "auto", alignSelf: "center" }}>
              {st.loading ? "Searching…" : st.data ? `${rows.length} fighter${rows.length === 1 ? "" : "s"}${rows.length >= 100 ? " (first 100)" : ""}` : ""}
            </span>
          </div>
        </div>
        {st.error && <div style={{ padding: 16 }}><ErrorPanel error={st.error} onRetry={st.reload} title="Fighter search failed" /></div>}
        {st.data?.warnings && <div style={{ padding: "0 16px 12px" }}><Warnings items={st.data.warnings} /></div>}
        {!st.data && !st.error && <div style={{ padding: 16 }}><SkeletonLines lines={8} height={20} /></div>}
        {st.data && (
          <DataTable<FighterSummary>
            rows={rows}
            rowKey={(f) => f.fighter_id}
            onRowClick={(f) => navigate(`/fighters/${encodeURIComponent(f.fighter_id)}`)}
            empty={
              <EmptyState title="No fighters found">
                {status === "active" ? "Try a different spelling or another division, or set Status to \u201cAny status\u201d to include retired, released and inactive fighters." : "Try a different spelling or another division."}
              </EmptyState>
            }
            columns={[
              {
                key: "name",
                header: "Fighter",
                sortValue: (f) => f.name,
                render: (f) => (
                  <div className="stack" style={{ gap: 0 }}>
                    <span className="strong"><FighterLink id={f.fighter_id} name={f.name} /> <RosterBadge status={f.roster_status} /></span>
                    <span className="tiny muted">{f.nationality ?? "nationality unknown"}</span>
                  </div>
                ),
              },
              { key: "division", header: "Division", sortValue: (f) => f.division, render: (f) => <span className="nowrap small">{f.division ?? "—"}</span> },
              {
                key: "rank",
                header: "Rank",
                sortValue: (f) => (f.rank === null ? null : f.rank),
                render: (f) => <RankBadge rank={f.rank} champion={f.is_champion || f.is_interim_champion} interim={f.is_interim_champion} />,
              },
              { key: "record", header: "UFC record", render: (f) => <span className="tabular nowrap">{f.ufc_record}</span> },
              { key: "elo", header: "Elo", numeric: true, sortValue: (f) => f.elo, render: (f) => num(f.elo) },
              {
                key: "streak",
                header: "Streak",
                sortValue: (f) => f.win_streak - f.loss_streak,
                render: (f) => (f.win_streak > 0 ? `W${f.win_streak}` : f.loss_streak > 0 ? `L${f.loss_streak}` : "—"),
              },
              {
                key: "last",
                header: "Last fight",
                sortValue: (f) => f.last_fight?.date,
                render: (f) =>
                  f.last_fight ? (
                    <span className="row nowrap" style={{ gap: 6, flexWrap: "nowrap" }}>
                      <ResultBadge result={f.last_fight.result} />
                      <span className="small">{date(f.last_fight.date)}</span>
                    </span>
                  ) : (
                    "—"
                  ),
              },
              { key: "me", header: "Main events", numeric: true, sortValue: (f) => f.main_events, render: (f) => f.main_events },
              { key: "tf", header: "Title fights", numeric: true, sortValue: (f) => f.title_fights, render: (f) => f.title_fights },
            ]}
          />
        )}
      </Card>
    </>
  );
}
