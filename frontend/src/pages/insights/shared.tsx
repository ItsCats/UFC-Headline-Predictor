/** Shared filter controls and helpers for the Insights tabs. */
import type { ReactNode } from "react";
import { isStaticMode } from "../../api/client";
import { DIVISIONS } from "../../lib/constants";
import { Note, Warnings } from "../../components/States";
import { DefinitionsBlock } from "../../components/Common";
import type { Highlight, InsightsBase } from "../../api/types";
import { num, pct } from "../../lib/format";

const THIS_YEAR = new Date().getFullYear();
export const YEARS = Array.from({ length: THIS_YEAR - 1993 + 1 }, (_, i) => THIS_YEAR - i);

export function SinceYear({ value, onChange }: { value: number | null; onChange: (v: number | null) => void }) {
  return (
    <label className="field" style={{ width: 130 }}>
      <span>Since year</span>
      <select className="select" disabled={isStaticMode()} value={value ?? ""} onChange={(e) => onChange(e.target.value ? Number(e.target.value) : null)}>
        <option value="">All time</option>
        {YEARS.map((y) => <option key={y} value={y}>{y}</option>)}
      </select>
    </label>
  );
}

export function DivisionSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <label className="field" style={{ width: 210 }}>
      <span>Division</span>
      <select className="select" disabled={isStaticMode()} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">All divisions</option>
        {DIVISIONS.map((d) => <option key={d} value={d}>{d}</option>)}
      </select>
    </label>
  );
}

export function NumberSelect({ label, value, options, onChange, width = 120 }: {
  label: string; value: number; options: number[]; onChange: (v: number) => void; width?: number;
}) {
  return (
    <label className="field" style={{ width }}>
      <span>{label}</span>
      <select className="select" disabled={isStaticMode()} value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );
}

/** Static snapshot: the filter controls above are disabled (insights are exported with default filters). */
export function StaticFilterNote() {
  if (!isStaticMode()) return null;
  return <span className="small muted" style={{ alignSelf: "center", paddingBottom: 8 }}>Filters are available in the desktop app.</span>;
}

/** Notes, warnings and definitions that accompany every insights response. */
export function ResponseMeta({ data, children }: { data: InsightsBase; children?: ReactNode }) {
  return (
    <>
      {data.note && <Note>{data.note}</Note>}
      <Warnings items={data.warnings} />
      {children}
      <DefinitionsBlock defs={data.definitions} />
    </>
  );
}

/** "Quick answers" cards (e.g. "Highest KO/TKO rate: Heavyweight"). */
export function Highlights({ items, title = "Quick answers" }: { items: Highlight[]; title?: string }) {
  if (items.length === 0) return null;
  const fmt = (h: Highlight) => {
    if (h.detail) return h.detail;
    if (h.value === null) return "";
    return /rate|share/.test(h.metric ?? "") ? pct(h.value) : num(h.value, Number.isInteger(h.value) ? 0 : 2);
  };
  return (
    <section aria-label={title}>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(210px, 1fr))", gap: 10 }}>
        {items.map((h, i) => (
          <div key={`${h.label}-${i}`} className="champ">
            <span className="div">{h.label}</span>
            <span className="name" title={h.subject}>{h.subject}</span>
            <span className="tiny secondary">{fmt(h)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
