/** Layout primitives: cards, stat tiles, tabs, page headers, definitions lists, fighter links. */
import { useEffect, useRef, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type { Definitions } from "../api/types";

export function Card({ title, sub, actions, children, flush, className }: {
  title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; flush?: boolean; className?: string;
}) {
  return (
    <section className={`card${flush ? " card-flush" : ""}${className ? ` ${className}` : ""}`}>
      {(title || actions) && (
        <div className="card-header">
          <div>
            {title && <h2>{title}</h2>}
            {sub && <div className="sub">{sub}</div>}
          </div>
          {actions && <div className="row">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function StatTile({ label, value, note, title }: { label: string; value: ReactNode; note?: ReactNode; title?: string }) {
  return (
    <div className="card stat" title={title}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  );
}

export function PageHeader({ title, children, actions }: { title: string; children?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="page-header">
      <div>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {actions && <div className="row">{actions}</div>}
    </header>
  );
}

export function Tabs<K extends string>({ tabs, value, onChange, label, className }: {
  tabs: { key: K; label: string }[]; value: K; onChange: (k: K) => void; label: string; className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  // keep the selected tab visible when the row scrolls horizontally (phones, many tabs)
  useEffect(() => {
    const el = ref.current;
    const sel = el?.querySelector<HTMLElement>('[aria-selected="true"]');
    if (!el || !sel || el.scrollWidth <= el.clientWidth) return;
    const left = sel.getBoundingClientRect().left - el.getBoundingClientRect().left + el.scrollLeft;
    if (left < el.scrollLeft || left + sel.offsetWidth > el.scrollLeft + el.clientWidth) el.scrollLeft = Math.max(0, left - 16);
  }, [value]);
  return (
    <div ref={ref} className={`tabs${className ? ` ${className}` : ""}`} role="tablist" aria-label={label}>
      {tabs.map((t) => (
        <button key={t.key} type="button" role="tab" className="tab" aria-selected={t.key === value} onClick={() => onChange(t.key)}>
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Segmented<K extends string>({ options, value, onChange, label }: {
  options: { key: K; label: string }[]; value: K; onChange: (k: K) => void; label: string;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.key} type="button" aria-pressed={o.key === value} onClick={() => onChange(o.key)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Renders a response's `definitions` (map, list or string). */
export function DefinitionsBlock({ defs, title = "Definitions" }: { defs: Definitions; title?: string }) {
  if (!defs || (Array.isArray(defs) && defs.length === 0) || (typeof defs === "object" && !Array.isArray(defs) && Object.keys(defs).length === 0)) {
    return null;
  }
  return (
    <details className="disclosure card" open={typeof defs === "string" || (Array.isArray(defs) ? defs.length : Object.keys(defs).length) <= 6}>
      <summary style={{ marginTop: 0, fontWeight: 650, color: "var(--text-primary)" }}>{title}</summary>
      <div className="mt-8">
        {typeof defs === "string" ? (
          <p className="secondary small" style={{ margin: 0 }}>{defs}</p>
        ) : Array.isArray(defs) ? (
          <ul className="secondary small" style={{ margin: 0, paddingLeft: 18 }}>
            {defs.map((d, i) => <li key={i}>{String(d)}</li>)}
          </ul>
        ) : (
          <dl className="defs">
            {Object.entries(defs).map(([k, v]) => (
              <div key={k} style={{ display: "contents" }}>
                <dt>{k}</dt>
                <dd>{typeof v === "string" ? v : JSON.stringify(v)}</dd>
              </div>
            ))}
          </dl>
        )}
      </div>
    </details>
  );
}

export function FighterLink({ id, name }: { id: string | null | undefined; name: string }) {
  if (!id) return <span>{name}</span>;
  return <Link className="flink" to={`/fighters/${encodeURIComponent(id)}`} onClick={(e) => e.stopPropagation()}>{name}</Link>;
}

export function initials(name: string): string {
  const parts = name.split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "?";
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}

