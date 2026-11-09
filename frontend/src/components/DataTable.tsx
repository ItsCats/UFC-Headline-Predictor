/** Generic, sortable, accessible data table. */
import { Fragment, useMemo, useState, type ReactNode } from "react";

export interface Column<T> {
  key: string;
  header: ReactNode;
  /** Cell renderer; defaults to String(row[key]). */
  render?: (row: T, index: number) => ReactNode;
  /** Sort value; providing it makes the column sortable. */
  sortValue?: (row: T) => number | string | null | undefined;
  numeric?: boolean;
  title?: string;
  className?: string;
  width?: number | string;
}

interface Props<T> {
  columns: Column<T>[];
  rows: T[];
  rowKey: (row: T, index: number) => string | number;
  initialSort?: { key: string; dir: "asc" | "desc" };
  rowClassName?: (row: T) => string | undefined;
  onRowClick?: (row: T) => void;
  compact?: boolean;
  caption?: string;
  maxHeight?: number;
  empty?: ReactNode;
  /** Show only the first `limit` rows after sorting. */
  limit?: number;
  /** Detail content rendered in a full-width row under a row (return null for none). */
  expandedRow?: (row: T) => ReactNode | null;
}

export function DataTable<T>({ columns, rows, rowKey, initialSort, rowClassName, onRowClick, compact, caption, maxHeight, empty, limit, expandedRow }: Props<T>) {
  const [sort, setSort] = useState(initialSort ?? null);

  const sorted = useMemo(() => {
    if (!sort) return rows;
    const col = columns.find((c) => c.key === sort.key);
    if (!col?.sortValue) return rows;
    const sv = col.sortValue;
    const dir = sort.dir === "asc" ? 1 : -1;
    return [...rows].sort((a, b) => {
      const va = sv(a);
      const vb = sv(b);
      // nulls always last regardless of direction
      if (va === null || va === undefined) return vb === null || vb === undefined ? 0 : 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    });
  }, [rows, sort, columns]);

  const toggle = (c: Column<T>) => {
    if (!c.sortValue) return;
    setSort((s) => (s && s.key === c.key ? { key: c.key, dir: s.dir === "desc" ? "asc" : "desc" } : { key: c.key, dir: c.numeric ? "desc" : "asc" }));
  };

  return (
    <div className="table-wrap" style={maxHeight ? { maxHeight, overflowY: "auto" } : undefined}>
      <table className={`table${compact ? " compact" : ""}`}>
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((c) => {
              const active = sort?.key === c.key;
              return (
                <th
                  key={c.key}
                  scope="col"
                  className={`${c.numeric ? "num " : ""}${c.sortValue ? "sortable" : ""}`}
                  title={c.title}
                  style={c.width ? { width: c.width } : undefined}
                  aria-sort={active ? (sort!.dir === "asc" ? "ascending" : "descending") : undefined}
                  onClick={() => toggle(c)}
                  onKeyDown={(e) => {
                    if (c.sortValue && (e.key === "Enter" || e.key === " ")) {
                      e.preventDefault();
                      toggle(c);
                    }
                  }}
                  tabIndex={c.sortValue ? 0 : undefined}
                >
                  {c.header}
                  {c.sortValue && <span className="sort-ind" aria-hidden="true">{active ? (sort!.dir === "asc" ? "▲" : "▼") : ""}</span>}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {sorted.length === 0 ? (
            <tr>
              <td colSpan={columns.length}>{empty ?? <span className="muted">No rows.</span>}</td>
            </tr>
          ) : (
            (limit !== undefined ? sorted.slice(0, limit) : sorted).map((r, i) => {
              const detail = expandedRow?.(r) ?? null;
              const key = rowKey(r, i);
              return (
                <Fragment key={key}>
                  <tr
                    className={rowClassName?.(r)}
                    onClick={onRowClick ? () => onRowClick(r) : undefined}
                    style={onRowClick ? { cursor: "pointer" } : undefined}
                  >
                    {columns.map((c) => (
                      <td key={c.key} className={`${c.numeric ? "num " : ""}${c.className ?? ""}`}>
                        {c.render ? c.render(r, i) : String((r as Record<string, unknown>)[c.key] ?? "—")}
                      </td>
                    ))}
                  </tr>
                  {detail !== null && (
                    <tr className="row-detail">
                      <td colSpan={columns.length}>{detail}</td>
                    </tr>
                  )}
                </Fragment>
              );
            })
          )}
        </tbody>
      </table>
    </div>
  );
}
