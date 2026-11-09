/** Loading skeletons, empty states, warning lists and an async wrapper that picks between them. */
import type { CSSProperties, ReactNode } from "react";
import type { ApiState } from "../api/hooks";
import { ErrorPanel } from "./ErrorPanel";
import { IconAlert, IconEmpty, IconInfo } from "./Icons";

export function Skeleton({ width = "100%", height = 14, style }: { width?: number | string; height?: number | string; style?: CSSProperties }) {
  return <div className="skeleton" style={{ width, height, ...style }} aria-hidden="true" />;
}

export function SkeletonLines({ lines = 4, height = 14 }: { lines?: number; height?: number }) {
  return (
    <div className="stack" style={{ gap: 10 }} aria-busy="true" aria-label="Loading">
      {Array.from({ length: lines }, (_, i) => (
        <Skeleton key={i} height={height} width={`${92 - ((i * 17) % 35)}%`} />
      ))}
    </div>
  );
}

export function SkeletonCard({ height = 180 }: { height?: number }) {
  return (
    <div className="card" aria-busy="true" aria-label="Loading">
      <Skeleton width="40%" height={16} />
      <Skeleton height={height} style={{ marginTop: 14 }} />
    </div>
  );
}

export function EmptyState({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="empty">
      {icon ?? <IconEmpty size={28} />}
      <div className="empty-title">{title}</div>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Warnings({ items, title = "Data warnings" }: { items: string[] | null | undefined; title?: string }) {
  if (!items || items.length === 0) return null;
  return (
    <div className="alert alert-warning" role="status">
      <IconAlert />
      <div className="alert-body">
        <div className="alert-title">{title}</div>
        <ul>
          {items.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}

export function Note({ children, title }: { children: ReactNode; title?: string }) {
  return (
    <div className="alert alert-info">
      <IconInfo />
      <div className="alert-body">
        {title && <div className="alert-title">{title}</div>}
        <div>{children}</div>
      </div>
    </div>
  );
}

/**
 * Render children(data) once loaded; skeleton while the first load runs; ErrorPanel on error.
 * Keeps showing stale data during reloads.
 */
export function Async<T>({
  state,
  children,
  skeleton,
  errorTitle,
}: {
  state: ApiState<T>;
  children: (data: T) => ReactNode;
  skeleton?: ReactNode;
  errorTitle?: string;
}) {
  if (state.error) return <ErrorPanel error={state.error} onRetry={state.reload} title={errorTitle} />;
  if (state.data === null) return <>{skeleton ?? <SkeletonLines />}</>;
  return <>{children(state.data)}</>;
}
