/**
 * Displays an API (or client) error: component, message, hint, and a collapsible traceback when present.
 */
import type { ApiError } from "../api/client";
import { IconError, IconRefresh } from "./Icons";

interface Props {
  error: ApiError;
  onRetry?: () => void;
  /** Short context, e.g. "Could not load the dashboard". */
  title?: string;
}

export function ErrorPanel({ error, onRetry, title }: Props) {
  const details =
    error.details === null || error.details === undefined
      ? null
      : typeof error.details === "string"
        ? error.details
        : JSON.stringify(error.details, null, 2);
  return (
    <div className="alert alert-error" role="alert">
      <IconError />
      <div className="alert-body">
        <div className="spread">
          <div className="alert-title">{title ?? "Request failed"}</div>
          {onRetry && (
            <button type="button" className="btn btn-sm" onClick={onRetry}>
              <IconRefresh size={14} /> Retry
            </button>
          )}
        </div>
        <div className="error-meta">
          <span className="badge badge-critical" title="Component that reported the error">
            {error.component}
          </span>
          <span className="badge badge-outline">{error.type}</span>
          {error.status > 0 && <span className="badge badge-outline">HTTP {error.status}</span>}
        </div>
        <div>{error.message}</div>
        {error.hint && (
          <div className="hint">
            <strong>Hint:</strong> {error.hint}
          </div>
        )}
        {details && details !== "{}" && (
          <details className="disclosure">
            <summary>Details</summary>
            <pre className="code">{details}</pre>
          </details>
        )}
        {error.traceback && (
          <details className="trace">
            <summary>Traceback</summary>
            <pre className="code">{error.traceback}</pre>
          </details>
        )}
      </div>
    </div>
  );
}
