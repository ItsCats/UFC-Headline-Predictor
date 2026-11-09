/** Small status / category badges. Status colours always ship with a text label (never colour alone). */
import type { Confidence, RosterStatus } from "../api/types";
import { EVENT_TYPE_LABEL, rankLabel } from "../lib/format";

export function Badge({ children, tone, title }: { children: React.ReactNode; tone?: string; title?: string }) {
  return (
    <span className={`badge${tone ? ` badge-${tone}` : ""}`} title={title}>
      {children}
    </span>
  );
}

const STATUS_TONE: Record<string, string> = {
  ok: "good",
  succeeded: "good",
  success: "good",
  degraded: "warning",
  stale: "warning",
  queued: "outline",
  running: "blue",
  blocked: "serious",
  down: "critical",
  failed: "critical",
  error: "critical",
  disabled: "outline",
  unknown: "outline",
};

/** Coloured status pill with a dot + label, e.g. ok / degraded / stale / blocked / down. */
export function StatusPill({ status, stale }: { status: string | null | undefined; stale?: boolean }) {
  const s = (status ?? "unknown").toLowerCase();
  const tone = STATUS_TONE[s] ?? "outline";
  return (
    <span className="row" style={{ gap: 4 }}>
      <span className={`badge badge-${tone}`}>
        <span className="dot" aria-hidden="true" />
        {s}
      </span>
      {stale && s !== "stale" && (
        <span className="badge badge-warning" title="Data from this source is older than expected">
          stale
        </span>
      )}
    </span>
  );
}

export function SeverityBadge({ severity }: { severity: string }) {
  const s = severity.toLowerCase();
  const tone = s === "error" || s === "critical" ? "critical" : s === "warning" || s === "warn" ? "warning" : "outline";
  return <span className={`badge badge-${tone}`}>{s}</span>;
}

export function EventTypeBadge({ type }: { type: string }) {
  const tone = type === "numbered" ? "accent" : type === "fight_night" ? "blue" : type === "tuf_finale" ? "violet" : "outline";
  return <span className={`badge badge-${tone}`}>{EVENT_TYPE_LABEL[type] ?? type}</span>;
}

export function ConfidenceBadge({ confidence }: { confidence: Confidence | null }) {
  if (!confidence) return <span className="badge badge-outline">confidence n/a</span>;
  const tone = confidence === "high" ? "good" : confidence === "medium" ? "warning" : "outline";
  return (
    <span className={`badge badge-${tone}`} title="Model confidence in its top pick">
      {confidence} confidence
    </span>
  );
}

export function RankBadge({ rank, interim, champion }: { rank: number | null; interim?: boolean; champion?: boolean }) {
  if (champion || rank === 0) {
    return (
      <span className="badge badge-gold" title={interim ? "Interim champion" : "Champion"}>
        {interim ? "IC" : "C"}
      </span>
    );
  }
  return (
    <span className={`badge ${rank === null ? "badge-outline" : ""}`} title={rank === null ? "Unranked / unknown" : `Ranked #${rank}`}>
      {rankLabel(rank)}
    </span>
  );
}

export function ResultBadge({ result }: { result: string }) {
  const tone = result === "W" ? "good" : result === "L" ? "critical" : "outline";
  return <span className={`badge badge-${tone}`} style={{ minWidth: 26, justifyContent: "center" }}>{result}</span>;
}

/** Retired / released / suspended marker; renders nothing for fighters on the roster (or unknown status). */
export function RosterBadge({ status }: { status?: RosterStatus | null }) {
  if (!status || status.code === "active") return null;
  const label = status.code === "retired" ? "Retired" : status.code === "released" ? "Released"
    : status.code === "suspended" ? "Suspended" : status.code === "inactive" ? "Inactive" : "Not on roster";
  const tone = status.code === "suspended" ? "warning" : "outline";
  const when = status.date ? ` (${status.date})` : "";
  const source = status.code === "inactive" ? "Based on the fighter's last UFC bout." : "Source: Wikipedia, List of current UFC fighters.";
  return <Badge tone={tone} title={`${status.label}${status.code === "inactive" ? "" : when}. ${source}`}>{label}</Badge>;
}
