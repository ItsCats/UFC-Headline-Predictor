/** Right / wrong marks for a logged pick against the result (results pages and the homepage banner). */
import type { ResultsSummary } from "../api/types";

export function PickMark({ outcome, methodHit }: { outcome: string | null | undefined; methodHit?: boolean | null }) {
  if (outcome === "correct")
    return <span className="badge badge-good" title={methodHit ? "Right winner and method" : "Right winner"}>✓ right{methodHit ? " + method" : ""}</span>;
  if (outcome === "wrong") return <span className="badge badge-critical" title="Wrong winner">✗ wrong</span>;
  return <span className="badge badge-outline">{outcome ?? "—"}</span>;
}

/** "10/14 winners (71%) · 4 methods" */
export function summaryText(s: ResultsSummary | null | undefined): string {
  if (!s || !s.scored) return "results pending";
  return `${s.winner_hits}/${s.scored} winners (${Math.round((100 * s.winner_hits) / s.scored)}%) · ${s.method_hits} method${s.method_hits === 1 ? "" : "s"}`;
}

export const METHOD_SHORT: Record<string, string> = {
  DEC_U: "Decision", DEC_S: "Decision", DEC_M: "Decision", SUB: "Submission", "KO/TKO": "KO/TKO", Decision: "Decision", Submission: "Submission",
};
