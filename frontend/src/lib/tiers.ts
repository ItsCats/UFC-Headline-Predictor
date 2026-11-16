/** Confidence labels on a pick's win probability (same cut-offs as ufcpredictor/track_record.py TIER_RANGES). */
export type Tier = "Strong" | "Lean" | "Toss-up";

export function tierOf(pWin: number | null | undefined): Tier | null {
  if (pWin === null || pWin === undefined || Number.isNaN(pWin)) return null;
  const p = Math.max(pWin, 1 - pWin);
  return p >= 0.7 ? "Strong" : p >= 0.6 ? "Lean" : "Toss-up";
}

/** A factor's log-odds contribution as approximate percentage points of win chance: dp = p(1 - p) dlogit. */
export function factorPoints(impact: number, pWin: number): number {
  return Math.round(100 * impact * pWin * (1 - pWin));
}
