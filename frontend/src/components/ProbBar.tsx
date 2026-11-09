/** Horizontal probability bar with an optional range overlay. Width is the raw probability (no client normalisation). */
import { prob, probRange } from "../lib/format";

export function ProbBar({
  p,
  range,
  scaleMax = 1,
  color,
}: {
  p: number;
  range?: [number, number] | null;
  /** Value that maps to 100% width (e.g. the top probability, for readability). */
  scaleMax?: number;
  color?: string;
}) {
  const w = (v: number) => `${Math.max(0, Math.min(100, (v / (scaleMax || 1)) * 100))}%`;
  const label = range ? `${prob(p)} (range ${probRange(range)})` : prob(p);
  return (
    <div className="pbar" role="img" aria-label={`Probability ${label}`} title={label}>
      <div className="pbar-fill" style={{ width: w(p), background: color }} />
      {range && <div className="pbar-range" style={{ left: w(range[0]), width: `calc(${w(range[1])} - ${w(range[0])})` }} />}
    </div>
  );
}

/** Small impact bar for explanation factors (|impact| relative to the largest factor). */
export function ImpactBar({ impact, max, direction }: { impact: number; max: number; direction: "up" | "down" }) {
  const pctW = Math.max(4, Math.min(100, (Math.abs(impact) / (max || 1)) * 100));
  return (
    <div className="impact" title={`impact ${impact.toFixed(2)}`} aria-hidden="true">
      <div style={{ width: `${pctW}%`, background: direction === "up" ? "var(--series-3)" : "var(--series-2)" }} />
    </div>
  );
}
