/**
 * Number / date formatting helpers. Probabilities are displayed exactly as the API returns them - never normalised.
 */

const NBSP = " ";

/** Fraction (0..1) -> "12.3%". `null` -> "—". */
export function pct(x: number | null | undefined, digits = 1): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return `${(x * 100).toFixed(digits)}%`;
}

/** Probability (0..1) -> "12.3%", tiny values -> "<0.1%". */
export function prob(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  if (x > 0 && x < 0.001) return "<0.1%";
  if (x < 1 && x > 0.999) return ">99.9%";
  return `${(x * 100).toFixed(1)}%`;
}

/** Probability range -> "8.1–14.0%". */
export function probRange(r: [number, number] | null | undefined): string {
  if (!r) return "—";
  return `${prob(r[0]).replace("%", "")}–${prob(r[1])}`;
}

export function num(x: number | null | undefined, digits = 0): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Compact integers: 1234567 -> "1.2M". */
export function compact(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(x);
}

export function bytes(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let v = n;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(i === 0 ? 0 : 1)}${NBSP}${units[i]}`;
}

/** Parse "YYYY-MM-DD" as a local calendar date (not UTC midnight). */
function parseDay(s: string): Date | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (m) return new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  const d = new Date(s);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** "2026-11-14" -> "Sat, Nov 14, 2026". */
export function date(s: string | null | undefined, opts: { weekday?: boolean } = {}): string {
  if (!s) return "—";
  const d = parseDay(s);
  if (!d) return s;
  return d.toLocaleDateString("en-US", {
    weekday: opts.weekday ? "short" : undefined,
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

/** "2026-11" -> "Nov 2026". */
export function month(s: string): string {
  const m = /^(\d{4})-(\d{2})/.exec(s);
  if (!m) return s;
  return new Date(Number(m[1]), Number(m[2]) - 1, 1).toLocaleDateString("en-US", { month: "short", year: "numeric" });
}

/** ISO timestamp -> "Nov 9, 2026, 14:03". */
export function dateTime(s: string | null | undefined): string {
  if (!s) return "—";
  const d = new Date(s);
  if (Number.isNaN(d.getTime())) return s;
  return d.toLocaleString("en-US", { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}

/** ISO timestamp -> "3 h ago" / "in 2 d". */
export function relative(s: string | null | undefined, now: Date = new Date()): string {
  if (!s) return "never";
  const d = new Date(s);
  if (Number.isNaN(d.getTime())) return s;
  const diff = (d.getTime() - now.getTime()) / 1000;
  const abs = Math.abs(diff);
  const fmt = (v: number, u: string) => (diff < 0 ? `${v}${NBSP}${u} ago` : `in ${v}${NBSP}${u}`);
  if (abs < 60) return diff < 0 ? "just now" : "in <1 min";
  if (abs < 3600) return fmt(Math.round(abs / 60), "min");
  if (abs < 86400) return fmt(Math.round(abs / 3600), "h");
  if (abs < 86400 * 60) return fmt(Math.round(abs / 86400), "d");
  return fmt(Math.round(abs / (86400 * 30.4)), "mo");
}

/** days_until -> "Today" / "Tomorrow" / "in 12 days" / "3 days ago". */
export function daysUntil(n: number | null | undefined): string {
  if (n === null || n === undefined) return "date TBD";
  if (n === 0) return "Today";
  if (n === 1) return "Tomorrow";
  if (n < 0) return `${-n} day${n === -1 ? "" : "s"} ago`;
  return `in ${n} days`;
}

/** Rank -> "C", "IC", "#3", "NR". */
export function rankLabel(rank: number | null | undefined, interim = false): string {
  if (rank === null || rank === undefined) return "NR";
  if (rank === 0) return interim ? "IC" : "C";
  return `#${rank}`;
}

export function signed(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return `${x > 0 ? "+" : ""}${x.toFixed(digits)}`;
}

export function inches(x: number | null | undefined): string {
  if (x === null || x === undefined) return "—";
  const ft = Math.floor(x / 12);
  const inch = Math.round(x - ft * 12);
  return `${ft}′${inch}″ (${Math.round(x * 2.54)} cm)`;
}

export const EVENT_TYPE_LABEL: Record<string, string> = {
  numbered: "Numbered",
  fight_night: "Fight Night",
  tuf_finale: "TUF Finale",
  special: "Special",
};

/** "elo_current" -> "Elo current", "ko_wins" -> "KO wins". */
export function humanize(key: string): string {
  const s = key
    .replace(/_/g, " ")
    .replace(/\bko\b/gi, "KO")
    .replace(/\btko\b/gi, "TKO")
    .replace(/\belo\b/gi, "Elo")
    .replace(/\bsub\b/gi, "submission")
    .replace(/\bsig\b/gi, "sig.")
    .replace(/\bufc\b/gi, "UFC")
    .replace(/\bpct\b/gi, "%");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Fixed decimals with null safety: fixed(null) -> "—". */
export function fixed(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return x.toFixed(digits);
}
