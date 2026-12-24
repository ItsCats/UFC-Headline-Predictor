/**
 * Which KnockoutCast version the picks show: "market" (with betting odds) or "stats" (stats only).
 * The site publishes the version with the better live record (versions.py), so the default comes with the data. A visitor
 * who picks one keeps it: the choice is remembered in this browser and every picks view on the page switches together.
 */
import { useEffect, useState } from "react";
import type { BoutPick } from "../api/types";

export type PickVariant = "market" | "stats";
const KEY = "mmap.pickVariant";
const EVENT = "mmap:pick-variant";

function read(): PickVariant | null {
  try {
    const v = localStorage.getItem(KEY);
    return v === "stats" || v === "market" ? v : null;
  } catch {
    return null;
  }
}

/** The visitor's own choice (null: none yet - show the published version). */
export function usePickVariant(): [PickVariant | null, (v: PickVariant) => void] {
  const [v, setV] = useState<PickVariant | null>(read);
  useEffect(() => {
    const on = () => setV(read());
    window.addEventListener(EVENT, on);
    return () => window.removeEventListener(EVENT, on);
  }, []);
  const set = (nv: PickVariant) => {
    try {
      localStorage.setItem(KEY, nv);
    } catch {
      /* storage unavailable: this page only */
    }
    setV(nv);
    window.dispatchEvent(new Event(EVENT));
  };
  return [v, set];
}

/** The bout as the chosen version predicts it (no choice: as published). Without a betting line both are the same. */
export function applyVariant(b: BoutPick, v: PickVariant | null): BoutPick {
  if (v === "stats" && b.stats_only) return { ...b, ...b.stats_only, variant: "stats" };
  if (v === "market" && b.with_odds) return { ...b, ...b.with_odds, variant: "market" };
  return b;
}

/** The version a bout is shown in: the visitor's choice, else the site's default. */
export function shownVariant(b: BoutPick, v: PickVariant | null): PickVariant {
  return v ?? b.default_version ?? b.variant ?? "market";
}
