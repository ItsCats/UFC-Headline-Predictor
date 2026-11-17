/**
 * KnockoutCast variant shown on the site: "market" (with betting odds, the default) or "stats" (stats only).
 * Remembered in this browser; every picks view on the page switches together.
 */
import { useEffect, useState } from "react";
import type { BoutPick } from "../api/types";

export type PickVariant = "market" | "stats";
const KEY = "mmap.pickVariant";
const EVENT = "mmap:pick-variant";

function read(): PickVariant {
  try {
    return localStorage.getItem(KEY) === "stats" ? "stats" : "market";
  } catch {
    return "market";
  }
}

export function usePickVariant(): [PickVariant, (v: PickVariant) => void] {
  const [v, setV] = useState<PickVariant>(read);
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

/** The bout as the chosen variant predicts it (stats only swaps in the stats-only fields when they exist). */
export function applyVariant(b: BoutPick, v: PickVariant): BoutPick {
  if (v === "stats" && b.stats_only) return { ...b, ...b.stats_only, variant: "stats" };
  return b;
}
