/** Public model names (ufcpredictor/model_names.py writes data/models.json); fallbacks if the file is missing. */
import { useEffect, useState } from "react";

export type ModelKind = "fight" | "headliner" | "champions" | "simulator" | "matchcast" | "bonus";
const FALLBACK: Record<ModelKind, string> = {
  fight: "KnockoutCast", headliner: "CardCast", champions: "CrownCast", simulator: "FightSim", matchcast: "MatchCast", bonus: "BonusCast",
};

let cache: Promise<Record<string, { label: string }>> | null = null;
function load() {
  cache ??= fetch("/data/models.json", { headers: { Accept: "application/json" } })
    .then((r) => (r.ok ? r.json() : {}))
    .catch(() => ({}));
  return cache;
}

/** "KnockoutCast 2.5" (or just "KnockoutCast" until the versions are loaded). */
export function useModelName(kind: ModelKind): string {
  const [label, setLabel] = useState<string>(FALLBACK[kind]);
  useEffect(() => {
    let live = true;
    void load().then((m) => { if (live && m?.[kind]?.label) setLabel(m[kind].label); });
    return () => { live = false; };
  }, [kind]);
  return label;
}
