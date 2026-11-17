import { useModelName, type ModelKind } from "../lib/modelNames";

/** The public name + version of one of the site's models, e.g. "KnockoutCast 2.5". */
export function ModelName({ kind, strong = true }: { kind: ModelKind; strong?: boolean }) {
  const label = useModelName(kind);
  return strong ? <strong>{label}</strong> : <>{label}</>;
}
