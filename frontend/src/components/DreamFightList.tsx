import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import { pct } from "../lib/format";
import { Card } from "./Common";

/** List of the curated dream fights (the /dream-fights hub, and "more" on each dream fight / the simulator). */
export function DreamFightList({ exclude, title = "More dream fights" }: { exclude?: string; title?: string }) {
  const st = useApi((s) => api.dreamFights(s), []);
  const items = (st.data?.fights ?? []).filter((x) => x.slug !== exclude);
  if (!items.length) return null;
  return (
    <Card title={title} sub="Famous match-ups that never happened, each fighter as they were in a chosen year">
      <ul className="link-list">
        {items.map((x) => (
          <li key={x.slug}>
            <Link to={`/dream-fights/${x.slug}`}>{x.label}</Link>{" "}
            <span className="muted small">· {x.summary.winner} {pct(x.summary.p_win, 0)}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}
