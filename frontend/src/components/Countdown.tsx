/** Fight-night start times in the visitor's own time zone, with a live countdown (from ESPN's schedule). */
import { useEffect, useState } from "react";

const parse = (s: string | null | undefined) => (s ? new Date(s) : null);

function fmt(d: Date) {
  return d.toLocaleString(undefined, { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short" });
}

function left(ms: number) {
  const m = Math.floor(ms / 60000);
  const d = Math.floor(m / 1440), h = Math.floor((m % 1440) / 60), mm = m % 60;
  return d > 0 ? `${d}d ${h}h ${mm}m` : h > 0 ? `${h}h ${mm}m` : `${mm}m`;
}

export function Countdown({ start }: { start?: { first_bout_utc: string | null; main_card_utc: string | null } | null }) {
  const first = parse(start?.first_bout_utc);
  const main = parse(start?.main_card_utc);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 30000);
    return () => window.clearInterval(t);
  }, []);
  if (!first || Number.isNaN(first.getTime())) return null;
  const target = main && main.getTime() > now ? main : first;
  const live = now >= first.getTime() && now < first.getTime() + 8 * 3600000;
  return (
    <div className="countdown card">
      <div className="countdown-main">
        {live ? <span className="badge badge-accent">Fight night - live now</span>
          : target.getTime() > now ? <><span className="pick-label">{target === main ? "Main card in" : "Starts in"}</span> <strong className="tabular">{left(target.getTime() - now)}</strong></>
          : null}
      </div>
      <div className="small secondary">
        First fight {fmt(first)}{main && main.getTime() !== first.getTime() ? ` · Main card ${fmt(main)}` : ""}
        <span className="tiny muted"> · your time zone · schedule from ESPN, can change</span>
      </div>
    </div>
  );
}
