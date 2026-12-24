/**
 * "Can you trust the fight picks?" - the trust kit of the best model sites: confidence labels with their hit rates,
 * calibration, Brier score and simple baselines on the same fights, tested and live results kept apart.
 */
import { useEffect } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { TierStat } from "../api/types";
import { num, pct } from "../lib/format";
import { Card } from "./Common";
import { ModelName } from "./ModelName";

function TierTable({ rows, caption }: { rows: TierStat[]; caption: string }) {
  return (
    <div className="table-scroll">
      <table className="table">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr><th>Label</th><th>Win probability</th><th className="num">Fights</th><th className="num">Winner right</th></tr>
        </thead>
        <tbody>
          {rows.map((t) => (
            <tr key={t.tier}>
              <td><span className={`badge tier-badge tier-${t.tier.toLowerCase().replace(/[^a-z]/g, "")}`}>{t.tier}</span></td>
              <td className="tabular">{pct(t.from, 0)}–{pct(t.to, 0)}</td>
              <td className="num">{num(t.n)}</td>
              <td className="num strong">{t.rate === null ? "—" : pct(t.rate, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TrustPanel() {
  const st = useApi((s) => api.trust(s), []);
  const t = st.data;
  useEffect(() => {   // /model#confidence (from the confidence labels on every pick)
    if (t && window.location.hash === "#confidence") document.getElementById("confidence")?.scrollIntoView({ block: "start" });
  }, [t]);
  if (!t || !t.tested?.n) return null;
  const live = t.live;
  return (
    <div id="confidence" style={{ scrollMarginTop: 80 }}>
      <Card title={<>Can you trust <ModelName kind="fight" strong={false} />'s fight picks?</>} sub="Confidence labels, calibration and simple baselines - misses included">
        <div className="grid grid-2" style={{ gap: 18 }}>
          <div>
            <h3 className="small strong" style={{ margin: "0 0 6px" }}>Stats-only picks tested on {num(t.tested.n)} past fights{t.tested.years ? ` (${t.tested.years[0]}–${t.tested.years[1]})` : ""}</h3>
            <TierTable rows={t.tested.tiers} caption="Tested accuracy by confidence label" />
            <p className="tiny muted" style={{ margin: "6px 0 0" }}>
              Each year predicted by a model trained only on earlier years. Overall {pct(t.tested.rate ?? 0, 1)} winners
              {t.tested.brier !== undefined ? ` · Brier score ${t.tested.brier.toFixed(3)} (always saying 50% scores 0.250; lower is better)` : ""}.
            </p>
          </div>
          <div>
            <h3 className="small strong" style={{ margin: "0 0 6px" }}>
              Live picks{live.n ? ` - ${num(live.n)} fights over ${live.events ?? 0} events` : ""}
            </h3>
            {live.n ? (
              <>
                <TierTable rows={live.tiers} caption="Live accuracy by confidence label" />
                <p className="tiny muted" style={{ margin: "6px 0 0" }}>The last pick published before fight night, scored afterwards. Overall {pct(live.rate ?? 0, 0)}.</p>
              </>
            ) : (
              <p className="small muted">Live picks are scored after every event - the record starts filling in now.</p>
            )}
          </div>
        </div>
        {t.baselines.length > 0 && (
          <>
            <h3 className="small strong" style={{ margin: "16px 0 6px" }}>Compared with simple rules, on the same fights</h3>
            <ul className="link-list small">
              {t.baselines.map((b) => (
                <li key={b.key}>
                  {b.label}: <strong>{pct(b.rate, 1)}</strong> · the model: <strong>{pct(b.model_rate, 1)}</strong>{" "}
                  <span className="muted">({num(b.n)} fights{b.disagreements ? `; when the model disagreed with the favourite it was right ${b.model_right_when_disagree} of ${b.disagreements} times` : ""})</span>
                </li>
              ))}
            </ul>
          </>
        )}
        <p className="tiny muted" style={{ margin: "12px 0 0" }}>
          {t.note}{" "}
          {t.version?.default === "stats" ? (
            <>The default picks are the stats-only ones. They never see the odds of the fight they pick, but one of their ratings looks at who
              was favoured in each fighter's earlier fights. That version has more winners right live so far
              {t.version.live.n ? ` (${t.version.live.stats.winner_hits} of ${t.version.live.n}, against ${t.version.live.market.winner_hits} with betting odds)` : ""}.
              Tested on past fights, the version with betting odds picked the winner about as often as the favourite; the site switches to it by itself if
              it takes the lead.</>
          ) : (
            <>The default picks also use who the betting favourite is when a line exists; tested on the same fights that version picks
              the winner about as often as the favourite (see the accuracy tiles above each card's picks). The site switches to the stats-only version by
              itself if that one takes the lead in the live record.</>
          )}{" "}See also the <Link to="/upsets">biggest upsets by the numbers</Link> and the{" "}
          <Link to="/predictable-fighters">most and least predictable fighters</Link>.
          {" "}Picks by <ModelName kind="fight" strong={false} />{t.model.trained_at ? `, trained ${t.model.trained_at.slice(0, 10)}${t.model.n_bouts ? ` on ${num(t.model.n_bouts)} UFC fights` : ""}` : ""}.
        </p>
      </Card>
    </div>
  );
}
