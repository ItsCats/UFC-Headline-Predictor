/**
 * Fight Simulator: any two fighters, each as they were in a chosen year, at a chosen venue, over 3 or 5 rounds.
 * Runs the real fight-pick model in the browser (lib/simModel.ts) on point-in-time snapshots exported by
 * ufcpredictor/simulator.py.
 */
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import type { SimFighter, SimIndexEntry, SimSnapshot, SimVenue } from "../api/types";
import { Card, FighterLink, PageHeader, Segmented } from "../components/Common";
import { DreamFightList } from "../components/DreamFightList";
import { IconAlert } from "../components/Icons";
import { SkeletonCard } from "../components/States";
import { num, pct } from "../lib/format";
import { outcomeProba, pairRow, roundProba, type Row, type SimModel } from "../lib/simModel";
import { ModelName } from "../components/ModelName";

const DIVISIONS = ["Flyweight", "Bantamweight", "Featherweight", "Lightweight", "Welterweight", "Middleweight", "Light Heavyweight",
  "Heavyweight", "Women's Strawweight", "Women's Flyweight", "Women's Bantamweight", "Women's Featherweight"];

// ------------------------------------------------------------------------------------------------ bout inputs

/** simulator.side_for_bout: snapshot features + the bout-specific ones (home crowd, weight-class move). */
function sideForBout(m: SimModel, f: SimFighter, snap: SimSnapshot, division: string, venue: SimVenue): Row {
  const s: Row = {};
  m.side_cols.forEach((c, i) => { s[c] = snap.side[i] === null || snap.side[i] === undefined ? NaN : (snap.side[i] as number); });
  if (f.nationality && venue.country) {
    s.home = f.nationality === venue.country ? 1 : 0;
    s.region_home = f.region && venue.region ? (f.region === venue.region ? 1 : 0) : NaN;
  } else {
    s.home = NaN;
    s.region_home = NaN;
  }
  const nowW = m.div_weight[division.replace("Women's ", "")];
  const lastW = m.div_weight[(snap.weight_class ?? "").replace("Women's ", "")];
  s.weight_move = nowW && lastW ? nowW - lastW : NaN;
  s.h2h_wins = 0;
  return s;
}

function boutContext(m: SimModel, division: string, rounds: number, title: boolean, venue: SimVenue): Row {
  const w = m.div_weight[division.replace("Women's ", "")];
  return { weight_lbs: w ?? NaN, five_rounds: rounds === 5 ? 1 : 0, title: title ? 1 : 0, womens: division.startsWith("Women") ? 1 : 0,
    apex: venue.apex ? 1 : 0, altitude_m: venue.altitude_m || 0 };
}

const v = (m: SimModel, snap: SimSnapshot, col: string): number | null => {
  const i = m.side_cols.indexOf(col);
  const x = i >= 0 ? snap.side[i] : null;
  return x === null || x === undefined || Number.isNaN(x) ? null : x;
};

// ------------------------------------------------------------------------------------------------ fighter picker

function FighterPicker({ label, index, value, year, onPick, onYear, years }: {
  label: string; index: SimIndexEntry[]; value: SimIndexEntry | null; year: number | null; years: number[];
  onPick: (f: SimIndexEntry) => void; onYear: (y: number) => void;
}) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const hits = useMemo(() => {
    const s = q.trim().toLowerCase();
    if (s.length < 2) return [];
    const norm = (t: string) => t.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
    const n = norm(s);
    return index.filter((f) => norm(f.name).includes(n)).slice(0, 8);
  }, [q, index]);
  return (
    <div className="sim-picker">
      <div className="field"><span>{label}</span></div>
      <div className="sim-search">
        <input className="input" placeholder={value ? value.name : "Search any UFC fighter…"} value={q}
          onChange={(e) => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)}
          onBlur={() => setTimeout(() => setOpen(false), 150)} aria-label={`${label}: search fighters`} />
        {open && hits.length > 0 && (
          <ul className="sim-hits" role="listbox">
            {hits.map((f) => (
              <li key={f.id}>
                <button type="button" onMouseDown={(e) => e.preventDefault()} onClick={() => { onPick(f); setQ(""); setOpen(false); }}>
                  <strong>{f.name}</strong>
                  <span className="tiny muted"> {f.division ?? ""} · {f.years[0]}–{f.years[f.years.length - 1]}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
      {value && (
        <div className="row" style={{ gap: 8, marginTop: 8, alignItems: "flex-end" }}>
          <div className="strong" style={{ fontSize: 16 }}>{value.name}</div>
          <label className="field" style={{ width: 110 }}>
            <span>Year</span>
            <select className="select" value={year ?? ""} onChange={(e) => onYear(Number(e.target.value))}>
              {years.map((y) => <option key={y} value={y}>{y}</option>)}
            </select>
          </label>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ page

type Choice = { f: SimIndexEntry | null; year: number | null };

export function Simulator() {
  const [params, setParams] = useSearchParams();
  const model = useApi((s) => api.simModel(s), []);
  const venuesSt = useApi((s) => api.simVenues(s), []);
  const indexSt = useApi((s) => api.simIndex(s), []);
  const index = indexSt.data?.fighters ?? [];
  const venues = venuesSt.data?.venues ?? [];

  const findById = (id: string | null) => (id ? index.find((f) => f.id === id) ?? null : null);
  const findByName = (n: string) => index.find((f) => f.name.toLowerCase() === n.toLowerCase()) ?? null;
  const [a, setA] = useState<Choice>({ f: null, year: null });
  const [b, setB] = useState<Choice>({ f: null, year: null });
  const [venueLabel, setVenueLabel] = useState(params.get("v") ?? "UFC Apex, Las Vegas");
  const [division, setDivision] = useState(params.get("div") ?? "");
  const [rounds, setRounds] = useState<"3" | "5">((params.get("r") as "3" | "5") ?? "5");
  const [title, setTitle] = useState(params.get("t") === "1");

  // initial fighters: from the link, else the example (2018 McGregor vs 2026 Holloway)
  useEffect(() => {
    if (!index.length || a.f || b.f) return;
    const fa = findById(params.get("a")) ?? findByName("Conor McGregor");
    const fb = findById(params.get("b")) ?? findByName("Max Holloway");
    const pickYear = (f: SimIndexEntry | null, want: string | null, dflt: number) =>
      f ? (want && f.years.includes(Number(want)) ? Number(want) : f.years.includes(dflt) ? dflt : f.years[f.years.length - 1]) : null;
    setA({ f: fa, year: pickYear(fa, params.get("ay"), 2018) });
    setB({ f: fb, year: pickYear(fb, params.get("by"), 2026) });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index.length]);

  const fa = useApi((s) => (a.f ? api.simFighter(a.f.id, s) : Promise.resolve(null)), [a.f?.id]);
  const fb = useApi((s) => (b.f ? api.simFighter(b.f.id, s) : Promise.resolve(null)), [b.f?.id]);
  const snapA = fa.data?.snapshots.find((s) => s.year === a.year) ?? null;
  const snapB = fb.data?.snapshots.find((s) => s.year === b.year) ?? null;
  const venue = venues.find((x) => x.label === venueLabel) ?? venues[0];

  // default division: the heavier of the two (unless chosen)
  const autoDiv = useMemo(() => {
    const m = model.data;
    if (!m) return "Lightweight";
    const wa = snapA?.weight_class ?? "";
    const wb = snapB?.weight_class ?? "";
    const w = (d: string) => m.div_weight[d.replace("Women's ", "")] ?? 0;
    const pick = w(wa) >= w(wb) ? wa : wb;
    return DIVISIONS.includes(pick) ? pick : "Lightweight";
  }, [model.data, snapA, snapB]);
  const div = division || autoDiv;

  // keep the link shareable
  useEffect(() => {
    if (!a.f || !b.f) return;
    const p: Record<string, string> = { a: a.f.id, ay: String(a.year), b: b.f.id, by: String(b.year), v: venueLabel, r: rounds };
    if (division) p.div = division;
    if (title) p.t = "1";
    setParams(p, { replace: true });
  }, [a, b, venueLabel, rounds, division, title, setParams]);

  const result = useMemo(() => {
    const m = model.data;
    if (!m || !fa.data || !fb.data || !snapA || !snapB || !venue) return null;
    const A = sideForBout(m, fa.data, snapA, div, venue);
    const B = sideForBout(m, fb.data, snapB, div, venue);
    const r = Number(rounds);
    const ctx = boutContext(m, div, r, title, venue);
    const p = outcomeProba(m, A, B, ctx);
    const x = pairRow(m, A, B, ctx);
    const rko = roundProba(m, false, r, x);
    const rsub = roundProba(m, true, r, x);
    const pa = p[0] + p[1] + p[2];
    const aWins = pa >= 0.5;
    const side = aWins ? 0 : 3;
    const meth = [0, 1, 2].reduce((best, j) => (p[side + j] > p[side + best] ? j : best), 0);
    const methodName = ["KO/TKO", "Submission", "Decision"][meth];
    const rp = meth === 0 ? rko : meth === 1 ? rsub : null;
    const round = rp ? rp.indexOf(Math.max(...rp.slice(0, r))) + 1 : null;
    const byRound = Array.from({ length: r }, (_, k) => (p[0] + p[3]) * rko[k] + (p[1] + p[4]) * rsub[k]);
    return { p, pa, aWins, methodName, pMethod: p[side + meth], pMethodGivenWin: p[side + meth] / (aWins ? pa : 1 - pa), round,
      pRoundGivenMethod: rp && round ? rp[round - 1] : null, byRound, decision: p[2] + p[5], A, B };
  }, [model.data, fa.data, fb.data, snapA, snapB, venue, div, rounds, title]);

  const loading = model.loading || indexSt.loading || venuesSt.loading;
  const nameA = fa.data?.name ?? a.f?.name ?? "Fighter A";
  const nameB = fb.data?.name ?? b.f?.name ?? "Fighter B";
  const mixed = snapA?.weight_class && snapB?.weight_class && snapA.weight_class.startsWith("Women") !== snapB.weight_class.startsWith("Women");

  return (
    <>
      <PageHeader title="UFC fight simulator">
        Pick any two UFC fighters, each as they were in any year of their career, choose the venue and the number of rounds, and see who the
        model thinks wins - and how. For fun: a hypothetical match-up, not a prediction of a real fight.
      </PageHeader>
      {model.error && <div className="alert alert-warning"><IconAlert /><div className="alert-body">The simulator model is not available yet: {model.error.message}</div></div>}
      {loading && !model.data ? <SkeletonCard height={360} /> : (
        <div className="stack">
          <Card title="Set up the fight">
            <div className="sim-setup">
              <FighterPicker label="Red corner" index={index} value={a.f} year={a.year} years={a.f?.years ?? []}
                onPick={(f) => setA({ f, year: f.years[f.years.length - 1] })} onYear={(y) => setA({ ...a, year: y })} />
              <div className="sim-vs" aria-hidden="true">VS</div>
              <FighterPicker label="Blue corner" index={index} value={b.f} year={b.year} years={b.f?.years ?? []}
                onPick={(f) => setB({ f, year: f.years[f.years.length - 1] })} onYear={(y) => setB({ ...b, year: y })} />
            </div>
            <div className="toolbar" style={{ marginTop: 16, marginBottom: 0 }}>
              <label className="field" style={{ width: 260 }}>
                <span>Venue / city</span>
                <select className="select" value={venueLabel} onChange={(e) => setVenueLabel(e.target.value)}>
                  {venues.map((x) => <option key={x.label} value={x.label}>{x.label}{x.altitude_m >= 1000 ? ` (${num(x.altitude_m)} m altitude)` : ""}</option>)}
                </select>
              </label>
              <label className="field" style={{ width: 220 }}>
                <span>Weight class</span>
                <select className="select" value={division} onChange={(e) => setDivision(e.target.value)}>
                  <option value="">Automatic ({autoDiv})</option>
                  {DIVISIONS.map((d) => <option key={d} value={d}>{d}</option>)}
                </select>
              </label>
              <label className="field">
                <span>Rounds</span>
                <Segmented label="Rounds" value={rounds} onChange={setRounds} options={[{ key: "3", label: "3 rounds" }, { key: "5", label: "5 rounds" }]} />
              </label>
              <label className="checkbox" style={{ height: 36 }}>
                <input type="checkbox" checked={title} onChange={(e) => setTitle(e.target.checked)} /> Title fight
              </label>
            </div>
            {mixed && <p className="small" style={{ color: "var(--warning, #b26b00)", margin: "10px 0 0" }}>One fighter competes in a women's division and the other in a men's - the model was never trained on such a match-up.</p>}
          </Card>

          {!result ? (
            (fa.loading || fb.loading) ? <SkeletonCard height={300} /> : <div className="muted small">Pick two fighters to simulate the fight.</div>
          ) : (
            <>
              <Card title={`${a.year} ${nameA} vs ${b.year} ${nameB}`}
                sub={`${div} · ${rounds} rounds${title ? " · title fight" : ""} · ${venue?.label ?? ""}`}>
                <div className="sim-result">
                  <div className="sim-call">
                    <span className="pick-label">Simulated result</span>
                    <div className="sim-call-text">
                      <strong>{result.aWins ? nameA : nameB}</strong> wins by <strong>{result.methodName}</strong>
                      {result.round ? <> in <strong>round {result.round}</strong></> : null}
                    </div>
                    <div className="small secondary">
                      {pct(result.aWins ? result.pa : 1 - result.pa, 0)} to win · {pct(result.pMethodGivenWin, 0)} of their wins come by {result.methodName.toLowerCase()}
                      {result.round && result.pRoundGivenMethod !== null ? ` · round ${result.round} is the likeliest (${pct(result.pRoundGivenMethod, 0)}) if it ends that way` : ""}
                    </div>
                  </div>
                  <div className="pick-bar" style={{ marginTop: 14 }} aria-label={`${nameA} ${pct(result.pa, 0)}, ${nameB} ${pct(1 - result.pa, 0)}`}>
                    <span className="pick-pct">{pct(result.pa, 0)}</span>
                    <span className="pick-track">
                      <span className={`pick-fill a${result.aWins ? " lead" : ""}`} style={{ width: `${result.pa * 100}%` }} />
                      <span className={`pick-fill b${!result.aWins ? " lead" : ""}`} style={{ width: `${(1 - result.pa) * 100}%` }} />
                    </span>
                    <span className="pick-pct">{pct(1 - result.pa, 0)}</span>
                  </div>
                  <div className="sim-outcomes">
                    {[[nameA, 0], [nameB, 3]].map(([n, o]) => (
                      <div key={String(o)}>
                        <div className="strong">{n as string}</div>
                        <div className="sim-outcome-row"><span>KO/TKO</span><strong>{pct(result.p[(o as number) + 0], 0)}</strong></div>
                        <div className="sim-outcome-row"><span>Submission</span><strong>{pct(result.p[(o as number) + 1], 0)}</strong></div>
                        <div className="sim-outcome-row"><span>Decision</span><strong>{pct(result.p[(o as number) + 2], 0)}</strong></div>
                      </div>
                    ))}
                    <div>
                      <div className="strong">When it ends</div>
                      {result.byRound.map((x, k) => <div key={k} className="sim-outcome-row"><span>Round {k + 1} finish</span><strong>{pct(x, 0)}</strong></div>)}
                      <div className="sim-outcome-row"><span>Goes the distance</span><strong>{pct(result.decision, 0)}</strong></div>
                    </div>
                  </div>
                </div>
              </Card>
              <TaleOfTheTape m={model.data!} fa={fa.data!} fb={fb.data!} sa={snapA!} sb={snapB!} ya={a.year!} yb={b.year!} />
              <p className="tiny muted" style={{ margin: 0 }}>
                Each fighter is used exactly as the record stood at the end of the chosen year (for the current year: today): record, Elo
                rating, striking and grappling rates, age, reach, form and layoff. The venue sets the home-crowd and altitude effects; the
                weight class sets weight-class moves. Elo ratings from different eras are not perfectly comparable, and the model has never
                seen fighters from different years meet - treat this as a well-informed what-if, not a forecast, and not betting advice. Simulated with <ModelName kind="simulator" />, built on the
                fight-pick model <ModelName kind="fight" strong={false} />{model.data?.n_bouts ? ` (trained on ${num(model.data.n_bouts)} UFC fights)` : ""}. The
                simulator leaves out that model's rating from earlier fights, so it uses no betting data at all.
              </p>
            </>
          )}
        </div>
      )}
      <div style={{ marginTop: 16 }}>
        <DreamFightList title="Popular dream fights" />
      </div>
    </>
  );
}

// ------------------------------------------------------------------------------------------------ tale of the tape

const TAPE: { label: string; col?: string; fmt: (x: number) => string; better?: "high" | "low" }[] = [
  { label: "Age", col: "age", fmt: (x) => `${x.toFixed(1)}` },
  { label: "Height", col: "height", fmt: (x) => `${Math.floor(x / 12)}'${Math.round(x % 12)}"` },
  { label: "Reach", col: "reach", fmt: (x) => `${Math.round(x)}"`, better: "high" },
  { label: "Stance", col: "southpaw", fmt: (x) => (x >= 0.5 ? "Southpaw" : "Orthodox") },
  { label: "Elo rating", col: "elo", fmt: (x) => num(x), better: "high" },
  { label: "UFC fights", col: "n_fights", fmt: (x) => num(x) },
  { label: "Win streak", col: "win_streak", fmt: (x) => num(x), better: "high" },
  { label: "Title fights", col: "title_fights", fmt: (x) => num(x), better: "high" },
  { label: "Sig. strikes landed / min", col: "slpm", fmt: (x) => x.toFixed(2), better: "high" },
  { label: "Sig. strikes absorbed / min", col: "sapm", fmt: (x) => x.toFixed(2), better: "low" },
  { label: "Striking accuracy", col: "sig_acc", fmt: (x) => pct(x, 0), better: "high" },
  { label: "Striking defence", col: "sig_def", fmt: (x) => pct(x, 0), better: "high" },
  { label: "Takedowns / 15 min", col: "td15", fmt: (x) => x.toFixed(2), better: "high" },
  { label: "Takedown defence", col: "td_def", fmt: (x) => pct(x, 0), better: "high" },
  { label: "Submission attempts / 15 min", col: "sub15", fmt: (x) => x.toFixed(2), better: "high" },
  { label: "Wins by KO/TKO (per fight)", col: "ko_rate", fmt: (x) => pct(x, 0), better: "high" },
  { label: "Lost by stoppage (per fight)", col: "finished_rate", fmt: (x) => pct(x, 0), better: "low" },
];

function TaleOfTheTape({ m, fa, fb, sa, sb, ya, yb }: { m: SimModel; fa: SimFighter; fb: SimFighter; sa: SimSnapshot; sb: SimSnapshot; ya: number; yb: number }) {
  return (
    <Card title="Tale of the tape" sub="Each fighter as of the end of the chosen year" flush>
      <div className="table-wrap">
        <table className="table sim-tape">
          <thead>
            <tr>
              <th className="num"><FighterLink id={fa.id} name={`${ya} ${fa.name}`} /></th>
              <th style={{ textAlign: "center" }} />
              <th><FighterLink id={fb.id} name={`${yb} ${fb.name}`} /></th>
            </tr>
          </thead>
          <tbody>
            <tr><td className="num strong">{sa.record}</td><td className="tape-label">UFC record</td><td className="strong">{sb.record}</td></tr>
            <tr><td className="num">{sa.weight_class ?? "—"}</td><td className="tape-label">Division (last fight)</td><td>{sb.weight_class ?? "—"}</td></tr>
            <tr><td className="num">{fa.nationality ?? "—"}</td><td className="tape-label">Country</td><td>{fb.nationality ?? "—"}</td></tr>
            {TAPE.map((t) => {
              const x = v(m, sa, t.col!);
              const y = v(m, sb, t.col!);
              const aBetter = t.better && x !== null && y !== null && x !== y && ((t.better === "high") === x > y);
              const bBetter = t.better && x !== null && y !== null && x !== y && !aBetter;
              return (
                <tr key={t.label}>
                  <td className={`num tabular${aBetter ? " strong accent" : ""}`}>{x === null ? "—" : t.fmt(x)}</td>
                  <td className="tape-label">{t.label}</td>
                  <td className={`tabular${bBetter ? " strong accent" : ""}`}>{y === null ? "—" : t.fmt(y)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
