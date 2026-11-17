/**
 * Browser copy of the fight-pick model (ufcpredictor/simulator.py exports it as data/sim/model.json).
 *
 * Rebuilds the model input exactly like fight_picks.pair_matrix -> Imputer.transform -> both corner orientations,
 * evaluates the LightGBM trees and the multinomial logistic regression, blends them, and applies the round model.
 * tests/test_simulator.py checks that this file and the Python model give the same probabilities.
 */

export type Tree = [number] | [number, number, number, number, Tree, Tree];

export interface SimModel {
  version: number;
  trained_at?: string;
  n_bouts?: number;
  side_cols: string[];
  cols: string[];
  num_class: number;
  forests: Tree[][];
  lr: null | { cols: string[]; impute: number[]; mean: number[]; scale: number[]; coef: number[][]; intercept: number[]; classes: number[] };
  lr_weight: number;
  imputer: null | {
    by_division: string[]; median_cols: string[]; zero_cols: string[];
    median: Record<string, number | null>; by_div: Record<string, Record<string, number | null>>;
  };
  rounds: { alpha: number; counts: Record<string, number[]>; model?: RoundModel | null };
  div_weight: Record<string, number>;
  glicko_q: number;
  evaluation?: Record<string, unknown> | null;
}

/** fight_picks.RoundModel: hazard coefficients per method ("0" KO/TKO, "1" submission) on top of the prior. */
export interface RoundModel {
  side: string[];
  context: string[];
  weight: number;
  med: number[];
  mean: number[];
  scale: number[];
  beta: Record<string, number[]>;
}

export type Row = Record<string, number>;
const SWAP = [3, 4, 5, 0, 1, 2];
const num = (v: number | null | undefined) => (v === null || v === undefined ? NaN : v);

/** fight_picks.pair_matrix for one bout. */
export function pairRow(m: SimModel, A: Row, B: Row, ctx: Row): Row {
  const out: Row = {};
  for (const c of m.side_cols) {
    const a = num(A[c]);
    const b = num(B[c]);
    out[`a_${c}`] = a;
    out[`b_${c}`] = b;
    out[`d_${c}`] = a - b;
  }
  out.a_ko_vs_b_chin = num(A.ko_rate) + num(B.finished_rate);
  out.b_ko_vs_a_chin = num(B.ko_rate) + num(A.finished_rate);
  out.elo_win_prob = 1 / (1 + 10 ** ((num(B.elo) - num(A.elo)) / 400));
  const rda = num(A.glicko_rd);
  const rdb = num(B.glicko_rd);
  const gq = 1 / Math.sqrt(1 + (3 * m.glicko_q ** 2 * (rda ** 2 + rdb ** 2)) / Math.PI ** 2);
  out.glicko_win_prob = 1 / (1 + 10 ** ((-gq * (num(A.glicko) - num(B.glicko))) / 400));
  for (const [k, v] of Object.entries(ctx)) out[k] = num(v);
  return out;
}

/** fight_picks.Imputer.transform for one row. */
export function impute(m: SimModel, row: Row): Row {
  const im = m.imputer;
  if (!im) return row;
  const x: Row = { ...row };
  const w = x.weight_lbs;
  const wm = x.womens;
  const key = `${Number.isNaN(w) || w === undefined ? "?" : Math.trunc(w)}|${Number.isNaN(wm) || wm === undefined ? 0 : Math.trunc(wm)}`;
  for (const c of [...im.by_division, ...im.median_cols, ...im.zero_cols]) {
    if (!(`a_${c}` in x) || !(`b_${c}` in x)) continue;
    let fill: number;
    if (im.zero_cols.includes(c)) fill = 0;
    else if (im.by_division.includes(c)) fill = num(im.by_div[c]?.[key] ?? im.median[c]);
    else fill = num(im.median[c]);
    for (const s of ["a", "b"]) if (Number.isNaN(x[`${s}_${c}`])) x[`${s}_${c}`] = fill;
    if (`d_${c}` in x) x[`d_${c}`] = x[`a_${c}`] - x[`b_${c}`];
  }
  return x;
}

/** fight_picks._swap: the same bout from the other corner. */
export function swap(m: SimModel, x: Row): Row {
  const s: Row = { ...x };
  for (const c of m.side_cols) {
    if (`a_${c}` in x && `b_${c}` in x) {
      s[`a_${c}`] = x[`b_${c}`];
      s[`b_${c}`] = x[`a_${c}`];
    }
    if (`d_${c}` in x) s[`d_${c}`] = -x[`d_${c}`];
  }
  if ("a_ko_vs_b_chin" in x) {
    s.a_ko_vs_b_chin = x.b_ko_vs_a_chin;
    s.b_ko_vs_a_chin = x.a_ko_vs_b_chin;
  }
  if ("elo_win_prob" in x) s.elo_win_prob = 1 - x.elo_win_prob;
  if ("glicko_win_prob" in x) s.glicko_win_prob = 1 - x.glicko_win_prob;
  return s;
}

/** One LightGBM tree, with LightGBM's missing-value rules for numerical splits. */
function evalTree(t: Tree, x: number[]): number {
  let n = t;
  while (n.length > 1) {
    const [f, thr, defaultLeft, missing, left, right] = n as [number, number, number, number, Tree, Tree];
    let v = x[f];
    if (Number.isNaN(v) && missing !== 2) v = 0;
    if ((missing === 1 && Math.abs(v) <= 1e-35) || (missing === 2 && Number.isNaN(v))) n = defaultLeft ? left : right;
    else n = v <= thr ? left : right;
  }
  return n[0];
}

function softmax(z: number[]): number[] {
  const mx = Math.max(...z);
  const e = z.map((v) => Math.exp(v - mx));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function probaOne(m: SimModel, x: Row): number[] {
  const k = m.num_class;
  const vec = m.cols.map((c) => num(x[c]));
  const trees = m.forests.map((forest) => {
    const raw = new Array(k).fill(0);
    forest.forEach((t, i) => { raw[i % k] += evalTree(t, vec); });
    return softmax(raw);
  });
  let p = new Array(k).fill(0).map((_, j) => trees.reduce((a, q) => a + q[j], 0) / trees.length);
  if (m.lr && m.lr_weight > 0) {
    const lr = m.lr;
    const z = lr.cols.map((c, i) => {
      let v = num(x[c]);
      if (!Number.isFinite(v)) v = NaN;               // _clean_matrix: inf -> NaN
      if (!Number.isNaN(v)) v = Math.min(1e4, Math.max(-1e4, v));
      if (Number.isNaN(v)) v = lr.impute[i];
      return (v - lr.mean[i]) / (lr.scale[i] || 1);
    });
    const logits = lr.coef.map((row, ci) => row.reduce((a, w, i) => a + w * z[i], lr.intercept[ci]));
    const plr = softmax(logits);
    const ordered = new Array(k).fill(0);
    lr.classes.forEach((c, i) => { ordered[c] = plr[i]; });
    p = p.map((v, j) => (1 - m.lr_weight) * v + m.lr_weight * ordered[j]);
  }
  return p;
}

/** Six outcome probabilities [A KO, A SUB, A DEC, B KO, B SUB, B DEC], averaged over both corners. */
export function outcomeProba(m: SimModel, A: Row, B: Row, ctx: Row): number[] {
  const x = impute(m, pairRow(m, A, B, ctx));
  const p1 = probaOne(m, x);
  const p2 = probaOne(m, swap(m, x));
  return p1.map((v, j) => (v + p2[SWAP[j]]) / 2);
}

/** Scheduled rounds as fight_picks reads them: 5 for 5+, otherwise 1-5. */
const schedRounds = (rounds: number) => (rounds >= 5 ? 5 : Math.min(Math.max(Math.trunc(rounds), 1), 5));

/** P(round | finish by the method, scheduled rounds) - the round prior (fight_picks.RoundPrior). */
export function roundPrior(m: SimModel, methodSub: boolean, rounds: number): number[] {
  const n = schedRounds(rounds);
  const c = (m.rounds.counts[`${methodSub ? 1 : 0}|${n === 5 ? 1 : 0}`] ?? []).slice(0, n).map((v) => v + m.rounds.alpha);
  const s = c.reduce((a, b) => a + b, 0);
  const out = new Array(5).fill(0);
  c.forEach((v, i) => { out[i] = v / s; });
  return out;
}

/** fight_picks.round_features: mean of both fighters' values, Elo gap, bout context (from the raw pair row). */
function roundFeatures(rm: RoundModel, x: Row): number[] {
  const v = rm.side.map((c) => (num(x[`a_${c}`]) + num(x[`b_${c}`])) / 2);
  v.push(Math.abs(num(x.a_elo) - num(x.b_elo)));
  for (const c of rm.context) v.push(num(x[c]));
  return v;
}

/**
 * P(round | finish by the method, scheduled rounds, the two fighters) - fight_picks.RoundModel: the prior's hazards
 * shifted by the fighters' features, blended with the prior. `x` is the raw pair row (pairRow, before impute);
 * without it, or without a round model in the export, the prior.
 */
export function roundProba(m: SimModel, methodSub: boolean, rounds: number, x?: Row): number[] {
  const p0 = roundPrior(m, methodSub, rounds);
  const rm = m.rounds.model;
  if (!rm || !x || rm.weight <= 0) return p0;
  const n = schedRounds(rounds);
  const beta = rm.beta[methodSub ? "1" : "0"];
  let z = 0;
  roundFeatures(rm, x).forEach((v, i) => {
    const w = Number.isFinite(v) ? v : rm.med[i];
    z += Math.min(5, Math.max(-5, (w - rm.mean[i]) / rm.scale[i])) * beta[i];
  });
  const tail = new Array(5).fill(0);              // P(round >= r), summed from the last round like numpy's cumsum
  for (let r = 4, acc = 0; r >= 0; r--) { acc += p0[r]; tail[r] = acc; }
  const out = new Array(5).fill(0);
  let surv = 1;
  for (let r = 0; r < 5; r++) {
    const h0 = Math.min(1 - 1e-6, Math.max(1e-6, tail[r] > 0 ? p0[r] / tail[r] : 1));
    const h = r + 1 === n ? 1 : r + 1 > n ? 0 : 1 / (1 + Math.exp(-(Math.log(h0) - Math.log1p(-h0) + z)));
    out[r] = surv * h;
    surv *= 1 - h;
  }
  return out.map((v, r) => rm.weight * v + (1 - rm.weight) * p0[r]);
}
