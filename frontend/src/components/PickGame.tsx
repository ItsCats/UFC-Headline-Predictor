/**
 * "You vs the model": a pick game on event pages.
 *
 * Upcoming events: the visitor picks the winner (and optionally the method) of every announced fight; the model's
 * call for a fight is shown once the visitor has picked it (or when they reveal all). Past events: the visitor's
 * saved picks are scored against the results and against the model on the same fights.
 *
 * Everything lives in this browser (localStorage `mmap.picks.<event slug>`) - no accounts, no server. Picks can be
 * shared as a link (`#picks=1.<base64url>`, read-only "your friend's picks") or as a 1200x630 PNG pick card.
 * Just for fun: picking "closes" on fight day client-side, on the honour system.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, foldText } from "../api/client";
import { useApi } from "../api/hooks";
import type { BoutPick, EventPage, EventPageResult } from "../api/types";
import { date, pct } from "../lib/format";
import { Card } from "./Common";

// ------------------------------------------------------------------------------------------------ model

type Method = "KO" | "SUB" | "DEC";
type Side = "a" | "b";
const METHODS: { m: Method; label: string }[] = [
  { m: "KO", label: "KO/TKO" }, { m: "SUB", label: "Submission" }, { m: "DEC", label: "Decision" },
];
const METHOD_LABEL: Record<Method, string> = { KO: "KO/TKO", SUB: "Submission", DEC: "Decision" };
const RESULT_METHOD: Record<string, string> = {
  DEC_U: "Unanimous decision", DEC_S: "Split decision", DEC_M: "Majority decision", SUB: "Submission",
};

/** "KO/TKO", "Submission", "Decision", "DEC_U", "SUB"... -> KO / SUB / DEC. */
function methodOf(s: string | null | undefined): Method | null {
  const u = (s ?? "").toUpperCase();
  if (u.startsWith("KO") || u.includes("TKO")) return "KO";
  if (u.startsWith("SUB")) return "SUB";
  if (u.startsWith("DEC")) return "DEC";
  return null;
}

/** 20-bit FNV-1a hash of a folded name, as 5 hex chars (fighters without an id). */
function nameKey(name: string): string {
  let h = 0x811c9dc5;
  for (const ch of foldText(name)) {
    h ^= ch.charCodeAt(0);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return (h & 0xfffff).toString(16).padStart(5, "0");
}

/** A fighter's 5-hex-char key: the start of the (hex) fighter id, else a hash of the name. */
function fighterKey(id: string | null | undefined, name: string): string {
  return id && /^[0-9a-f]{5}/i.test(id) ? id.slice(0, 5).toLowerCase() : nameKey(name);
}

interface GFighter { key: string; alt: string; name: string }
interface GFight {
  key: string;
  a: GFighter;
  b: GFighter;
  label: string;
  meta: string;
  model: { side: Side | null; winner: string; method: Method | null; p: number | null; round: number | null } | null;
  /** Past events only. `scored` = a winner was decided (correct / wrong); draws, no contests and cancellations are not. */
  result?: { scored: boolean; side: Side | null; method: Method | null; text: string; modelHit: boolean; modelMethodHit: boolean };
}
interface Choice { side: Side; m: Method | null }

const fighter = (id: string | null | undefined, name: string): GFighter => ({ key: fighterKey(id, name), alt: nameKey(name), name });
const fightKey = (a: GFighter, b: GFighter) => [a.key, b.key].sort().join("-");
const same = (f: GFighter, keyOrName: string) => keyOrName === f.key || keyOrName === f.alt || foldText(keyOrName) === foldText(f.name);
function sideOf(g: GFight, keyOrName: string | null | undefined): Side | null {
  if (!keyOrName) return null;
  if (same(g.a, keyOrName)) return "a";
  if (same(g.b, keyOrName)) return "b";
  return null;
}

function fromBout(b: BoutPick): GFight {
  const a = fighter(b.fighter1.fighter_id, b.fighter1.name);
  const c = fighter(b.fighter2.fighter_id, b.fighter2.name);
  const g: GFight = {
    key: fightKey(a, c), a, b: c, label: `${a.name} vs. ${c.name}`,
    meta: [b.is_main_event ? "Main event" : null, b.title_fight ? "Title fight" : null, b.weight_class].filter(Boolean).join(" · "),
    model: null,
  };
  const side = (b.pick.winner_id && sideOf(g, fighterKey(b.pick.winner_id, b.pick.winner))) || sideOf(g, b.pick.winner);
  g.model = { side, winner: b.pick.winner, method: methodOf(b.pick.method), p: b.pick.p_win, round: b.pick.round?.round ?? null };
  return g;
}

function fromResult(r: EventPageResult): GFight {
  const [n1, n2 = ""] = r.fight.split(" vs. ");
  const a = fighter(r.fighter1_id, n1);
  const c = fighter(r.fighter2_id, n2);
  const g: GFight = { key: fightKey(a, c), a, b: c, label: r.fight, meta: r.main ? "Main event" : "", model: null };
  g.model = { side: sideOf(g, r.pick), winner: r.pick, method: methodOf(r.method), p: r.p_win, round: r.round };
  const scored = r.outcome === "correct" || r.outcome === "wrong";
  const how = r.actual_method ? RESULT_METHOD[r.actual_method] ?? r.actual_method : "";
  const text = r.actual_winner
    ? `${r.actual_winner}${how ? ` by ${how.toLowerCase().startsWith("ko") ? how : how.toLowerCase()}` : ""}${r.actual_round ? ` (R${r.actual_round})` : ""}`
    : r.outcome === "draw / no contest" ? "Draw / no contest" : r.outcome === "pending" ? "Result pending" : "Cancelled or changed";
  g.result = {
    scored, side: r.actual_winner ? sideOf(g, r.actual_winner) : null, method: methodOf(r.actual_method), text,
    modelHit: r.outcome === "correct", modelMethodHit: r.outcome === "correct" && !!r.method_hit,
  };
  return g;
}

// ------------------------------------------------------------------------------------------------ storage

const PREFIX = "mmap.picks.";
interface SavedPick { w: string; n: string; m?: Method; f: string; t: string }
interface Score { hits: number; n: number; mhits: number; model: number; mmodel: number; final: boolean; at: string }
interface SavedEvent { v: 1; name: string; date: string | null; saved_at: string; picks: Record<string, SavedPick>; score?: Score }

function storage(): Storage | null {
  try {
    const s = window.localStorage;
    s.setItem("mmap.__probe", "1");
    s.removeItem("mmap.__probe");
    return s;
  } catch {
    return null;
  }
}

function readSaved(s: Storage | null, slug: string): SavedEvent | null {
  if (!s) return null;
  try {
    const v = JSON.parse(s.getItem(PREFIX + slug) ?? "null") as SavedEvent | null;
    return v && typeof v === "object" && v.picks && typeof v.picks === "object" ? v : null;
  } catch {
    return null;
  }
}

function writeSaved(s: Storage | null, slug: string, v: SavedEvent | null): boolean {
  if (!s) return false;
  try {
    if (v && Object.keys(v.picks).length) s.setItem(PREFIX + slug, JSON.stringify(v));
    else s.removeItem(PREFIX + slug);
    return true;
  } catch {
    return false;
  }
}

function savedSlugs(s: Storage | null): string[] {
  if (!s) return [];
  try {
    const out: string[] = [];
    for (let i = 0; i < s.length; i++) {
      const k = s.key(i);
      if (k?.startsWith(PREFIX)) out.push(k.slice(PREFIX.length));
    }
    return out;
  } catch {
    return [];
  }
}

/** The saved picks that belong to this card, by fight key (falls back to matching the fight's names). */
function choicesFor(fights: GFight[], saved: SavedEvent | null): Record<string, Choice> {
  const out: Record<string, Choice> = {};
  if (!saved) return out;
  const byLabel = new Map(Object.values(saved.picks).map((p) => [foldText(p.f), p]));
  for (const g of fights) {
    const p = saved.picks[g.key] ?? byLabel.get(foldText(g.label)) ?? byLabel.get(foldText(`${g.b.name} vs. ${g.a.name}`));
    const side = p ? sideOf(g, p.n) ?? sideOf(g, p.w) : null;   // name first: results rows can swap the two ids
    if (p && side) out[g.key] = { side, m: p.m ?? null };
  }
  return out;
}

function grade(fights: GFight[], ch: Record<string, Choice>): Score {
  const s: Score = { hits: 0, n: 0, mhits: 0, model: 0, mmodel: 0, final: true, at: new Date().toISOString() };
  for (const g of fights) {
    const c = ch[g.key];
    if (!c || !g.result) continue;
    if (!g.result.scored) {
      if (g.result.text === "Result pending") s.final = false;
      continue;
    }
    s.n++;
    if (c.side === g.result.side) {
      s.hits++;
      if (c.m && c.m === g.result.method) s.mhits++;
    }
    if (g.result.modelHit) s.model++;
    if (g.result.modelMethodHit) s.mmodel++;
  }
  return s;
}

// ------------------------------------------------------------------------------------------------ share links

const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const METHOD_CODE: Record<Method, number> = { KO: 1, SUB: 2, DEC: 3 };
const CODE_METHOD: (Method | null)[] = [null, "KO", "SUB", "DEC"];

/**
 * Each pick is 24 bits = 4 base64url characters: a 20-bit hash of the picked fighter's name and a 2-bit method
 * (0 none, 1 KO/TKO, 2 submission, 3 decision), 2 bits spare. Keyed by fighter, not by card position, so a link still
 * reads right after bouts are added, dropped or reordered; names rather than ids because results rows can list the
 * two ids in the other order. "1." is the format version.
 */
function encodePicks(fights: GFight[], ch: Record<string, Choice>): string {
  let out = "";
  for (const g of fights) {
    const c = ch[g.key];
    if (!c) continue;
    const v = (parseInt((c.side === "a" ? g.a : g.b).alt, 16) << 4) | ((c.m ? METHOD_CODE[c.m] : 0) << 2);
    for (let i = 3; i >= 0; i--) out += B64[(v >> (i * 6)) & 63];
  }
  return out ? `1.${out}` : "";
}

function decodePicks(fights: GFight[], code: string): Record<string, Choice> {
  const out: Record<string, Choice> = {};
  const m = /^1\.([A-Za-z0-9_-]+)$/.exec(code);
  if (!m) return out;
  const s = m[1];
  for (let i = 0; i + 4 <= s.length && i < 4 * 64; i += 4) {
    let v = 0;
    for (let j = 0; j < 4; j++) v = (v << 6) | B64.indexOf(s[i + j]);
    const key = (v >> 4).toString(16).padStart(5, "0");
    const meth = CODE_METHOD[(v >> 2) & 3];
    // a fighter can appear in two bouts (a replaced opponent): take the first one without a pick yet, in card order
    for (const g of fights) {
      if (out[g.key]) continue;
      const side = key === g.a.alt || key === g.a.key ? "a" : key === g.b.alt || key === g.b.key ? "b" : null;
      if (side) { out[g.key] = { side, m: meth }; break; }
    }
  }
  return out;
}

function hashPicks(): string {
  try {
    return /(?:^#|&)picks=([^&]+)/.exec(window.location.hash)?.[1] ?? "";
  } catch {
    return "";
  }
}

// ------------------------------------------------------------------------------------------------ pick card (PNG)

interface CardRow { fight: string; you: string; youOk: boolean | null; model: string; modelOk: boolean | null }

function fit(ctx: CanvasRenderingContext2D, text: string, width: number): string {
  if (ctx.measureText(text).width <= width) return text;
  let t = text;
  while (t.length > 1 && ctx.measureText(`${t}…`).width > width) t = t.slice(0, -1);
  return `${t.trimEnd()}…`;
}

function mark(ctx: CanvasRenderingContext2D, x: number, y: number, s: number, ok: boolean) {
  ctx.save();
  ctx.lineWidth = Math.max(2.5, s / 6);
  ctx.lineCap = "round";
  ctx.strokeStyle = ok ? "#4cc94c" : "#f07070";
  ctx.beginPath();
  if (ok) {
    ctx.moveTo(x, y - s * 0.05);
    ctx.lineTo(x + s * 0.35, y + s * 0.3);
    ctx.lineTo(x + s, y - s * 0.4);
  } else {
    ctx.moveTo(x + s * 0.1, y - s * 0.35);
    ctx.lineTo(x + s * 0.8, y + s * 0.35);
    ctx.moveTo(x + s * 0.8, y - s * 0.35);
    ctx.lineTo(x + s * 0.1, y + s * 0.35);
  }
  ctx.stroke();
  ctx.restore();
}

function drawCard(o: { event: string; when: string; headline: string; rows: CardRow[] }): HTMLCanvasElement {
  const W = 1200, H = 630, X = 56;
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const ctx = cv.getContext("2d");
  if (!ctx) return cv;
  const display = `"Arial Narrow", "Roboto Condensed", "Liberation Sans Narrow", "Helvetica Neue", Arial, sans-serif`;
  const body = `"Helvetica Neue", Helvetica, Arial, "Liberation Sans", sans-serif`;
  ctx.fillStyle = "#111110";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#e0161c";
  ctx.fillRect(0, 0, W, 10);
  ctx.textBaseline = "alphabetic";

  ctx.font = `800 22px ${display}`;
  ctx.fillStyle = "#ff5a60";
  ctx.fillText("YOU VS THE MODEL", X, 62);
  ctx.font = `600 20px ${body}`;
  ctx.fillStyle = "#9a998f";
  ctx.textAlign = "right";
  ctx.fillText(o.when, W - X, 62);
  ctx.textAlign = "left";

  ctx.font = `800 46px ${display}`;
  ctx.fillStyle = "#f2f1ee";
  ctx.fillText(fit(ctx, o.event.toUpperCase(), W - 2 * X), X, 116);
  ctx.font = `700 26px ${body}`;
  ctx.fillStyle = "#f2f1ee";
  ctx.fillText(fit(ctx, o.headline, W - 2 * X), X, 158);

  const cols = [X, 400, 772];
  const widths = [cols[1] - cols[0] - 24, cols[2] - cols[1] - 24, W - X - cols[2]];
  ctx.font = `800 15px ${body}`;
  ctx.fillStyle = "#9a998f";
  ["FIGHT", "MY PICK", "MODEL'S PICK"].forEach((h, i) => ctx.fillText(h, cols[i], 204));
  ctx.fillStyle = "#33332f";
  ctx.fillRect(X, 214, W - 2 * X, 2);

  const top = 220, bottom = 560;
  const maxRows = 14;
  const rows = o.rows.length > maxRows ? o.rows.slice(0, maxRows - 1) : o.rows;
  const extra = o.rows.length - rows.length;
  const n = rows.length + (extra ? 1 : 0);
  const rh = Math.min(36, Math.floor((bottom - top) / Math.max(1, n)));
  const fs = Math.max(15, Math.min(20, Math.round(rh * 0.56)));
  rows.forEach((r, i) => {
    const y = top + rh * (i + 1) - Math.round((rh - fs) / 2) - 2;
    if (i % 2 === 1) {
      ctx.fillStyle = "#1a1a19";
      ctx.fillRect(X - 10, top + rh * i, W - 2 * X + 20, rh);
    }
    ctx.font = `600 ${fs}px ${body}`;
    ctx.fillStyle = "#c3c2b7";
    ctx.fillText(fit(ctx, r.fight, widths[0]), cols[0], y);
    ([[r.you, r.youOk], [r.model, r.modelOk]] as [string, boolean | null][]).forEach(([t, ok], j) => {
      let x = cols[j + 1];
      if (ok !== null) {
        mark(ctx, x, y - fs * 0.35, fs * 0.8, ok);
        x += fs * 1.2;
      }
      ctx.font = `${j === 0 ? 800 : 600} ${fs}px ${body}`;
      ctx.fillStyle = t === "-" ? "#6b6b65" : j === 0 ? "#f2f1ee" : "#c3c2b7";
      ctx.fillText(fit(ctx, t, widths[j + 1] - (x - cols[j + 1])), x, y);
    });
  });
  if (extra) {
    ctx.font = `600 ${fs}px ${body}`;
    ctx.fillStyle = "#9a998f";
    ctx.fillText(`+ ${extra} more fight${extra > 1 ? "s" : ""}`, X, top + rh * n - Math.round((rh - fs) / 2) - 2);
  }

  ctx.fillStyle = "#33332f";
  ctx.fillRect(X, 574, W - 2 * X, 2);
  ctx.font = `600 20px ${body}`;
  ctx.fillStyle = "#9a998f";
  ctx.fillText("mmapredictor.net · just for fun, not betting advice", X, 610);
  ctx.font = `800 22px ${display}`;
  ctx.fillStyle = "#ff5a60";
  ctx.textAlign = "right";
  ctx.fillText("MMA PREDICTOR", W - X, 610);
  ctx.textAlign = "left";
  return cv;
}

async function saveCard(cv: HTMLCanvasElement, filename: string, title: string): Promise<"shared" | "downloaded" | "cancelled"> {
  const blob = await new Promise<Blob | null>((res) => cv.toBlob(res, "image/png"));
  if (!blob) throw new Error("Could not draw the pick card in this browser.");
  try {
    const file = new File([blob], filename, { type: "image/png" });
    if (typeof navigator.share === "function" && navigator.canShare?.({ files: [file] })) {
      await navigator.share({ files: [file], title, text: `${title} - mmapredictor.net` });
      return "shared";
    }
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") return "cancelled";
    // anything else (no permission, unsupported type): fall back to a plain download
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  return "downloaded";
}

// ------------------------------------------------------------------------------------------------ UI

const callText = (g: GFight, c: { side: Side | null; m: Method | null } | null, winner?: string) => {
  if (!c || (!c.side && !winner)) return "-";
  const name = winner ?? (c.side === "a" ? g.a.name : g.b.name);
  return `${name}${c.m ? ` by ${METHOD_LABEL[c.m]}` : ""}`;
};
const record = (w: number, n: number) => `${w}-${n - w}`;
/** "Junior dos Santos" -> "dos Santos": the last name with its lower-case particles, for the narrow card column. */
function surname(name: string): string {
  const w = name.trim().split(/\s+/);
  let i = w.length - 1;
  while (i > 0 && /^[a-z]/.test(w[i - 1])) i--;
  return w.slice(i).join(" ");
}

function Tick({ ok }: { ok: boolean | null }) {
  if (ok === null) return <span className="pg-tick none" aria-hidden="true">·</span>;
  return <span className={`pg-tick ${ok ? "ok" : "bad"}`} role="img" aria-label={ok ? "right" : "wrong"}>{ok ? "✓" : "✗"}</span>;
}

/** Season record: every event with saved picks this calendar year, graded against its results page. */
function useSeason(s: Storage | null, refresh: unknown) {
  const [season, setSeason] = useState<{ year: number; events: number; you: number; model: number; n: number } | null>(null);
  useEffect(() => {
    const ctrl = new AbortController();
    const year = new Date().getFullYear();
    const today = todayIso();
    const jobs = savedSlugs(s).map(async (slug) => {
      const ev = readSaved(s, slug);
      if (!ev || !ev.date || ev.date.slice(0, 4) !== String(year) || ev.date > today) return null;
      if (ev.score?.final) return ev.score;
      try {
        const p = await api.eventPage(slug, ctrl.signal);
        if (p.status !== "past" || !p.results?.length) return null;
        const fights = p.results.map(fromResult);
        const sc = grade(fights, choicesFor(fights, ev));
        // cache once nothing is pending (or a week on: a bout replaced on fight night stays "pending" for good)
        if (sc.final || Date.now() - new Date(`${ev.date}T00:00:00`).getTime() > 8 * 864e5) writeSaved(s, slug, { ...ev, score: { ...sc, final: true } });
        return sc;
      } catch {
        return null;
      }
    });
    Promise.all(jobs).then((scores) => {
      if (ctrl.signal.aborted) return;
      const done = scores.filter((x): x is Score => !!x && x.n > 0);
      setSeason(done.length ? {
        year, events: done.length, you: done.reduce((t, x) => t + x.hits, 0), model: done.reduce((t, x) => t + x.model, 0),
        n: done.reduce((t, x) => t + x.n, 0),
      } : null);
    });
    return () => ctrl.abort();
  }, [s, refresh]);
  return season;
}

function todayIso(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

export function PickGame({ page, eventId }: { page: EventPage; eventId?: string | null }) {
  const past = page.status === "past";
  const picksSt = useApi((sig) => api.fightPicks(eventId ?? "", sig), [eventId], !past && !!eventId);
  const fights = useMemo<GFight[]>(() => {
    if (past) return (page.results ?? []).map(fromResult);
    const bouts = picksSt.data?.available ? picksSt.data.bouts ?? [] : [];
    return bouts.map(fromBout);
  }, [past, page.results, picksSt.data]);

  const store = useMemo(storage, []);
  const [saved, setSaved] = useState<SavedEvent | null>(() => readSaved(store, page.slug));
  useEffect(() => setSaved(readSaved(store, page.slug)), [store, page.slug]);
  const choices = useMemo(() => choicesFor(fights, saved), [fights, saved]);

  const [friendCode, setFriendCode] = useState(hashPicks);
  useEffect(() => {
    const on = () => setFriendCode(hashPicks());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const friend = useMemo(() => decodePicks(fights, friendCode), [fights, friendCode]);
  const hasFriend = Object.keys(friend).length > 0;

  const locked = past || (!!page.date && todayIso() >= page.date);
  const [reveal, setReveal] = useState(false);
  useEffect(() => { if (hasFriend) setReveal(true); }, [hasFriend]);
  const [status, setStatus] = useState("");
  const [shareUrl, setShareUrl] = useState("");
  const [confirmClear, setConfirmClear] = useState(false);
  const season = useSeason(store, saved);

  const update = useCallback((g: GFight, next: Choice | null) => {
    if (locked) return;
    setSaved((prev) => {
      const now = new Date().toISOString();
      const picks = { ...(prev?.picks ?? {}) };
      if (next) {
        const f = next.side === "a" ? g.a : g.b;
        picks[g.key] = { w: f.key, n: f.name, ...(next.m ? { m: next.m } : {}), f: g.label, t: now };
      } else delete picks[g.key];
      const v: SavedEvent = { v: 1, name: page.name, date: page.date, saved_at: now, picks };
      writeSaved(store, page.slug, v);
      return v;
    });
    setShareUrl("");
  }, [locked, page.name, page.date, page.slug, store]);

  const graded = past ? grade(fights, choices) : null;
  const friendGraded = past && hasFriend ? grade(fights, friend) : null;
  const nPicked = fights.filter((g) => choices[g.key]).length;
  const agree = fights.filter((g) => choices[g.key] && g.model?.side === choices[g.key].side).length;

  if (!past && (picksSt.loading || !fights.length)) return null;
  if (past && !fights.length) return null;

  const shareLink = () => {
    const code = encodePicks(fights, choices);
    if (!code) return;
    const url = `${window.location.origin}${page.path || `/predictions/${page.slug}`}#picks=${code}`;
    setShareUrl(url);
    const done = (ok: boolean) => setStatus(ok ? "Link copied - send it to a friend." : "Copy the link below to share it.");
    try {
      if (navigator.clipboard?.writeText) navigator.clipboard.writeText(url).then(() => done(true), () => done(false));
      else done(false);
    } catch {
      done(false);
    }
  };

  const downloadCard = async () => {
    const rows: CardRow[] = fights.map((g) => {
      const c = choices[g.key] ?? null;
      const r = g.result;
      return {
        fight: `${surname(g.a.name)} vs. ${surname(g.b.name)}`,
        you: callText(g, c),
        youOk: r?.scored && c ? c.side === r.side : null,
        model: g.model ? callText(g, { side: g.model.side, m: g.model.method }, g.model.winner) : "-",
        modelOk: r?.scored ? r.modelHit : null,
      };
    });
    const headline = graded && graded.n
      ? `You ${graded.hits}/${graded.n} · Model ${graded.model}/${graded.n}`
      : `${nPicked} of ${fights.length} fights picked · same pick as the model in ${agree}`;
    try {
      const res = await saveCard(drawCard({ event: page.name, when: page.date ? date(page.date) : "", headline, rows }),
        `mmapredictor-${page.slug}-picks.png`, `My picks for ${page.short_name || page.name}`);
      setStatus(res === "shared" ? "Pick card shared." : res === "downloaded" ? "Pick card downloaded." : "");
    } catch (e) {
      setStatus(e instanceof Error ? e.message : "Could not make the pick card.");
    }
  };

  const hideFriend = () => {
    try {
      window.history.replaceState(window.history.state, "", window.location.pathname + window.location.search);
    } catch { /* ignore */ }
    setFriendCode("");
  };

  const sub = past
    ? "How your picks did against the results - and against the model on the same fights"
    : locked
      ? "Picking is closed for this event - your picks are scored here once the results are in"
      : "Pick the winner of every fight, then see how you did against the model after fight night";

  return (
    <Card title="You vs the model" sub={sub} className="pick-game">
      {season && (
        <p className="pg-season">
          <span className="pg-season-lbl">You vs the model this season</span>{" "}
          <strong>{record(season.you, season.n)}</strong> vs <strong>{record(season.model, season.n)}</strong>
          <span className="muted small"> · {season.events} event{season.events > 1 ? "s" : ""} in {season.year}, same fights</span>
        </p>
      )}

      {hasFriend && (
        <div className="pg-friend-note small" role="note">
          <strong>Your friend's picks</strong> are shown read-only next to the model's{past ? "" : " - make your own picks below"}.{" "}
          <button type="button" className="link-btn small" onClick={hideFriend}>Hide them</button>
        </div>
      )}

      {past ? (
        <div className="pg-score" aria-live="polite">
          {graded && graded.n > 0 ? (
            <>
              <div className="pg-score-item you"><span className="pg-score-num">{graded.hits}/{graded.n}</span><span className="pg-score-lbl">You</span></div>
              <div className="pg-score-item"><span className="pg-score-num">{graded.model}/{graded.n}</span><span className="pg-score-lbl">Model</span></div>
              {friendGraded && friendGraded.n > 0 && (
                <div className="pg-score-item"><span className="pg-score-num">{friendGraded.hits}/{friendGraded.n}</span><span className="pg-score-lbl">Friend</span></div>
              )}
              <div className="pg-score-note small secondary">
                {graded.hits > graded.model ? "You beat the model on this card." : graded.hits === graded.model ? "Level with the model on this card." : "The model edged this one."}{" "}
                Winner and method right: you {graded.mhits}, model {graded.mmodel}.
              </div>
            </>
          ) : (
            <div className="small secondary">
              {nPicked ? "None of your picks for this event have been scored yet." : <>You didn't save picks for this event in this browser.
                {friendGraded && friendGraded.n > 0 ? ` Your friend got ${friendGraded.hits}/${friendGraded.n}; the model got ${friendGraded.model}/${friendGraded.n} on those fights.` : ""}{" "}
                Play the next one from the <Link to="/predictions">upcoming predictions</Link>.</>}
            </div>
          )}
        </div>
      ) : (
        <div className="pg-bar">
          <span className="small"><strong>{nPicked}</strong> of {fights.length} picked{nPicked ? <> · same as the model in <strong>{agree}</strong></> : null}</span>
          {!locked && (
            <label className="pg-toggle small">
              <input type="checkbox" checked={reveal} onChange={(e) => setReveal(e.target.checked)} /> Reveal model picks
            </label>
          )}
        </div>
      )}

      <div className="pg-list">
        {fights.map((g) => {
          const c = choices[g.key] ?? null;
          const fr = friend[g.key] ?? null;
          const r = g.result;
          const showModel = past || locked || reveal || !!c;
          return (
            <div key={g.key} className={`pg-fight${r && !r.scored ? " unscored" : ""}`}>
              {g.meta && <div className="pg-meta">{g.meta}</div>}
              {past ? (
                <>
                  <div className="pg-title">{g.label}</div>
                  <div className="small secondary">Result: <strong className="pg-result">{r?.text}</strong>{r && !r.scored ? " · not scored" : ""}</div>
                </>
              ) : (
                <>
                  <div className="pg-sides" role="group" aria-label={`Who wins ${g.label}?`}>
                    {(["a", "b"] as Side[]).map((sd, i) => (
                      <button key={sd} type="button" className={`pg-side${i ? " right" : ""}`} aria-pressed={c?.side === sd} disabled={locked}
                        onClick={() => update(g, c?.side === sd ? null : { side: sd, m: c?.m ?? null })}>
                        {(sd === "a" ? g.a : g.b).name}
                      </button>
                    ))}
                  </div>
                  {c && !locked && (
                    <div className="pg-methods" role="group" aria-label="How? (optional)">
                      <span className="tiny muted">How? <span className="pg-opt">optional</span></span>
                      <div className="segmented">
                        {METHODS.map(({ m, label }) => (
                          <button key={m} type="button" aria-pressed={c.m === m} onClick={() => update(g, { side: c.side, m: c.m === m ? null : m })}>{label}</button>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
              <div className="pg-calls">
                {(past || locked) && nPicked > 0 && (
                  <div className="pg-call">
                    <span className="pg-tag you">You</span>
                    {r?.scored && c ? <Tick ok={c.side === r.side} /> : null}
                    <span className={c ? "strong" : "muted"}>{c ? callText(g, c) : "no pick"}</span>
                    {r?.scored && c && c.side === r.side && c.m && c.m === r.method && <span className="badge badge-good">+ method</span>}
                  </div>
                )}
                {hasFriend && (
                  <div className="pg-call">
                    <span className="pg-tag">Friend</span>
                    {r?.scored && fr ? <Tick ok={fr.side === r.side} /> : null}
                    <span className={fr ? "" : "muted"}>{fr ? callText(g, fr) : "no pick"}</span>
                  </div>
                )}
                <div className="pg-call">
                  <span className="pg-tag model">Model</span>
                  {showModel && g.model ? (
                    <>
                      {r?.scored ? <Tick ok={r.modelHit} /> : null}
                      <span>{callText(g, { side: g.model.side, m: g.model.method }, g.model.winner)}</span>
                      {g.model.p !== null && <span className="muted small">{pct(g.model.p, 0)}</span>}
                      {!past && c && (
                        <span className={`badge ${g.model.side === c.side ? "badge-good" : "badge-outline"}`}>
                          {g.model.side === c.side ? "same as you" : "differs"}
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="muted small">pick a fighter to see the model's call</span>
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div className="pg-actions">
        <button type="button" className="btn btn-primary btn-sm" onClick={shareLink} disabled={!nPicked}>Copy share link</button>
        <button type="button" className="btn btn-sm" onClick={downloadCard} disabled={!nPicked}>Download pick card</button>
        {!locked && nPicked > 0 && (
          <button type="button" className="btn btn-ghost btn-sm"
            onClick={() => {
              if (!confirmClear) { setConfirmClear(true); return; }
              setConfirmClear(false);
              setSaved(null);
              writeSaved(store, page.slug, null);
              setStatus("Your picks for this event were cleared.");
            }}
            onBlur={() => setConfirmClear(false)}>
            {confirmClear ? "Tap again to clear" : "Clear my picks"}
          </button>
        )}
        <span className="small secondary" role="status" aria-live="polite">{status}</span>
      </div>
      {shareUrl && (
        <input className="pg-share-url" readOnly value={shareUrl} aria-label="Share link" onFocus={(e) => e.currentTarget.select()} />
      )}

      <p className="pg-foot tiny muted">
        <strong>Just for fun - not betting advice.</strong>{" "}
        {store ? "Your picks are saved only in this browser." : "This browser is not letting the site save anything, so your picks will be gone when you leave the page."}{" "}
        {past ? "Draws, no contests and cancelled fights are not scored." :
          `Picking closes when fight day starts${page.date ? ` (${date(page.date)})` : ""} - on the honour system, as nothing here can stop a determined time-traveller.`}
      </p>
    </Card>
  );
}
