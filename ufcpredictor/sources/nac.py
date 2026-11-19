"""Nevada Athletic Commission (NAC) show results: official weigh-in weights, hometowns and referees of the UFC
cards held in Nevada (www.boxing.nv.gov, public PDFs, no account).

Checked 2026-11-19: ``robots.txt`` disallows only ``/episerver/``, ``/ui/`` and ``/utils/`` for ``User-agent: *``;
the results pages (``/results/{year}-results/``) and the PDFs under ``/siteassets/`` and ``/uploadedFiles/`` are
allowed. The site states no terms for reuse of the public results. The reads are gentle: one results page per
year (cached a day), then one PDF per UFC card held in Nevada, at least ``MIN_INTERVAL`` seconds apart, cached for
good (the shared HTTP client also honours robots.txt). The commission publishes results from 2024 on.

Each "MIXED MARTIAL ARTS SHOW RESULTS" PDF lists, per bout, both contestants' legal names, hometowns, the
scheduled rounds, the **official weigh-in weight** (the day before the fight) and the bout's **referee**; judges'
names appear only next to the scores of a decision (outcome-dependent, so never used as an input). The card header
lists the referees and judges working the show.

When is it known? The weights and the referee are fixed before the first bell (weigh-in the day before, officials
assigned by the commission on fight night), but the PDF is posted days *after* the card (e.g. a 2025-03-01 card,
PDF created 2025-03-03). So for a live prediction the data are only ever usable as *history* (a later bout), and in
a backtest as a fight-night input only to measure what the information would be worth if another live source had
it. KnockoutCast 5.0 tests both (docs/METHODOLOGY.md section 11, batch 3); nothing from this source is shown or
exported.

Text extraction uses poppler's ``pdftotext -layout`` when it is installed; without it the step records nothing.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urljoin

from .. import db
from ..errors import UFCPError
from ..http import HttpClient
from ..ingest.normalize import normalize_name
from ..logging_setup import get_logger

log = get_logger("sources.nac")

SOURCE = "nac"
BASE = "https://www.boxing.nv.gov"
RESULTS_URL = BASE + "/results/{year}-results/"
FIRST_YEAR = 2024               # the first year the commission publishes results PDFs for
MIN_INTERVAL = 3.0              # seconds between requests (a state agency's site)
LIST_TTL = 24 * 3600.0
STATUS_VERSION = "1"
SETTLE_DAYS = 14             # a PDF dated within this many days that matches no completed UFC card is retried later

ProgressFn = Callable[[float, str], None]

_PDF_RE = re.compile(r'href="([^"]+\.pdf)"', re.I)
_FILE_DATE_RE = re.compile(r"(\d{2})-(\d{2})-(\d{2})")
_WEIGHT_RE = re.compile(r"(?<![\d.:-])(\d{2,3}\.\d)(?![\d])")
_FED_RE = re.compile(r"\b\d{2,3}-\d{3}\b")
_RDS_RE = re.compile(r"\b\d{2,3}-\d{3}\s+(\d)\s+\d{2,3}\.\d")
_VS_RE = re.compile(r"-{3,}\s*vs\.?\s*-{3,}", re.I)
_REF_RE = re.compile(r"Referee:\s*([A-Z][A-Za-z.'’\- ]+?)\s*(?:$|\s{2,})")
_SPLIT_RE = re.compile(r"\s{2,}")


# =============================================================================== parsing (pure)
def list_pdfs(html: str, base: str = BASE) -> list[dict[str, str]]:
    """The MMA results PDFs of a results page: ``[{"date", "url"}]`` (date from the file name, MM-DD-YY)."""
    out, seen = [], set()
    for href in _PDF_RE.findall(html):
        name = href.rsplit("/", 1)[-1]
        if "mma" not in name.lower():
            continue
        m = _FILE_DATE_RE.search(name)
        if not m:
            continue
        mm, dd, yy = (int(g) for g in m.groups())
        try:
            day = date(2000 + yy, mm, dd).isoformat()
        except ValueError:
            continue
        url = urljoin(base + "/", quote(href, safe="/:%-_.~"))
        if url not in seen:
            seen.add(url)
            out.append({"date": day, "url": url})
    return out


def _lead(line: str) -> str:
    """The left-most column of a layout line (text up to the first run of 2+ spaces)."""
    s = line.strip()
    return _SPLIT_RE.split(s, 1)[0] if s and not line.startswith(" " * 6) else ""


def _side(lines: list[str], i0: int, i1: int) -> dict[str, Any]:
    """One contestant from the layout lines [i0, i1): the name (capitals, possibly wrapped over two lines), the
    hometown (the first left-column line with lower case or a comma after the name) and the weight (the last
    weight-like number on the first line carrying the federal id)."""
    name: list[str] = []
    home = weight = None
    for j in range(i0, i1):
        line = lines[j]
        if weight is None and _FED_RE.search(line):
            w = _WEIGHT_RE.findall(line[_FED_RE.search(line).end():])
            weight = float(w[-1]) if w else None
        ld = _lead(line)
        if not ld or _VS_RE.search(line) or "Contestants" in line or ld == "Number":
            continue
        if any(c.islower() for c in ld) or "," in ld:
            if name:
                home = ld
                break
            continue
        if len(name) < 3:
            name.append(ld)
    return {"name": " ".join(name).strip(), "hometown": home, "weight": weight}


def parse_results(text: str) -> list[dict[str, Any]]:
    """Bouts of a results PDF's text (``pdftotext -layout``): ``[{"a": side, "b": side, "rounds", "referee"}]``,
    side = ``{"name", "hometown", "weight"}``. The first contestant's line carries the federal id, the scheduled
    rounds and the weight; the second contestant's weight can sit a line above the name. Bouts whose layout does
    not parse are skipped."""
    lines = text.replace("\f", "\n").splitlines()
    start = next((i for i, ln in enumerate(lines) if "Contestants" in ln), len(lines))
    a_lines = [i for i in range(start, len(lines)) if _RDS_RE.search(lines[i]) and _lead(lines[i])]
    vs = [i for i in range(start, len(lines)) if _VS_RE.search(lines[i])]
    bouts = []
    for v in vs:
        before = [i for i in a_lines if i < v]
        if not before:
            continue
        ia = before[-1]
        if any(ia < x < v for x in vs):
            continue
        nxt = next((i for i in a_lines if i > v), len(lines))
        a, b = _side(lines, ia, v), _side(lines, v + 1, nxt)
        if not a["name"] or not b["name"] or a["weight"] is None or b["weight"] is None:
            continue
        ref = None
        for j in range(v + 1, nxt):
            r = _REF_RE.search(lines[j])
            if r:
                ref = r.group(1).strip()
                break
        bouts.append({"a": a, "b": b, "rounds": int(_RDS_RE.search(lines[ia]).group(1)), "referee": ref})
    return bouts


def pdf_text(content: bytes) -> str | None:
    """``pdftotext -layout`` of a PDF (None when poppler is not installed or the file does not parse)."""
    exe = shutil.which("pdftotext")
    if not exe:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.pdf"
        p.write_bytes(content)
        try:
            res = subprocess.run([exe, "-layout", str(p), "-"], capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
    return res.stdout.decode("utf-8", "replace") if res.returncode == 0 else None


# =============================================================================== linking
def _tokens(name: str | None) -> set[str]:
    return set(normalize_name(name).split())


def link_bouts(parsed: list[dict], bouts: list[dict]) -> list[dict]:
    """Our bout / fighter ids per parsed bout: the bout whose two fighters' name tokens best match the legal names
    (every token of our surname must appear; either corner order). Unmatched bouts keep None."""
    out = []
    for pb in parsed:
        ta, tb = _tokens(pb["a"]["name"]), _tokens(pb["b"]["name"])
        best, best_s = None, 0
        for b in bouts:
            n1, n2 = normalize_name(b.get("fighter1_name")).split(), normalize_name(b.get("fighter2_name")).split()
            if not n1 or not n2:
                continue
            for x, y, flip in ((n1, n2, False), (n2, n1, True)):
                if n1 and set(x[-1:]) <= ta and set(y[-1:]) <= tb:
                    s = len(set(x) & ta) + len(set(y) & tb)
                    if s > best_s:
                        best, best_s = (b, flip), s
        if best is None:
            out.append({**pb, "bout_id": None, "a_id": None, "b_id": None})
            continue
        b, flip = best
        a_id, b_id = (b["fighter2_id"], b["fighter1_id"]) if flip else (b["fighter1_id"], b["fighter2_id"])
        out.append({**pb, "bout_id": b["bout_id"], "a_id": a_id, "b_id": b_id})
    return out


# =============================================================================== fetching
def _client(http: HttpClient | None = None) -> HttpClient:
    return http or HttpClient(SOURCE, min_interval=MIN_INTERVAL)


def _nevada_ufc_event(day: str) -> str | None:
    rows = db.query("SELECT event_id FROM events WHERE date=? AND status='completed' AND "
                    "(region IN ('Nevada', 'NV') OR city LIKE '%Las Vegas%' OR city LIKE '%Reno%' OR "
                    " location_raw LIKE '%Nevada%')", (day,))
    return rows[0]["event_id"] if rows else None


def _store(url: str, day: str, event_id: str | None, rows: list[dict]) -> int:
    now = db.utcnow_iso()
    n = 0
    with db.session() as conn:
        conn.execute("DELETE FROM nac_weighins WHERE pdf_url=?", (url,))
        for k, r in enumerate(rows):
            for side, fid in (("a", r.get("a_id")), ("b", r.get("b_id"))):
                s = r[side]
                conn.execute("INSERT INTO nac_weighins(pdf_url, bout_no, side, event_id, event_date, bout_id, fighter_id, "
                             "name, hometown, weight_lbs, rounds, referee, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (url, k, side, event_id, day, r.get("bout_id"), fid, s["name"], s.get("hometown"),
                              s.get("weight"), r.get("rounds"), r.get("referee"), now))
                n += fid is not None
    return n


def update(progress: ProgressFn | None = None, max_minutes: float = 5.0, http: HttpClient | None = None,
           first_year: int = FIRST_YEAR, today: date | None = None) -> dict[str, Any]:
    """Read the results PDFs of the UFC cards held in Nevada (resumable, ``nac_status``), at most ``max_minutes``."""
    db.init_db()
    out: dict[str, Any] = {"pdfs": 0, "bouts": 0, "linked": 0, "failed": 0, "no_pdftotext": False,
                           "stopped_early": False}
    if not shutil.which("pdftotext"):
        out["no_pdftotext"] = True
        log.info("NAC results: pdftotext (poppler) not installed; nothing read")
        return out
    http = _client(http)
    today = today or date.today()
    done = {r["pdf_url"] for r in db.query("SELECT pdf_url FROM nac_status WHERE version=?", (STATUS_VERSION,))}
    t0 = time.monotonic()
    todo = []
    for year in range(first_year, today.year + 1):
        try:
            html = http.get(RESULTS_URL.format(year=year), cache_ttl=LIST_TTL).text
        except UFCPError as exc:
            log.warning("NAC results page %s unavailable: %s", year, exc)
            continue
        todo += [p for p in list_pdfs(html) if p["url"] not in done]
    recent = (today - timedelta(days=SETTLE_DAYS)).isoformat()
    handled = 0
    for k, p in enumerate(todo):
        if time.monotonic() - t0 > max_minutes * 60:
            out["stopped_early"] = True
            break
        handled = k + 1
        if progress and k % 5 == 0:
            progress(k / max(1, len(todo)), f"NAC results {k}/{len(todo)}")
        event_id = _nevada_ufc_event(p["date"])
        if event_id is None and p["date"] >= recent:
            continue        # not (yet) a completed UFC card in our database: look again on a later run
        n_rows = n_link = 0
        if event_id is not None:
            try:
                content = http.get(p["url"], cache_ttl=float("inf")).content
            except UFCPError as exc:
                out["failed"] += 1
                log.warning("NAC PDF %s failed: %s", p["url"], exc)
                continue
            text = pdf_text(content)
            parsed = parse_results(text) if text else []
            bouts = db.query("SELECT bout_id, fighter1_id, fighter2_id, fighter1_name, fighter2_name FROM bouts "
                             "WHERE event_id=?", (event_id,))
            rows = link_bouts(parsed, bouts)
            n_rows, n_link = len(rows), _store(p["url"], p["date"], event_id, rows)
            out["pdfs"] += 1
            out["bouts"] += n_rows
            out["linked"] += n_link
        with db.session() as conn:
            conn.execute("INSERT OR REPLACE INTO nac_status(pdf_url, event_date, event_id, n_bouts, n_linked, done_at, "
                         "version) VALUES (?,?,?,?,?,?,?)",
                         (p["url"], p["date"], event_id, n_rows, n_link, db.utcnow_iso(), STATUS_VERSION))
    out["remaining"] = len(todo) - handled
    return out


def weighins_by_bout() -> dict[tuple[str, str], dict[str, Any]]:
    """{(bout_id, fighter_id): {"weight_lbs", "hometown", "referee", "event_date"}} of linked rows."""
    try:
        rows = db.query("SELECT bout_id, fighter_id, weight_lbs, hometown, referee, event_date FROM nac_weighins "
                        "WHERE bout_id IS NOT NULL AND fighter_id IS NOT NULL")
    except Exception:
        return {}
    return {(r["bout_id"], r["fighter_id"]): r for r in rows}
