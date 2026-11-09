"""Point-in-time context: champions, rankings, popularity, bookings, nationality.

Every query takes a ``cutoff`` and only uses information published strictly before it:
* champions: title-bout results before the cutoff, corrected by the latest rankings
  snapshot published before the cutoff (captures vacancies/strippings);
* rankings: the latest snapshot whose publication timestamp precedes the cutoff;
* popularity: Wikipedia pageviews of full calendar months before the cutoff month;
* bookings: (live) announced bouts on other cards; (backtest) the fighter's next real bout
  on another card within the booking window - see METHODOLOGY.md "booking proxy".
"""
from __future__ import annotations

import bisect
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import db
from ..ingest.normalize import DIVISIONS

# --------------------------------------------------------------------- champions
@dataclass
class TitleEvent:
    date: str
    division: str
    kind: str            # 'undisputed' | 'interim'
    fighter_id: str | None
    defense: bool = False


class ChampionTimeline:
    """Champion state per division derived from title-bout results."""

    def __init__(self, bouts: pd.DataFrame):
        tb = bouts[(bouts["is_title_bout"] == 1) & bouts["weight_class"].isin(DIVISIONS)].sort_values(
            ["date", "bout_order"], ascending=[True, False])
        self.title_bouts = tb
        champ: dict[str, str | None] = {}
        interim: dict[str, str | None] = {}
        reign_start: dict[tuple[str, str], str] = {}
        self.events: list[TitleEvent] = []
        # per-fighter running counts (for defenses), recorded at each title-bout date
        self._defense_log: list[tuple[str, str, str]] = []   # (date, fighter, division)
        for b in tb.itertuples(index=False):
            div, w = b.weight_class, b.winner_id
            f1, f2 = b.fighter1_id, b.fighter2_id
            if b.result != "win" or w is None or (isinstance(w, float) and math.isnan(w)):
                continue  # draw / NC: titles do not change hands
            loser = f2 if w == f1 else f1
            if b.is_interim_title:
                interim[div] = w
                self.events.append(TitleEvent(b.date, div, "interim", w))
                continue
            defense = champ.get(div) == w
            if defense:
                self._defense_log.append((b.date, w, div))
            if champ.get(div) != w:
                reign_start[(div, w)] = b.date
            champ[div] = w
            self.events.append(TitleEvent(b.date, div, "undisputed", w, defense))
            if interim.get(div) in (w, loser):
                interim[div] = None
                self.events.append(TitleEvent(b.date, div, "interim", None))
        self._dates = [e.date for e in self.events]
        self._def_dates = [d for d, _, _ in self._defense_log]

    def state_at(self, cutoff: str, snapshot: "RankSnapshot | None" = None) -> dict[str, dict[str, str | None]]:
        """{division: {'undisputed': fid|None, 'interim': fid|None}} as of ``cutoff``."""
        st: dict[str, dict[str, str | None]] = {d: {"undisputed": None, "interim": None} for d in DIVISIONS}
        start_idx = 0
        if snapshot is not None:
            for d in DIVISIONS:
                st[d] = {"undisputed": snapshot.champion.get(d), "interim": snapshot.interim.get(d)}
            # re-apply title results dated on/after the snapshot day (idempotent if already reflected)
            start_idx = bisect.bisect_left(self._dates, snapshot.published_date)
        end_idx = bisect.bisect_left(self._dates, cutoff)
        for e in self.events[start_idx:end_idx]:
            st[e.division][e.kind] = e.fighter_id
        return st

    def defenses_before(self, cutoff: str) -> dict[str, int]:
        """Successful title defenses per fighter before cutoff (career)."""
        n = bisect.bisect_left(self._def_dates, cutoff)
        out: dict[str, int] = defaultdict(int)
        for _, f, _ in self._defense_log[:n]:
            out[f] += 1
        return out

    def reign_defenses(self, cutoff: str, fighter_id: str, division: str) -> int:
        """Defenses in the current reign (consecutive defenses since winning the belt)."""
        n = 0
        for e in self.events[: bisect.bisect_left(self._dates, cutoff)][::-1]:
            if e.division != division or e.kind != "undisputed":
                continue
            if e.fighter_id != fighter_id:
                break
            if e.defense:
                n += 1
            else:
                break
        return n

    def last_title_fight_date(self, cutoff: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for b in self.title_bouts.itertuples(index=False):
            if b.date >= cutoff:
                break
            out[b.weight_class] = b.date
        return out


# --------------------------------------------------------------------- rankings
@dataclass
class RankSnapshot:
    snapshot_id: int
    source: str
    published_at: str
    published_date: str
    label: str | None
    rank: dict[str, tuple[str, int]] = field(default_factory=dict)       # fighter -> (division, rank)
    p4p: dict[str, int] = field(default_factory=dict)
    champion: dict[str, str] = field(default_factory=dict)
    interim: dict[str, str] = field(default_factory=dict)
    next_fight: dict[str, str] = field(default_factory=dict)              # fighter -> event text
    note: dict[str, str] = field(default_factory=dict)
    nationality: dict[str, str] = field(default_factory=dict)


_UNAVAILABLE_RE = re.compile(r"injur|surgery|suspend|suspension|retir|vacat|pregnan|medical|jail|arrest|visa|illness", re.I)


class RankingsHistory:
    """All stored snapshots; ``at(cutoff)`` returns the latest one published before the cutoff."""

    SOURCE_PRIORITY = {"ufc.com": 0, "wikipedia": 1, "octagon": 2}

    def __init__(self, sources: tuple[str, ...] = ("wikipedia", "ufc.com"), max_age_days: int = 120):
        snaps = db.query(
            f"SELECT snapshot_id, source, published_at, as_of_label FROM rankings_snapshots "
            f"WHERE source IN ({','.join('?' for _ in sources)}) ORDER BY published_at", tuple(sources))
        entries = db.read_df(
            "SELECT snapshot_id, division, rank, is_champion, is_interim, fighter_id, next_fight_event, note, nationality "
            "FROM ranking_entries WHERE fighter_id IS NOT NULL")
        by_snap = {k: g for k, g in entries.groupby("snapshot_id")}
        self.max_age_days = max_age_days
        self.snaps: list[RankSnapshot] = []
        for s in snaps:
            g = by_snap.get(s["snapshot_id"])
            if g is None:
                continue
            rs = RankSnapshot(s["snapshot_id"], s["source"], s["published_at"], s["published_at"][:10], s["as_of_label"])
            for e in g.itertuples(index=False):
                div = e.division
                if div.startswith("media:"):
                    continue          # Meta rankings are official after 2026-06-20; media list kept only for display
                if div in ("P4P", "Women's P4P"):
                    rs.p4p[e.fighter_id] = int(e.rank)
                    continue
                if div not in DIVISIONS:
                    continue
                if e.is_champion and not e.is_interim:
                    rs.champion[div] = e.fighter_id
                elif e.is_interim:
                    rs.interim[div] = e.fighter_id
                prev = rs.rank.get(e.fighter_id)
                if prev is None or int(e.rank) < prev[1]:
                    rs.rank[e.fighter_id] = (div, int(e.rank))
                # values come from pandas: missing = NaN (truthy!), so test with isinstance
                if isinstance(e.next_fight_event, str) and e.next_fight_event:
                    rs.next_fight[e.fighter_id] = e.next_fight_event
                if isinstance(e.note, str) and e.note:
                    rs.note[e.fighter_id] = e.note
                if isinstance(e.nationality, str) and e.nationality:
                    rs.nationality[e.fighter_id] = e.nationality
            self.snaps.append(rs)
        self._keys = [s.published_at for s in self.snaps]

    def __len__(self) -> int:
        return len(self.snaps)

    def at(self, cutoff: str) -> RankSnapshot | None:
        """Latest snapshot published strictly before the cutoff (and not older than max_age_days)."""
        i = bisect.bisect_left(self._keys, cutoff) - 1
        if i < 0:
            return None
        s = self.snaps[i]
        age = (pd.Timestamp(cutoff) - pd.Timestamp(s.published_date)).days
        return s if age <= self.max_age_days else None

    def at_days_before(self, cutoff: str, days: int) -> RankSnapshot | None:
        c = (pd.Timestamp(cutoff) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        return self.at(c)

    @staticmethod
    def unavailable_note(note: str | None) -> bool:
        return isinstance(note, str) and bool(_UNAVAILABLE_RE.search(note))


# --------------------------------------------------------------------- popularity
class Popularity:
    """Monthly Wikipedia pageviews per fighter (only months before the cutoff month are used)."""

    def __init__(self):
        titles = db.query("SELECT fighter_id, wiki_title FROM wiki_titles")
        self.checked = {t["fighter_id"] for t in titles}
        self.title = {t["fighter_id"]: t["wiki_title"] for t in titles if t["wiki_title"]}
        pv = db.read_df("SELECT wiki_title, month, views FROM pageviews ORDER BY wiki_title, month")
        self.series: dict[str, tuple[list[str], np.ndarray]] = {}
        for t, g in pv.groupby("wiki_title", sort=False):
            self.series[t] = (g["month"].tolist(), g["views"].to_numpy(dtype=float))
        fetched = db.query("SELECT COUNT(*) n FROM pageviews_fetch WHERE status IN ('ok','missing')")[0]["n"]
        resolved = len(set(self.title.values()))
        self.coverage = (fetched / resolved) if resolved else 0.0
        # Partial coverage would be leaky (WHICH fighters have data can encode later importance) and biased,
        # so popularity features are only used once (almost) every resolved article has been downloaded.
        self.enabled = resolved > 0 and self.coverage >= self.MIN_COVERAGE
        self.available = self.enabled

    FIRST_MONTH = "2015-07"
    MIN_COVERAGE = 0.95

    def features(self, fighter_id: str, cutoff: str) -> tuple[float, float, float]:
        """(log1p mean monthly views last 3 full months, log1p max month in last 12, trend) - NaN if unknown."""
        nan = (math.nan, math.nan, math.nan)
        cut_month = cutoff[:7]
        if not self.enabled or cut_month <= "2015-09" or fighter_id not in self.checked:
            return nan
        title = self.title.get(fighter_id)
        if title is None:
            return (0.0, 0.0, 0.0)          # verified: no Wikipedia article -> no views
        ser = self.series.get(title)
        if ser is None:
            return nan
        months, views = ser
        hi = bisect.bisect_left(months, cut_month)    # months strictly before the cutoff month
        if hi == 0:
            return (0.0, 0.0, 0.0)
        last3 = views[max(0, hi - 3):hi]
        last12 = views[max(0, hi - 12):hi]
        m3 = float(last3.mean()) if len(last3) else 0.0
        m12 = float(last12.mean()) if len(last12) else 0.0
        return (math.log1p(m3), math.log1p(float(last12.max()) if len(last12) else 0.0), math.log1p(m3) - math.log1p(m12))

    def monthly(self, fighter_id: str) -> list[dict]:
        title = self.title.get(fighter_id)
        if not title or title not in self.series:
            return []
        months, views = self.series[title]
        return [{"month": m, "views": int(v)} for m, v in zip(months, views)]


def nationalities() -> dict[str, str]:
    return {r["fighter_id"]: r["nationality"] for r in db.query(
        "SELECT fighter_id, nationality FROM fighters WHERE nationality IS NOT NULL")}
