"""Entity resolution: map fighter names from any source to UFCStats fighter ids.

Strategy (most to least certain):
1. exact match on the normalised name (accents/punctuation/suffixes removed) or a known alias;
2. when several fighters share a name: disambiguate by activity window around the date,
   division and date of birth;
3. name variants: given-name/surname swap (e.g. "Zhang Weili" / "Weili Zhang"), dropped middle names;
4. fuzzy token match (rapidfuzz) with a high threshold, restricted to fighters active near the date,
   and requiring the surname to match closely.
Low-confidence matches are rejected (``None``) rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

from rapidfuzz import fuzz, process

from .normalize import DIVISION_LIMIT_LBS, normalize_name, to_date


def _collapse_initials(toks: list[str]) -> list[str]:
    """Join runs of single-letter tokens: ['t', 'j', 'dillashaw'] -> ['tj', 'dillashaw']."""
    out: list[str] = []
    run = ""
    for t in toks:
        if len(t) == 1:
            run += t
            continue
        if run:
            out.append(run)
            run = ""
        out.append(t)
    if run:
        out.append(run)
    return out


# Curated name variants that no generic rule bridges: the name another source (Wikipedia rankings, ESPN) uses ->
# the UFCStats name. Applied only when the UFCStats name belongs to exactly one fighter and the variant is not the
# name of a different fighter, so a rebuild resolves them without hand edits to the database.
KNOWN_ALIASES: dict[str, str] = {
    "Carlos Diego Ferreira": "Diego Ferreira",
    "Mizuki Inoue": "Mizuki",
    "Stephen Erceg": "Steve Erceg",
    "Antônio Rogério Nogueira": "Rogerio Nogueira",
    "Antonio Rogerio Nogueira": "Rogerio Nogueira",
    "Oleksiy Oliynyk": "Aleksei Oleinik",
    "Oleksiy Oliinyk": "Aleksei Oleinik",
    "Alexey Oleynik": "Aleksei Oleinik",
    "Darya Zheleznyakova": "Daria Zhelezniakova",
    "Dariya Zheleznyakova": "Daria Zhelezniakova",
    "Sergey Spivak": "Serghei Spivac",
    "Sergei Spivac": "Serghei Spivac",
}


@dataclass
class Match:
    fighter_id: str | None
    score: float
    method: str


@dataclass
class _Meta:
    first: date | None = None
    last: date | None = None
    divisions: set | None = None
    dob: date | None = None
    weight: float | None = None


class FighterIndex:
    def __init__(self, fighters: Iterable[dict], activity: dict[str, dict] | None = None,
                 aliases: Iterable[tuple[str, str]] = ()):
        self.by_key: dict[str, list[str]] = {}
        self.names: dict[str, str] = {}
        self.meta: dict[str, _Meta] = {}
        activity = activity or {}
        for f in fighters:
            fid = f["fighter_id"]
            key = f.get("name_norm") or normalize_name(f["name"])
            self.by_key.setdefault(key, []).append(fid)
            self.names[fid] = f["name"]
            a = activity.get(fid, {})
            self.meta[fid] = _Meta(
                first=to_date(a.get("first")), last=to_date(a.get("last")),
                divisions=set(a.get("divisions") or []), dob=to_date(f.get("dob")), weight=f.get("weight_lbs"),
            )
        for alias_norm, fid in aliases:
            if fid in self.names:
                lst = self.by_key.setdefault(alias_norm, [])
                if fid not in lst:
                    lst.append(fid)
        real_names = {normalize_name(n) for n in self.names.values()}
        for variant, canonical in KNOWN_ALIASES.items():
            owners = [f for f in self.by_key.get(normalize_name(canonical), []) if normalize_name(self.names[f]) == normalize_name(canonical)]
            key = normalize_name(variant)
            if len(owners) == 1 and key not in real_names:
                lst = self.by_key.setdefault(key, [])
                if owners[0] not in lst:
                    lst.append(owners[0])
        self._choices = list(self.by_key.keys())

    # ------------------------------------------------------------------
    def _plausible(self, fid: str, on: date | None, division: str | None) -> float:
        """Higher = more plausible for a bout/ranking on date ``on`` in ``division``."""
        m = self.meta.get(fid)
        if m is None:
            return 0.0
        score = 0.0
        if on is not None:
            if m.dob is not None:
                age = (on - m.dob).days / 365.25
                if age < 17 or age > 50:
                    score -= 5
            if m.first and m.last:
                if m.first - timedelta(days=400) <= on <= m.last + timedelta(days=900):
                    score += 2
                else:
                    score -= 1
        if division:
            if m.divisions and division in m.divisions:
                score += 1.5
            elif m.weight and division in DIVISION_LIMIT_LBS:
                if abs(m.weight - DIVISION_LIMIT_LBS[division]) <= 12:
                    score += 1
        return score

    def _pick(self, cands: list[str], on: date | None, division: str | None) -> tuple[str | None, float]:
        if len(cands) == 1:
            return cands[0], 1.0
        scored = sorted(((self._plausible(c, on, division), c) for c in cands), reverse=True)
        if len(scored) >= 2 and scored[0][0] > scored[1][0]:
            return scored[0][1], 0.8
        return None, 0.0

    def resolve(self, name: str | None, *, on_date=None, division: str | None = None,
                restrict_to: set[str] | None = None, min_score: float = 92.0) -> Match:
        if not name:
            return Match(None, 0.0, "empty")
        key = normalize_name(name)
        if not key or key in ("tba", "opponent tba", "tbd"):
            return Match(None, 0.0, "placeholder")
        on = to_date(on_date) if on_date is not None else None
        cands = list(self.by_key.get(key, []))
        if restrict_to is not None:
            cands = [c for c in cands if c in restrict_to]
        if cands:
            fid, conf = self._pick(cands, on, division)
            if fid:
                return Match(fid, 100.0 * conf, "exact" if conf == 1.0 else "exact+context")
            return Match(None, 0.0, "ambiguous")
        toks = key.split()
        variants = []
        if len(toks) >= 2:
            variants.append(" ".join(toks[1:] + toks[:1]))       # surname-first order
            variants.append(" ".join(toks[-1:] + toks[:-1]))
            variants.append("".join(toks))                        # mononym on UFCStats: "Su Mudaerji" -> "Sumudaerji"
        if len(toks) >= 3:
            # Korean names with a hyphenated given name: "Park Jun-yong" -> "park jun yong" / UFCStats "JunYong Park"
            variants.append(f"{''.join(toks[1:])} {toks[0]}")
            variants.append(f"{toks[0]} {''.join(toks[1:])}")
            variants.append(f"{''.join(toks[:-1])} {toks[-1]}")
            # initials written with dots: "T.J. Dillashaw" -> "t j dillashaw" / UFCStats "TJ Dillashaw"
            ini = _collapse_initials(toks)
            if ini != toks:
                variants.append(" ".join(ini))
            variants.append(f"{toks[0]} {toks[-1]}")              # drop middle names
            variants.append(" ".join(toks[:2]))
        for v in variants:
            vc = self.by_key.get(v, [])
            if restrict_to is not None:
                vc = [c for c in vc if c in restrict_to]
            if vc:
                fid, conf = self._pick(vc, on, division)
                if fid:
                    return Match(fid, 95.0 * conf, "variant")
        # fuzzy
        if restrict_to is not None:
            pool = {normalize_name(self.names[f]): f for f in restrict_to if f in self.names}
            threshold = min(min_score, 80.0)
        else:
            pool = None
            threshold = min_score
        choices = list(pool.keys()) if pool is not None else self._choices
        if not choices:
            return Match(None, 0.0, "no_candidates")
        hits = process.extract(key, choices, scorer=fuzz.token_sort_ratio, limit=5, score_cutoff=threshold)
        best: tuple[float, str] | None = None
        for choice, score, _ in hits:
            # surname must match closely (prevents 'Jon Jones' -> 'Jon Tuck')
            if fuzz.ratio(choice.split()[-1], toks[-1]) < 80 and fuzz.partial_ratio(choice, key) < 90:
                continue
            fids = [pool[choice]] if pool is not None else self.by_key[choice]
            fid, conf = self._pick(fids, on, division)
            if fid is None:
                continue
            if on is not None and pool is None and self._plausible(fid, on, division) < 0:
                continue
            if best is None or score > best[0]:
                best = (score * conf, fid)
        if best:
            return Match(best[1], best[0], "fuzzy")
        return Match(None, 0.0, "not_found")
