"""Build (and cache on disk) the historical prediction problems used for training/backtesting.

For every completed UFC event E since ``train_start`` and every horizon H in ``cfg.horizons``
a *group* is created: "predict E's main event on date E.date - H days".

Processing is chronological by year so that the stage-A retrieval model applied to a group
of year Y was itself trained only on groups whose events finished before
(Y-01-01 - embargo). The resulting candidate sets are therefore exactly what the system
could have produced at the time - no look-ahead even in the retrieval step.

Output per year (``.npz``, float32): full candidate matrices (for calibration/testing) and
negative-sampled matrices with sampling offsets (for training), plus per-group metadata.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .. import db
from ..config import ModelConfig, get_settings
from ..errors import InsufficientDataError
from ..logging_setup import get_logger
from .builder import (PROMO_PAIR_GROUPS, EventSpec, FeatureContext, article_for_features, pair_feature_columns,
                      stage_a_matrix)
from .candidates import FighterScorer, generate_pairs

log = get_logger("features.dataset")
FEATURE_VERSION = "f12"   # f6: as-of nationality/popularity availability, champion overrides; f10: next-fight features;
#                          f11 (CardCast 6.0): Wikidata regional ties + cancelled pairings (booking_notes);
#                          f12 (CardCast 6.5): MatchCast's pair score (pair_scores.py), host country / region left out
HARD_NEGATIVES = 30
STAGE_A_NEGATIVES = 100
STAGE_A_START = "2005-01-01"


@dataclass
class GroupMeta:
    gid: int
    event_id: str
    event_name: str
    event_date: str
    event_type: str
    country: str | None
    year: int
    horizon: int
    cutoff: str
    true1: str
    true2: str
    has_positive: bool
    true1_in_pool: bool
    true2_in_pool: bool
    true1_retrieved: bool
    true2_retrieved: bool
    n_pool: int
    n_pairs: int
    announced_at_cutoff: bool = False   # the event article already stated the main event at the cutoff
    has_article: bool = False
    # the real pairing was listed as each other's next fight (for this event, or a card that may be it) in the
    # rankings snapshot in force at the cutoff - i.e. it was effectively public already
    pair_listed_at_cutoff: bool = False


def effective_embargo(cfg: ModelConfig) -> int:
    """Embargo actually applied between the last training label and the first test cutoff.

    A test event on Jan 1 predicted ``h`` days ahead has its cutoff ``h`` days before Jan 1, so the embargo must be at
    least the longest horizon; otherwise labels of events after that cutoff would be in the training data."""
    return max(int(cfg.embargo_days), max((int(h) for h in cfg.horizons), default=0))


def labelled_events(ctx: FeatureContext, start: str) -> list[EventSpec]:
    ev = db.query(
        "SELECT event_id, name, date, event_type, country, city FROM events WHERE status='completed' AND date>=? ORDER BY date",
        (start,))
    out = []
    for e in ev:
        if e["event_type"] == "other":
            continue
        pair = ctx.main_pair.get(e["event_id"])
        if not pair or not all(isinstance(x, str) for x in pair):
            continue
        out.append(EventSpec(e["event_id"], e["name"], e["date"], e["event_type"], e["country"], e.get("city")))
    return out


def train_horizons(cfg: ModelConfig) -> tuple[int, ...]:
    """Horizons whose problems are used to train / calibrate (the rest are evaluated only)."""
    th = tuple(h for h in (cfg.train_horizons or cfg.horizons) if h in cfg.horizons)
    return th or tuple(cfg.horizons)


def pair_listed(ff: pd.DataFrame, t1: str, t2: str) -> bool:
    """Were t1 and t2 listed against each other for this event (or an unresolved card) in the rankings?"""
    if "nf_status" not in ff.columns:
        return False
    for a, b in ((t1, t2), (t2, t1)):
        if a in ff.index and ff.at[a, "nf_status"] in ("this", "unresolved") and ff.at[a, "nf_opponent"] == b:
            return True
    return False


def fingerprint(cfg: ModelConfig) -> str:
    # train_horizons only selects which stored problems are trained on: it does not change the store
    parts = [FEATURE_VERSION, json.dumps({k: v for k, v in asdict(cfg).items() if k != "train_horizons"},
                                         sort_keys=True, default=str)]
    for sql in ("SELECT COUNT(*), MAX(date) FROM events WHERE status='completed'", "SELECT COUNT(*) FROM bouts",
                "SELECT COUNT(*), MAX(published_at) FROM rankings_snapshots", "SELECT COUNT(*) FROM pageviews",
                "SELECT COUNT(*), SUM(status IN ('ok','missing')) FROM pageviews_fetch",   # popularity on/off gate
                "SELECT COUNT(*) FROM nationality_evidence", "SELECT COUNT(*), SUM(revid IS NOT NULL), SUM(main_f1 IS NOT NULL), SUM(length(card_ids)), "
                "SUM(length(mentioned_ids)) FROM event_article_state",
                "SELECT COUNT(*), SUM(ok) FROM roster_snapshots",
                "SELECT COUNT(*), COUNT(setback_date) FROM roster_history", "SELECT COUNT(*) FROM wiki_titles",
                # multi-language pageviews, Wikidata profiles, booking notes (CardCast 6.0 inputs)
                "SELECT COUNT(*), SUM(status IN ('ok','missing')) FROM wiki_pageviews_fetch",
                "SELECT COUNT(*) FROM wiki_pageviews", "SELECT COUNT(*), COUNT(qid) FROM wikidata_fighters",
                "SELECT COUNT(*), COUNT(country) FROM wikidata_places",
                "SELECT (SELECT COUNT(*) FROM bout_cancellations), (SELECT COUNT(*) FROM bout_billing)",
                # batch-3 inputs: bonuses, follower counts, venue capacity, contract status
                "SELECT (SELECT COUNT(*) FROM bonus_awards), (SELECT COUNT(*) FROM wikidata_followers), "
                "(SELECT COUNT(*) FROM event_venues), (SELECT COUNT(capacity) FROM venue_capacity), "
                "(SELECT COUNT(visible_from) FROM contract_notes)",
                # inputs of MatchCast's pair score
                "SELECT (SELECT COUNT(*) FROM fightmatrix_ranks), (SELECT COUNT(*) FROM news_headlines)"):
        with db.reader() as conn:
            parts.append(str(tuple(conn.execute(sql).fetchone())))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


# Matchup features that are built (and kept in the store) but not given to the models: measured in the
# 2026-11-09 backtest, the roster-history counts (no longer listed / recent injury or withdrawal notes) did not help
# - the conditional-logit ablation scored better without them. Roster status is still used live as a hard rule.
# CardCast 6.0 (f11, 2026-11-18): the regional-tie and cancelled-pairing columns are used; the title-eliminator columns
# did not help in the ablation (docs/METHODOLOGY.md "Wikidata, multi-language pageviews and booking notes"), and the
# all-language pageview columns stay out until a backtest with full pageview coverage has tested them.
# CardCast 6.5 (f12, 2026-12-24): the host-country and region counts score worse than leaving them out (log loss -0.024,
# -0.039 to -0.009, 30 days ahead); the fighter-level host inputs of the retrieval model stay.
# Batch-3 data (2026-11-19: bonuses, follower counts, venue capacity, contract status - PROMO_PAIR_GROUPS) did not
# help in the conditional-logit ablation either (METHODOLOGY "Batch-3 data"): computed and stored, not used.
EXCLUDED_PAIR_FEATURES = ("roster_off_count", "recent_setback_count",
                          "pv_all_3m_max", "pv_all_3m_min", "pv_intl_3m_max", "pv_intl_3m_min", "pv_local_3m_max",
                          "pv_local_3m_min", "won_eliminator_count", "eliminator_x_title",
                          "host_match_count", "host_x_fn", "host_x_numbered", "region_match_count", "cis_at_gulf_count",
                          *(c for cols in PROMO_PAIR_GROUPS.values() for c in cols))


class ProblemStore:
    """Disk-backed per-year matrices."""

    def __init__(self, root: Path):
        self.root = root
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        stored = meta["columns"]
        self._keep = np.array([i for i, c in enumerate(stored) if c not in EXCLUDED_PAIR_FEATURES], dtype=int)
        self._all_kept = len(self._keep) == len(stored)
        self.extra: list[str] = meta.get("extra_columns", [])       # stored beside the matrices (mc_{year}.npz)
        self.columns: list[str] = [stored[i] for i in self._keep] + self.extra
        self.stage_a_columns: list[str] = meta["stage_a_columns"]
        self.years: list[int] = meta["years"]
        self.groups = pd.DataFrame(meta["groups"])
        self.recall = meta.get("recall", {})

    def load(self, years: list[int], kind: str) -> dict[str, np.ndarray]:
        """kind = 'full' | 'train'. Concatenates years; groups stay contiguous."""
        parts = []
        for y in years:
            p = self.root / f"{kind}_{y}.npz"
            if p.exists():
                with np.load(p, allow_pickle=True) as z:
                    d = {k: z[k] for k in z.files}
                row = d.pop("row", None)              # train rows: their row in the year's full file
                if not self._all_kept:
                    d["X"] = d["X"][:, self._keep]
                if self.extra:
                    with np.load(self.root / f"mc_{y}.npz") as z:
                        d["X"] = np.hstack([d["X"], z["S"] if kind == "full" else z["S"][row]])
                parts.append(d)
        if not parts:
            return {}
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def stage_a(self) -> dict[str, np.ndarray]:
        with np.load(self.root / "stage_a.npz", allow_pickle=True) as z:
            return {k: z[k] for k in z.files}


def _sample(n_rows: int, positive: int | None, prior: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Stratified negative sampling: keep the positive and the HARD_NEGATIVES highest-prior pairs (offset 0),
    plus a uniform sample of the rest with offset ln(N_rest / n_sampled) (McFadden sampling-of-alternatives correction)."""
    order = np.argsort(-prior)
    hard = set(order[:HARD_NEGATIVES].tolist())
    if positive is not None:
        hard.add(positive)
    rest = np.array([i for i in range(n_rows) if i not in hard], dtype=int)
    k = min(len(rest), get_settings().model.train_negatives_per_event - HARD_NEGATIVES)
    samp = rng.choice(rest, size=k, replace=False) if k > 0 else np.array([], dtype=int)
    idx = np.concatenate([np.array(sorted(hard), dtype=int), np.sort(samp)])
    off = np.zeros(len(idx), dtype=np.float32)
    if k > 0:
        off[len(hard):] = math.log(len(rest) / k)
    return idx, off


def prune_stores(keep: Path) -> int:
    """Delete feature stores other than ``keep`` (each is ~1 GB; only the current fingerprint is ever used)."""
    import shutil

    base = keep.parent
    n = 0
    if base.exists():
        for d in base.iterdir():
            if d.is_dir() and d.resolve() != keep.resolve():
                shutil.rmtree(d, ignore_errors=True)
                n += 1
    if n:
        log.info("removed %d obsolete feature store(s)", n)
    return n


def build(ctx: FeatureContext | None = None, cfg: ModelConfig | None = None,
          progress: Callable[[float, str], None] | None = None, force: bool = False) -> ProblemStore:
    cfg = cfg or get_settings().model
    progress = progress or (lambda p, m: log.info("[%3.0f%%] %s", 100 * p, m))
    fp = fingerprint(cfg)
    root = get_settings().artifacts_dir / "features" / fp
    if (root / "meta.json").exists() and not force:
        progress(1.0, f"Using cached feature store {fp}")
        return ProblemStore(root)
    ctx = ctx or FeatureContext(cfg)
    prune_stores(keep=root.parent / "__none__")   # old stores (~1 GB each) are obsolete once the data changed
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.random_seed)
    events = labelled_events(ctx, STAGE_A_START)
    if len([e for e in events if e.date >= cfg.train_start]) < 150:
        raise InsufficientDataError(
            f"Only {len(events)} labelled UFC events available since {STAGE_A_START}; at least 150 are needed to train "
            "the headliner model. Run a data update and check the UFCStats source status.")
    years = sorted({int(e.date[:4]) for e in events})
    groups_meta: list[dict] = []
    stage_a_rows: list[pd.DataFrame] = []      # accumulated sampled fighter rows (with event date for embargo)
    stage_a_y: list[np.ndarray] = []
    stage_a_w: list[np.ndarray] = []
    stage_a_dates: list[np.ndarray] = []
    columns: list[str] | None = None
    stage_a_cols: list[str] | None = None
    gid = 0
    recall_acc: dict[int, list[int]] = {h: [0, 0, 0] for h in cfg.horizons}   # pairs hit, both fighters retrieved, n
    total = len(events)
    done = 0
    for year in years:
        yevents = [e for e in events if int(e.date[:4]) == year]
        # stage-A model for this year: trained on accumulated rows of events < Jan 1 - embargo
        limit = (pd.Timestamp(f"{year}-01-01") - pd.Timedelta(days=effective_embargo(cfg))).strftime("%Y-%m-%d")
        scorer = None
        if stage_a_rows:
            dates = np.concatenate(stage_a_dates)
            mask = dates < limit
            if mask.sum() > 1000 and np.concatenate(stage_a_y)[mask].sum() >= 20:
                X = pd.concat(stage_a_rows, ignore_index=True)[mask]
                scorer = FighterScorer().fit(X, np.concatenate(stage_a_y)[mask], np.concatenate(stage_a_w)[mask])
        full_parts: dict[str, list] = {"X": [], "y": [], "group": [], "f1": [], "f2": [], "div": []}
        train_parts: dict[str, list] = {"X": [], "y": [], "group": [], "offset": [], "row": []}
        n_full = 0
        for ev in yevents:
            done += 1
            if done % 25 == 0:
                progress(done / total, f"Building features: {ev.date} {ev.name} ({done}/{total})")
            t1, t2 = ctx.main_pair[ev.event_id]
            for h in cfg.horizons:
                cutoff = (pd.Timestamp(ev.date) - pd.Timedelta(days=h)).strftime("%Y-%m-%d")
                art, announced = article_for_features(ctx.articles.get((ev.event_id, h)))
                ff = ctx.fighter_frame(ev, cutoff, article=art)
                if len(ff) < 10:
                    continue
                XA = stage_a_matrix(ff, ev, h)
                if stage_a_cols is None:
                    stage_a_cols = list(XA.columns)
                ya = ff.index.isin([t1, t2]).astype(int)
                # stage-A training rows: positives + random negatives (weighted back to the full pool)
                neg = np.where(ya == 0)[0]
                k = min(len(neg), STAGE_A_NEGATIVES)
                samp = np.concatenate([np.where(ya == 1)[0], rng.choice(neg, size=k, replace=False)])
                w = np.ones(len(samp))
                w[ya[samp] == 0] = len(neg) / max(1, k)
                stage_a_rows.append(XA.iloc[samp].reset_index(drop=True))
                stage_a_y.append(ya[samp])
                stage_a_w.append(w)
                stage_a_dates.append(np.array([ev.date] * len(samp)))
                if ev.date < cfg.train_start:
                    continue             # early events only feed stage A
                # retrieval
                if scorer is not None:
                    sc = scorer.score(XA)
                else:   # cold start (first training year only): transparent prior
                    sc = (-XA["rank_eff"].fillna(20).to_numpy() + 0.01 * XA["elo"].fillna(1500).to_numpy()
                          + 3 * XA["main_events"].fillna(0).to_numpy())
                pairs = generate_pairs(ff, sc, cfg, max_pairs=cfg.max_pairs)     # + pairs listed for this event
                if len(pairs) == 0:
                    continue
                P = ctx.pair_frame(ff, pairs, ev, cutoff, h, retrieval_scores=sc)
                if columns is None:
                    columns = pair_feature_columns(P)
                ids = list(ff.index)
                pos_mask = ((P["fighter1_id"] == t1) & (P["fighter2_id"] == t2)) | ((P["fighter1_id"] == t2) & (P["fighter2_id"] == t1))
                pos = int(np.where(pos_mask)[0][0]) if pos_mask.any() else None
                retrieved = set(P["fighter1_id"]) | set(P["fighter2_id"])
                y = np.zeros(len(P), dtype=np.int8)
                if pos is not None:
                    y[pos] = 1
                Xm = P[columns].to_numpy(dtype=np.float32)
                full_parts["X"].append(Xm)
                full_parts["y"].append(y)
                full_parts["group"].append(np.full(len(P), gid, dtype=np.int32))
                full_parts["f1"].append(P["fighter1_id"].to_numpy(dtype=object))
                full_parts["f2"].append(P["fighter2_id"].to_numpy(dtype=object))
                full_parts["div"].append(P["division"].to_numpy(dtype=object))
                prior = sc[pairs[:, 0]] + sc[pairs[:, 1]]
                idx, off = _sample(len(P), pos, prior, rng)
                train_parts["X"].append(Xm[idx])
                train_parts["y"].append(y[idx])
                train_parts["group"].append(np.full(len(idx), gid, dtype=np.int32))
                train_parts["offset"].append(off)
                train_parts["row"].append(n_full + idx)
                n_full += len(P)
                groups_meta.append(asdict(GroupMeta(
                    gid=gid, event_id=ev.event_id, event_name=ev.name, event_date=ev.date, event_type=ev.event_type,
                    country=ev.country, year=year, horizon=h, cutoff=cutoff, true1=t1, true2=t2,
                    has_positive=pos is not None, true1_in_pool=t1 in ids, true2_in_pool=t2 in ids,
                    true1_retrieved=t1 in retrieved, true2_retrieved=t2 in retrieved, n_pool=len(ff), n_pairs=len(P),
                    announced_at_cutoff=bool(announced), has_article=bool(art and art.get("article")),
                    pair_listed_at_cutoff=pair_listed(ff, t1, t2))))
                ra = recall_acc[h]
                ra[0] += pos is not None
                ra[1] += (t1 in retrieved) + (t2 in retrieved)
                ra[2] += 1
                gid += 1
        if full_parts["X"]:
            np.savez(root / f"full_{year}.npz", **{k: np.concatenate(v) for k, v in full_parts.items()})
            np.savez(root / f"train_{year}.npz", **{k: np.concatenate(v) for k, v in train_parts.items()})
    if columns is None:
        raise InsufficientDataError("No prediction problems could be built (empty candidate sets).")
    from .. import pair_scores

    try:
        extra = pair_scores.add_to_store(root, groups_meta, ctx, progress=lambda p, m: progress(1.0, m))
    except Exception as exc:       # better a headliner model without them than no training (and no site update) that day
        log.error("MatchCast's pair scores failed, training without them: %s", exc, exc_info=True)
        db.record_issue("features", "error", "matchcast_scores_missing", f"Headliner model trained without MatchCast's scores: {exc}")
        extra = []
    XA_all = pd.concat(stage_a_rows, ignore_index=True)
    np.savez(root / "stage_a.npz", X=XA_all.to_numpy(dtype=np.float32), y=np.concatenate(stage_a_y),
             w=np.concatenate(stage_a_w), date=np.concatenate(stage_a_dates))
    recall = {str(h): {"pair_recall": v[0] / v[2] if v[2] else None,
                       "fighter_recall": v[1] / (2 * v[2]) if v[2] else None, "n": v[2]} for h, v in recall_acc.items()}
    meta = {"fingerprint": fp, "columns": columns, "extra_columns": extra, "stage_a_columns": stage_a_cols,
            "years": sorted({g["year"] for g in groups_meta}), "groups": groups_meta, "recall": recall,
            "config": asdict(cfg)}
    (root / "meta.json").write_text(json.dumps(meta, default=str), encoding="utf-8")
    progress(1.0, f"Feature store {fp}: {len(groups_meta)} groups")
    return ProblemStore(root)
