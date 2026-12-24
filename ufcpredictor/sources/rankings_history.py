"""Official UFC rankings from 2013-02-04 to September 2017: the boards before our first own Wikipedia snapshot.

Source: Kaggle dataset ``martj42/ufc-rankings`` (CC0, weekly official rankings since the first board), cut to the 176
boards before 2017-09-15 and shipped as ``ufcpredictor/seed/rankings_2013_2017.csv.gz`` (date, division, rank with 0 =
champion, fighter). They never change, so they are stored once (``rankings_snapshots.source = 'kaggle'``) and read like
any other snapshot: at a date T only a board published before T counts. They do not mark interim champions, so those stay
what the title fights say (``features/context.py``).
"""
from __future__ import annotations

import csv
import gzip
import io
from itertools import groupby
from pathlib import Path

from .. import db
from ..logging_setup import get_logger

log = get_logger("sources.rankings_history")

SOURCE = "kaggle"
SEED = Path(__file__).resolve().parent.parent / "seed" / "rankings_2013_2017.csv.gz"


def load() -> int:
    """Store the boards that are missing (only those older than our own first snapshot); returns how many."""
    have = {r["revision_id"] for r in db.query("SELECT revision_id FROM rankings_snapshots WHERE source=?", (SOURCE,))}
    own = db.query("SELECT MIN(published_at) AS m FROM rankings_snapshots WHERE source != ?", (SOURCE,))[0]["m"]
    rows = csv.DictReader(io.StringIO(gzip.decompress(SEED.read_bytes()).decode("utf-8")))
    n, now = 0, db.utcnow_iso()
    with db.session() as conn:
        for day, g in groupby(rows, key=lambda r: r["date"]):
            if day in have or (own and day >= own[:10]):
                continue
            board = list(g)
            cur = conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, as_of_label, system, "
                               "retrieved_at, n_entries) VALUES (?,?,?,?,'media',?,?)",
                               (SOURCE, f"{day}T12:00:00Z", day, day, now, len(board)))
            conn.executemany("INSERT OR IGNORE INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, "
                             "fighter_name) VALUES (?,?,?,?,0,?)",
                             [(cur.lastrowid, r["division"], int(r["rank"]),
                               int(r["rank"] == "0" and "P4P" not in r["division"]), r["fighter"]) for r in board
                              if r["fighter"] != "NA"])                  # "NA" = the belt was vacant
            n += 1
    if n:
        log.info("stored %d official rankings boards from before our own history", n)
    return n
