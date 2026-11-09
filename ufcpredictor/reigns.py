"""Title reigns reconstructed from title-bout results (for fighter profiles).

Rules
-----
* An **undisputed** reign starts when a fighter wins an undisputed title bout in a division they did not
  already hold, and ends when someone else wins that division's undisputed title (or, if no later title fight
  exists and the fighter is no longer champion according to the current rankings, it is marked vacated).
* An **interim** reign starts with an interim title-bout win and ends at the next undisputed title bout in
  that division (unification, or the regular champion's return) or the next interim title bout won by someone else.
* A successful defense = winning an undisputed (resp. interim) title bout while already holding that title.
Draws / no contests never change the holder.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from .ingest.normalize import DIVISIONS


def title_reigns(bouts: pd.DataFrame, fighter_id: str, *, current_divisions: set[str] | None = None,
                 current_interim_divisions: set[str] | None = None) -> list[dict[str, Any]]:
    """``current_*divisions``: divisions the fighter holds *today* (from the champion state), used only to decide
    whether a reign with no later title fight is ongoing or was vacated."""
    current_divisions = current_divisions or set()
    current_interim_divisions = current_interim_divisions or set()
    tb = bouts[(bouts["is_title_bout"] == 1) & bouts["weight_class"].isin(DIVISIONS)]
    tb = tb.sort_values(["date", "bout_order"], ascending=[True, False])
    holder: dict[tuple[str, str], str | None] = {}          # (division, kind) -> current holder
    open_reign: dict[tuple[str, str], dict] = {}            # reigns of `fighter_id` still open
    out: list[dict[str, Any]] = []

    def close(key, date):
        r = open_reign.pop(key, None)
        if r is not None:
            r["end"] = date
            out.append(r)

    for b in tb.itertuples(index=False):
        div = b.weight_class
        w = b.winner_id
        decisive = b.result == "win" and isinstance(w, str)
        kind = "interim" if b.is_interim_title else "undisputed"
        if kind == "undisputed":
            # any undisputed title bout ends an open interim reign in that division
            if (div, "interim") in open_reign:
                close((div, "interim"), b.date)
            holder[(div, "interim")] = None
        if not decisive:
            continue
        key = (div, kind)
        prev = holder.get(key)
        if w == fighter_id:
            if prev == fighter_id and key in open_reign:
                open_reign[key]["defenses"] += 1
            else:
                open_reign[key] = {"division": div, "start": b.date, "end": None, "defenses": 0,
                                   "interim": kind == "interim"}
        elif key in open_reign:
            close(key, b.date)
        holder[key] = w
    for key, r in list(open_reign.items()):
        still = r["division"] in (current_interim_divisions if r["interim"] else current_divisions)
        r["end"] = None if still else "vacated/unknown"
        out.append(r)
    out.sort(key=lambda r: r["start"])
    return out
