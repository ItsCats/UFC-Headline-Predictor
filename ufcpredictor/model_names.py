"""Public names and versions of the site's models.

Each model keeps its internal version (bumped when what it uses changes); the public version starts at 1.0 and goes
up 0.5 per internal version, so the numbers stay modest:  public = 1.0 + 0.5 x (internal - 1).
"""
from __future__ import annotations

from typing import Any

NAMES = {
    # internal version = fight_picks.feature_signature() (v5: with-betting-odds and stats-only variants -> 3.0;
    # v6: fight-week shift for short-notice replacements -> 3.5; v7: method pool with the total-rounds / method odds -> 4.0;
    # v8: FightMatrix pre-fight rating and division rank of every fighter -> 4.5; v9: closing lines since 2013 and the
    # odds-memory rating -> 5.0)
    "fight": ("KnockoutCast", "Fight picks: winner, method and round of every fight"),
    # internal version = FEATURE_VERSION (f11: Wikidata regional ties + cancelled pairings -> 6.0; f12: MatchCast's
    # pair score as an input, host country left out -> 6.5)
    "headliner": ("CardCast", "Who will headline each UFC event"),
    "champions": ("CrownCast", "Each fighter's chance of winning a UFC title"),
    "simulator": ("FightSim", "Any two fighters, as they were in any year"),
    # internal version = matchcast.MODEL_VERSION (2: cancelled pairings + title eliminators -> 1.5; 3: FightMatrix
    # closeness, rivals, averaged scorers, rankings since 2013, booking headlines -> 2.0)
    "matchcast": ("MatchCast", "Each fighter's most likely next opponent"),
    # internal version = bonuscast.MODEL_VERSION (3: K window chosen from earlier years -> 2.0; 4: fighting styles in the
    # Fight of the Night scorer -> 2.5)
    "bonus": ("BonusCast", "Fight of the Night and Performance of the Night chances for every fight"),
}
# Future Champions: 1 hazard model, 2 nested Wilson cap, 3 soft cap + booked title fights blended with fight picks,
# 4 title-shot base rates by rank / division / era (CrownCast 2.5), 5 FightMatrix rating + official rankings since 2013 (3.0)
CHAMPIONS_VERSION = 5


def public_version(internal: int) -> str:
    return f"{1 + 0.5 * (max(int(internal), 1) - 1):.1f}"


def internal_versions() -> dict[str, int]:
    from . import bonuscast, fight_picks, matchcast, simulator
    from .features.dataset import FEATURE_VERSION

    return {"fight": int(fight_picks.feature_signature().split(":")[0].lstrip("v")),
            "headliner": int(FEATURE_VERSION.lstrip("f")),
            "champions": CHAMPIONS_VERSION,
            "simulator": int(simulator.MODEL_VERSION),
            "matchcast": int(matchcast.MODEL_VERSION),
            "bonus": int(bonuscast.MODEL_VERSION)}


def label(kind: str) -> str:
    return f"{NAMES[kind][0]} {public_version(internal_versions()[kind])}"


def all_models() -> dict[str, Any]:
    iv = internal_versions()
    return {k: {"name": n, "version": public_version(iv[k]), "label": f"{n} {public_version(iv[k])}", "what": what,
                "internal_version": iv[k]} for k, (n, what) in NAMES.items()}
