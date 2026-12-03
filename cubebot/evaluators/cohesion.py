"""Deck cohesion: competing game plans and half-built synergy packages.

Shared by the deck judge (cohesion score, flags) and the outcome model (features), so both use one rule.

- Each nonland card goes to the lane it is most characteristic of (its lane profile divided by the
  average card's profile, if that lift is >= ``LIFT_MIN``); a *plan* is a lane with ``PLAN_MIN``+ cards.
- ``top2_share``: share of those cards in the two biggest plans.
- A *half-built package*: among the deck's plans, a lane whose role list shows 2+ enablers and no payoff
  or 2+ payoffs and no enabler; plus a reanimation plan with nothing to bring back (2+ pure reanimation
  spells and no big target).

On 17Lands decks of 60%+ drafters (cross-fitted outcome model), each half-built package costs synergy/combo
decks ~3 pts of game win rate and concentration (top2_share) helps them; neither matters for good-stuff decks.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from cubebot import deckfeatures as dfx

LIFT_MIN = 1.3
# Lanes whose enablers are good on their own: mana rocks and dorks need no big-mana payoff, so a ramp
# lane without payoffs isn't a half-built package (they made the adjustment misfire on 6-3 / 7-1 decks).
NOT_A_PACKAGE = ("ramp",)
PLAN_MIN = 4
_base_cache: dict[int, np.ndarray | None] = {}


def lane_base(ctx) -> np.ndarray | None:
    key = id(ctx.lane_profile)
    if key not in _base_cache:
        prof = np.array(list(ctx.lane_profile.values()))
        _base_cache[key] = prof.mean(0) if len(prof) else None
    return _base_cache[key]


def plans(deck: dict[str, int], ctx, lift_min: float = LIFT_MIN, plan_min: int = PLAN_MIN) -> dict:
    from cubebot.autosheet import LANE_CLASS

    base = lane_base(ctx)
    c: Counter = Counter()
    for n, k in deck.items():
        f = ctx.facts.get(n)
        p = ctx.lane_profile.get(n)
        if f is None or f.is_land or p is None or base is None:
            continue
        lift = p / np.maximum(base, 1e-9)
        j = int(np.argmax(lift))
        if lift[j] >= lift_min:
            c[j + 1] += k
    tot = sum(c.values())
    top = c.most_common()
    plan_ids = {j for j, k in top if k >= plan_min}
    incoherent = []
    for lane, roles in ctx.roles.items():
        if lane not in plan_ids:  # only packages the deck is actually pursuing
            continue
        if ctx.lane_names[lane - 1].lower().startswith(NOT_A_PACKAGE):  # rocks / dorks are fine without a payoff
            continue
        rc = dfx.role_counts(deck, roles)
        if (rc["enabler"] >= 2 and rc["payoff"] == 0) or (rc["payoff"] >= 2 and rc["enabler"] == 0):
            incoherent.append(ctx.lane_names[lane - 1].split(":")[0])
    return {"combo_plan": any(LANE_CLASS.get(j) == "combo" and k >= 3 for j, k in top),
            "plans": sum(1 for _, k in top if k >= plan_min),
            "plan_lanes": [ctx.lane_names[j - 1].split(":")[0] for j, k in top if k >= plan_min],
            "top2_share": round(sum(k for _, k in top[:2]) / tot, 3) if tot else 1.0,
            "incoherent": incoherent}


def reanimation(deck: dict[str, int], facts) -> dict:
    """Pure reanimation spells (non-creature enablers that need a target in the graveyard) and the deck's
    targets: role-list payoffs plus any big creature (mana value 6+ or power 6+)."""
    from cubebot.theme_checks import _reanimation_sets

    spells, payoffs = _reanimation_sets()
    n_sp = sum(k for n, k in deck.items() if n in spells and n in facts and "Creature" not in facts[n].types)
    n_tg = sum(k for n, k in deck.items() if n in facts and "Creature" in facts[n].types and not shuffles_away(facts[n])
               and (n in payoffs or facts[n].cmc >= 6 or (facts[n].power or 0) >= 6))
    return {"spells": n_sp, "targets": n_tg}


def reanimation_unsupported(re_: dict) -> bool:
    """2+ pure reanimation spells and no big target. One Reanimate on incidental targets is fine."""
    return re_["spells"] >= 2 and re_["targets"] == 0


# Combo pieces that put something big onto the battlefield (Jonathan's batch_005 notes: Show and Tell, Channel,
# Tinker, Entomb, Natural Order with nothing worth cheating in). name -> what counts as a target.
CHEATS = {
    "Show and Tell": "big", "Sneak Attack": "big_creature", "Through the Breach": "big_creature",
    "Eureka": "big", "Oath of Druids": "big_creature", "Defense of the Heart": "big_creature",
    "Elvish Piper": "big_creature", "Quicksilver Amulet": "big_creature", "Lurking Predators": "big_creature",
    "Natural Order": "green_creature", "Tinker": "artifact", "Kuldotha Forgemaster": "artifact",
    "Channel": "colorless", "Entomb": "grave", "Buried Alive": "grave",
    "Flash": "flash",   # batch_007: Flash with no targets; Atraxa / Archon / Griselbrand, or a Worldspine (dies trigger)
}

# Eldrazi that shuffle back when they hit a graveyard (Emrakul, the Aeons Torn; Ulamog, the Infinite Gyre):
# no reanimation or Entomb target, and Flash just loses them (batch_007: "Necromancy does not work with Emrakul").
_SHUFFLE_RE = re.compile(r"(?:is|would be) put into a graveyard from anywhere,? [^.]*shuffle", re.I)
_DIES_RE = re.compile(r"\bwhen [^.]* dies\b", re.I)


def shuffles_away(f) -> bool:
    return f is not None and bool(_SHUFFLE_RE.search(f.text or ""))


# Best target (batch_007: "both decks very obviously need to be running Atraxa" for Natural Order and Flash): a cheat
# doesn't care about the target's colors, so the builder looks for targets in the whole pool and plays the best one
# when it beats the deck's best current target by this much (builder._best_targets).
BEST_TARGET_MARGIN = 0.3


def is_cheat_target(kind: str, f) -> bool:
    if f is None or f.is_land or "{X}" in (getattr(f, "cost", "") or ""):
        x_colorless = f is not None and not f.is_land and not f.pips and "{X}" in (getattr(f, "cost", "") or "")
        return kind == "colorless" and x_colorless  # Channel into Walking Ballista / Stonecoil
    big = f.cmc >= 6 or (f.power or 0) >= 6
    creature = "Creature" in f.types
    if kind == "flash":  # put in from hand and (usually) sacrificed: needs an enters or dies payoff, not a cast trigger
        return big and creature and (not shuffles_away(f) or bool(_DIES_RE.search(f.text or "")))
    if kind == "big":
        return big and any(t in f.types for t in ("Creature", "Planeswalker", "Artifact", "Enchantment"))
    if kind == "big_creature":
        return big and creature
    if kind == "green_creature":
        return creature and "G" in f.pips and (f.cmc >= 5 or (f.power or 0) >= 5)
    if kind == "artifact":
        return "Artifact" in f.types and f.cmc >= 6
    if kind == "colorless":
        return not f.pips and f.cmc >= 6
    if kind == "grave":
        return creature and big and not shuffles_away(f)
    return False


def cheated(deck: dict[str, int], facts) -> set[str]:
    """Cards the deck can put into play without casting them: targets of its cheats (Show and Tell, Natural Order,
    Flash, Tinker...) and, with a pure reanimation spell, its reanimation targets."""
    kinds = {CHEATS[n] for n in deck if n in CHEATS}
    if reanimation(deck, facts)["spells"]:
        kinds.add("grave")
    return {n for n in deck if n not in CHEATS and any(is_cheat_target(k, facts.get(n)) for k in kinds)}


def unsupported_cheats(deck: dict[str, int], facts) -> list[str]:
    """Cheat/combo enablers in the deck with no target for them (the card itself doesn't count)."""
    out = []
    for n in deck:
        kind = CHEATS.get(n)
        if kind and not any(m != n and is_cheat_target(kind, facts.get(m)) for m in deck):
            out.append(n)
    return out


def half_built(deck: dict[str, int], ctx, pl: dict | None = None) -> int:
    pl = pl or plans(deck, ctx)
    return (len(pl["incoherent"]) + int(reanimation_unsupported(reanimation(deck, ctx.facts)))
            + len(unsupported_cheats(deck, ctx.facts)))


# Win-rate adjustment for half-built packages in synergy decks, applied after the outcome model (which
# can't learn it: few decks have one). Source: cross-fitted test on 5,462 17Lands decks of 60%+ drafters
# (5-fold out-of-fold outcome predictions, game win rate ~ skill + prediction + feature), ramp lanes not
# counted as packages: synergy/combo lanes -4.89 pts per half-built package, 90% CI -8.0 to -1.8
# (n = 1,522, 121 with a half-built package); no effect for other decks (+2.2, CI -1.4 to +5.8).
HALF_BUILT_PENALTY = 0.049


def main_lane(deck: dict[str, int], ctx) -> int:
    """The deck's main lane from its nonland cards' lane profiles (as in outcome.deck_features)."""
    lane = None
    for n, k in deck.items():
        f = ctx.facts.get(n)
        p = ctx.lane_profile.get(n)
        if p is None or (f is not None and f.is_land) or n in dfx.BASIC_COLOR:
            continue
        lane = k * p if lane is None else lane + k * p
    return int(np.argmax(lane)) + 1 if lane is not None and np.any(lane) else 0


# Cohesion bonus (calibration on Jonathan's labels, eval-calibration): the share of the deck's lane cards in its
# top two plans (plans()["top2_share"]) adds signal the outcome model misses. On 4,271 held-out 17Lands decks
# (outcome-model test drafts), +COHESION_WEIGHT x (top2_share - COHESION_CENTER) raised the 6-7 vs 0-1 win AUC
# 0.7257 -> 0.7293 (+0.0036, bootstrap 90% CI +0.0016 to +0.0058) and r with game win rate 0.277 -> 0.283, in
# every subgroup (skill above/below 60%, synergy and other lanes). The weight was picked on Jonathan's labels
# (34 decided pairs: 22 -> 24 agree in sample, 23 leave-one-batch-out: within noise), not on the 17Lands test set.
# The center is the 17Lands mean, so the average deck's score doesn't move.
COHESION_WEIGHT = 0.04
COHESION_CENTER = 0.715


def win_rate_adjustment(deck: dict[str, int], ctx) -> float:
    """Cohesion bonus COHESION_WEIGHT x (top2_share - COHESION_CENTER) for every deck, and -HALF_BUILT_PENALTY
    per half-built package for decks whose main lane is a synergy lane."""
    pl = plans(deck, ctx)
    adj = COHESION_WEIGHT * (pl["top2_share"] - COHESION_CENTER)
    if ctx.lane_class.get(main_lane(deck, ctx)) == "synergy":
        adj -= HALF_BUILT_PENALTY * half_built(deck, ctx, pl)
    return adj
