"""Deckbuilder: 45-card pool -> 40-card deck (about 23 spells + 17 lands).

Card values come from a scorer (our draft model, with the whole pool as context);
the builder then applies the phase 3b deck requirements:

- prefer two colors; consider one-color decks and a light splash (<= 3 cards)
  only when the splash color can have 4+ sources;
- castability: allocate basics to Karsten-style source targets; reject color
  sets whose castability shortfall stays above 10%;
- synergy lanes: keep the enabler share near what winning decks run (+/- 0.2);
- control lanes: run 4+ finishers when the pool has them;
- 16 lands with 3+ cheap mana sources, else 17.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np

from cubebot import deckfeatures as dfx
from cubebot.evaluators.context import CardContext

COLORS = "WUBRG"
BASIC_FOR = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
CONTROL_LANES = {4, 7, 11}
MAX_SHORTFALL = 0.10
SPLASH_MIN_SOURCES = 4
UNSUPPORTED_COST = 1.0   # value lost per card the final deck can't support (support rules, cheats)
MONO_FETCH_DISCOUNT = 1.0
PARTIAL_COST = 0.5       # half that for partial support (LED with draw-sevens but no storm finisher)
# Encoder fit (cubebot.setmodel.fit), behind CUBEBOT_BUILDER_FIT=1: how well the rest of the deck supports each card,
# from the set encoder's masked likelihood net of the card's typical fit. Card values get FIT_WEIGHT x adjustment(z)
# (a penalty below z = -1, a quarter-slope bonus above +1) and up to FIT_SWAPS cards are swapped against the bench.
# The hand support rules stay on as the safety net. Weight picked by leave-one-family-out on the rule families and
# Jonathan's batch_007 notes (cubebot.setmodel.fit_eval).
FIT_ENV = "CUBEBOT_BUILDER_FIT"
FIT_WEIGHT = 3.0
FIT_SWAPS = 4
FIT_BENCH = 10


def fit_enabled() -> bool:
    return os.environ.get(FIT_ENV, "") not in ("", "0")


def fit_weight() -> float:
    return float(os.environ.get(FIT_ENV + "_WEIGHT", FIT_WEIGHT))


@dataclass
class Built:
    colors: str
    spells: list[str]
    lands: list[str]                 # nonbasic lands
    basics: dict[str, int]
    value: float
    shortfall: float
    main_lane: int
    notes: list[str]

    def maindeck(self) -> dict[str, int]:
        d: dict[str, int] = {}
        for n in self.spells + self.lands:
            d[n] = d.get(n, 0) + 1
        for n, k in self.basics.items():
            d[n] = d.get(n, 0) + k
        return d


def needs(f: dfx.CardFacts) -> tuple[set[str], list[set[str]]]:
    """(colors strictly required, groups where any one color is enough) for a spell."""
    hard = {c for c, v in f.pips.items() if v >= 0.75}
    soft = [{c for c, v in f.pips.items() if 0 < v < 0.75}] if any(0 < v < 0.75 for v in f.pips.values()) else []
    return hard, soft


def castable_in(f: dfx.CardFacts, colors: set[str]) -> bool:
    hard, soft = needs(f)
    return hard <= colors and all(g & colors for g in soft)


def allocate_basics(n: int, colors: str, spells: list[dfx.CardFacts], nonbasic_sources: dict[str, float]) -> dict[str, int]:
    """Give each basic to the color furthest (relatively) from its source target.

    Targets are the Karsten-style requirement of each color's hardest spell, scaled
    down for colors with fewer than five spells (a one-card splash doesn't get 9 sources)."""
    if not colors:
        return {}
    target = {c: 0.0 for c in colors}
    for f in spells:
        for c, p in f.pips.items():
            if c in target:
                target[c] = max(target[c], dfx.source_target(p, f.cmc))
    # a color used by only a few cards needs fewer sources than its hardest card says
    count = {c: sum(1 for f in spells if c in f.pips) for c in colors}
    for c in colors:
        target[c] = max(target[c] * min(1.0, (count[c] + 1) / 6.0), 1.0)
    have = {c: nonbasic_sources.get(c, 0.0) for c in colors}
    alloc = {c: 0 for c in colors}
    for _ in range(n):
        c = min(colors, key=lambda c: (have[c] / target[c], -target[c]))
        alloc[c] += 1
        have[c] += 1
    return {BASIC_FOR[c]: k for c, k in alloc.items() if k}


def build(pool: list[str], values: dict[str, float], ctx: CardContext, spells_n: int = 23) -> Built:
    if not fit_enabled():
        return _build(pool, values, ctx, spells_n, False)
    # encoder fit on: the hand rules stay the safety net. Keep the fit build only if it leaves no more cards the
    # rules call unsupported (or cheats without a target) than the plain build does.
    plain = _build(pool, values, ctx, spells_n, False)
    fitted = _build(pool, values, ctx, spells_n, True)
    if _rule_problems(fitted.maindeck(), ctx) > _rule_problems(plain.maindeck(), ctx):
        plain.notes.append("fit build reverted: more unsupported cards")
        return plain
    return fitted


def _build(pool: list[str], values: dict[str, float], ctx: CardContext, spells_n: int, fit: bool) -> Built:
    facts = ctx.facts
    known = [n for n in pool if n in facts]
    spells_pool = [n for n in known if not facts[n].is_land]
    lands_pool = [n for n in known if facts[n].is_land and n not in dfx.BASIC_COLOR]
    best: Built | None = None
    candidates = [set(c) for k in (2, 1) for c in combinations(COLORS, k)]
    for base in candidates:
        cand = _build_for(base, spells_pool, lands_pool, values, ctx, spells_n, fit=fit)
        if cand is None:
            continue
        # light splash: up to 3 strong cards of one more color if it can get 4+ sources
        for extra in (c for c in COLORS if c not in base and len(base) == 2):
            sp = _build_for(base, spells_pool, lands_pool, values, ctx, spells_n, splash=extra, fit=fit)
            if sp is not None and sp.value > cand.value + 0.5:
                cand = sp
        score = cand.value - (100 if cand.shortfall > MAX_SHORTFALL else 0) - 0.3 * (len(base) == 1)
        if best is None or score > best.value - (100 if best.shortfall > MAX_SHORTFALL else 0) - 0.3 * (len(best.colors) == 1):
            best = cand
    if best is None:  # degenerate pool: best cards regardless of color
        top = sorted(spells_pool, key=lambda n: -values.get(n, 0))[:spells_n]
        best = Built("", top, [], {"Wastes": 40 - len(top)}, 0.0, 1.0, 0, ["no castable color set"])
    return best


def _build_for(base: set[str], spells_pool, lands_pool, values, ctx: CardContext, spells_n: int,
               splash: str | None = None, _stretch_checked: bool = False, fit: bool = False) -> Built | None:
    facts = ctx.facts
    colors = set(base) | ({splash} if splash else set())
    on = [n for n in spells_pool if castable_in(facts[n], base)]
    splash_cards: list[str] = []
    if splash:
        extra = [n for n in spells_pool if n not in on and castable_in(facts[n], colors)]
        splash_cards = sorted(extra, key=lambda n: -values.get(n, 0))[:3]
        if not splash_cards:
            return None
    ranked = sorted(on, key=lambda n: -values.get(n, 0))
    chosen = ranked[: spells_n - len(splash_cards)] + splash_cards
    if len(chosen) < spells_n - 3:  # too thin for this color set
        return None
    notes: list[str] = []
    traps = midrange_traps(chosen, ctx, on)
    if traps:  # ramp / combo deck: value creatures at 4-5 mana lose MIDRANGE_PENALTY, then rank again
        values = {**values, **{n: values.get(n, 0.0) - MIDRANGE_PENALTY for n in traps}}
        ranked = sorted(on, key=lambda n: -values.get(n, 0))
        chosen = ranked[: spells_n - len(splash_cards)] + splash_cards
        gone = [n for n in traps if n not in chosen]
        if gone:
            notes.append("midrange trap: " + ", ".join(gone) + " out")
    # cheats don't cast their targets, so a target may be any color (Atraxa under Natural Order in a UG deck)
    offcolor = [n for n in spells_pool if n not in on and n not in splash_cards]
    chosen = _enforce_roles(chosen, [n for n in on if n not in chosen], values, ctx, notes, offcolor)
    chosen = _best_targets(chosen, [n for n in ranked if n not in chosen] + offcolor, values, ctx, notes)
    chosen = _fix_support(chosen, [n for n in ranked if n not in chosen], values, ctx, lands_pool, notes)
    if fit and not _stretch_checked:  # (a stretch rebuild gets values that already carry the fit)
        chosen, values = _fit_pass(chosen, [n for n in ranked if n not in chosen], values, ctx, lands_pool, notes)
        ranked = sorted(on, key=lambda n: -values.get(n, 0))
    chosen = _trim_top_end(chosen, [n for n in ranked if n not in chosen], values, ctx, notes)
    chosen = _fill_curve_holes(chosen, [n for n in ranked if n not in chosen], values, ctx, lands_pool, notes)
    # spell // land cards and landcyclers fill part of a land slot: play that many fewer lands and more spells
    mdfc_slots = int(round(sum(facts[n].land_share for n in chosen)))
    if mdfc_slots:
        bench = _bench(ranked, chosen, facts, lands_pool, _top_cap(chosen, ctx))
        chosen = chosen + bench[:mdfc_slots]
        mdfc_slots = min(mdfc_slots, len(bench))
    spell_facts = [facts[n] for n in chosen]
    deck_colors = "".join(c for c in COLORS if c in colors and any(c in f.pips for f in spell_facts))
    if splash and splash not in deck_colors:
        return None
    # lands: nonbasics that make a deck color (fixers first), then basics to source targets
    n_target = land_count(spell_facts, deck_colors)
    extra = 17 - n_target  # spells beyond 23 (or fewer, for 18 lands)
    if extra > 0:
        chosen = chosen + _bench(ranked, chosen, facts, lands_pool, _top_cap(chosen, ctx))[:extra]
    elif extra < 0:
        for _ in range(-extra):
            chosen.remove(min(chosen, key=lambda n: values.get(n, 0.0)))
    spell_facts = [facts[n] for n in chosen]
    n_lands = n_target + max(0, spells_n + mdfc_slots + extra - len(chosen)) - mdfc_slots
    useful, utility = [], []
    hard_colors = {c for n in chosen for c in needs(facts[n])[0]}
    for n in lands_pool:
        src = dfx.mana_sources(facts[n], deck_colors)
        k = len([c for c in src if c in deck_colors])
        if k == 2 and enters_tapped(facts[n]) and not {c for c in src if c in deck_colors} <= hard_colors:
            continue  # Meticulous Archive when blue is only a hybrid cost: a tapped land for a color nothing needs
        util = dfx.land_utility(facts[n], deck_colors)
        if k >= 2 or (k == 1 and (util or set(facts[n].produces) <= set(deck_colors))):
            useful.append((k, values.get(n, 0.0), n))
        elif util:  # Wasteland, Library of Alexandria, Urza's Saga, colorless creature lands
            utility.append((values.get(n, 0.0), n))
        # else: an off-color dual is a basic with a downside (Stomping Ground with no red cards)
    useful.sort(reverse=True)
    # three-color decks take more duals over basics (Jonathan, batch_006: two Verges left in the sideboard)
    duals_max = 10 if len(deck_colors) >= 3 else 8
    # one-color lands: a fetch that finds only one deck color is about a basic (batch_007: "Otawara should definitely
    # be played" over an Arid Mesa that finds only Plains), so it ranks MONO_FETCH_DISCOUNT lower
    mono = sorted((t for t in useful if t[0] == 1), key=lambda t: -(t[1] - MONO_FETCH_DISCOUNT * bool(facts[t[2]].fetches)))
    nonbasics = [n for k, v, n in useful if k >= 2][:duals_max] + [n for k, v, n in mono][:2]
    nonbasics = nonbasics[:n_lands]

    def lands_for(nb: list[str]) -> tuple[dict[str, int], float]:
        nb_sources: dict[str, float] = {}
        for n in nb + chosen:
            for c, v in dfx.mana_sources(facts[n], deck_colors).items():
                nb_sources[c] = nb_sources.get(c, 0.0) + v
        bs = allocate_basics(n_lands - len(nb), deck_colors, spell_facts, nb_sources)
        return bs, dfx.mana_report(Built(deck_colors, chosen, nb, bs, 0.0, 0.0, 0, []).maindeck(), facts).shortfall

    basics, short = lands_for(nonbasics)
    # colorless utility lands (max 2) take a basic's slot when they're worth about a playable, the deck can use
    # them (utility_land_groups), and the deck still meets its colored-source targets without that basic
    floor = min((values.get(n, 0.0) for n in chosen), default=0.0)
    added = 0
    for group in utility_land_groups([n for _, n in utility], chosen, values, ctx):
        if added + len(group) > 2 or len(nonbasics) + len(group) > n_lands:
            continue
        if min(values.get(n, 0.0) for n in group) < floor:
            continue
        bs, sh = lands_for(nonbasics + group)
        if sh <= short + 1e-9:
            nonbasics, basics, added = nonbasics + group, bs, added + len(group)
    # land destruction lands (Jonathan): Wasteland is real disruption and can take a spell's place, Strip Mine
    # even more so. One that didn't get a basic's slot comes in as an extra land for the weakest spell when it is
    # worth about as much (its value plus DISRUPTION_LANDS credit), keeping every basic.
    for n in sorted((n for _, n in utility if n in DISRUPTION_LANDS and n not in nonbasics),
                    key=lambda n: -values.get(n, 0.0)):
        if not chosen or n_lands >= 17 or not utility_land_ok(n, chosen, ctx):
            break
        weakest = min(chosen, key=lambda m: values.get(m, 0.0))
        if values.get(n, 0.0) + DISRUPTION_LANDS[n] < values.get(weakest, 0.0):
            break
        chosen = [m for m in chosen if m != weakest] + [m for m in chosen if m == weakest][1:]
        nonbasics, n_lands = nonbasics + [n], n_lands + 1
        notes.append(f"{n} in a spell slot (for {weakest})")
        break
    b = Built(deck_colors, chosen, nonbasics, basics, 0.0, 0.0, 0, notes)
    # support against the lands actually played (a Field of the Dead left in the sideboard is no Crop Rotation target)
    from cubebot.evaluators import support

    for _pass in range(2):  # a cut can leave another card unsupported (Timetwister out, then LED)
        for n in support.unsupported(Built(deck_colors, chosen, nonbasics, basics, 0.0, 0.0, 0, []).maindeck(),
                                     facts, getattr(ctx, "power", None)):
            if n in chosen:
                playable = sorted((m for m in spells_pool if castable_in(facts[m], set(deck_colors))), key=lambda m: -values.get(m, 0))
                alt = [m for m in _bench(playable, chosen, facts, nonbasics, _top_cap(chosen, ctx))
                       if facts[m].land_share == facts[n].land_share and support.rule_for(facts[m]) is None]
                alt = alt or [m for m in _bench(playable, chosen, facts, nonbasics, _top_cap(chosen, ctx))
                              if facts[m].land_share == facts[n].land_share]
                if alt:
                    chosen[chosen.index(n)] = alt[0]
                    notes.append(f"support: {support.describe(n, facts)}, swapped for {alt[0]}")
                elif n_lands < 17 and not facts[n].land_share:
                    # nothing to swap in: one more land beats a blank (batch_007: "Otawara should definitely be played")
                    spare = sorted((m for m in lands_pool if m not in nonbasics
                                    and set(dfx.mana_sources(facts[m], deck_colors)) & set(deck_colors)),
                                   key=lambda m: -values.get(m, 0.0))
                    chosen.remove(n)
                    if spare:
                        nonbasics.append(spare[0])
                    else:
                        c = max(deck_colors or "C", key=lambda c: sum(c in facts[m].pips for m in chosen)) if deck_colors else None
                        bn = BASIC_FOR.get(c, "Wastes")
                        basics[bn] = basics.get(bn, 0) + 1
                    n_lands += 1
                    notes.append(f"support: {support.describe(n, facts)}, cut for a land ({spare[0] if spare else bn})")
    b = Built(deck_colors, chosen, nonbasics, basics, 0.0, 0.0, 0, notes)
    rep = dfx.mana_report(b.maindeck(), facts)
    if splash and rep.sources.get(splash, 0.0) < SPLASH_MIN_SOURCES:
        return None
    # mana stretching (3+ colors or a splash): early double-pip cards and one-drop mana dorks the mana base
    # can't support lose STRETCH_PENALTY, so an about-equal castable card takes their place
    if not _stretch_checked and (len(deck_colors) >= 3 or splash):
        bad = stretched(chosen, rep.sources, facts)
        if bad:
            v2 = dict(values)
            for n in bad:
                v2[n] = v2.get(n, 0.0) - STRETCH_PENALTY
            rebuilt = _build_for(base, spells_pool, lands_pool, v2, ctx, spells_n, splash, _stretch_checked=True)
            if rebuilt is not None:
                gone = [n for n in bad if n not in rebuilt.spells]
                if gone:
                    rebuilt.notes.append("mana stretch: " + ", ".join(gone) + " out")
                return rebuilt
    b.shortfall = rep.shortfall
    b.value = float(sum(values.get(n, 0.0) for n in chosen) + 0.3 * sum(values.get(n, 0.0) for n in nonbasics))
    # cards left in without their support (a thin color pair with no alternatives) count as bench cards, so the
    # color choice prefers a coherent deck (batch_007: a WU build kept Narset, Upheaval, Kappa and Hearse unsupported)
    from cubebot.evaluators import cohesion

    left = support.unsupported(b.maindeck(), facts, getattr(ctx, "power", None))
    left += cohesion.unsupported_cheats(Counter(chosen), facts)
    b.value -= UNSUPPORTED_COST * len([n for n in left if n in chosen])
    b.value -= PARTIAL_COST * len([n for n in support.partially_supported(b.maindeck(), facts) if n in chosen])
    b.main_lane = _main_lane(chosen, ctx)
    return b


# Land count (Jonathan's batch_005 notes; docs/land_count.md). On 17Lands decks of 60%+ drafters, cross-fitted
# against the outcome model without its lands feature, 17 lands did 1.7 pts worse than 16 (90% CI -2.7 to -0.7)
# and 15 the same as 16, in every curve x cheap-mana cell. So 16 is the default; 15 for low curves with cheap
# mana; 17 (18) only for top-heavy decks with no cheap mana, as a castability guard where the data are thin.
FAST_MANA = frozenset({"Mana Crypt", "Sol Ring", "Mox Pearl", "Mox Sapphire", "Mox Jet", "Mox Ruby", "Mox Emerald",
                       "Black Lotus", "Mana Vault", "Grim Monolith", "Lotus Petal", "Chrome Mox", "Mox Diamond",
                       "Mox Opal", "Mox Amber", "Jeweled Lotus"})


def mean_mv(spell_facts) -> float:
    """Mean curve slot of the nonland spells, multi-slot and X cards by their slot weights (spell // lands left out)."""
    tot = n = 0.0
    for f in spell_facts:
        if f.mdfc_land:
            continue
        tot += sum(k * v for k, v in dfx.slot_weights(f).items())
        n += 1
    return tot / n if n else 3.0


def cheap_mana(spell_facts, deck_colors: str) -> float:
    """Cheap mana sources (mana value <= 2 rocks and dorks); fast mana (Crypt, Sol Ring, Moxen) counts double."""
    return sum((2.0 if f.name in FAST_MANA else 1.0) for f in spell_facts
               if f.name in FAST_MANA or (dfx.mana_sources(f, deck_colors) and f.cmc <= 2))


def land_count(spell_facts, deck_colors: str) -> int:
    mv, cheap = mean_mv(spell_facts), cheap_mana(spell_facts, deck_colors)
    if cheap >= 5 or (mv <= 2.4 and cheap >= 2):
        n = 15
    elif mv > 3.5 and cheap == 0:
        n = 18
    elif mv > 3.0 and cheap == 0:
        n = 17
    else:
        n = 16
    return min(18, max(15, n))


# Mana stretching (Jonathan, batch_006: True-Name Nemesis and Brazen Borrower at UU in a three-color deck;
# Kytheon and Birds as one-drops on a mana base that can't cast them on turn 1).
STRETCH_PENALTY = 0.4
DORK_SOURCES = 9


def stretched(chosen: list[str], sources: dict[str, float], facts) -> list[str]:
    """Cards the mana base can't cast on curve: mana value <= 3 with 2+ pips of a color below its Karsten
    target for that turn, and one-drop creatures (Birds, Kytheon) whose color has fewer than DORK_SOURCES sources."""
    out = []
    for n in chosen:
        f = facts.get(n)
        if f is None or f.is_land:
            continue
        pips = dfx.firm_pips(f.cost) if f.cost else f.pips
        if f.cmc <= 3 and any(p >= 2 and sources.get(c, 0.0) < dfx.source_target(p, f.cmc) for c, p in pips.items()):
            out.append(n)
        elif f.cmc <= 1 and "Creature" in f.types and any(sources.get(c, 0.0) < DORK_SOURCES for c in pips):
            out.append(n)
    return out


def _rule_problems(cards, ctx: CardContext) -> int:
    """Cards the hand rules call unsupported, plus cheats without a target (the fit pass may not add to these)."""
    from cubebot.evaluators import cohesion, support

    deck = Counter(cards)
    return len(support.unsupported(deck, ctx.facts, getattr(ctx, "power", None))) + len(cohesion.unsupported_cheats(deck, ctx.facts))


def _fit_pass(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
              lands_pool: list[str], notes: list[str]) -> tuple[list[str], dict[str, float]]:
    """Encoder fit: values gain FIT_WEIGHT x adjustment(z) (z from cubebot.setmodel.fit), then the chosen card with the
    lowest adjusted value is swapped for the best bench card by adjusted value while either side's fit is past the
    threshold (a poorly supported card out, or a strongly supported one in). Bench cards a hand rule says lack
    support, and cheats, are never brought in. Returns the new spells and the fit-adjusted values."""
    from cubebot.evaluators import cohesion, support
    from cubebot.setmodel import fit as FT

    F = FT.get()
    w = fit_weight()
    facts, power = ctx.facts, getattr(ctx, "power", None)
    chosen = list(chosen)
    bench = [n for n in sorted(bench, key=lambda n: -values.get(n, 0.0)) if n in facts and not facts[n].is_land]
    adjusted = dict(values)
    for _ in range(FIT_SWAPS + 1):
        deck = chosen + list(lands_pool)
        zc = F.z(deck, chosen)
        adj = {n: values.get(n, 0.0) + w * float(FT.adjustment(zc[n])) for n in chosen}
        adjusted.update(adj)
        # never cut a card the rest of the deck leans on under the hand rules (a cheat's target, Stoneforge's equipment)
        base_bad = _rule_problems(deck, ctx)
        safe = [n for n in sorted(chosen, key=lambda n: adj[n])[:6]
                if _rule_problems([m for m in deck if m != n], ctx) <= base_bad]
        if not safe:
            break
        worst = safe[0]
        rest = list(deck)
        rest.remove(worst)
        cands = [b for b in bench if b not in chosen and b not in cohesion.CHEATS
                 and not support.needs_help(b, Counter(rest + [b]), facts, power)][:FIT_BENCH]
        if not cands or _ == FIT_SWAPS:
            break
        zb = F.z(rest, cands)
        adj_b = {b: values.get(b, 0.0) + w * float(FT.adjustment(zb[b])) for b in cands}
        best = max(cands, key=lambda b: adj_b[b])
        if adj_b[best] <= adj[worst] or not (zc[worst] < -FT.THRESHOLD or zb[best] > FT.THRESHOLD):
            adjusted.update(adj_b)
            break
        adjusted.update(adj_b)
        chosen[chosen.index(worst)] = best
        bench.remove(best)
        bench.append(worst)
        notes.append(f"fit: {worst} (z {zc[worst]:+.1f}) swapped for {best} (z {zb[best]:+.1f})")
    # later steps (top end, curve holes) rank by the adjusted values: a penalized card the hand rules protect keeps
    # its plain value there
    deck = chosen + list(lands_pool)
    base_bad = _rule_problems(deck, ctx)
    for n in chosen:
        if adjusted.get(n, 0.0) < values.get(n, 0.0) and _rule_problems([m for m in deck if m != n], ctx) > base_bad:
            adjusted[n] = values.get(n, 0.0)
    return chosen, adjusted


def _fix_support(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
                 lands_pool: list[str], notes: list[str]) -> list[str]:
    """Cards whose support is missing (evaluators.support: Karn without artifacts, Narset without draw-sevens,
    Green Sun's Zenith without green creatures...) are worth a bench card: each is swapped for the best bench
    card that doesn't need support itself, and stays only if the bench is empty."""
    from collections import Counter

    from cubebot.evaluators import cohesion, support

    chosen = list(chosen)
    bench = sorted(bench, key=lambda n: -values.get(n, 0.0))
    for _ in range(8):
        deck = Counter(chosen + list(lands_pool))
        bad = [n for n in support.unsupported(deck, ctx.facts, getattr(ctx, "power", None)) if n in chosen]
        if not bad:
            break
        worst = min(bad, key=lambda n: values.get(n, 0.0))
        rest = Counter([m for m in chosen if m != worst] + list(lands_pool))
        add = next((n for n in bench if n in ctx.facts and n not in cohesion.CHEATS
                    and not support.needs_help(n, rest + Counter([n]), ctx.facts, getattr(ctx, "power", None))), None)
        if add is None:
            break
        chosen[chosen.index(worst)] = add
        bench.remove(add)
        notes.append(f"support: {support.describe(worst, ctx.facts)}, swapped for {add}")
    return chosen
    # partial support (a marginal playable): swap for the best bench card worth at least its value minus PARTIAL_COST
    deck = Counter(chosen + list(lands_pool))
    for n in support.partially_supported(deck, ctx.facts, getattr(ctx, "power", None)):
        if n not in chosen:
            continue
        rest = Counter([m for m in chosen if m != n] + list(lands_pool))
        add = next((m for m in bench if m in ctx.facts and m not in cohesion.CHEATS and m not in chosen
                    and not support.needs_help(m, rest + Counter([m]), ctx.facts, getattr(ctx, "power", None))), None)
        if add is not None and values.get(add, 0.0) >= values.get(n, 0.0) - PARTIAL_COST:
            chosen[chosen.index(n)] = add
            bench.remove(add)
            notes.append(f"support: {n} only partly supported, swapped for {add}")
    return chosen


# 4+ drops (slot-weighted) in 6+ win 17Lands decks of 60%+ drafters, 75th percentile by deck class
# (aggro 5.3, tempo 7.0, value 7.0, control 7.9; n = 1,913); more than this and the curve is top-heavy
# (Jonathan, batch_006: "too many 4-drops").
TOP_END_MAX = {"aggro": 5.5, "tempo": 7.0, "value": 7.0, "control": 8.0, "combo": 7.0}
TOP_END_SLACK = 0.5   # value a cheaper card may give up to replace a top-end card


def top_end(chosen: list[str], facts) -> float:
    t = 0.0
    for n in chosen:
        f = facts.get(n)
        if f is None or f.is_land or f.mdfc_land or (f.produces and "Artifact" in f.types):
            continue
        t += sum(v for s, v in dfx.slot_weights(f).items() if s >= 4)
    return t


def _deck_class(chosen: list[str], ctx: CardContext) -> str:
    from cubebot.autosheet import LANE_CLASS

    return LANE_CLASS.get(_main_lane(chosen, ctx)) or "value"


def _top_cap(chosen: list[str], ctx: CardContext) -> float:
    return TOP_END_MAX.get(_deck_class(chosen, ctx), 7.0)


def _trim_top_end(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
                  notes: list[str]) -> list[str]:
    from cubebot.evaluators import cohesion, support

    facts = ctx.facts
    cls = _deck_class(chosen, ctx)
    cap = TOP_END_MAX.get(cls, 7.0)
    chosen = list(chosen)
    cheap = sorted((n for n in bench if n in facts and not facts[n].is_land and max(dfx.slot_weights(facts[n]), default=9) <= 3
                    and support.rule_for(facts[n]) is None and n not in cohesion.CHEATS),
                   key=lambda n: -values.get(n, 0.0))

    for _ in range(4):
        if top_end(chosen, facts) <= cap or not cheap:
            break
        tops = [n for n in chosen if n in facts and min(dfx.slot_weights(facts[n]), default=0) >= 4
                and n not in cohesion.CHEATS and not any(cohesion.is_cheat_target(cohesion.CHEATS[c], facts[n])
                                                         for c in chosen if c in cohesion.CHEATS)]
        if not tops:
            break
        drop = min(tops, key=lambda n: values.get(n, 0.0))
        add = cheap[0]
        if values.get(add, 0.0) < values.get(drop, 0.0) - TOP_END_SLACK:
            break
        chosen[chosen.index(drop)] = add
        cheap.pop(0)
        notes.append(f"curve: {cls} top end over {cap:g}, swapped {drop} for {add}")
    return chosen


# ---------------------------------------------------------------- batch_007 deckbuilding rules (Jonathan's notes)

# Midrange trap: "neither deck loves running questing beast, which is a midrange trap card in a ramp/combo deck
# like this (same for ulvenwald oddity)". In ramp and combo decks, 4-5 mana creatures that neither make mana nor
# get cheated in lose this much value, so interaction or a cheaper card takes their slot when it's about as good.
MIDRANGE_PENALTY = 0.3
RAMP_COMBO_LANES = ("ramp", "tutor", "card-advantage / recursion")
_RAMPY = re.compile(r"\bland\b|search your library|add \{", re.I)


def ramp_or_combo(chosen: list[str], ctx: CardContext) -> bool:
    """Main lane ramp, tutor/ritual or storm-style recursion, or a cheat that isn't reanimation (Natural Order, Sneak
    Attack, Flash, Show and Tell...)."""
    from cubebot.evaluators import cohesion

    lane = _main_lane(chosen, ctx)
    if lane and ctx.lane_names[lane - 1].lower().startswith(RAMP_COMBO_LANES):
        return True
    return any(cohesion.CHEATS.get(n) not in (None, "grave") for n in chosen)


def midrange_traps(chosen: list[str], ctx: CardContext, candidates: list[str]) -> list[str]:
    """Candidates that are midrange traps for this deck (none unless it is a ramp or combo deck)."""
    from cubebot.evaluators import cohesion

    if not ramp_or_combo(chosen, ctx):
        return []
    kinds = {cohesion.CHEATS[c] for c in chosen if c in cohesion.CHEATS}
    out = []
    for n in candidates:
        f = ctx.facts.get(n)
        if f is None or f.is_land or "Creature" not in f.types or not 4 <= f.cmc <= 5 or n in cohesion.CHEATS:
            continue
        if f.produces or _RAMPY.search(f.text or "") or any(cohesion.is_cheat_target(k, f) for k in kinds):
            continue
        out.append(n)
    return out


def _best_targets(chosen: list[str], pool: list[str], values: dict[str, float], ctx: CardContext,
                  notes: list[str]) -> list[str]:
    """Play the best target for the deck's cheats: a pool card (any color) that beats the deck's best target for a
    cheat by cohesion.BEST_TARGET_MARGIN comes in for the weakest card that no cheat needs (batch_007: Atraxa for
    Natural Order and Flash left in the sideboard behind Worldspine Wurm and Primeval Titan)."""
    from collections import Counter

    from cubebot.evaluators import cohesion

    chosen = list(chosen)
    rean_spells, _ = _reanimation_spell_set()
    for _ in range(2):
        kinds = {cohesion.CHEATS[c] for c in chosen if c in cohesion.CHEATS}
        if cohesion.reanimation(Counter(chosen), ctx.facts)["spells"]:
            kinds.add("grave")
        swap = None
        for kind in sorted(kinds):
            have = [n for n in chosen if cohesion.is_cheat_target(kind, ctx.facts.get(n))]
            if not have:
                continue  # _fix_cheats already handled cheats with no target at all
            cands = sorted((n for n in pool if n not in chosen and cohesion.is_cheat_target(kind, ctx.facts.get(n))),
                           key=lambda n: -values.get(n, 0.0))
            if cands and values.get(cands[0], 0.0) > max(values.get(n, 0.0) for n in have) + cohesion.BEST_TARGET_MARGIN:
                swap = cands[0]
                break
        if swap is None:
            break

        def droppable(n: str) -> bool:
            if n in cohesion.CHEATS or n in rean_spells or ctx.facts[n].land_share:
                return False
            rest = [m for m in chosen if m != n] + [swap]
            return not cohesion.unsupported_cheats(Counter(rest), ctx.facts) and not (
                cohesion.reanimation_unsupported(cohesion.reanimation(Counter(rest), ctx.facts)))

        drop = min((n for n in chosen if n in ctx.facts and droppable(n)), key=lambda n: values.get(n, 0.0), default=None)
        if drop is None:
            break
        chosen[chosen.index(drop)] = swap
        notes.append(f"best target: {swap} for {drop}")
    return chosen


# Curve holes (batch_007: "the curve is bad with nothing at 3 or 4", "B is really missing 3-drops"): a deck with no
# 3-drop (no 4-drop, outside aggro) takes the best castable card for that slot when it is within HOLE_SLACK of the
# weakest card it replaces.
HOLE_SLACK = 0.6


def _slot_count(chosen: list[str], facts, slot: int) -> float:
    return sum(dfx.slot_weights(facts[n]).get(slot, 0.0) for n in chosen
               if n in facts and not facts[n].is_land and not facts[n].mdfc_land)


def _fill_curve_holes(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
                      lands_pool: list[str], notes: list[str]) -> list[str]:
    from collections import Counter

    from cubebot.evaluators import cohesion, support

    facts = ctx.facts
    chosen = list(chosen)
    cls = _deck_class(chosen, ctx)
    for slot in (3, 4):
        if slot == 4 and cls == "aggro":
            continue
        if _slot_count(chosen, facts, slot) >= 0.5:
            continue
        deck = Counter(chosen + list(lands_pool))
        cands = [n for n in bench if n in facts and not facts[n].is_land and dfx.slot_weights(facts[n]).get(slot, 0.0) >= 0.5
                 and n not in cohesion.CHEATS and not support.needs_help(n, deck + Counter([n]), facts, getattr(ctx, "power", None))]
        if not cands:
            continue
        add = max(cands, key=lambda n: values.get(n, 0.0))

        def droppable(n: str) -> bool:
            f = facts[n]
            if n in cohesion.CHEATS or f.land_share or n in cohesion.cheated(Counter(chosen), facts):
                return False
            w = dfx.slot_weights(f)
            return not any(w.get(s, 0.0) >= 0.5 and _slot_count(chosen, facts, s) < 1.5 for s in (3, 4))

        drop = min((n for n in chosen if n in facts and droppable(n)), key=lambda n: values.get(n, 0.0), default=None)
        if drop is None or values.get(add, 0.0) < values.get(drop, 0.0) - HOLE_SLACK:
            continue
        chosen[chosen.index(drop)] = add
        notes.append(f"curve: no {slot}-drop, {add} for {drop}")
    return chosen


_TAPPED = re.compile(r"enters (?:the battlefield )?tapped", re.I)
_UNTAPPED_IF = re.compile(r"tapped unless|unless you|if you don't", re.I)


def enters_tapped(f) -> bool:
    t = f.text or ""
    return bool(_TAPPED.search(t)) and not _UNTAPPED_IF.search(t)


def _bench(ranked: list[str], chosen: list[str], facts, lands_pool=(), top_cap: float | None = None) -> list[str]:
    """Unchosen cards in value order for extra spell slots, without cheat enablers or needs-support cards the
    deck can't support (a Tinker that _fix_cheats cut, or a Karn that _fix_support cut, must not come back as
    the 24th spell), and without top-end cards once the deck's 4+ drops are at the class cap."""
    from collections import Counter

    from cubebot.evaluators import cohesion, support

    out = []
    top = top_end(chosen, facts) if top_cap is not None else 0.0
    for n in ranked:
        if n in chosen:
            continue
        if n in cohesion.CHEATS and not any(cohesion.is_cheat_target(cohesion.CHEATS[n], facts.get(m)) for m in chosen):
            continue
        if support.rule_for(facts.get(n)) is not None and n in support.unsupported(Counter(chosen + [n] + list(lands_pool)), facts):
            continue
        if top_cap is not None and top + top_end([n], facts) > top_cap + 0.5 and top_end([n], facts) > 0.5:
            continue
        out.append(n)
    return out


# Land destruction lands count as part disruption spell (Jonathan): value credit when they replace a spell.
DISRUPTION_LANDS = {"Strip Mine": 0.5, "Wasteland": 0.3}

# Lands gated on the deck (Jonathan's batch_005 notes, follow-up to #79). Colorless-mana lands are utility only
# for decks of artifacts and colorless spells; Mishra's Workshop needs a real artifact count.
DEPTHS_COMBO = ("Dark Depths", "Thespian's Stage")
DEPTHS_ENABLERS = ("Vampire Hexmage",)
WORKSHOP_ARTIFACTS = 6
COLORLESS_MANA_SPELLS = 5
_TWO_COLORLESS = re.compile(r"Add \{C\}\{C\}")
_GRAVE_TEXT = re.compile(r"\b(?:dredge|flashback|escape|unearth|madness|retrace|jump-start)\b|from your graveyard", re.I)
GRAVEYARD_LANE = "reanimate"


def utility_land_ok(name: str, chosen: list[str], ctx: CardContext) -> bool:
    """Whether this deck can use a colorless utility land (Dark Depths and Thespian's Stage go as a pair,
    see ``utility_land_groups``)."""
    facts = ctx.facts
    f = facts.get(name)
    if f is None:
        return False
    spells = [facts[n] for n in chosen if n in facts]
    artifacts = sum("Artifact" in s.types for s in spells)
    if name == "Mishra's Workshop":
        return artifacts >= WORKSHOP_ARTIFACTS
    if name == "Bazaar of Baghdad":
        return _graveyard_plan(chosen, ctx)
    if name == "Dark Depths":
        return any(n in chosen for n in DEPTHS_ENABLERS)
    if name == "Thespian's Stage":
        return False  # only with Dark Depths
    if _TWO_COLORLESS.search(f.text or ""):  # Ancient Tomb, City of Traitors, Eldrazi Temple
        colorless = sum(1 for s in spells if "Artifact" in s.types or not s.pips)
        return colorless >= COLORLESS_MANA_SPELLS or "Tinker" in chosen or "Mishra's Workshop" in chosen
    return True


def _graveyard_plan(chosen: list[str], ctx: CardContext) -> bool:
    from collections import Counter

    from cubebot.evaluators import cohesion

    re_ = cohesion.reanimation(Counter(chosen), ctx.facts)
    if re_["spells"] >= 1 or any(n in chosen for n in ("Entomb", "Buried Alive")):
        return True
    lane = _main_lane(chosen, ctx)
    if lane and ctx.lane_names[lane - 1].lower().startswith(GRAVEYARD_LANE):
        return True
    return sum(1 for n in chosen if n in ctx.facts and _GRAVE_TEXT.search(ctx.facts[n].text or "")) >= 2


def utility_land_groups(names: list[str], chosen: list[str], values: dict[str, float], ctx: CardContext) -> list[list[str]]:
    """Utility lands this deck can use, best first, as groups that go in together (Dark Depths + Thespian's Stage)."""
    groups = [[n] for n in names if utility_land_ok(n, chosen, ctx)]
    if all(n in names for n in DEPTHS_COMBO) and not any(n in chosen for n in DEPTHS_ENABLERS):
        groups.append(list(DEPTHS_COMBO))
    return sorted(groups, key=lambda g: -min(values.get(n, 0.0) for n in g))


def _main_lane(cards: list[str], ctx: CardContext) -> int:
    v = sum((ctx.lane_profile[n] for n in cards if n in ctx.lane_profile), np.zeros(len(ctx.lane_names)))
    return int(np.argmax(v)) + 1 if np.any(v) else 0


def _enforce_roles(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
                   notes: list[str], offcolor: list[str] = ()) -> list[str]:
    facts = ctx.facts
    chosen = list(chosen)
    bench = sorted(bench, key=lambda n: -values.get(n, 0))
    lane = _main_lane(chosen, ctx)
    # synergy lanes: keep the enabler share within 0.2 of winning decks'
    roles = ctx.roles.get(lane)
    target = ctx.enabler_target.get(lane)
    if roles and target is not None:
        for _ in range(4):
            e = [n for n in chosen if roles.get(n) == "enabler"]
            p = [n for n in chosen if roles.get(n) == "payoff"]
            if len(e) + len(p) < 3:
                break
            share = len(e) / (len(e) + len(p))
            if abs(share - target) <= 0.2:
                break
            want, have = ("payoff", e) if share > target else ("enabler", p)
            add = next((n for n in bench if roles.get(n) == want), None)
            if add is None:
                break
            drop = min((n for n in chosen if roles.get(n) not in (want, "enabler" if want == "payoff" else "payoff")),
                       key=lambda n: values.get(n, 0), default=None) or min(have, key=lambda n: values.get(n, 0))
            chosen[chosen.index(drop)] = add
            bench.remove(add)
            notes.append(f"lane {lane}: swapped {drop} for {want} {add}")
    chosen = _complete_packages(chosen, bench, values, ctx, notes)
    # control lanes: 4+ finishers
    if lane in CONTROL_LANES:
        for _ in range(4):
            fin = [n for n in chosen if dfx.is_finisher(facts[n])]
            if len(fin) >= 4:
                break
            add = next((n for n in bench if dfx.is_finisher(facts[n])), None)
            if add is None:
                break
            drop = min((n for n in chosen if not dfx.is_finisher(facts[n])), key=lambda n: values.get(n, 0))
            chosen[chosen.index(drop)] = add
            bench.remove(add)
            notes.append(f"control: swapped {drop} for finisher {add}")
    return _fix_cheats(chosen, bench, values, ctx, notes, offcolor)


def _complete_packages(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
                       notes: list[str]) -> list[str]:
    """Don't ship a half-built synergy package (``evaluators.cohesion`` rule) when the pool has the fix.

    For a deck whose main lane is a synergy lane: a package among its plans with 2+ enablers and no payoff
    (or the reverse) gets the best on-color bench card of the missing role; 2+ reanimation spells with no
    big target get the best big target. Each swap drops the weakest chosen card that has no role in that
    package. Half-built packages cost synergy decks ~4.9 pts of game win rate (cross-fitted 17Lands test)."""
    from collections import Counter

    from cubebot.evaluators import cohesion

    chosen = list(chosen)
    for _ in range(3):
        deck = Counter(chosen)
        if ctx.lane_class.get(cohesion.main_lane(deck, ctx)) != "synergy":
            break
        pl = cohesion.plans(deck, ctx)
        fix = None
        for name in pl["incoherent"]:
            lane = next((j for j in ctx.roles if ctx.lane_names[j - 1].split(":")[0] == name), None)
            roles = ctx.roles.get(lane, {})
            rc = dfx.role_counts(deck, roles)
            want = "payoff" if rc["payoff"] == 0 else "enabler"
            add = next((n for n in bench if roles.get(n) == want), None)
            if add is not None:
                fix = (add, roles, f"{name}: added {want}")
                break
        if fix is None and cohesion.reanimation_unsupported(cohesion.reanimation(deck, ctx.facts)):
            add = next((n for n in bench if cohesion.reanimation({n: 1}, ctx.facts)["targets"]), None)
            if add is not None:
                fix = (add, {}, "reanimation: added a target")
        if fix is None:
            break
        add, roles, why = fix
        spells, _ = _reanimation_spell_set()
        keep = lambda n: roles.get(n) in ("enabler", "payoff") or n in spells  # noqa: E731
        drop = min((n for n in chosen if not keep(n)), key=lambda n: values.get(n, 0), default=None)
        if drop is None:
            break
        chosen[chosen.index(drop)] = add
        bench.remove(add)
        notes.append(f"{why} {add} for {drop}")
    return chosen


def _fix_cheats(chosen: list[str], bench: list[str], values: dict[str, float], ctx: CardContext,
                notes: list[str], offcolor: list[str] = ()) -> list[str]:
    """Any deck: a cheat enabler (Show and Tell, Tinker, Channel, Entomb, Natural Order...) with nothing to
    cheat in gets the best bench target in place of the weakest other card, or is cut for the best bench card.
    Targets may come from ``offcolor`` (cards the deck can't cast but its cheats can put into play)."""
    from collections import Counter

    from cubebot.evaluators import cohesion

    chosen = list(chosen)

    def supports_a_cheat(n: str) -> bool:  # don't drop Craterhoof for Channel's target if it's Natural Order's
        return any(cohesion.is_cheat_target(cohesion.CHEATS[c], ctx.facts.get(n)) for c in chosen if c in cohesion.CHEATS and c != n)

    for _ in range(6):
        bad = cohesion.unsupported_cheats(Counter(chosen), ctx.facts)
        if not bad:
            break
        cheat = bad[0]
        kind = cohesion.CHEATS[cheat]
        targets = sorted([n for n in bench + [m for m in offcolor if m not in chosen]
                          if cohesion.is_cheat_target(kind, ctx.facts.get(n))], key=lambda n: -values.get(n, 0.0))
        add = targets[0] if targets else None
        drop = None
        if add is not None:
            drop = min((n for n in chosen if n not in cohesion.CHEATS and not supports_a_cheat(n)),
                       key=lambda n: values.get(n, 0), default=None)
        if add is not None and drop is not None:
            notes.append(f"{cheat}: added target {add} for {drop}")
        else:
            add = next((n for n in bench if n not in cohesion.CHEATS), None)
            if add is None:  # nothing left on the bench: play a land instead (the builder adds one per missing spell)
                chosen.remove(cheat)
                notes.append(f"{cheat}: no target in the pool, cut")
                continue
            drop = cheat
            notes.append(f"{cheat}: no target in the pool, cut for {add}")
        chosen[chosen.index(drop)] = add
        if add in bench:
            bench.remove(add)
    return chosen


def _reanimation_spell_set():
    from cubebot.theme_checks import _reanimation_sets

    return _reanimation_sets()


# ---------------------------------------------------------------- card values from our draft model


def model_values(pool: list[str], cube_id: int, skill_bin: int = 6) -> dict[str, float]:
    """Our draft model's scores for every pool card, with the whole pool as context
    (as if choosing the last card of the draft from all of them)."""
    import torch

    from cubebot import cards as cn
    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.run import OUT

    model, ids, _, device = load_model(OUT)
    pid = [ids.get(cn.normalize(n), 0) for n in pool]
    t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt, device=device)  # noqa: E731
    b = {"pack": t(pid), "pack_mask": t([True] * len(pid), torch.bool),
         "pool": t(pid), "pool_mask": t([True] * len(pid), torch.bool),
         "hist": t([0]), "hist_mask": t([False], torch.bool), "hist_w": t([0.0], torch.float32),
         "skill": t(skill_bin), "cube": t(cube_id), "pick_frac": t(1.0, torch.float32),
         "pack_frac": t(1.0, torch.float32), "pack_no": t(2)}
    with torch.no_grad():
        logits, _ = model(b)
    s = logits[0].float().cpu().numpy()
    s = (s - s.mean()) / (s.std() or 1.0)
    out: dict[str, float] = {}
    for n, v in zip(pool, s):
        out[n] = max(out.get(n, -9.0), float(v))
    return out


def card_values(pool: list[str], ctx: CardContext, cube_id: int, model_weight: float = 0.5) -> dict[str, float]:
    """Deckbuilding value: z-scored card power (17Lands GIH, model-based fallback) plus
    ``model_weight`` x our draft model's in-context score. Model alone builds worse decks
    (by the outcome model) than power + 0.5 x model, which edges out the human builds."""
    m = model_values(pool, cube_id)
    p = np.array([ctx.power(n) for n in pool])
    pz = (p - p.mean()) / (p.std() or 1.0)
    out: dict[str, float] = {}
    for n, v in zip(pool, pz):
        out[n] = float(v + model_weight * m[n])
    return out


def sim_builder(ctx: CardContext, value_fn: Callable[[list[str], object], dict[str, float]]):
    """A ``build_deck(pool, cube)`` for cubebot.sim using this builder."""
    from cubebot.sim.deckbuild import Deck

    def build_deck(pool, cube):
        names = [c.name for c in pool]
        b = build(names, value_fn(names, cube), ctx)
        main = b.spells + b.lands
        side = list(names)
        for n in main:
            side.remove(n)
        note = f"main lane {ctx.lane_names[b.main_lane - 1] if b.main_lane else '-'}; shortfall {b.shortfall:.0%}"
        if b.notes:
            note += "; " + "; ".join(b.notes)
        return Deck(colors=b.colors, main=main, side=side, basics=b.basics, note=note)

    return build_deck
