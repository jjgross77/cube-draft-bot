"""Default deck builder: best colour pair by card quality, 23 spells + 17 lands.

Quality is Cube Cobra ELO when known; otherwise earlier picks count as better.
Bots can replace this by defining ``build_deck``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from cubebot.sim.cube import BASIC_FOR, COLORS, Card

SPELLS = 23
LANDS = 17


@dataclass
class Deck:
    colors: str
    main: list[str]
    side: list[str]
    basics: dict[str, int] = field(default_factory=dict)
    note: str | None = None

    def to_json(self) -> dict:
        return {"colors": self.colors, "main": self.main, "side": self.side,
                "basics": self.basics, "note": self.note}


def _quality(pool: list[Card]) -> list[float]:
    """ELO when known. Unknown cards count as an average card (1200) when the pool has
    ELOs; with no ELOs at all, earlier picks count as better."""
    n = len(pool)
    if any(c.elo is not None for c in pool):
        return [c.elo if c.elo is not None else 1200.0 for c in pool]
    return [1200.0 + 4.0 * (n - i) for i in range(n)]


def build_deck(pool: list[Card]) -> Deck:
    q = _quality(pool)
    spells = [i for i, c in enumerate(pool) if not c.is_land]
    lands = [i for i, c in enumerate(pool) if pool[i].is_land]

    def fits(i: int, cols: set[str]) -> bool:
        return set(pool[i].colors) <= cols

    best = None
    for k in (2, 1):
        for combo in combinations(COLORS, k):
            cols = set(combo)
            on = sorted((i for i in spells if fits(i, cols)), key=lambda i: -q[i])[:SPELLS]
            # short decks are penalised so a deep pair beats a thin one
            score = sum(q[i] for i in on) - 400.0 * (SPELLS - len(on))
            if best is None or score > best[0]:
                best = (score, combo, on)
    _, combo, main_spells = best
    cols = set(combo)
    extra_lands = 0
    short = SPELLS - len(main_spells)
    if short > 0:  # splash one colour for at most 3 cards, then run an 18th land
        best_splash: list[int] = []
        for c in COLORS:
            if c in cols:
                continue
            cand = sorted((i for i in spells if i not in main_spells and fits(i, cols | {c})),
                          key=lambda i: -q[i])[:min(3, short)]
            if sum(q[i] for i in cand) > sum(q[i] for i in best_splash):
                best_splash = cand
        main_spells += best_splash
        short = SPELLS - len(main_spells)
        if short > 0:
            extra_lands = 1
            short -= 1
        if short > 0:  # still short: best remaining cards that add no new colour, then anything
            used = {c for i in main_spells for c in pool[i].colors}
            rest = sorted((i for i in spells if i not in main_spells),
                          key=lambda i: (not set(pool[i].colors) <= used, -q[i]))
            main_spells += rest[:short]
    deck_colors = {c for i in main_spells for c in pool[i].colors}
    main_lands = [i for i in lands if set(pool[i].produces) & deck_colors and len(set(pool[i].produces) & deck_colors) >= min(2, len(deck_colors))]
    main_lands = sorted(main_lands, key=lambda i: -q[i])[:7]
    n_basics = LANDS + extra_lands - len(main_lands)
    pips = {c: 0.0 for c in COLORS}
    for i in main_spells:
        for c in pool[i].colors:
            pips[c] += 1.0
    total = sum(pips.values())
    basics: dict[str, int] = {}
    if total == 0:
        basics = {"Wastes": n_basics} if n_basics else {}
    else:
        alloc = {c: n_basics * pips[c] / total for c in COLORS if pips[c]}
        floor = {c: int(v) for c, v in alloc.items()}
        left = n_basics - sum(floor.values())
        for c in sorted(alloc, key=lambda c: -(alloc[c] - floor[c]))[:left]:
            floor[c] += 1
        basics = {BASIC_FOR[c]: n for c, n in floor.items() if n}
    main = set(main_spells) | set(main_lands)
    colors = "".join(c for c in COLORS if c in deck_colors)
    return Deck(colors=colors, main=[pool[i].name for i in sorted(main)],
                side=[c.name for i, c in enumerate(pool) if i not in main], basics=basics)
