"""Goldfish gate: Monte Carlo of a deck's first four turns on the play, no opponent.

Each game: shuffle, draw 7 (one simple mulligan to 6 for 0-1 or 6-7 land hands),
draw from turn 2. Each turn play a land (the one that best fixes the hand),
then cast spells greedily to spend as much mana as possible, respecting colors.
Mana rocks and mana creatures (cheap, mana-producing nonlands) add their mana
from the next turn. Fetch lands count as any color they can find.

Per deck we report:
- color_screw: share of games where on 2+ of turns 2-4 the hand held a spell
  whose mana value fit the available mana but nothing could be cast for color
  reasons.
- on_curve: share of turns 1-4 with an on-curve play (turn 1: any 1-drop;
  turns 2-4: spending at least ``turn - 1`` mana that turn).
- mana_by_t4: mean total mana spent on turns 1-4.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np

from cubebot import deckfeatures as dfx

COLORS = "WUBRG"


@dataclass
class GCard:
    name: str
    land: bool
    cmc: int
    pips: dict[str, int]          # colored requirements (hybrid -> first option)
    makes: str                    # colors it can produce (lands/rocks/dorks)
    source: bool                  # nonland mana source
    land_face: str = ""           # spell // land card: colors of its land face ("" = not one)
    alts: tuple = ()              # other cast modes: (cmc, pips, returns) -- Stomp, warp, split halves


def to_gcards(deck: dict[str, int], facts: dict[str, dfx.CardFacts]) -> list[GCard]:
    out = []
    deck_colors = "".join(c for c in COLORS if any(c in f.pips for n in deck if (f := facts.get(n)) and not f.is_land))
    for name, n in deck.items():
        if name in dfx.BASIC_COLOR:
            g = GCard(name, True, 0, {}, dfx.BASIC_COLOR[name], False)
        else:
            f = facts.get(name)
            if f is None:
                g = GCard(name, False, 3, {}, "", False)
            elif f.is_land:
                makes = set(dfx.mana_sources(f, deck_colors))  # incl. choose-a-type lands (Multiversal Passage)
                g = GCard(name, True, 0, {}, "".join(c for c in COLORS if c in makes) or "C", False)
            else:
                pips = {c: max(1, int(round(v))) for c, v in f.pips.items()}
                if f.mdfc_land:  # a spell that can be played as a land when there is no land to play
                    g = GCard(name, False, int(f.cmc), pips, "", False, f.produces or "C")
                else:
                    src = dfx.mana_sources(f, deck_colors)
                    g = GCard(name, False, int(f.cmc), pips, "".join(src) if src else "", bool(src))
                alts = tuple((a.cmc, {c: max(1, int(round(v))) for c, v in dfx.parse_pips(a.cost).items()}, a.returns)
                             for a in getattr(f, "alt_costs", ()))
                if any(a.kind == "split" for a in getattr(f, "alt_costs", ())) and f.cost:
                    # a split card's printed cmc is both halves together; its own cost is the first half
                    g = replace(g, cmc=dfx.cost_cmc(f.cost))
                if alts:
                    g = replace(g, alts=alts)
                xw = dfx.x_weights(f)
                if xw:  # X spells: never cast for X=0; each usual X is a mode, the greedy caster takes the biggest
                    slots = sorted(xw)
                    g = replace(g, cmc=slots[0], alts=tuple((m, pips, False) for m in slots[1:]))
        out += [g] * n
    return out


def _modes(card: GCard) -> list[GCard]:
    """The card as printed plus one GCard per alternative mode (marked by ``alts`` = "returns" when the
    card stays usable afterwards)."""
    return [card] + [replace(card, cmc=m, pips=p, source=False, alts="returns" if ret else ())
                     for m, p, ret in card.alts]


def _castable(card: GCard, pool: list[str], total: int) -> bool:
    """pool: list of producible-color strings, one per mana available this turn."""
    if card.cmc > total:
        return False
    need = [c for c, k in card.pips.items() for _ in range(k)]
    if not need:
        return True
    # assign colored pips to sources (small bipartite match by greedy on scarcity)
    avail = sorted(pool, key=len)
    used = [False] * len(avail)
    for c in sorted(need, key=lambda c: sum(c in s for s in avail)):
        for i, s in enumerate(avail):
            if not used[i] and c in s:
                used[i] = True
                break
        else:
            return False
    return True


def _pay(card: GCard, pool: list[str]) -> list[str]:
    need = [c for c, k in card.pips.items() for _ in range(k)]
    avail = sorted(pool, key=len)
    used = [False] * len(avail)
    for c in sorted(need, key=lambda c: sum(c in s for s in avail)):
        for i, s in enumerate(avail):
            if not used[i] and c in s:
                used[i] = True
                break
    generic = card.cmc - len(need)
    for i in range(len(avail)):  # pay generic with the least flexible remaining sources
        if generic <= 0:
            break
        if not used[i]:
            used[i] = True
            generic -= 1
    return [s for s, u in zip(avail, used) if not u]


def play_game(cards: list[GCard], rng: random.Random, turns: int = 4) -> tuple[bool, int, int]:
    deck = cards[:]
    rng.shuffle(deck)
    hand = deck[:7]
    lands_in_hand = sum(c.land or (0.6 if c.land_face else 0) for c in hand)
    if lands_in_hand <= 1 or lands_in_hand >= 6:  # one mulligan to 6 (bottom the worst card)
        rng.shuffle(deck)
        hand = deck[:7]
        nl = sum(c.land or (0.6 if c.land_face else 0) for c in hand)
        worst = max(hand, key=lambda c: (c.land if nl > 3 else not c.land, c.cmc))
        hand.remove(worst)
        library = deck[7:] + [worst]
    else:
        library = deck[7:]
    battlefield_lands: list[str] = []
    sources: list[str] = []          # nonland sources active this turn
    pending: list[str] = []          # nonland sources that become active next turn
    screw_turns = on_curve = spent_total = 0
    for t in range(1, turns + 1):
        if t > 1 and library:
            hand.append(library.pop(0))
        sources += pending
        pending = []
        lands = [c for c in hand if c.land]
        if not lands:  # no land: play a spell // land card's land face, if any (the costliest one)
            mdfc = [c for c in hand if c.land_face]
            if mdfc:
                m = max(mdfc, key=lambda c: c.cmc)
                hand.remove(m)
                battlefield_lands.append(m.land_face)
        if lands:
            spells = [c for c in hand if not c.land]
            have = set("".join(battlefield_lands + sources))
            # pick the land that adds the most missing colors needed by spells in hand
            def gain(l):
                need = {c for s in spells for c in s.pips}
                return (len(set(l.makes) & (need - have)), len(l.makes))
            land = max(lands, key=gain)
            hand.remove(land)
            battlefield_lands.append(land.makes)
        pool = battlefield_lands + sources
        total = len(pool)
        spent = 0
        castable_any = False
        fit_but_blocked = False
        while True:
            # each card's printed mode plus its other modes (Stomp before Giant, a warp creature on turn 3)
            options = [(c, m) for c in hand if not c.land for m in _modes(c) if _castable(m, pool, total - spent)]
            if not options:
                break
            castable_any = True
            card, best = max(options, key=lambda o: (o[1].cmc, o[1].source))
            pool = _pay(best, pool)
            spent += best.cmc
            hand.remove(card)
            if best is not card and best.alts == "returns":  # adventure / warp: castable again later, at full cost
                hand.append(replace(card, alts=()))
            if best.source:
                pending.append(best.makes)
        if not castable_any:
            fit_but_blocked = any(not c.land and min([c.cmc] + [a[0] for a in c.alts]) <= total for c in hand)
        if t >= 2 and fit_but_blocked:
            screw_turns += 1
        if (t == 1 and spent >= 1) or (t >= 2 and spent >= t - 1):
            on_curve += 1
        spent_total += spent
    return screw_turns >= 2, on_curve, spent_total


@dataclass
class GoldfishResult:
    color_screw: float
    on_curve: float
    mana_by_t4: float
    games: int

    def to_json(self) -> dict:
        return {"color_screw": round(self.color_screw, 4), "on_curve": round(self.on_curve, 4),
                "mana_by_t4": round(self.mana_by_t4, 3), "games": self.games}


def goldfish(deck: dict[str, int], facts: dict[str, dfx.CardFacts], games: int = 2000, seed: int = 0,
             turns: int = 4) -> GoldfishResult:
    cards = to_gcards(deck, facts)
    rng = random.Random(seed)
    screw = curve = mana = 0
    for _ in range(games):
        s, c, m = play_game(cards, rng, turns)
        screw += s
        curve += c
        mana += m
    return GoldfishResult(screw / games, curve / (games * turns), mana / games, games)


@dataclass
class Gate:
    max_color_screw: float
    min_on_curve: float
    min_mana_by_t4: float

    def passes(self, r: GoldfishResult) -> bool:
        return (r.color_screw <= self.max_color_screw and r.on_curve >= self.min_on_curve
                and r.mana_by_t4 >= self.min_mana_by_t4)

    def to_json(self) -> dict:
        return {"max_color_screw": round(self.max_color_screw, 4), "min_on_curve": round(self.min_on_curve, 4),
                "min_mana_by_t4": round(self.min_mana_by_t4, 3)}


def calibrate(results: list[GoldfishResult], pct: float = 10.0) -> Gate:
    """Thresholds that ``100 - pct``% of reference (winning) decks pass on each metric."""
    return Gate(max_color_screw=float(np.percentile([r.color_screw for r in results], 100 - pct)),
                min_on_curve=float(np.percentile([r.on_curve for r in results], pct)),
                min_mana_by_t4=float(np.percentile([r.mana_by_t4 for r in results], pct)))
