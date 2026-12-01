"""Run one draft: deal packs, ask each seat's bot for a pick, pass, build decks, log everything.

Log format (version 1), consumed by viewer/index.html:

    {
      "version": 1, "cube": {"key", "name"}, "seed", "packs", "pack_size",
      "seats": [{"seat", "bot"}],
      "cards": {name: {type, cmc, colors, produces, elo, image}},
      "picks": [{"pack", "pick", "seat", "cards": [names], "picked": name,
                 "scores": {name: float} | null, "note": str | null, "info": {...}}],
      "decks": [{"seat", "colors", "main": [names], "side": [names], "basics": {name: n}, "note"}]
    }

Picks are ordered by (pack, pick, seat); every seat picks from its current pack at
the same time, then packs pass left (packs 1 and 3) or right (pack 2).
"""

from __future__ import annotations

import random
import time
from typing import Callable, Sequence

from cubebot.sim import deckbuild
from cubebot.sim.bots import Bot, Pick, PickView, SeenPack, make_bot
from cubebot.sim.cube import Card, Cube

LOG_VERSION = 1


def deal(cube: Cube, seats: int, packs: int, pack_size: int, rng: random.Random) -> list[list[list[Card]]]:
    """packs_by_round[round][seat] -> list of cards."""
    need = seats * packs * pack_size
    if len(cube.cards) < need:
        raise ValueError(f"cube has {len(cube.cards)} cards; {seats} seats x {packs} packs x {pack_size} needs {need}")
    order = list(cube.cards)
    rng.shuffle(order)
    it = iter(order)
    return [[[next(it) for _ in range(pack_size)] for _ in range(seats)] for _ in range(packs)]


def run_draft(cube: Cube, bots: Sequence[str] | Sequence[Bot], *, seed: int | None = None,
              packs: int = 3, pack_size: int = 15,
              on_pick: Callable[[dict], None] | None = None,
              builder: Callable | None = None) -> dict:
    """``builder(pool, cube) -> Deck`` overrides both bots' own builders and the default."""
    seed = seed if seed is not None else random.randrange(2**31)
    rng = random.Random(seed)
    n = len(bots)
    seat_rngs = [random.Random(rng.randrange(2**63)) for _ in range(n)]
    seat_bots: list[Bot] = [make_bot(b, cube, seat_rngs[i]) if isinstance(b, str) else b for i, b in enumerate(bots)]
    rounds = deal(cube, n, packs, pack_size, rng)
    pools: list[list[Card]] = [[] for _ in range(n)]
    history: list[list[SeenPack]] = [[] for _ in range(n)]
    picks: list[dict] = []
    t0 = time.time()

    for r in range(packs):
        direction = "left" if r % 2 == 0 else "right"
        current = rounds[r]
        for p in range(pack_size):
            chosen: list[int] = []
            for s in range(n):
                pack = current[s]
                view = PickView(seat=s, n_seats=n, pack_no=r + 1, pick_no=p + 1, packs=packs,
                                pack_size=pack_size, pass_direction=direction, pack=list(pack),
                                pool=list(pools[s]), history=list(history[s]), cube=cube, rng=seat_rngs[s])
                decision: Pick = seat_bots[s].pick(view)
                if not 0 <= decision.index < len(pack):
                    raise ValueError(f"seat {s} bot {seat_bots[s].name} picked index {decision.index} from {len(pack)}")
                chosen.append(decision.index)
                rec = {"pack": r + 1, "pick": p + 1, "seat": s, "cards": [c.name for c in pack],
                       "picked": pack[decision.index].name, "scores": decision.scores,
                       "note": decision.note, "info": decision.info or {}}
                picks.append(rec)
                if on_pick:
                    on_pick(rec)
            for s in range(n):
                card = current[s].pop(chosen[s])
                pools[s].append(card)
                history[s].append(SeenPack(r + 1, p + 1, [*current[s][:chosen[s]], card, *current[s][chosen[s]:]], card))
            step = 1 if direction == "left" else -1
            current = [current[(s - step) % n] for s in range(n)]

    decks = []
    for s, bot in enumerate(seat_bots):
        build = builder or getattr(bot, "build_deck", None)
        deck = build(pools[s], cube) if build else deckbuild.build_deck(pools[s])
        decks.append({"seat": s, **deck.to_json()})

    used: dict[str, Card] = {}  # every dealt card ends in some pool
    for pool in pools:
        for c in pool:
            used[c.name] = c
    return {
        "version": LOG_VERSION,
        "cube": {"key": cube.key, "name": cube.name},
        "seed": seed, "packs": packs, "pack_size": pack_size,
        "seats": [{"seat": s, "bot": b.name} for s, b in enumerate(seat_bots)],
        "cards": {name: {k: v for k, v in c.to_json().items() if k not in ("name", "oracle_id")}
                  for name, c in sorted(used.items())},
        "picks": picks,
        "seen": [sorted({c.name for sp in history[s] for c in sp.cards}) for s in range(n)],
        "decks": decks,
        "elapsed_s": round(time.time() - t0, 2),
    }

