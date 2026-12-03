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
the same time, then packs pass left (packs 1 and 3) or right (pack 2). Seats may be
human (``DraftTable``): their records have ``scores: null`` and, with an advisor bot,
``advice: {"picked", "scores", "bot"}``; ``seats[i].bot`` is ``"human"`` and ``name`` is the
player's name.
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


HUMAN = "human"


class DraftTable:
    """A draft that advances one pick round at a time and can wait for human seats.

    ``seats`` holds bot names, bot objects, or ``"human"``. Bots pick as soon as a pick round starts;
    the round ends (packs pass) once every human seat has picked with ``pick(seat, card)``. With no
    human seats, ``advance()`` runs the whole draft. ``advisor`` (a bot name or factory result) scores each
    human seat's pack in the background; its choice is logged as ``advice`` and not shown during the draft.
    """

    def __init__(self, cube: Cube, seats: Sequence, *, seed: int | None = None, packs: int = 3,
                 pack_size: int = 15, builder: Callable | None = None, advisor: str | Bot | None = None,
                 on_pick: Callable[[dict], None] | None = None, names: Sequence[str | None] | None = None):
        self.cube, self.packs, self.pack_size, self.builder, self.on_pick = cube, packs, pack_size, builder, on_pick
        self.seed = seed if seed is not None else random.randrange(2**31)
        rng = random.Random(self.seed)
        self.n = n = len(seats)
        self.seat_rngs = [random.Random(rng.randrange(2**63)) for _ in range(n)]
        self.human = [b == HUMAN for b in seats]
        self.bots: list[Bot | None] = [None if h else make_bot(b, cube, self.seat_rngs[i]) if isinstance(b, str) else b
                                       for i, (b, h) in enumerate(zip(seats, self.human))]
        self.names = [(names[i] if names and i < len(names) and names[i] else None) or
                      ("You" if self.human[i] else self.bots[i].name) for i in range(n)]
        self.advisor = None
        if advisor is not None and any(self.human):
            try:
                self.advisor = make_bot(advisor, cube, random.Random(self.seed + 1)) if isinstance(advisor, str) else advisor
            except Exception:  # noqa: BLE001 - advice is optional (e.g. no trained model)
                self.advisor = None
        self.rounds = deal(cube, n, packs, pack_size, rng)
        self.pools: list[list[Card]] = [[] for _ in range(n)]
        self.history: list[list[SeenPack]] = [[] for _ in range(n)]
        self.picks: list[dict] = []
        self.r, self.p = 0, 0                    # current pack (0-based) and pick within it
        self.current = self.rounds[0]
        self.chosen: dict[int, int] = {}         # seat -> index picked this round
        self.recs: dict[int, dict] = {}          # seat -> pick record this round
        self.decks: list[dict] | None = None
        self.t0 = time.time()
        self.elapsed = 0.0

    # ---------------------------------------------------------------- state
    @property
    def done(self) -> bool:
        return self.decks is not None

    @property
    def direction(self) -> str:
        return "left" if self.r % 2 == 0 else "right"

    def waiting(self) -> list[int]:
        """Human seats that still have to pick in the current round."""
        return [] if self.done else [s for s in range(self.n) if self.human[s] and s not in self.chosen]

    def _view(self, s: int) -> PickView:
        return PickView(seat=s, n_seats=self.n, pack_no=self.r + 1, pick_no=self.p + 1, packs=self.packs,
                        pack_size=self.pack_size, pass_direction=self.direction, pack=list(self.current[s]),
                        pool=list(self.pools[s]), history=list(self.history[s]), cube=self.cube, rng=self.seat_rngs[s])

    def _record(self, s: int, index: int, decision: Pick | None) -> None:
        pack = self.current[s]
        if not 0 <= index < len(pack):
            raise ValueError(f"seat {s} picked index {index} from {len(pack)}")
        self.chosen[s] = index
        self.recs[s] = {"pack": self.r + 1, "pick": self.p + 1, "seat": s, "cards": [c.name for c in pack],
                        "picked": pack[index].name, "scores": decision.scores if decision else None,
                        "note": decision.note if decision else None, "info": (decision.info or {}) if decision else {}}

    # ---------------------------------------------------------------- moves
    def pick(self, seat: int, card: str | int, advance: bool = True) -> None:
        """A human seat's pick (card name or index into its current pack). With ``advance`` the bots then
        play on until a human has to pick again; otherwise call ``advance()`` yourself (e.g. off-thread)."""
        if self.done:
            raise ValueError("the draft is over")
        if not self.human[seat]:
            raise ValueError(f"seat {seat} is a bot")
        if seat in self.chosen:
            raise ValueError(f"seat {seat} already picked this round")
        pack = self.current[seat]
        index = card if isinstance(card, int) else next((i for i, c in enumerate(pack) if c.name == card), -1)
        advice = None
        if self.advisor is not None:
            try:
                a = self.advisor.pick(self._view(seat))
                advice = {"picked": pack[a.index].name, "scores": a.scores, "bot": self.advisor.name}
            except Exception:  # noqa: BLE001
                advice = None
        self._record(seat, index, None)
        self.recs[seat]["note"] = "human pick"
        if advice:
            self.recs[seat]["advice"] = advice
        if advance:
            self.advance()

    def advance(self) -> None:
        """Let the bots pick; finish rounds until a human has to pick or the draft ends."""
        while not self.done:
            for s in range(self.n):
                if not self.human[s] and s not in self.chosen:
                    decision = self.bots[s].pick(self._view(s))
                    self._record(s, decision.index, decision)
            if self.waiting():
                return
            self._end_round()

    def _end_round(self) -> None:
        for s in range(self.n):
            self.picks.append(self.recs[s])
            if self.on_pick:
                self.on_pick(self.recs[s])
        for s in range(self.n):
            i = self.chosen[s]
            card = self.current[s].pop(i)
            self.pools[s].append(card)
            self.history[s].append(SeenPack(self.r + 1, self.p + 1, [*self.current[s][:i], card, *self.current[s][i:]], card))
        step = 1 if self.direction == "left" else -1
        self.current = [self.current[(s - step) % self.n] for s in range(self.n)]
        self.chosen, self.recs = {}, {}
        self.p += 1
        if self.p == self.pack_size:
            self.r, self.p = self.r + 1, 0
            if self.r == self.packs:
                self._finish()
                return
            self.current = self.rounds[self.r]

    def _finish(self) -> None:
        self.elapsed = round(time.time() - self.t0, 2)
        decks = []
        for s in range(self.n):
            bot = self.bots[s]
            build = self.builder or (getattr(bot, "build_deck", None) if bot else None) or (
                getattr(self.advisor, "build_deck", None) if self.advisor else None)
            deck = build(self.pools[s], self.cube) if build else deckbuild.build_deck(self.pools[s])
            decks.append({"seat": s, **deck.to_json()})
        self.decks = decks

    # ---------------------------------------------------------------- output
    def seat_state(self, s: int) -> dict:
        """What seat ``s`` can see now: its pack (if it has to pick), its pool, and the table's progress."""
        cards = {c.name: {k: v for k, v in c.to_json().items() if k not in ("name", "oracle_id")}
                 for c in [*self.pools[s], *([] if self.done else self.current[s])]}
        return {
            "seat": s, "name": self.names[s], "n_seats": self.n, "done": self.done,
            "pack_no": min(self.r + 1, self.packs), "pick_no": self.p + 1, "packs": self.packs,
            "pack_size": self.pack_size, "direction": self.direction,
            "pack": [] if self.done or s in self.chosen else [c.name for c in self.current[s]],
            "picked_this_round": None if s not in self.chosen else self.current[s][self.chosen[s]].name,
            "pool": [c.name for c in self.pools[s]],
            "waiting_for": [self.names[w] for w in self.waiting() if w != s],
            "seats": [{"seat": i, "name": self.names[i], "human": self.human[i], "picks": len(self.pools[i])}
                      for i in range(self.n)],
            "cards": cards,
            "deck": self.decks[s] if self.done else None,
        }

    def log(self) -> dict:
        if not self.done:
            raise ValueError("the draft is not finished")
        used: dict[str, Card] = {}  # every dealt card ends in some pool
        for pool in self.pools:
            for c in pool:
                used[c.name] = c
        return {
            "version": LOG_VERSION,
            "cube": {"key": self.cube.key, "name": self.cube.name},
            "seed": self.seed, "packs": self.packs, "pack_size": self.pack_size,
            "seats": [{"seat": s, "bot": self.bots[s].name if self.bots[s] else HUMAN, "name": self.names[s]}
                      for s in range(self.n)],
            "cards": {name: {k: v for k, v in c.to_json().items() if k not in ("name", "oracle_id")}
                      for name, c in sorted(used.items())},
            "picks": self.picks,
            "seen": [sorted({c.name for sp in self.history[s] for c in sp.cards}) for s in range(self.n)],
            "decks": self.decks,
            "elapsed_s": self.elapsed,
        }


def run_draft(cube: Cube, bots: Sequence[str] | Sequence[Bot], *, seed: int | None = None,
              packs: int = 3, pack_size: int = 15,
              on_pick: Callable[[dict], None] | None = None,
              builder: Callable | None = None) -> dict:
    """An all-bot draft. ``builder(pool, cube) -> Deck`` overrides both bots' own builders and the default."""
    if any(b == HUMAN for b in bots):
        raise ValueError("run_draft is for bot-only tables; use DraftTable for human seats")
    table = DraftTable(cube, bots, seed=seed, packs=packs, pack_size=pack_size, builder=builder, on_pick=on_pick)
    table.advance()
    return table.log()
