"""Bot interface and the built-in bots.

A bot is any object with ``name`` and ``pick(view) -> Pick``. It may also define
``build_deck(pool, cube) -> Deck``; otherwise ``deckbuild.build_deck`` runs.

To add a bot, write a factory ``(cube, rng) -> bot`` and add it to ``BOTS``.
Each seat gets its own bot instance, so bots may keep per-draft state.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from cubebot.sim.cube import COLORS, Card, Cube


@dataclass
class SeenPack:
    pack_no: int          # 1-based
    pick_no: int          # 1-based within the pack
    cards: list[Card]     # the pack as the seat saw it
    picked: Card


@dataclass
class PickView:
    seat: int                 # 0-based
    n_seats: int
    pack_no: int              # 1-based
    pick_no: int              # 1-based within the pack
    packs: int                # packs per player
    pack_size: int            # cards per pack (= picks per pack)
    pass_direction: str       # "left" or "right" for the pack being drafted
    pack: list[Card]
    pool: list[Card]
    history: list[SeenPack]   # every earlier pack this seat saw, oldest first
    cube: Cube
    rng: random.Random        # the seat's own seeded rng


@dataclass
class Pick:
    index: int                                        # into view.pack
    scores: dict[str, float] | None = None            # card name -> score (shown as bars; probs preferred)
    note: str | None = None                           # one line shown under the pick
    info: dict[str, Any] = field(default_factory=dict)  # structured extras, e.g. {"lane_beliefs": {"UR": 0.4}}


class Bot(Protocol):
    name: str

    def pick(self, view: PickView) -> Pick: ...


def softmax(xs: list[float], temp: float = 1.0) -> list[float]:
    if not xs:
        return []
    m = max(xs)
    e = [math.exp((x - m) / temp) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def _scores(pack: list[Card], probs: list[float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c, p in zip(pack, probs):
        out[c.name] = max(out.get(c.name, 0.0), round(p, 4))
    return out


class RandomBot:
    name = "random"

    def pick(self, view: PickView) -> Pick:
        return Pick(view.rng.randrange(len(view.pack)), note="random pick")


class HeuristicBot:
    """Card quality (Cube Cobra ELO) plus a colour-commitment bonus that grows with the pool.

    Needs no model, so it also runs in the cloud and in tests.
    """

    name = "heuristic"

    def __init__(self, commit: float = 1.0, temp: float = 60.0):
        self.commit = commit
        self.temp = temp

    def color_weights(self, pool: list[Card]) -> dict[str, float]:
        w = {c: 0.0 for c in COLORS}
        for card in pool:
            cols = card.colors
            for c in cols:
                w[c] += 1.0 / len(cols)
        return w

    def value(self, card: Card, weights: dict[str, float], n_pool: int) -> float:
        base = card.elo if card.elo is not None else 1200.0
        if not card.colors:
            return base  # colourless / lands: playable anywhere
        top = sorted(weights.values(), reverse=True)
        lane = set(c for c, _ in sorted(weights.items(), key=lambda kv: -kv[1])[:2] if weights[c] > 0)
        strength = min(1.0, n_pool / 12.0) * self.commit
        off = [c for c in card.colors if c not in lane]
        bonus = 40.0 * strength * (len(card.colors) - len(off)) - 90.0 * strength * len(off)
        if top and top[0] == 0:
            bonus = 0.0
        return base + bonus

    def pick(self, view: PickView) -> Pick:
        weights = self.color_weights(view.pool)
        vals = [self.value(c, weights, len(view.pool)) for c in view.pack]
        best = max(range(len(vals)), key=lambda i: vals[i])
        lane = "".join(c for c, w in sorted(weights.items(), key=lambda kv: -kv[1])[:2] if w > 0)
        return Pick(best, _scores(view.pack, softmax(vals, self.temp)),
                    note=f"leaning {lane}" if lane else "taking the best card",
                    info={"color_weights": {c: round(w, 2) for c, w in weights.items() if w}})


class CubeCobraBot:
    """Cube Cobra's production draft model (cubebot.cubecobra_model). Needs torch + the model files."""

    name = "cubecobra"

    def __init__(self, model, index_of_card: Callable[[Card], int | None]):
        self.model = model
        self.index_of_card = index_of_card
        self.fallback = HeuristicBot()

    def pick(self, view: PickView) -> Pick:
        idx = [self.index_of_card(c) for c in view.pack]
        known = [i for i, x in enumerate(idx) if x is not None]
        if not known:
            p = self.fallback.pick(view)
            p.note = "no pack card known to the model; heuristic pick"
            return p
        pool = [x for x in (self.index_of_card(c) for c in view.pool) if x is not None]
        logits = self.model.score_packs([pool], [[idx[i] for i in known]])[0]
        probs = softmax([float(v) for v in logits])
        full = [0.0] * len(view.pack)
        for i, p in zip(known, probs):
            full[i] = p
        best = max(known, key=lambda i: full[i])
        note = f"model {full[best]:.0%} on this pick"
        unknown = [view.pack[i].name for i in range(len(view.pack)) if idx[i] is None]
        if unknown:
            note += f"; unknown to the model, never picked: {', '.join(unknown)}"
        return Pick(best, _scores(view.pack, full), note=note, info={"unknown_to_model": unknown} if unknown else {})


# ---------------------------------------------------------------- registry

_model_cache: dict[str, Any] = {}


def _cubecobra_factory(cube: Cube, rng: random.Random) -> CubeCobraBot:
    from cubebot import config

    if "model" not in _model_cache:
        from cubebot.cubecobra_model import DraftModel

        if not (config.CUBE_COBRA_MODEL_DIR / "indexToOracleMap.json").exists():
            raise RuntimeError(f"Cube Cobra model not found in {config.CUBE_COBRA_MODEL_DIR}; "
                               "run `python -m cubebot fetch-cubecobra` first")
        _model_cache["model"] = DraftModel(config.CUBE_COBRA_MODEL_DIR)
    model = _model_cache["model"]
    by_name = _model_name_index(model)

    def index_of_card(card: Card) -> int | None:
        if card.oracle_id and card.oracle_id in model.index_of:
            return model.index_of[card.oracle_id]
        from cubebot import cards as cn
        return by_name.get(cn.normalize(card.name))

    return CubeCobraBot(model, index_of_card)


def _model_name_index(model) -> dict[str, int]:
    """normalized name -> model index, via carddict.json (real names) when present."""
    if "by_name" in _model_cache:
        return _model_cache["by_name"]
    from cubebot import cards as cn, config
    from cubebot.data import cubecobra_export as ce

    out: dict[str, int] = {}
    src = config.CUBE_COBRA_EXPORT_DIR / "carddict.json"
    if src.exists():
        for c in ce.load_json(src).values():
            o, n = c.get("oracle_id"), c.get("name")
            if o in model.index_of and n and not c.get("hasFlavorName"):
                out.setdefault(cn.normalize(n), model.index_of[o])
    _model_cache["by_name"] = out
    return out


def _ours_factory(cube: Cube, rng: random.Random) -> Bot:
    """Our draft model (cubebot.draftmodel). Needs torch + a trained model_full.pt."""
    from cubebot.draftmodel.bot import factory

    return factory(cube, rng)


def _ours_sheet_factory(cube: Cube, rng: random.Random) -> Bot:
    """Our sheet-conditioned model (guide-driven drafting) with the cube's sheet."""
    from cubebot.draftmodel.sheet_bot import factory

    return factory(cube, rng)


def _ours_needs_factory(cube: Cube, rng: random.Random) -> Bot:
    """Our draft model plus the need-aware pick bonus (cubebot.needs)."""
    from cubebot.draftmodel.needs_bot import factory

    return factory(cube, rng)


def _ours_running_factory(cube: Cube, rng: random.Random) -> Bot:
    """ours_needs plus the running-deck value (cubebot.running)."""
    from cubebot.draftmodel.needs_bot import running_factory

    return running_factory(cube, rng)


BOTS: dict[str, Callable[[Cube, random.Random], Bot]] = {
    "ours": _ours_factory,
    "ours_needs": _ours_needs_factory,
    "ours_running": _ours_running_factory,
    "ours_sheet": _ours_sheet_factory,
    "cubecobra": _cubecobra_factory,
    "heuristic": lambda cube, rng: HeuristicBot(),
    "random": lambda cube, rng: RandomBot(),
}


def make_bot(name: str, cube: Cube, rng: random.Random) -> Bot:
    if name not in BOTS:
        raise KeyError(f"unknown bot {name!r}; known: {', '.join(BOTS)}")
    return BOTS[name](cube, rng)
