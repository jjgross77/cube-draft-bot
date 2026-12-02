from types import SimpleNamespace

import numpy as np

from cubebot.deckfeatures import CardFacts
from cubebot.evaluators.builder import _complete_packages


def _ctx():
    names = ["e1", "e2", "x1", "x2", "y1", "y2", "p1", "z"]
    facts = {n: CardFacts(n, ["Creature"], 2, {"B": 1}, power=2) for n in names}
    prof = {n: np.array([1.0, 0.0]) for n in ("e1", "e2", "x1", "x2", "p1")}
    prof.update({n: np.array([0.0, 1.0]) for n in ("y1", "y2", "z")})
    return SimpleNamespace(facts=facts, lane_profile=prof, lane_class={1: "synergy", 2: "good-stuff"},
                           roles={1: {"e1": "enabler", "e2": "enabler", "p1": "payoff"}},
                           lane_names=["graveyard / combo: x", "midrange: y"])


def test_builder_adds_missing_payoff_for_weakest_off_plan_card():
    ctx = _ctx()
    chosen = ["e1", "e2", "x1", "x2", "y1", "y2"]
    values = {"e1": 1, "e2": 1, "x1": 0.9, "x2": 0.8, "y1": 0.5, "y2": 0.1, "p1": 0.3, "z": 0.4}
    notes = []
    out = _complete_packages(chosen, ["z", "p1"], values, ctx, notes)
    assert "p1" in out and "y2" not in out and len(out) == len(chosen)
    assert notes and "payoff" in notes[0]


def test_builder_leaves_good_stuff_decks_alone():
    ctx = _ctx()
    ctx.lane_class = {1: "good-stuff", 2: "good-stuff"}
    chosen = ["e1", "e2", "x1", "x2", "y1", "y2"]
    assert _complete_packages(chosen, ["p1"], {n: 1 for n in chosen + ["p1"]}, ctx, []) == chosen
