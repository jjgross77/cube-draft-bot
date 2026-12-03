"""Needs-support rules, landcyclers as partial lands, mana stretching and the top-end trim (batch_006 notes)."""
from collections import Counter
from types import SimpleNamespace

import numpy as np

from cubebot.deckfeatures import CardFacts
from cubebot.evaluators import builder as B
from cubebot.evaluators import support


def _f(name, types=("Creature",), cmc=2, pips=None, **kw):
    return CardFacts(name, list(types), cmc, pips or {"U": 1}, **kw)


def test_karn_needs_artifacts():
    facts = {"Karn, the Great Creator": _f("Karn, the Great Creator", ["Planeswalker"], 4, {}, text="")}
    facts.update({f"a{i}": _f(f"a{i}", ["Artifact"], 1, {}) for i in range(6)})
    deck = Counter({"Karn, the Great Creator": 1, "a0": 1, "a1": 1})
    assert support.unsupported(deck, facts) == ["Karn, the Great Creator"]
    deck.update({f"a{i}": 1 for i in range(2, 6)})
    assert support.unsupported(deck, facts) == []
    assert "artifacts" in support.describe("Karn, the Great Creator", facts)


def test_text_rules_cover_unnamed_cards():
    narset_like = _f("Lock Piece", ["Enchantment"], 3, text="Each opponent can't draw more than one card each turn.")
    wheel = _f("Wheel", ["Sorcery"], 3, {"R": 1}, text="Each player discards their hand, then draws seven cards.")
    facts = {"Lock Piece": narset_like, "Wheel": wheel}
    assert support.rule_for(narset_like).id == "draw7"
    assert support.unsupported(Counter({"Lock Piece": 1}), facts) == ["Lock Piece"]
    assert support.unsupported(Counter({"Lock Piece": 1, "Wheel": 1}), facts) == []


def test_gsz_counts_green_creatures_and_deathrite_counts_fetches():
    facts = {"Green Sun's Zenith": _f("Green Sun's Zenith", ["Sorcery"], 1, {"G": 1}),
             "Deathrite Shaman": _f("Deathrite Shaman", ["Creature"], 1, {"B": 1}),
             "Fetch": CardFacts("Fetch", ["Land"], 0, {},
                                text="{T}, Pay 1 life, Sacrifice Fetch: Search your library for a Swamp or Forest card.")}
    facts.update({f"g{i}": _f(f"g{i}", pips={"G": 1}) for i in range(3)})
    deck = Counter({"Green Sun's Zenith": 1, "Deathrite Shaman": 1, "g0": 1, "Fetch": 2})
    assert set(support.unsupported(deck, facts)) == {"Green Sun's Zenith", "Deathrite Shaman"}
    deck.update({"g1": 1, "g2": 1, "Fetch": 1})
    assert support.unsupported(deck, facts) == []


def test_landcyclers_count_as_partial_lands():
    from cubebot import deckfeatures as dfx

    cyc = _f("Cycler", ["Creature"], 6, {"G": 1}, text="Forestcycling {2}")
    plain = _f("Plain", ["Creature"], 6, {"G": 1}, text="Trample")
    assert dfx.is_landcycler(cyc) and cyc.land_share == dfx.LANDCYCLE_SHARE
    assert plain.land_share == 0


def test_stretched_double_pips_and_one_drop_dorks():
    facts = {"TNN": _f("TNN", cmc=3, pips={"U": 2}, cost="{1}{U}{U}"),
             "Bolt": _f("Bolt", ["Instant"], 1, {"R": 1}, cost="{R}"),
             "Birds": _f("Birds", cmc=1, pips={"G": 1}, cost="{G}", produces="WUBRG", text="{T}: Add one mana of any color."),
             "Hybrid": _f("Hybrid", cmc=2, pips={"B": 1, "R": 1}, cost="{B/R}{B/R}")}
    out = B.stretched(list(facts), {"U": 6, "R": 9, "G": 6, "B": 8}, facts)
    assert "TNN" in out and "Birds" in out and "Bolt" not in out
    assert B.stretched(["TNN", "Birds"], {"U": 12, "G": 10}, facts) == []


def _ctx(facts):
    names = list(facts)
    return SimpleNamespace(facts=facts, lane_profile={n: np.array([1.0]) for n in names}, lane_class={1: "good-stuff"},
                           roles={}, lane_names=["midrange: x"], enabler_target={})


def test_fix_support_swaps_unsupported_card_for_bench():
    facts = {"Karn, the Great Creator": _f("Karn, the Great Creator", ["Planeswalker"], 4, {}),
             "x": _f("x"), "y": _f("y"), "spare": _f("spare")}
    notes = []
    out = B._fix_support(["Karn, the Great Creator", "x", "y"], ["spare"], {"Karn, the Great Creator": 3, "spare": 0.1},
                         _ctx(facts), [], notes)
    assert "Karn, the Great Creator" not in out and "spare" in out and "artifacts" in notes[0]


def test_trim_top_end_swaps_weakest_big_card_for_close_cheap_one():
    facts = {f"big{i}": _f(f"big{i}", cmc=5) for i in range(9)}
    facts.update({"cheap": _f("cheap", cmc=2), "weak": _f("weak", cmc=2)})
    vals = {f"big{i}": 1.0 for i in range(9)}
    vals.update({"big0": 0.5, "cheap": 0.4, "weak": -2})
    notes = []
    out = B._trim_top_end([f"big{i}" for i in range(9)], ["cheap", "weak"], vals, _ctx(facts), notes)
    assert "cheap" in out and "big0" not in out and "weak" not in out
    assert notes and "curve" in notes[0]


def test_judge_flags_needs_support():
    from cubebot.judge import Judge

    j = Judge.__new__(Judge)
    facts = {"Narset, Parter of Veils": _f("Narset, Parter of Veils", ["Planeswalker"], 3)}
    j.ctx = SimpleNamespace(facts=facts)
    j.needs = {"targets": {}}
    j.ref = {}
    r = {"cls": "value", "counts": {}, "shortfall": 0, "reanimation": {"spells": 0, "targets": 0}, "plans": 1,
         "synergy": False, "finishers": 1, "colors": "U", "no_color_screw": 0,
         "needs_support": ["Narset, Parter of Veils"], "combo_plan": False, "plan_lanes": [], "interaction": 3, "threats": 8}
    j.reanimation_unsupported = lambda re_: False
    fl = j._flags({}, r, {"draw7_unsupported": False})
    assert any(f["id"] == "needs_support" and "draw-sevens" in f["text"] for f in fl)
