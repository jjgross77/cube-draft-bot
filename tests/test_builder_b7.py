"""Deckbuilding rules from Jonathan's batch_007 notes: best cheat target, Flash, Emrakul, new support rules,
midrange traps, curve holes, tapped duals, off-color cheat targets in the mana report."""
from collections import Counter
from types import SimpleNamespace

import numpy as np

from cubebot import deckfeatures as dfx
from cubebot.deckfeatures import CardFacts
from cubebot.evaluators import builder as B
from cubebot.evaluators import cohesion, support

EMRAKUL_TEXT = ("When you cast this spell, take an extra turn after this one.\nFlying, annihilator 6\n"
                "When Emrakul, the Aeons Torn is put into a graveyard from anywhere, its owner shuffles their graveyard "
                "into their library.")
WURM_TEXT = ("Trample\nWhen Worldspine Wurm dies, create three 5/5 green Wurm creature tokens with trample.\n"
             "When Worldspine Wurm is put into a graveyard from anywhere, shuffle it into its owner's library.")


def _f(name, types=("Creature",), cmc=2, pips=None, **kw):
    return CardFacts(name, list(types), cmc, {"U": 1} if pips is None else pips, **kw)


def _ctx(facts, lane="midrange: x", cls="good-stuff"):
    return SimpleNamespace(facts=facts, lane_profile={n: np.array([1.0]) for n in facts}, lane_class={1: cls},
                           roles={}, lane_names=[lane], enabler_target={})


ATRAXA = _f("Atraxa, Grand Unifier", cmc=7, pips={"G": 1, "W": 1, "U": 1, "B": 1}, cost="{3}{G}{W}{U}{B}", power=7)
EMRAKUL = _f("Emrakul, the Aeons Torn", cmc=15, pips={}, cost="{15}", power=15, text=EMRAKUL_TEXT)
WURM = _f("Worldspine Wurm", cmc=11, pips={"G": 3}, cost="{8}{G}{G}{G}", power=15, text=WURM_TEXT)


def test_flash_is_a_cheat_and_emrakul_is_not_its_target():
    facts = {"Flash": _f("Flash", ["Instant"], 2), "Emrakul, the Aeons Torn": EMRAKUL, "Worldspine Wurm": WURM,
             "Atraxa, Grand Unifier": ATRAXA}
    assert cohesion.CHEATS["Flash"] == "flash"
    assert cohesion.unsupported_cheats(Counter({"Flash": 1, "Emrakul, the Aeons Torn": 1}), facts) == ["Flash"]
    assert cohesion.unsupported_cheats(Counter({"Flash": 1, "Worldspine Wurm": 1}), facts) == []  # dies trigger
    assert cohesion.unsupported_cheats(Counter({"Flash": 1, "Atraxa, Grand Unifier": 1}), facts) == []


def test_emrakul_is_no_reanimation_target_and_needs_a_cheat():
    facts = {"Emrakul, the Aeons Torn": EMRAKUL, "Necromancy": _f("Necromancy", ["Enchantment"], 3, {"B": 1}),
             "Sneak Attack": _f("Sneak Attack", ["Enchantment"], 4, {"R": 1}), "Entomb": _f("Entomb", ["Instant"], 1, {"B": 1})}
    assert cohesion.shuffles_away(EMRAKUL)
    assert cohesion.reanimation(Counter({"Emrakul, the Aeons Torn": 1}), facts)["targets"] == 0
    assert cohesion.unsupported_cheats(Counter({"Entomb": 1, "Emrakul, the Aeons Torn": 1}), facts) == ["Entomb"]
    assert support.rule_for(EMRAKUL).id == "cheat_only"
    assert support.unsupported(Counter({"Emrakul, the Aeons Torn": 1, "Necromancy": 1}), facts) == ["Emrakul, the Aeons Torn"]
    assert support.unsupported(Counter({"Emrakul, the Aeons Torn": 1, "Sneak Attack": 1}), facts) == []


def test_offcolor_cheat_target_is_left_out_of_the_mana_report():
    facts = {"Natural Order": _f("Natural Order", ["Sorcery"], 4, {"G": 1}, cost="{2}{G}{G}"),
             "Atraxa, Grand Unifier": ATRAXA, "Bear": _f("Bear", cmc=2, pips={"G": 1}, cost="{1}{G}"),
             "Wiz": _f("Wiz", cmc=2, pips={"U": 1}, cost="{1}{U}")}
    deck = {"Natural Order": 1, "Atraxa, Grand Unifier": 1, "Bear": 10, "Wiz": 10, "Forest": 9, "Island": 8}
    rep = dfx.mana_report(deck, facts)
    assert rep.colors == "UG"
    without_cheat = dfx.mana_report({**{k: v for k, v in deck.items() if k != "Natural Order"}, "Bear": 11}, facts)
    assert without_cheat.colors == "WUBG" and without_cheat.shortfall > rep.shortfall


def test_best_target_replaces_the_weak_one():
    facts = {"Natural Order": _f("Natural Order", ["Sorcery"], 4, {"G": 1}), "Atraxa, Grand Unifier": ATRAXA,
             "Weak Fatty": _f("Weak Fatty", cmc=6, pips={"G": 1}, power=6)}
    facts.update({f"c{i}": _f(f"c{i}", pips={"G": 1}) for i in range(5)})
    vals = {"Natural Order": 1.0, "Atraxa, Grand Unifier": 0.7, "Weak Fatty": -0.2, **{f"c{i}": 0.5 + i / 10 for i in range(5)}}
    notes = []
    chosen = ["Natural Order", "Weak Fatty"] + [f"c{i}" for i in range(5)]
    out = B._best_targets(chosen, ["Atraxa, Grand Unifier"], vals, _ctx(facts), notes)
    assert "Atraxa, Grand Unifier" in out and "Weak Fatty" not in out and "best target" in notes[0]
    # no swap when the pool target isn't clearly better
    vals["Atraxa, Grand Unifier"] = -0.1
    assert B._best_targets(chosen, ["Atraxa, Grand Unifier"], vals, _ctx(facts), []) == chosen


def test_fix_cheats_finds_offcolor_targets():
    facts = {"Flash": _f("Flash", ["Instant"], 2), "Atraxa, Grand Unifier": ATRAXA, "x": _f("x"), "y": _f("y")}
    notes = []
    out = B._fix_cheats(["Flash", "x", "y"], [], {"Flash": 2, "x": 1, "y": 0.5, "Atraxa, Grand Unifier": 0.7},
                        _ctx(facts), notes, ["Atraxa, Grand Unifier"])
    assert "Atraxa, Grand Unifier" in out and "Flash" in out and "y" not in out


def test_batch_007_support_rules():
    def unsup(deck, facts):
        return set(support.unsupported(Counter(deck), facts))

    facts = {n: _f(n, ["Artifact"], 0, {}) for n in ("Lion's Eye Diamond", "Zuran Orb", "Witch's Oven")}
    facts.update({"Echo of Eons": _f("Echo of Eons", ["Sorcery"], 6, {"U": 1}),
                  "Vampiric Tutor": _f("Vampiric Tutor", ["Instant"], 1, {"B": 1}),
                  "Spellseeker": _f("Spellseeker", cmc=3), "Thassa's Oracle": _f("Thassa's Oracle", cmc=2),
                  "Stoneforge Mystic": _f("Stoneforge Mystic", pips={"W": 1}),
                  "Cori-Steel Cutter": _f("Cori-Steel Cutter", ["Artifact"], 2, {"R": 1}, text="Equipped creature gets +1/+1."),
                  "Batterskull": _f("Batterskull", ["Artifact"], 5, {}, text="Living weapon\nEquip {5}"),
                  "Vampire Hexmage": _f("Vampire Hexmage", pips={"B": 2}), "Dark Depths": _f("Dark Depths", ["Land"], 0, {}),
                  "Upheaval": _f("Upheaval", ["Sorcery"], 6, {"U": 2}), "Kappa Cannoneer": _f("Kappa Cannoneer", cmc=6),
                  "Barrowgoyf": _f("Barrowgoyf", cmc=3, pips={"B": 1}), "Umezawa's Jitte": _f("Umezawa's Jitte", ["Artifact"], 2, {}),
                  "Tendrils of Agony": _f("Tendrils of Agony", ["Sorcery"], 4, {"B": 2}, text="Storm"),
                  "Brain Freeze": _f("Brain Freeze", ["Instant"], 2, {"U": 1}, text="Storm"),
                  "Doomsday": _f("Doomsday", ["Instant"], 3, {"B": 3}), "Reanimate": _f("Reanimate", ["Sorcery"], 1, {"B": 1}),
                  "Crucible of Worlds": _f("Crucible of Worlds", ["Artifact"], 3, {}),
                  "Exploration": _f("Exploration", ["Enchantment"], 1, {"G": 1})})
    facts.update({f"rock{i}": _f(f"rock{i}", ["Artifact"], 1, {}, produces="C") for i in range(4)})
    facts.update({f"bear{i}": _f(f"bear{i}") for i in range(12)})
    facts.update({f"food{i}": _f(f"food{i}", text="When this creature dies, create a Food token.") for i in range(3)})
    # LED: a burst-mana payoff, not draw-sevens (Jonathan's correction)
    facts["Wheel of Fortune"] = _f("Wheel of Fortune", ["Sorcery"], 3, {"R": 1},
                                   text="Each player discards their hand, then draws seven cards.")
    # graded: draw-sevens alone make LED a marginal playable (partial support), not a blank
    led_wheel = Counter(["Lion's Eye Diamond", "Wheel of Fortune", "Echo of Eons"])
    assert unsup(led_wheel, facts) == {"Echo of Eons"}
    assert support.partially_supported(led_wheel, facts) == ["Lion's Eye Diamond"]
    assert unsup(["Lion's Eye Diamond", "bear0"], facts) == {"Lion's Eye Diamond"}
    facts["Yawgmoth's Will"] = _f("Yawgmoth's Will", ["Sorcery"], 3, {"B": 1})
    facts["Narset, Parter of Veils"] = _f("Narset, Parter of Veils", ["Planeswalker"], 3, {"U": 1})
    facts["Megrim"] = _f("Megrim", ["Enchantment"], 3, {"B": 1})
    # support has to reach a win: an engine without a storm finisher, or a refill alone, isn't enough
    assert unsup(["Lion's Eye Diamond", "Echo of Eons", "Yawgmoth's Will"], facts) >= {"Echo of Eons"}
    assert "Lion's Eye Diamond" not in unsup(["Lion's Eye Diamond", "Tendrils of Agony"], facts)
    facts["Underworld Breach"] = _f("Underworld Breach", ["Enchantment"], 2, {"R": 1})
    assert support.support_count(support.rule_for(facts["Lion's Eye Diamond"]), Counter(["Underworld Breach", "Brain Freeze"]), facts, "x") == 2
    assert unsup(["Lion's Eye Diamond", "Underworld Breach"], facts) == set()  # Breach + LED loop: full support
    assert unsup(["Echo of Eons", "Narset, Parter of Veils"], facts) >= {"Echo of Eons"}
    assert "Echo of Eons" not in unsup(["Echo of Eons", "Narset, Parter of Veils", "Megrim"], facts)
    assert support.rule_for(facts["Lion's Eye Diamond"]).id == "led"
    # tutors: Vampiric needs two combo pieces, Spellseeker a high-value cheap spell (Vampiric Tutor is one)
    assert unsup(["Vampiric Tutor", "Spellseeker", "bear0"], facts) == {"Vampiric Tutor"}
    assert unsup(["Vampiric Tutor", "Doomsday", "Reanimate"], facts) == set()
    assert unsup(["Spellseeker", "bear0"], facts) == {"Spellseeker"}
    bad = ["Lion's Eye Diamond", "Echo of Eons", "Thassa's Oracle", "Stoneforge Mystic",
           "Vampire Hexmage", "Upheaval", "Kappa Cannoneer", "Barrowgoyf", "Umezawa's Jitte", "Zuran Orb", "Witch's Oven"]
    assert unsup(bad + ["Cori-Steel Cutter"], facts) == set(bad)
    good = bad + ["Tendrils of Agony", "Brain Freeze", "Doomsday", "Reanimate", "Batterskull", "Dark Depths",
                  "Crucible of Worlds", "Exploration"] + [f"rock{i}" for i in range(4)] + [f"bear{i}" for i in range(12)] \
        + [f"food{i}" for i in range(3)]
    # Kappa: 4 rocks + Zuran, LED, Oven, Jitte, Batterskull, Crucible are artifacts
    assert unsup(good, facts) == set()


def test_midrange_traps_only_in_ramp_or_combo_decks():
    facts = {"Questing Beast": _f("Questing Beast", cmc=4, pips={"G": 2}, text="Vigilance, deathtouch, haste"),
             "Icetill Explorer": _f("Icetill Explorer", cmc=4, pips={"G": 2}, text="You may play an additional land on each of your turns."),
             "Natural Order": _f("Natural Order", ["Sorcery"], 4, {"G": 1}), "Elf": _f("Elf", cmc=1, pips={"G": 1}, produces="G")}
    cands = list(facts)
    assert B.midrange_traps(["Elf"], _ctx(facts), cands) == []
    assert B.midrange_traps(["Elf"], _ctx(facts, lane="ramp / mana-dork: x"), cands) == ["Questing Beast"]
    assert B.midrange_traps(["Natural Order", "Elf"], _ctx(facts), cands) == ["Questing Beast"]


def test_curve_hole_takes_a_close_three_drop():
    facts = {f"two{i}": _f(f"two{i}", cmc=2) for i in range(10)}
    facts.update({f"four{i}": _f(f"four{i}", cmc=4) for i in range(3)})
    facts.update({"three": _f("three", cmc=3), "bad_three": _f("bad_three", cmc=3)})
    vals = {**{f"two{i}": 1.0 + i / 10 for i in range(10)}, **{f"four{i}": 1.0 for i in range(3)}, "three": 0.6, "bad_three": -2}
    chosen = [f"two{i}" for i in range(10)] + [f"four{i}" for i in range(3)]
    notes = []
    out = B._fill_curve_holes(chosen, ["three", "bad_three"], vals, _ctx(facts), [], notes)
    assert "three" in out and "two0" not in out and "3-drop" in notes[0]
    vals["three"] = -1.0  # too weak: keep the hole
    assert B._fill_curve_holes(chosen, ["three"], vals, _ctx(facts), [], []) == chosen


def test_tapped_dual_for_a_hybrid_only_color_is_skipped():
    archive = CardFacts("Meticulous Archive", ["Land"], 0, {}, produces="WU",
                        text="({T}: Add {W} or {U}.)\nThis land enters tapped.\nWhen this land enters, surveil 1.")
    shock = CardFacts("Hallowed Fountain", ["Land"], 0, {}, produces="WU",
                      text="({T}: Add {W} or {U}.)\nAs this land enters, you may pay 2 life. If you don't, it enters tapped.")
    assert B.enters_tapped(archive) and not B.enters_tapped(shock)
