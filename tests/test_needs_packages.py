from types import SimpleNamespace

from cubebot.deckfeatures import CardFacts
from cubebot.needs import PACKAGE_PTS, Needs


def _needs(lane_name="reanimate / recursion: x", cls="synergy"):
    facts = {n: CardFacts(n, ["Creature"], 2, {"B": 1}, power=2) for n in ("e1", "e2", "p1", "x")}
    facts.update({"Animate Dead": CardFacts("Animate Dead", ["Enchantment"], 2, {"B": 1}),
                  "Reanimate": CardFacts("Reanimate", ["Sorcery"], 1, {"B": 1}),
                  "Griselbrand": CardFacts("Griselbrand", ["Creature"], 8, {"B": 4}, power=7)})
    n = Needs.__new__(Needs)
    n.ctx = SimpleNamespace(facts=facts, lane_class={1: cls}, lane_names=[lane_name],
                            roles={1: {"e1": "enabler", "e2": "enabler", "p1": "payoff"}})
    n.packages = True
    return n


def test_payoff_bonus_when_enablers_lack_a_payoff():
    n = _needs()
    b = n.package_bonus(["p1", "x", "e1"], ["e1", "e2"], 1)
    assert b[0] == PACKAGE_PTS and b[1] == 0 and b[2] == 0
    assert not n.package_bonus(["p1"], ["e1", "e2", "p1"], 1).any()          # package already complete


def test_reanimation_targets_only_after_two_spells():
    n = _needs()
    assert not n.package_bonus(["Griselbrand"], ["Animate Dead"], 1).any()  # one spell isn't a plan
    assert n.package_bonus(["Griselbrand", "x"], ["Animate Dead", "Reanimate"], 1)[0] == PACKAGE_PTS


def test_no_bonus_for_ramp_or_good_stuff_lanes():
    assert not _needs(lane_name="ramp / mana-rock: y").package_bonus(["p1"], ["e1", "e2"], 1).any()
    assert not _needs(cls="good-stuff").package_bonus(["p1"], ["e1", "e2"], 1).any()
