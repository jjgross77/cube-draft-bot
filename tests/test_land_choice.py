"""Builder land choice from Jonathan's batch_005 notes: no off-color downside duals, play utility lands."""
from cubebot import deckfeatures as dfx

CASES = [  # name, text, produces, deck colors, utility?
    ("Stomping Ground", "({T}: Add {R} or {G}.)\nAs Stomping Ground enters, you may pay 2 life. If you don't, it enters tapped.", "RG", "G", False),
    ("Wasteland", "{T}: Add {C}.\n{T}, Sacrifice Wasteland: Destroy target nonbasic land.", "", "G", True),
    ("Restless Cottage", "This land enters tapped.\n{T}: Add {B} or {G}.\n{2}{B}{G}: This land becomes a 4/4 Horror creature until end of turn.", "BG", "UB", False),
    ("Restless Cottage", "This land enters tapped.\n{T}: Add {B} or {G}.\n{2}{B}{G}: This land becomes a 4/4 Horror creature until end of turn.", "BG", "BG", True),
    ("Copperline Gorge", "Copperline Gorge enters tapped unless you control two or fewer other lands.\n{T}: Add {R} or {G}.", "RG", "R", False),
    ("Library of Alexandria", "{T}: Add {C}.\n{T}: Draw a card. Activate only if you have exactly seven cards in hand.", "", "U", True),
    ("Bayou", "({T}: Add {B} or {G}.)", "BG", "B", False),
    ("Bleachbone Verge", "{T}: Add {B}.\n{T}: Add {W}. Activate only if you control a Plains or a Swamp.", "BW", "B", False),
]


def test_land_utility():
    for name, text, prod, dc, want in CASES:
        f = dfx.CardFacts(name, ["Land"], 0, text=text, produces=prod)
        assert dfx.land_utility(f, dc) == want, name


def test_cheats_need_targets():
    from collections import Counter
    from types import SimpleNamespace

    import numpy as np

    from cubebot.evaluators import cohesion
    from cubebot.evaluators.builder import _fix_cheats

    C = dfx.CardFacts
    facts = {"Show and Tell": C("Show and Tell", ["Sorcery"], 3, {"U": 1}),
             "Griselbrand": C("Griselbrand", ["Creature"], 8, {"B": 4}, power=7),
             "Tinker": C("Tinker", ["Sorcery"], 3, {"U": 1}),
             "Channel": C("Channel", ["Sorcery"], 2, {"G": 2}),
             "Walking Ballista": C("Walking Ballista", ["Artifact", "Creature"], 0, cost="{X}{X}"),
             **{f"x{i}": C(f"x{i}", ["Creature"], 2, {"U": 1}, power=2) for i in range(5)}}
    assert cohesion.unsupported_cheats(Counter(["Show and Tell", "x1"]), facts) == ["Show and Tell"]
    assert cohesion.unsupported_cheats(Counter(["Show and Tell", "Griselbrand"]), facts) == []
    assert cohesion.unsupported_cheats(Counter(["Channel", "Walking Ballista"]), facts) == []
    ctx = SimpleNamespace(facts=facts)
    vals = {"x0": 1, "x1": .9, "x2": .1, "Show and Tell": .8, "Tinker": .8, "Griselbrand": .5, "x3": .4}
    notes = []
    out = _fix_cheats(["Show and Tell", "x0", "x1", "x2"], ["Griselbrand", "x3"], vals, ctx, notes)
    assert "Griselbrand" in out and "x2" not in out  # target in for the weakest card
    out = _fix_cheats(["Tinker", "x0", "x1"], ["x3"], vals, ctx, [])
    assert "Tinker" not in out and "x3" in out  # no artifact target anywhere: cut it


def test_chosen_color_land_is_a_source():
    f = dfx.CardFacts("Multiversal Passage", ["Land"], 0, text="As this land enters, choose a basic land type. Then you may pay "
                      "2 life. If you don't, it enters tapped.\nThis land is the chosen type.")
    assert dfx.mana_sources(f, "UR") == {"U": 1.0, "R": 1.0}
    assert not dfx.land_utility(f, "UR")


def _ctx(spells):
    from types import SimpleNamespace

    C = dfx.CardFacts
    facts = {n: C(n, ["Land"], 0, text=t) for n, t in LANDS.items()}
    facts.update(spells)
    return SimpleNamespace(facts=facts, lane_profile={}, lane_names=["reanimate / recursion: x"], roles={})


LANDS = {
    "Dark Depths": "Dark Depths enters with ten ice counters on it.\n{3}: Remove an ice counter from Dark Depths.",
    "Thespian's Stage": "{T}: Add {C}.\n{2}, {T}: This land becomes a copy of target land, except it has this ability.",
    "Mishra's Workshop": "{T}: Add {C}{C}{C}. Spend this mana only to cast artifact spells.",
    "Bazaar of Baghdad": "{T}: Draw two cards, then discard three cards.",
    "Ancient Tomb": "{T}: Add {C}{C}. This land deals 2 damage to you.",
    "Wasteland": "{T}: Add {C}.\n{T}, Sacrifice Wasteland: Destroy target nonbasic land.",
}


def _spells(n_art=0, n_other=10, extra=()):
    C = dfx.CardFacts
    out = {f"a{i}": C(f"a{i}", ["Artifact"], 2) for i in range(n_art)}
    out.update({f"s{i}": C(f"s{i}", ["Creature"], 2, {"U": 1}, power=2) for i in range(n_other)})
    for n, types, text in extra:
        out[n] = C(n, types, 3, {"B": 1}, text=text)
    return out


def test_utility_land_gates():
    from cubebot.evaluators.builder import utility_land_groups, utility_land_ok

    plain = _spells()
    ctx = _ctx(plain)
    chosen = list(plain)
    assert utility_land_ok("Wasteland", chosen, ctx)
    for n in ("Mishra's Workshop", "Bazaar of Baghdad", "Ancient Tomb", "Dark Depths", "Thespian's Stage"):
        assert not utility_land_ok(n, chosen, ctx), n
    arts = _spells(n_art=6)
    assert utility_land_ok("Mishra's Workshop", list(arts), _ctx(arts))
    assert utility_land_ok("Ancient Tomb", list(arts), _ctx(arts))
    few = _spells(n_art=4)
    assert not utility_land_ok("Mishra's Workshop", list(few), _ctx(few))
    assert not utility_land_ok("Ancient Tomb", list(few), _ctx(few))
    grave = _spells(extra=[("Reanimate", ["Sorcery"], "Put target creature card from a graveyard onto the battlefield."),
                           ("Deep Analysis", ["Sorcery"], "Draw two cards.\nFlashback-{1}{U}, Pay 3 life."),
                           ("Ghoulcaller", ["Creature"], "Return target creature card from your graveyard to your hand.")])
    assert utility_land_ok("Bazaar of Baghdad", list(grave), _ctx(grave))
    # Depths + Stage only as a pair; Depths alone with Vampire Hexmage
    groups = utility_land_groups(["Dark Depths", "Thespian's Stage", "Wasteland"], chosen, {"Wasteland": 1.0}, ctx)
    assert ["Dark Depths", "Thespian's Stage"] in groups and ["Dark Depths"] not in groups and ["Thespian's Stage"] not in groups
    hex_ = {**plain, "Vampire Hexmage": dfx.CardFacts("Vampire Hexmage", ["Creature"], 2, {"B": 2}, power=2)}
    assert utility_land_ok("Dark Depths", list(hex_), _ctx(hex_))


def test_utility_land_keeps_source_targets():
    """A utility land takes a basic only if the colored-source targets are still met."""
    import numpy as np

    from cubebot.evaluators.builder import build

    C = dfx.CardFacts
    # 23 blue spells with UU costs: needs 14+ blue sources out of 17 lands
    spells = {f"u{i}": C(f"u{i}", ["Creature"], 2, {"U": 2}, power=2, cost="{U}{U}") for i in range(23)}
    ctx = _ctx(spells)
    ctx.facts["Island"] = C("Island", ["Land"], 0, produces="U")
    ctx.lane_profile = {n: np.ones(1) for n in spells}
    ctx.lane_class, ctx.enabler_target, ctx.roles = {}, {}, {}
    ctx.power = lambda n: 0.55
    vals = {n: 1.0 for n in spells} | {"Wasteland": 5.0}
    b = build(list(spells) + ["Wasteland"], vals, ctx)
    assert sum(b.basics.values()) + len(b.lands) == 17
    assert "Wasteland" in b.lands  # 16 Islands still meet the 14-source target
    # two colors with UU and RR costs can't both reach 14 sources: no basic to spare
    tight = {f"u{i}": C(f"u{i}", ["Creature"], 2, {"U": 2}, power=2, cost="{U}{U}") for i in range(12)}
    tight |= {f"r{i}": C(f"r{i}", ["Creature"], 2, {"R": 2}, power=2, cost="{R}{R}") for i in range(11)}
    ctx.facts.update(tight)
    ctx.facts["Mountain"] = C("Mountain", ["Land"], 0, produces="R")
    ctx.lane_profile = {n: np.ones(1) for n in tight}
    b = build(list(tight) + ["Wasteland"], vals | {n: 1.0 for n in tight}, ctx)
    assert b.colors == "UR" and b.shortfall > 0
    assert "Wasteland" not in b.lands


def test_cut_cheat_does_not_come_back_and_targets_are_kept():
    from types import SimpleNamespace

    from cubebot.evaluators.builder import _bench, _fix_cheats

    C = dfx.CardFacts
    facts = {"Tinker": C("Tinker", ["Sorcery"], 3, {"U": 1}),
             "Natural Order": C("Natural Order", ["Sorcery"], 4, {"G": 2}),
             "Channel": C("Channel", ["Sorcery"], 2, {"G": 2}),
             "Craterhoof Behemoth": C("Craterhoof Behemoth", ["Creature"], 8, {"G": 3}, power=5),
             "Ulamog": C("Ulamog", ["Creature"], 10, {}, power=10),
             **{f"x{i}": C(f"x{i}", ["Creature"], 2, {"G": 1}, power=2) for i in range(4)}}
    # a cut Tinker is not offered again for an extra spell slot
    assert "Tinker" not in _bench(["Tinker", "x3"], ["x0", "x1"], facts)
    # Channel's target swap doesn't drop Natural Order's target
    vals = {"Craterhoof Behemoth": 0.0, "x0": 1, "x1": 1, "x2": 0.5, "Ulamog": 0.1, "Natural Order": 1, "Channel": 1}
    out = _fix_cheats(["Natural Order", "Channel", "x0", "x1", "x2"], ["Craterhoof Behemoth", "Ulamog"], vals,
                      SimpleNamespace(facts=facts), [])
    assert {"Craterhoof Behemoth", "Ulamog", "Natural Order", "Channel"} <= set(out)
    # nothing on the bench: the cheat is cut (a land takes its place)
    out = _fix_cheats(["Tinker", "x0", "x1"], [], vals, SimpleNamespace(facts=facts), [])
    assert "Tinker" not in out


def test_land_count_by_curve_and_cheap_mana():
    from cubebot.evaluators.builder import land_count

    C = dfx.CardFacts
    two = [C(f"t{i}", ["Creature"], 2, {"R": 1}, cost="{1}{R}") for i in range(23)]
    three = [C(f"h{i}", ["Creature"], 3, {"R": 1}, cost="{2}{R}") for i in range(23)]
    four = [C(f"f{i}", ["Creature"], 4, {"R": 1}, cost="{3}{R}") for i in range(23)]
    crypt = C("Mana Crypt", ["Artifact"], 0, text="{T}: Add {C}{C}.", cost="{0}")
    elf = C("Llanowar Elves", ["Creature"], 1, {"G": 1}, produces="G", text="{T}: Add {G}.", cost="{G}")
    assert land_count(three, "R") == 16                       # the default
    assert land_count(two[:21] + [crypt, elf], "RG") == 15    # low curve + fast mana (Crypt counts double)
    assert land_count(three[:20] + [elf, elf, elf, elf, elf], "RG") == 15   # lots of cheap mana
    assert land_count(four, "R") == 18                        # top-heavy, no cheap mana
    assert land_count(three[:16] + four[:7], "R") == 17       # mean 3.3, no cheap mana


def test_build_uses_land_count_and_stays_40():
    import numpy as np

    from cubebot.evaluators.builder import build

    C = dfx.CardFacts
    spells = {f"r{i}": C(f"r{i}", ["Creature"], 1 if i < 12 else 2, {"R": 1}, power=2, cost="{R}" if i < 12 else "{1}{R}")
              for i in range(30)}
    spells["Mana Crypt"] = C("Mana Crypt", ["Artifact"], 0, text="{T}: Add {C}{C}.", cost="{0}")
    spells["Sol Ring"] = C("Sol Ring", ["Artifact"], 1, text="{T}: Add {C}{C}.", cost="{1}")
    ctx = _ctx(spells)
    ctx.facts["Mountain"] = C("Mountain", ["Land"], 0, produces="R")
    ctx.lane_profile = {n: np.ones(1) for n in spells}
    ctx.lane_class, ctx.enabler_target, ctx.roles = {}, {}, {}
    ctx.power = lambda n: 0.55
    b = build(list(spells), {n: 1.0 for n in spells} | {"Mana Crypt": 3.0, "Sol Ring": 3.0}, ctx)
    assert len(b.spells) + len(b.lands) + sum(b.basics.values()) == 40
    assert len(b.lands) + sum(b.basics.values()) == 15 and len(b.spells) == 25


def test_surveil_dual_is_not_utility():
    f = dfx.CardFacts("Hedge Maze", ["Land"], 0, produces="GU",
                      text="({T}: Add {G} or {U}.)\nHedge Maze enters tapped.\nWhen Hedge Maze enters, surveil 1.")
    assert not dfx.land_utility(f, "UB")


def test_wasteland_can_take_a_spell_slot():
    """Jonathan: Wasteland is disruption and can take a spell's place (Strip Mine even more so)."""
    import numpy as np

    from cubebot.evaluators.builder import build

    C = dfx.CardFacts
    tight = {f"u{i}": C(f"u{i}", ["Creature"], 2, {"U": 2}, power=2, cost="{U}{U}") for i in range(14)}
    tight |= {f"r{i}": C(f"r{i}", ["Creature"], 2, {"R": 2}, power=2, cost="{R}{R}") for i in range(14)}
    ctx = _ctx(tight)
    ctx.facts["Island"] = C("Island", ["Land"], 0, produces="U")
    ctx.facts["Mountain"] = C("Mountain", ["Land"], 0, produces="R")
    ctx.lane_profile = {n: np.ones(1) for n in tight}
    ctx.lane_class, ctx.enabler_target, ctx.roles = {}, {}, {}
    ctx.power = lambda n: 0.55
    vals = {n: 1.0 + i / 100 for i, n in enumerate(tight)}
    without = build(list(tight), vals, ctx)
    b = build(list(tight) + ["Wasteland"], vals | {"Wasteland": 0.9}, ctx)
    assert "Wasteland" in b.lands and b.basics == without.basics  # no basic lost: colors still stretched
    assert len(b.spells) == len(without.spells) - 1
    assert len(b.spells) + len(b.lands) + sum(b.basics.values()) == 40
    weak = build(list(tight) + ["Wasteland"], vals | {"Wasteland": 0.2}, ctx)
    assert "Wasteland" not in weak.lands
