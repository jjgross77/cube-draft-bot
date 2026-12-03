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
