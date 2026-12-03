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
