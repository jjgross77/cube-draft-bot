import json
import random
from collections import Counter

import pytest

from cubebot.sim import bots, deckbuild
from cubebot.sim.cube import Card, Cube, from_cubecobra_json, from_names
from cubebot.sim.engine import run_draft
from cubebot.sim.server import lineup


def synthetic_cube(n=400, seed=1):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        cols = rng.choice([["W"], ["U"], ["B"], ["R"], ["G"], ["W", "U"], ["B", "R"], []])
        land = i % 20 == 0
        out.append(Card(name=f"Card {i}", type="Land" if land else rng.choice(["Creature", "Instant", "Sorcery"]),
                        cmc=0 if land else rng.randint(1, 6), colors=[] if land else cols,
                        produces=cols if land else [], elo=rng.gauss(1200, 80)))
    return Cube("t", "Test", out)


class Recorder:
    name = "recorder"

    def __init__(self):
        self.views = []

    def pick(self, view):
        self.views.append(view)
        return bots.Pick(0, info={"lane_beliefs": {"UR": 0.5}})


def test_draft_structure_and_passing():
    cube = synthetic_cube()
    rec = Recorder()
    log = run_draft(cube, [rec] + ["heuristic"] * 7, seed=5)
    assert len(log["picks"]) == 8 * 45
    # every card is picked exactly once, by exactly one seat
    assert len({(p["pack"], p["pick"], p["seat"]) for p in log["picks"]}) == 360
    picked = Counter(p["picked"] for p in log["picks"])
    assert sum(picked.values()) == 360 and max(picked.values()) == 1
    # pack sizes shrink 15 -> 1 within each pack
    assert [len(p["cards"]) for p in log["picks"] if p["seat"] == 0][:15] == list(range(15, 0, -1))
    by = {(p["pack"], p["pick"], p["seat"]): p for p in log["picks"]}
    # pack 1 passes left: what seat 0 saw at pick 2 is seat 7's pick-1 pack minus its pick
    p1 = by[(1, 1, 7)]
    rest = list(p1["cards"]); rest.remove(p1["picked"])
    assert by[(1, 2, 0)]["cards"] == rest
    # pack 2 passes right: seat 0 gets seat 1's pack
    p2 = by[(2, 1, 1)]
    rest = list(p2["cards"]); rest.remove(p2["picked"])
    assert by[(2, 2, 0)]["cards"] == rest
    # the view carries history, sizes and an rng
    v = rec.views[-1]
    assert (v.pack_no, v.pick_no, v.pack_size, v.packs) == (3, 15, 15, 3)
    assert len(v.history) == 44 and len(v.pool) == 44
    assert v.history[1].picked.name == v.pool[1].name and v.history[1].picked in v.history[1].cards
    assert len(v.history[0].cards) == 15
    assert log["picks"][0]["info"] == {"lane_beliefs": {"UR": 0.5}}
    # deterministic for a seed
    assert run_draft(cube, ["heuristic"] * 8, seed=9)["picks"] == run_draft(cube, ["heuristic"] * 8, seed=9)["picks"]


def test_decks_are_40_cards():
    log = run_draft(synthetic_cube(), ["heuristic"] * 8, seed=2)
    pools = Counter()
    for p in log["picks"]:
        pools[p["seat"]] += 1
    for d in log["decks"]:
        assert len(d["main"]) + sum(d["basics"].values()) == 40
        assert len(d["main"]) + len(d["side"]) == pools[d["seat"]]
        assert 1 <= len(d["colors"]) <= 3
    json.dumps(log)  # serializable


def test_heuristic_commits_to_colors():
    log = run_draft(synthetic_cube(), ["heuristic"] * 8, seed=3)
    cards = log["cards"]
    for d in log["decks"]:
        on = sum(1 for n in d["main"] if set(cards[n].get("colors", [])) <= set(d["colors"]))
        assert on >= 20


def test_deckbuild_basics_follow_pips():
    pool = [Card(f"u{i}", "Creature", 2, ["U"], elo=1300) for i in range(16)] + \
           [Card(f"r{i}", "Instant", 1, ["R"], elo=1250) for i in range(8)] + \
           [Card(f"g{i}", "Sorcery", 3, ["G"], elo=1100) for i in range(10)] + \
           [Card("Volcanic Island", "Land", 0, [], ["U", "R"], elo=1400)]
    d = deckbuild.build_deck(pool)
    assert d.colors == "UR"
    assert "Volcanic Island" in d.main
    assert d.basics["Island"] > d.basics["Mountain"]
    assert sum(d.basics.values()) == 16


def test_cube_cobra_bot_uses_model_and_falls_back():
    class FakeModel:
        def score_packs(self, pools, packs):
            return [[float(i) for i in packs[0]]]  # higher index = better

    idx = {"A": 1, "B": 5, "C": 3}
    bot = bots.CubeCobraBot(FakeModel(), lambda c: idx.get(c.name))
    pack = [Card("A"), Card("B"), Card("X"), Card("C")]
    view = bots.PickView(0, 8, 1, 1, 3, 15, "left", pack, [], [], Cube("t", "t", []), random.Random(0))
    p = bot.pick(view)
    assert p.index == 1 and p.scores["X"] == 0.0 and "X" in p.note and p.info == {"unknown_to_model": ["X"]}
    assert abs(sum(p.scores.values()) - 1) < 1e-3
    view.pack = [Card("Y"), Card("Z", colors=["U"], elo=1500)]
    assert bot.pick(view).index == 1  # heuristic fallback


def test_lineup():
    assert lineup("heuristic") == ["heuristic"] * 8
    assert lineup("heuristic+random")[:3] == ["heuristic", "random", "heuristic"]
    with pytest.raises(KeyError):
        lineup("nope")


def test_cube_loaders():
    cj = {"name": "LSV", "cards": {"mainboard": [
        {"details": {"name": "Lightning Bolt", "type": "Instant", "cmc": 1, "colors": ["R"], "elo": 1500,
                     "oracle_id": "o1", "image_normal": "http://img"}},
        {"details": {"name": "Volcanic Island", "type": "Land — Island Mountain", "cmc": 0, "colors": [],
                     "color_identity": ["U", "R"]}},
        {"colors": ["W"], "details": {"name": "Recolored", "type": "Creature", "cmc": 2, "colors": ["G"]}},
    ]}}
    c = from_cubecobra_json(cj, "lsv")
    bolt, volc, rec = c.cards
    assert bolt.colors == ["R"] and bolt.oracle_id == "o1" and bolt.image == "http://img"
    assert volc.is_land and volc.produces == ["U", "R"] and volc.colors == []
    assert rec.colors == ["W"]
    c2 = Cube.from_json(json.loads(json.dumps(c.to_json())))
    assert c2.cards[0] == bolt

    carddict = {"a": {"name": "Solitude", "oracle_id": "s", "type": "Creature", "cmc": 5, "colors": ["W"]},
                "b": {"name": "Yojimbo", "oracle_id": "s", "hasFlavorName": True, "colors": ["W"]}}
    cube, missing = from_names(["Solitude", "Mystery Card"], carddict, "arena", "Arena")
    assert cube.cards[0].oracle_id == "s" and missing == ["Mystery Card"]


def test_deckbuild_short_pool_splashes_instead_of_going_wide():
    pool = [Card(f"u{i}", "Creature", 2, ["U"], elo=1300) for i in range(11)] + \
           [Card(f"b{i}", "Instant", 1, ["B"], elo=1250) for i in range(8)] + \
           [Card(f"r{i}", "Sorcery", 3, ["R"], elo=1280) for i in range(4)] + \
           [Card(f"g{i}", "Sorcery", 3, ["G"], elo=1270) for i in range(4)] + \
           [Card(f"w{i}", "Sorcery", 3, ["W"], elo=1260) for i in range(4)]
    d = deckbuild.build_deck(pool)
    assert len(d.colors) <= 3
    assert len(d.main) + sum(d.basics.values()) == 40
