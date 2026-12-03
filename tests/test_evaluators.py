import random

import numpy as np
import pytest

from cubebot import deckfeatures as dfx
from cubebot.evaluators import builder as B
from cubebot.evaluators import goldfish as GF
from cubebot.evaluators.context import CardContext
from cubebot.evaluators.outcome import auc, deck_features, feature_names


def card(name, type_line, cost="", cmc=0, text="", power=None, produced=None):
    c = {"name": name, "type_line": type_line, "mana_cost": cost, "cmc": cmc, "oracle_text": text,
         "produced_mana": produced or []}
    if power is not None:
        c["power"] = str(power)
    return dfx.from_scryfall(name, c)


def make_facts():
    f = {}
    for i in range(12):
        f[f"Red {i}"] = card(f"Red {i}", "Creature — Goblin", "{R}" if i < 6 else "{1}{R}", 1 if i < 6 else 2, "", 2)
        f[f"Blue {i}"] = card(f"Blue {i}", "Instant", "{1}{U}", 2, "Counter target spell.")
        f[f"Green {i}"] = card(f"Green {i}", "Creature — Beast", "{2}{G}{G}", 4, "Trample", 5)
    f["Big Red"] = card("Big Red", "Creature — Dragon", "{4}{R}{R}", 6, "Flying", 6)
    f["Volcanic Island"] = card("Volcanic Island", "Land — Island Mountain", "", 0, "", produced=["U", "R"])
    f["Splashy"] = card("Splashy", "Sorcery", "{B}", 1, "Destroy target creature.")
    for b, col in dfx.BASIC_COLOR.items():
        f[b] = card(b, f"Basic Land — {b}", produced=[col])
    return f


def make_ctx(facts):
    names = [n for n in facts]
    return CardContext(facts=facts, lane_profile={n: np.ones(3, np.float32) / 3 for n in names},
                       lane_names=["a", "b", "c"], lane_class={1: "good-stuff", 2: "synergy", 3: "good-stuff"},
                       roles={}, enabler_target={}, gih={n: 0.55 for n in names}, model_power={}, default_power=0.55)


def test_goldfish_basic_behaviour():
    facts = make_facts()
    mono_red = {f"Red {i}": 2 for i in range(12)}
    mono_red["Mountain"] = 16
    r = GF.goldfish(mono_red, facts, games=400, seed=1)
    assert r.color_screw == 0.0 and r.on_curve > 0.8 and r.mana_by_t4 > 5
    # blue spells with only Mountains: never castable -> color screw
    screwed = {f"Blue {i}": 2 for i in range(12)}
    screwed["Mountain"] = 16
    s = GF.goldfish(screwed, facts, games=400, seed=1)
    assert s.color_screw > 0.5 and s.mana_by_t4 == 0
    gate = GF.calibrate([r, r, r])
    assert gate.passes(r) and not gate.passes(s)


def test_castable_assignment():
    pool = ["R", "UR", "U"]
    big = GF.GCard("x", False, 3, {"U": 2, "R": 1}, "", False)
    assert GF._castable(big, pool, 3)
    assert not GF._castable(GF.GCard("y", False, 2, {"G": 1}, "", False), pool, 3)
    assert GF._pay(GF.GCard("z", False, 1, {"R": 1}, "", False), pool) == ["U", "UR"]


def test_builder_picks_two_colors_and_mana():
    facts = make_facts()
    ctx = make_ctx(facts)
    pool = ([f"Red {i}" for i in range(12)] + [f"Blue {i}" for i in range(12)]
            + [f"Green {i}" for i in range(6)] + ["Big Red", "Volcanic Island", "Splashy"])
    values = {n: (2.0 if n.startswith("Red") or n == "Big Red" else 1.0 if n.startswith("Blue") else 0.1)
              for n in pool}
    b = B.build(pool, values, ctx)
    assert b.colors == "UR" and len(b.spells) == 24  # 16 lands by default (builder.land_count)
    assert "Volcanic Island" in b.lands
    deck = b.maindeck()
    assert sum(deck.values()) == 40
    assert set(b.basics) <= {"Island", "Mountain"}
    assert b.shortfall < 0.1
    assert "Splashy" not in b.spells  # no black sources: never splashed


def test_allocate_basics_follows_targets():
    facts = make_facts()
    spells = [facts["Blue 0"]] * 10 + [facts["Red 0"]]
    out = B.allocate_basics(16, "UR", spells, {})
    assert out["Island"] > out["Mountain"] and sum(out.values()) == 16


def test_outcome_features_and_auc():
    facts = make_facts()
    ctx = make_ctx(facts)
    deck = {f"Red {i}": 2 for i in range(12)}
    deck["Mountain"] = 16
    x = deck_features(deck, ctx, 0.6)
    names = feature_names(3)
    assert len(x) == len(names)
    assert x[names.index("lands")] == 16 and x[names.index("creatures")] == 24
    assert x[names.index("skill")] == pytest.approx(0.6) and x[names.index("skill_missing")] == 0
    assert deck_features(deck, ctx, None)[names.index("skill_missing")] == 1
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0]), np.array([1.0])) == 0.5


def test_wasted_and_regret_helpers():
    from cubebot.evaluators.e2e import deck_dict

    d = deck_dict({"main": ["A", "A", "B"], "basics": {"Island": 3}})
    assert d == {"A": 2, "B": 1, "Island": 3}


def test_cube_lane_map_primary_lanes():
    from cubebot.cube_report import lane_map

    ctx = make_ctx(make_facts())
    ctx.lane_profile = {"a": np.array([0.8, 0.1, 0.1]), "b": np.array([0.1, 0.8, 0.1]),
                        "c": np.array([0.4, 0.3, 0.3]), "d": np.array([0.1, 0.1, 0.8])}
    v = lane_map(["a", "b", "c", "x"], ctx)
    assert v.tolist() == [0.25, 0.25, 0.0]  # c is generic, x unknown


def test_synergy_profile():
    from cubebot.evaluators.e2e import synergy_profile

    ctx = make_ctx(make_facts())
    ctx.roles = {8: {"Reanimate": "enabler", "Animate Dead": "enabler", "Griselbrand": "payoff", "Atraxa": "payoff"}}
    ctx.enabler_target = {8: 0.5}
    out = synergy_profile({"Reanimate": 1, "Animate Dead": 1, "Griselbrand": 1, "Atraxa": 1, "Swamp": 16}, ctx)
    assert out == {"synergy_lane": 8, "enablers": 2, "payoffs": 2, "balance": 1.0, "balanced": True}
    assert synergy_profile({"Reanimate": 1, "Swamp": 16}, ctx) == {"synergy_lane": None}


def test_forge_dck_and_parse():
    from cubebot.evaluators import forge as F

    txt = F.dck_text({"Fable of the Mirror-Breaker // Reflection of Kiki-Jiki": 1, "Mountain": 16}, "x")
    assert txt.splitlines() == ["[metadata]", "Name=x", "[Main]", "1 Fable of the Mirror-Breaker", "16 Mountain"]
    out = ("Game Outcome: Turn 7\nMatch Result: Ai(1)-p001a: 1 Ai(2)-p001b: 0\n"
           "Game Outcome: Turn 9\nMatch Result: Ai(1)-p001a: 1 Ai(2)-p001b: 1\n")
    assert F.parse(out) == (1, 1, [7, 9])
    assert F.parse("nothing") == (0, 0, [])


def test_forge_unsupported():
    from cubebot.evaluators import forge as F

    names = {"Mountain", "Fable of the Mirror-Breaker"}
    deck = {"Mountain": 16, "Fable of the Mirror-Breaker // Reflection of Kiki-Jiki": 1, "Mons's Goblin Waiters": 1}
    assert F.unsupported(deck, names) == ["Mons's Goblin Waiters"]


def test_forge_name_aliases():
    from cubebot.evaluators import forge as F

    aliases = {"Goben, Gene-Splice Savant": "Norman Osborn // Green Goblin"}
    assert F.forge_name("Goben, Gene-Splice Savant", aliases) == "Norman Osborn"
    assert F.forge_name("Fable of the Mirror-Breaker // Reflection of Kiki-Jiki", aliases) == "Fable of the Mirror-Breaker"
    txt = F.dck_text({"Goben, Gene-Splice Savant": 1}, "x", aliases)
    assert txt.splitlines()[-1] == "1 Norman Osborn"


def test_cardnames_build_map(monkeypatch):
    from cubebot import cardnames as C

    def fake_req(url, body=None):
        if url.endswith("/cards/collection"):
            return {"not_found": [{"name": n["name"]} for n in body["identifiers"] if n["name"].startswith("Goben")]}
        if "/cards/da13" in url:
            return {"object": "card", "id": "da13", "name": "Norman Osborn // Green Goblin"}
        return {"object": "error"}

    monkeypatch.setattr(C, "_req", fake_req)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    carddict = {"x": {"name": "Goben, Gene-Splice Savant", "scryfall_id": "da13"}}
    m, still = C.build_map(["Goben, Gene-Splice Savant", "Lightning Bolt", "Nowhere Card"], carddict, log=lambda *_: None)
    assert m == {"Goben, Gene-Splice Savant": {"id": "da13", "scryfall_name": "Norman Osborn // Green Goblin",
                                               "how": "cube cobra printing"}}
    assert still == []
