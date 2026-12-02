import json
from pathlib import Path

import pytest

from cubebot import deckfeatures as dfx
from cubebot.resources import roles_source as RS


def card(name, type_line, mana_cost="", cmc=0, text="", power=None, produced=None, tags=None):
    c = {"name": name, "type_line": type_line, "mana_cost": mana_cost, "cmc": cmc, "oracle_text": text,
         "produced_mana": produced or []}
    if power is not None:
        c["power"] = str(power)
    return dfx.from_scryfall(name, c, tags)


FACTS = {
    "Lightning Bolt": card("Lightning Bolt", "Instant", "{R}", 1, "Lightning Bolt deals 3 damage to any target."),
    "Counterspell": card("Counterspell", "Instant", "{U}{U}", 2, "Counter target spell."),
    "Griselbrand": card("Griselbrand", "Legendary Creature — Demon", "{4}{B}{B}{B}{B}", 8, "Flying, lifelink", 7),
    "Goblin Guide": card("Goblin Guide", "Creature — Goblin Scout", "{R}", 1, "Haste", 2),
    "Serra Angel": card("Serra Angel", "Creature — Angel", "{3}{W}{W}", 5, "Flying, vigilance", 4),
    "Brazen Borrower": card("Brazen Borrower", "Creature — Faerie", "{1}{U}{U}", 3, "Flash. Flying", 3),
    "Volcanic Island": card("Volcanic Island", "Land — Island Mountain", "", 0, "({T}: Add {U} or {R}.)", produced=["U", "R"]),
    "Scalding Tarn": card("Scalding Tarn", "Land", "", 0,
                          "{T}, Pay 1 life, Sacrifice Scalding Tarn: Search your library for an Island or Mountain card, put it onto the battlefield, then shuffle."),
    "Talisman of Creativity": card("Talisman of Creativity", "Artifact", "{2}", 2,
                                   "{T}: Add {C}. {T}: Add {U} or {R}. This artifact deals 1 damage to you.",
                                   produced=["C", "U", "R"], tags=["mana-rock"]),
    "Tendrils of Agony": card("Tendrils of Agony", "Sorcery", "{2}{B}{B}", 4, "Target player loses 2 life. Storm"),
    "Thalia, Guardian of Thraben": card("Thalia, Guardian of Thraben", "Legendary Creature — Human Soldier", "{1}{W}", 2,
                                        "First strike. Noncreature spells cost {1} more to cast.", 2),
    "Kitchen Finks": card("Kitchen Finks", "Creature — Ouphe", "{1}{G/W}{G/W}", 3, "Persist", 3),
}


def test_pips_and_fetch_colors():
    assert dfx.parse_pips("{4}{B}{B}{B}{B}") == {"B": 4.0}
    assert dfx.parse_pips("{1}{G/W}{G/W}") == {"G": 1.0, "W": 1.0}
    assert dfx.parse_pips("{G/P}") == {"G": 0.5}
    assert FACTS["Scalding Tarn"].fetches == "UR"
    assert dfx.fetch_colors("Search your library for a basic land card") == "WUBRG"


def test_interaction_and_finishers():
    yes = {n for n, f in FACTS.items() if dfx.is_interaction(f)}
    assert yes == {"Lightning Bolt", "Counterspell", "Thalia, Guardian of Thraben"}
    fin = {n for n, f in FACTS.items() if dfx.is_finisher(f)}
    assert fin == {"Griselbrand", "Serra Angel", "Brazen Borrower", "Tendrils of Agony"}


def test_mana_sources_and_report():
    assert dfx.mana_sources(FACTS["Volcanic Island"], "UR") == {"U": 1.0, "R": 1.0}
    assert dfx.mana_sources(FACTS["Scalding Tarn"], "UR") == {"U": 1.0, "R": 1.0}
    assert dfx.mana_sources(FACTS["Talisman of Creativity"], "UR") == {"U": 0.5, "R": 0.5}
    assert dfx.source_target(1, 1) == 9 and dfx.source_target(2, 2) == 14 and dfx.source_target(4, 8) == 12
    deck = {"Lightning Bolt": 4, "Counterspell": 4, "Volcanic Island": 2, "Scalding Tarn": 1, "Island": 8, "Mountain": 7}
    r = dfx.mana_report(deck, FACTS)
    assert r.colors == "UR" and r.sources == {"U": 11.0, "R": 10.0}
    assert r.splash_colors == "" and r.fixers == 3
    # Bolt needs 9 red sources (has 10), Counterspell needs 14 blue (has 11): 3/14 short on half the spells
    assert r.shortfall == pytest.approx(0.5 * 3 / 14)
    assert dfx.is_fixing_land(FACTS["Volcanic Island"]) and not dfx.is_fixing_land(FACTS["Lightning Bolt"])


def test_balance_and_role_counts():
    assert dfx.balance(3, 3) == 1.0 and dfx.balance(4, 0) == 0.0 and dfx.balance(0, 0) == 0.0
    assert dfx.balance(6, 4, target=0.6) == 1.0
    assert dfx.balance(10, 0, target=0.6) == pytest.approx(1 - 0.4 / 0.6)
    roles = {"Reanimate": "enabler", "Entomb": "enabler", "Griselbrand": "payoff", "Brainstorm": "glue"}
    assert dfx.role_counts({"Reanimate": 1, "Entomb": 1, "Griselbrand": 1, "Island": 9}, roles) == \
        {"enabler": 2, "payoff": 1, "glue": 0}


def test_roles_source_is_consistent():
    assert set(RS.LANE_CLASS) == set(range(1, 16))
    for lane, items in RS.ROLES.items():
        assert RS.LANE_CLASS[lane] == "synergy"
        names = [n for n, _, _ in items]
        assert len(names) == len(set(names)), f"duplicate card in lane {lane}"
        assert all(r in ("enabler", "payoff", "glue") and why for _, r, why in items)
    path = Path(__file__).resolve().parent.parent / "cubebot" / "resources" / "card_roles.json"
    if path.exists():  # the generated file matches the source
        data = json.loads(path.read_text(encoding="utf-8"))
        for lane, items in RS.ROLES.items():
            assert set(data["lanes"][str(lane)]["roles"]) == {n for n, _, _ in items}


def test_hybrid_and_phyrexian_follow_the_deck():
    facts = {
        "Lightning Bolt": card("Lightning Bolt", "Instant", "{R}", 1),
        "Carnage Interpreter": card("Carnage Interpreter", "Artifact Creature", "{1}{B/R}{B/R}", 3),
        "Mutagenic Growth": card("Mutagenic Growth", "Instant", "{G/P}", 1),
        "Mountain": card("Mountain", "Basic Land — Mountain", produced=["R"]),
    }
    rep = dfx.mana_report({"Lightning Bolt": 1, "Carnage Interpreter": 1, "Mutagenic Growth": 1, "Mountain": 8}, facts)
    assert rep.colors == "R"  # hybrid paid with red, phyrexian with life
    alone = dfx.mana_report({"Carnage Interpreter": 1, "Mountain": 8}, facts)
    assert alone.colors == "BR"  # no firm color: either half could be the plan
    old = dfx.CardFacts(name="x", types=["Instant"], cmc=1, pips={"G": 0.5})
    assert dfx.resolve_pips(old, {}) == {"G": 0.5}  # cached facts without a cost keep their pips
