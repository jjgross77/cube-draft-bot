import json

import pytest

from cubebot.sim import custom
from cubebot.sim.cube import Card, Cube
from cubebot.sim.engine import run_draft

EXAMPLE = "examples/custom_cards.json"


def test_parse_cost():
    assert custom.parse_cost("{2}{U}{U}") == (4, ["U"])
    assert custom.parse_cost("{X}{R}{G}") == (2, ["R", "G"])
    assert custom.parse_cost("{2/W}{B/P}{U/R}") == (4, ["W", "U", "B", "R"])
    assert custom.parse_cost(None) == (0, [])


def test_example_file_loads():
    cards = {c.name: c for c in custom.load_custom_cards(EXAMPLE)}
    a = cards["Archivist of Glass Tides"]
    assert (a.cmc, a.colors, a.pt, a.custom) == (3, ["U"], "2/2", True)
    assert "When Archivist of Glass Tides enters" in a.text  # CARDNAME filled in
    land = cards["Thornreach Expanse"]
    assert land.is_land and land.produces == ["W", "G"] and land.colors == []
    assert cards["Prism Engine"].colors == [] and cards["Vexing Hybrid"].colors == ["U", "R"]


def test_csv_and_overrides(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("name,mana_cost,type_line,oracle_text,power,toughness,colors,cmc\n"
                 "Odd One,{3},Artifact Creature — Golem,Devoid,2,2,B,5\n", encoding="utf-8")
    (c,) = custom.load_custom_cards(p)
    assert (c.colors, c.cmc, c.pt) == (["B"], 5.0, "2/2")
    with pytest.raises(ValueError):
        custom.card_from_custom({"name": "No Type"})


def test_read_list(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("# my cube\nLightning Bolt\n2 Island\n\n3x Counterspell  # comment\n", encoding="utf-8")
    assert custom.read_list(p) == ["Lightning Bolt", "Island", "Island", "Counterspell", "Counterspell", "Counterspell"]


def test_build_cube_from_list_and_base():
    carddict = {"o1": {"name": "Lightning Bolt", "oracle_id": "o1", "type": "Instant", "cmc": 1, "colors": ["R"],
                       "oracle_text": "Lightning Bolt deals 3 damage to any target."}}
    mine = custom.card_from_custom({"name": "Lightning Bolt", "mana_cost": "{R}{R}", "type_line": "Instant",
                                    "oracle_text": "Deal 4."})
    extra = custom.card_from_custom({"name": "New Thing", "mana_cost": "{G}", "type_line": "Creature", "power": 1, "toughness": 1})
    cube, missing = custom.build_cube("k", "K", names=["Lightning Bolt", "Mystery", "Lightning Bolt"],
                                      custom=[extra], carddict=carddict)
    assert [c.name for c in cube.cards] == ["Lightning Bolt", "Mystery", "Lightning Bolt", "New Thing"]
    assert cube.cards[0].text.startswith("Lightning Bolt deals") and missing == ["Mystery"]
    # a custom definition replaces a base card of the same name; remove drops cards
    cube2, _ = custom.build_cube("k2", "K2", base=cube, custom=[mine], remove=["Mystery"])
    assert [c.name for c in cube2.cards] == ["Lightning Bolt", "Lightning Bolt", "New Thing"]
    assert all(c.custom and c.cmc == 2 for c in cube2.cards[:2])


def test_custom_cube_drafts_and_logs_card_text():
    cards = custom.load_custom_cards(EXAMPLE)
    filler = [Card(f"Card {i}", "Creature", 1 + i % 5, ["WUBRG"[i % 5]], elo=1200 + i % 50) for i in range(360)]
    cube = Cube("c", "Custom", filler + cards)
    log = run_draft(cube, ["heuristic"] * 8, seed=1)
    for c in cards:
        if c.name in log["cards"]:
            info = log["cards"][c.name]
            assert info["custom"] is True and info["text"] == c.text
    json.dumps(log)
    # round trip through a cube file keeps custom fields
    back = Cube.from_json(json.loads(json.dumps(cube.to_json())))
    assert back.cards[-1] == cards[-1]


def test_scryfall_like_feeds_card_features():
    cf = pytest.importorskip("cubebot.cardfeatures")
    (c,) = [x for x in custom.load_custom_cards(EXAMPLE) if x.name == "Vexing Hybrid"]
    row = cf.basic_features(custom.scryfall_like(c))
    assert row["types"] == ["Creature"] and row["cmc"] == 4 and row["colors"] == "UR"
    assert "CARDNAME enters" in row["text"] and "{M}" not in row["text"]  # ward {2} is generic
    land = [x for x in custom.load_custom_cards(EXAMPLE) if x.name == "Thornreach Expanse"][0]
    lrow = cf.basic_features(custom.scryfall_like(land))
    assert lrow["produced_mana"] == "WG" and "{M}" in lrow["text"]


def test_cubecobra_custom_cards():
    from cubebot.sim.cube import from_cubecobra_json

    cj = {"name": "Friend", "cards": {"mainboard": [
        {"cardID": "abc", "details": {"name": "Lightning Bolt", "type": "Instant", "cmc": 1, "colors": ["R"]}},
        {"cardID": "custom-card", "custom_name": "Grove Tyrant", "type_line": "Creature — Elf", "cmc": "4",
         "colors": ["G"], "imgUrl": "https://example.com/g.png", "notes": "Trample\nWhen CARDNAME dies, draw a card.",
         "details": {"name": "Custom Card", "oracle_id": "custom-card", "type_line": "", "cmc": 0, "colors": []}},
        {"cardID": "custom-card", "custom_name": "Twin Falls", "type_line": "Land", "colors": "UG",
         "notes": "{T}: Add {U} or {G}."},
    ]}}
    c = from_cubecobra_json(cj, "friend")
    bolt, tyrant, falls = c.cards
    assert not bolt.custom
    assert (tyrant.name, tyrant.type, tyrant.cmc, tyrant.colors, tyrant.custom) == ("Grove Tyrant", "Creature — Elf", 4.0, ["G"], True)
    assert tyrant.image == "https://example.com/g.png" and tyrant.text.startswith("Trample")
    assert falls.is_land and falls.produces == ["U", "G"] and falls.colors == []
    # a custom card file can then fill in or replace the Cube Cobra definition
    better = custom.card_from_custom({"name": "Grove Tyrant", "mana_cost": "{2}{G}{G}", "type_line": "Creature — Elf",
                                      "oracle_text": "Trample", "power": 4, "toughness": 4})
    c2, _ = custom.build_cube("friend", "Friend", base=c, custom=[better])
    assert c2.cards[1].mana_cost == "{2}{G}{G}" and c2.cards[1].pt == "4/4"
