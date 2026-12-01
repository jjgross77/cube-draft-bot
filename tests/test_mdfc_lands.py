from cubebot import deckfeatures as dfx
from cubebot.evaluators import goldfish as GF

WITCH = {"name": "Witch Enchanter // Witch-Blessed Meadow", "cmc": 4, "produced_mana": ["W"], "card_faces": [
    {"name": "Witch Enchanter", "type_line": "Creature — Human Warlock", "mana_cost": "{3}{W}", "oracle_text": "..."},
    {"name": "Witch-Blessed Meadow", "type_line": "Land", "mana_cost": "", "oracle_text": "{T}: Add {W}."}]}
BEAR = {"name": "Savannah Lions", "cmc": 1, "type_line": "Creature — Cat", "mana_cost": "{W}", "oracle_text": ""}


def test_mdfc_counts_as_part_land():
    f = dfx.from_scryfall("Witch Enchanter // Witch-Blessed Meadow", WITCH)
    assert f.mdfc_land and not f.is_land and f.land_share == dfx.MDFC_LAND_SHARE
    assert dfx.mana_sources(f, "W") == {"W": dfx.MDFC_LAND_SHARE}
    assert not dfx.from_scryfall("Savannah Lions", BEAR).mdfc_land


def test_goldfish_plays_mdfc_as_land_when_out_of_lands():
    facts = {"W": dfx.from_scryfall("Witch Enchanter // Witch-Blessed Meadow", WITCH),
             "L": dfx.from_scryfall("Savannah Lions", BEAR)}
    no_lands = GF.goldfish({"L": 30, "Plains": 2}, facts, games=300, seed=1)
    with_mdfc = GF.goldfish({"L": 22, "W": 8, "Plains": 2}, facts, games=300, seed=1)
    assert with_mdfc.mana_by_t4 > no_lands.mana_by_t4
