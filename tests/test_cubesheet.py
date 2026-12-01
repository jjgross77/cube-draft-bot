import json
from pathlib import Path

from cubebot import cubesheet

GUIDES = Path(cubesheet.__file__).resolve().parent / "resources" / "cube_guides"


def test_synergy_sheet_loads_and_matches_cube_list():
    sheet = cubesheet.load("synergy")
    assert len(sheet.archetypes) >= 15
    cards = [c["name"] for c in json.loads((GUIDES / "synergy" / "cards.json").read_text(encoding="utf-8"))["cards"]]
    assert sheet.unknown_cards(cards) == []
    m = sheet.membership()
    assert m["aluren"]["glimpse_elves"][0] == "enablers"
    assert "persist" in m["goblin bombardment"] and "sacrifice" in m["goblin bombardment"]
    assert all(a.cls in cubesheet.CLASSES and a.description for a in sheet.archetypes)
