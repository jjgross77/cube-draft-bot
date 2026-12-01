"""Custom cards (not on Scryfall) and cubes built from a card list.

A custom card file is JSON (a list, or ``{"cards": [...]}``) or CSV with a header.
Fields per card (only ``name`` and ``type_line`` are required):

    name          "Sky Archivist"
    mana_cost     "{2}{U}{U}"   (hybrid {W/U}, phyrexian {U/P}, {X}, {C} all work)
    type_line     "Creature — Sphinx Wizard"
    oracle_text   "Flying\\nWhen CARDNAME enters, draw two cards."  (CARDNAME or the card's name)
    power, toughness, loyalty
    colors        optional override, e.g. "U" or ["W", "U"]; default: from mana_cost
    cmc           optional override; default: from mana_cost
    produced_mana optional for lands, e.g. "UR"; default: read from "Add {U} or {R}" in the text
    image         optional image URL; without one the viewer draws a text card

Cube lists are text files with one card per line (``Card Name`` or ``2 Card Name``;
blank lines and ``#`` comments are ignored).
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Iterable

from cubebot import cards as cardnames
from cubebot.sim.cube import COLORS, Card, Cube, from_names

_SYM = re.compile(r"\{([^}]+)\}")


def parse_cost(cost: str | None) -> tuple[float, list[str]]:
    """Mana value and colors of a mana cost like ``{2}{W/U}{B/P}``."""
    mv, cols = 0.0, set()
    for sym in _SYM.findall(cost or ""):
        s = sym.upper()
        if s.isdigit():
            mv += int(s)
            continue
        if s in ("X", "Y", "Z"):
            continue
        parts = s.split("/")
        if parts[0].isdigit():  # {2/W}
            mv += int(parts[0])
        else:
            mv += 1
        cols |= {p for p in parts if p in COLORS}
    return mv, [c for c in COLORS if c in cols]


def produced_from_text(text: str) -> list[str]:
    out: set[str] = set()
    for clause in re.findall(r"[Aa]dd ([^.\n]*)", text or ""):
        if "any color" in clause or "any one color" in clause:
            out |= set(COLORS)
        out |= {c for c in _SYM.findall(clause) if c in COLORS}
    return [c for c in COLORS if c in out]


def _colors_field(v) -> list[str] | None:
    if v in (None, ""):
        return None
    letters = v if isinstance(v, list) else re.findall(r"[WUBRGwubrg]", str(v))
    return [c for c in COLORS if c in {x.upper() for x in letters}]


def card_from_custom(d: dict) -> Card:
    name = (d.get("name") or "").strip()
    type_line = (d.get("type_line") or d.get("type") or "").strip()
    if not name or not type_line:
        raise ValueError(f"custom card needs name and type_line: {d}")
    cost = (d.get("mana_cost") or "").strip() or None
    mv, cost_colors = parse_cost(cost)
    text = (d.get("oracle_text") or d.get("text") or "").replace("\\n", "\n").strip() or None
    if text:
        text = text.replace("CARDNAME", name)
    colors = _colors_field(d.get("colors"))
    land = "Land" in type_line
    produces = _colors_field(d.get("produced_mana")) if d.get("produced_mana") not in (None, "") else None
    if land and produces is None:
        produces = produced_from_text(text or "")
    power, tough, loyalty = (str(d.get(k) or "").strip() for k in ("power", "toughness", "loyalty"))
    pt = f"{power}/{tough}" if power and tough else (loyalty or None)
    cmc = d.get("cmc")
    return Card(name=name, type=type_line, cmc=float(cmc) if cmc not in (None, "") else mv,
                colors=[] if land else (colors if colors is not None else cost_colors),
                produces=produces or [], image=(d.get("image") or None), mana_cost=cost, text=text,
                pt=pt, custom=True)


def load_custom_cards(path: Path) -> list[Card]:
    raw = Path(path).read_text(encoding="utf-8-sig")
    if Path(path).suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(raw)))
    else:
        data = json.loads(raw)
        rows = data["cards"] if isinstance(data, dict) else data
    cards = [card_from_custom(r) for r in rows]
    seen: set[str] = set()
    for c in cards:
        k = cardnames.normalize(c.name)
        if k in seen:
            raise ValueError(f"custom card defined twice: {c.name}")
        seen.add(k)
    return cards


def read_list(path: Path) -> list[str]:
    """Card names from a cube list (``Name`` or ``N Name`` per line); counts repeat the name."""
    out = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^(\d+)x?\s+(.+)$", line)
        n, name = (int(m.group(1)), m.group(2)) if m else (1, line)
        out += [name.strip()] * n
    return out


def build_cube(key: str, name: str, *, base: Cube | None = None, names: Iterable[str] | None = None,
               custom: Iterable[Card] = (), carddict: dict[str, dict] | None = None,
               remove: Iterable[str] = ()) -> tuple[Cube, list[str]]:
    """A cube from a base cube and/or a list of names, plus custom cards.

    Custom cards replace same-named cards; custom cards not already in the cube are added.
    Returns the cube and listed names that had no card data (kept as bare cards).
    """
    custom = list(custom)
    by_custom = {cardnames.normalize(c.name): c for c in custom}
    cards: list[Card] = list(base.cards) if base else []
    missing: list[str] = []
    if names is not None:
        names = list(names)
        real = [n for n in names if cardnames.normalize(n) not in by_custom]
        listed, missing = from_names(real, carddict or {}, key, name)
        it = iter(listed.cards)
        cards += [by_custom.get(cardnames.normalize(n)) or next(it) for n in names]
    drop = {cardnames.normalize(n) for n in remove}
    cards = [c for c in cards if cardnames.normalize(c.name) not in drop]
    cards = [by_custom.get(cardnames.normalize(c.name), c) for c in cards]
    present = {cardnames.normalize(c.name) for c in cards}
    cards += [c for c in custom if cardnames.normalize(c.name) not in present]
    return Cube(key, name, cards), missing


def scryfall_like(card: Card) -> dict:
    """The card in the shape of a Scryfall oracle object, for ``cardfeatures.basic_features``."""
    power, _, tough = (card.pt or "").partition("/")
    return {
        "name": card.name, "type_line": card.type, "oracle_text": card.text or "", "mana_cost": card.mana_cost or "",
        "cmc": card.cmc, "colors": list(card.colors), "color_identity": sorted(set(card.colors) | set(card.produces)),
        "produced_mana": list(card.produces), "keywords": [], "oracle_id": card.oracle_id,
        **({"power": power, "toughness": tough} if tough else {}),
    }
