"""Cube lists for the simulator: cards with the fields bots and the viewer need.

A cube file is JSON ``{"key", "name", "cards": [Card...]}``. ``python -m cubebot
sim-cube`` builds them for the target cubes from data already on disk:

- LSVCube: the Cube Cobra cube JSON (``fetch-cubes``), whose entries carry details.
- Arena Powered Cube: card names from the 17Lands draft file, with type/cmc/colors
  from Cube Cobra's ``carddict.json`` (``fetch-cubecobra``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from cubebot import cards as cardnames

COLORS = "WUBRG"
BASIC_FOR = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}


@dataclass
class Card:
    name: str
    type: str = ""
    cmc: float = 0
    colors: list[str] = field(default_factory=list)      # casting colors, WUBRG order
    produces: list[str] = field(default_factory=list)    # lands: colors of mana made
    elo: float | None = None
    oracle_id: str | None = None
    image: str | None = None
    mana_cost: str | None = None      # "{1}{U}{R}"
    text: str | None = None           # rules text
    pt: str | None = None             # "2/3", or loyalty for planeswalkers
    custom: bool = False              # defined by the user, not on Scryfall

    @property
    def is_land(self) -> bool:
        return "Land" in self.type

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v not in (None, [], "", False)}

    @classmethod
    def from_json(cls, d: dict) -> "Card":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Cube:
    key: str
    name: str
    cards: list[Card]

    def to_json(self) -> dict:
        return {"key": self.key, "name": self.name, "cards": [c.to_json() for c in self.cards]}

    @classmethod
    def from_json(cls, d: dict) -> "Cube":
        return cls(d["key"], d.get("name", d["key"]), [Card.from_json(c) for c in d["cards"]])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Cube":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def _colors(xs: Iterable[str] | None) -> list[str]:
    s = {x.upper() for x in (xs or []) if x and x.upper() in COLORS}
    return [c for c in COLORS if c in s]


def card_from_details(d: dict, overrides: dict | None = None) -> Card:
    """A Card from a Cube Cobra card details record (cube JSON ``details`` or carddict entry)."""
    o = overrides or {}
    name = d.get("name") or o.get("name") or ""
    type_line = o.get("type_line") or d.get("type") or d.get("type_line") or ""
    colors = o.get("colors") if o.get("colors") is not None else d.get("colors")
    if "Land" in type_line:
        cast_colors: list[str] = []
        produces = _colors(d.get("produced_mana")) or _colors(d.get("color_identity"))
    else:
        cast_colors = _colors(colors if colors is not None else d.get("color_identity"))
        produces = []
    elo = d.get("elo")
    image = d.get("image_normal") or d.get("image_small") or d.get("image")
    pt = f"{d['power']}/{d['toughness']}" if d.get("power") not in (None, "") and d.get("toughness") not in (None, "") \
        else (str(d["loyalty"]) if d.get("loyalty") not in (None, "") else None)
    return Card(name=name, type=type_line, cmc=float(o.get("cmc", d.get("cmc", 0)) or 0),
                colors=cast_colors, produces=produces, elo=float(elo) if elo else None,
                oracle_id=d.get("oracle_id"), image=image, mana_cost=d.get("mana_cost") or None,
                text=d.get("oracle_text") or None, pt=pt)


def from_cubecobra_json(cube_json: dict, key: str) -> Cube:
    from cubebot.data.cubecobra import mainboard

    out = []
    for entry in mainboard(cube_json):
        if is_cubecobra_custom(entry):
            out.append(card_from_cubecobra_custom(entry))
            continue
        d = entry.get("details") or {}
        if not (d.get("name") or entry.get("name")):
            continue
        overrides = {k: entry[k] for k in ("type_line", "colors", "cmc") if entry.get(k) not in (None, "")}
        out.append(card_from_details({**d, "name": d.get("name") or entry.get("name")}, overrides))
    return Cube(key, cube_json.get("name") or key, out)


def is_cubecobra_custom(entry: dict) -> bool:
    """Cube Cobra custom cards (not on Scryfall) have cardID "custom-card" and the name in custom_name."""
    return entry.get("cardID") == "custom-card" or (entry.get("details") or {}).get("oracle_id") == "custom-card"


def card_from_cubecobra_custom(entry: dict) -> Card:
    """A Cube Cobra custom card. Cube Cobra stores name, type line, cmc, colors and image on
    the entry; it has no rules-text field, so the card's notes are used as its text."""
    import re

    name = (entry.get("custom_name") or (entry.get("details") or {}).get("name") or "Custom Card").strip()
    type_line = entry.get("type_line") or ""
    colors = entry.get("colors")
    if isinstance(colors, str):
        colors = re.findall(r"[WUBRG]", colors.upper())
    text = (entry.get("notes") or "").strip() or None
    land = "Land" in type_line
    produces: list[str] = []
    if land:
        from cubebot.sim.custom import produced_from_text
        produces = produced_from_text(text or "") or _colors(colors)
    try:
        cmc = float(entry.get("cmc") or 0)
    except (TypeError, ValueError):
        cmc = 0.0
    image = entry.get("imgUrl") or None
    if image and image.startswith("/"):
        image = "https://cubecobra.com" + image
    return Card(name=name, type=type_line, cmc=cmc, colors=[] if land else _colors(colors), produces=produces,
                image=image, text=text, custom=True)


def from_names(names: Iterable[str], carddict: dict[str, dict], key: str, name: str) -> tuple[Cube, list[str]]:
    """Cube from bare card names, filling details from Cube Cobra's carddict (by normalized name).

    Returns the cube and the names that had no carddict entry (kept as bare cards).
    """
    by_name: dict[str, dict] = {}
    for c in carddict.values():
        if c.get("isExtra") or c.get("hasFlavorName") or c.get("language", "en") != "en":
            continue
        k = cardnames.normalize(c.get("name") or "")
        if k and k not in by_name:
            by_name[k] = c
    out, missing = [], []
    for n in names:
        d = by_name.get(cardnames.normalize(n))
        if d is None:
            missing.append(n)
            out.append(Card(name=n))
        else:
            out.append(card_from_details({**d, "name": n}))
    return Cube(key, name, out), missing
