"""Cube sheets: a cube's archetypes written from its guide (or its card list), for guide-driven drafting.

A sheet (``cubebot/resources/cube_sheets/<cube>.yaml``) lists archetypes, each with a class
(aggro / tempo / value / control / combo), a prose description, and anchor cards split by role:
``enablers`` turn the engine on, ``payoffs`` convert it into a win, ``support`` is good in the deck
but not the engine. Cards not named in a sheet get archetype affinity from their rules text
(similarity to the archetype description and to its anchors), so a sheet never has to cover every card.

The drafting model reads lanes from the sheet instead of from its fixed learned lanes, so a new cube
only needs a sheet, not pick data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cubebot.cards import normalize

SHEETS_DIR = Path(__file__).resolve().parent / "resources" / "cube_sheets"
ROLES = ("enablers", "payoffs", "support")
ROLE_WEIGHT = {"enablers": 1.0, "payoffs": 1.0, "support": 0.5}
CLASSES = ("aggro", "tempo", "value", "control", "combo")


@dataclass
class Archetype:
    id: str
    name: str
    colors: list[str]
    cls: str
    description: str
    enablers: list[str] = field(default_factory=list)
    payoffs: list[str] = field(default_factory=list)
    support: list[str] = field(default_factory=list)

    def anchors(self) -> dict[str, str]:
        """normalized card name -> role (enabler wins over payoff wins over support)."""
        out: dict[str, str] = {}
        for role in reversed(ROLES):
            for n in getattr(self, role):
                out[normalize(n)] = role
        return out

    def text(self) -> str:
        """What gets embedded to place the archetype in card-text space."""
        return f"{self.name}. {self.description}"


@dataclass
class CubeSheet:
    cube: str
    source: str
    notes: str
    archetypes: list[Archetype]
    lane_rules: list[str] = field(default_factory=list)

    def membership(self) -> dict[str, dict[str, tuple[str, float]]]:
        """normalized card -> {archetype id: (role, weight)} for anchor cards."""
        out: dict[str, dict[str, tuple[str, float]]] = {}
        for a in self.archetypes:
            for n, role in a.anchors().items():
                out.setdefault(n, {})[a.id] = (role, ROLE_WEIGHT[role])
        return out

    def unknown_cards(self, cube_cards: list[str]) -> list[str]:
        """Anchors that are not in the cube list (rotated out since the guide was written)."""
        have = {normalize(c) for c in cube_cards}
        return sorted({n for a in self.archetypes for r in ROLES for n in getattr(a, r) if normalize(n) not in have})


def load(cube: str | Path) -> CubeSheet:
    path = Path(cube) if str(cube).endswith((".yaml", ".yml")) else SHEETS_DIR / f"{cube}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    arch = []
    for a in raw["archetypes"]:
        if a["class"] not in CLASSES:
            raise ValueError(f"{path.name}: archetype {a['id']} has unknown class {a['class']!r}")
        arch.append(Archetype(id=a["id"], name=a["name"], colors=list(a.get("colors") or []), cls=a["class"],
                              description=" ".join(a["description"].split()),
                              **{r: list(a.get(r) or []) for r in ROLES}))
    ids = [a.id for a in arch]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate archetype ids")
    return CubeSheet(cube=raw["cube"], source=raw.get("source", "guide"), notes=" ".join((raw.get("notes") or "").split()),
                     archetypes=arch, lane_rules=[" ".join(r.split()) for r in raw.get("lane_rules") or []])


def guide_payoffs(cube_key: str) -> frozenset:
    """Card names a cube's *written guide* sheet lists as archetype payoffs (empty for auto-generated
    sheets and cubes without a sheet). These count as win conditions for plan / no-finisher checks."""
    for name in ("synergy", "friend", "lsv", "vintage", "arena"):
        if cube_key.lower().startswith(name) and (SHEETS_DIR / f"{name}.yaml").exists():
            sheet = load(name)
            if sheet.source != "guide":
                return frozenset()
            return frozenset(n for a in sheet.archetypes for n in a.payoffs)
    return frozenset()
