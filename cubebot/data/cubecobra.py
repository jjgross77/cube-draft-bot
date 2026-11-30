"""Cube Cobra cube lists."""

from __future__ import annotations

import json
from pathlib import Path

from cubebot.config import CUBE_COBRA_JSON_URL, RAW_DIR
from cubebot.data.http import get_json


def fetch_cube(cube_id: str, *, cache_dir: Path = RAW_DIR / "cubecobra", force: bool = False) -> dict:
    path = Path(cache_dir) / f"{cube_id}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    data = get_json(CUBE_COBRA_JSON_URL.format(cube_id=cube_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def mainboard(cube: dict) -> list[dict]:
    """Return mainboard card entries, handling both old and new export shapes."""
    cards = cube.get("cards")
    if isinstance(cards, dict):
        return list(cards.get("mainboard") or [])
    if isinstance(cards, list):
        return cards
    return []


def card_name(entry: dict) -> str | None:
    details = entry.get("details") or {}
    return details.get("name") or entry.get("name")


def card_names(cube: dict) -> list[str]:
    return [n for n in (card_name(c) for c in mainboard(cube)) if n]
