"""Card-name normalization so 17Lands, Cube Cobra and Scryfall names line up."""

from __future__ import annotations

import unicodedata


def _fold(name: str) -> str:
    front = name.split("//")[0]
    folded = unicodedata.normalize("NFKD", front)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return " ".join(folded.lower().split())


_ALIASES: dict[str, str] | None = None


def aliases() -> dict[str, str]:
    """Folded Arena-only rename -> folded paper name (resources/card_aliases.json)."""
    global _ALIASES
    if _ALIASES is None:
        import json
        from pathlib import Path

        p = Path(__file__).resolve().parent / "resources" / "card_aliases.json"
        raw = json.loads(p.read_text(encoding="utf-8"))["aliases"] if p.exists() else {}
        _ALIASES = {_fold(a): _fold(c) for a, c in raw.items()}
    return _ALIASES


def normalize(name: str) -> str:
    """Canonical key for a card name.

    - Double-faced / split cards: 17Lands uses the front face, Cube Cobra and
      Scryfall use ``Front // Back``. Keep the front face.
    - Strip accents (Lim-Dûl, Jötun) and case, collapse whitespace.
    - Arena-only renames of Universes Beyond cards ("Through the Omenpaths", e.g.
      Goben, Gene-Splice Savant = Norman Osborn) map to the paper card, so both
      names are one card everywhere names are matched.
    - Arena "A-" rebalanced prefixes are kept distinct on purpose: the rebalanced
      card is a different card from the paper one.
    """
    k = _fold(name)
    return aliases().get(k, k)


def overlap(a: list[str], b: list[str]) -> dict:
    """Overlap between two card lists, by normalized name."""
    na = {normalize(x): x for x in a}
    nb = {normalize(x): x for x in b}
    shared = na.keys() & nb.keys()
    return {
        "a_size": len(na),
        "b_size": len(nb),
        "shared": len(shared),
        "share_of_a": round(len(shared) / len(na), 4) if na else None,
        "share_of_b": round(len(shared) / len(nb), 4) if nb else None,
        "only_a": sorted(na[k] for k in na.keys() - nb.keys()),
        "only_b": sorted(nb[k] for k in nb.keys() - na.keys()),
    }
