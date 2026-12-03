"""Data for the set model: a card vocabulary described by features (not just names) and Cube Cobra decklists.

Prepared once and cached under data/derived/setmodel/ (gitignored):

- ``cards.npz``: ``names`` (vocab order; index 0 is padding, 1 is the mask token), ``feats`` (numeric card
  features), ``text`` (MiniLM embedding of the color-neutral oracle text), ``oracle``.
- ``decks.npz``: ``cards`` (flat int32 vocab indices), ``offsets`` (deck i is cards[offsets[i]:offsets[i+1]]),
  ``cube`` (cube index per deck). Mainboards without basics, deduplicated, 20-45 cards.

Every card's input is (text embedding, features, optional learned ID embedding with dropout), so cards outside the
training decks (new or custom cards) still get a sensible representation.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cubebot import config

OUT = config.DERIVED_DIR / "setmodel"
EXPORT = config.CUBE_COBRA_EXPORT_DIR
COLORS = "WUBRG"
TYPES = ["Creature", "Planeswalker", "Instant", "Sorcery", "Artifact", "Enchantment", "Land", "Battle"]
BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes", "Snow-Covered Plains", "Snow-Covered Island",
          "Snow-Covered Swamp", "Snow-Covered Mountain", "Snow-Covered Forest"}
PAD, MASK = 0, 1
MIN_CARDS, MAX_CARDS = 20, 45
_PIP = re.compile(r"\{[WUBRG](?:/[WUBRGP])?\}")


def _load(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def card_table() -> dict[str, dict]:
    """oracle_id -> carddict entry (first printing)."""
    out: dict[str, dict] = {}
    for c in _load(EXPORT / "carddict.json").values():
        o = c.get("oracle_id")
        if not o or c.get("isToken"):
            continue
        # prefer a printing under the card's real name (Universes Beyond / promo printings carry a flavor name)
        if o not in out or (out[o].get("hasFlavorName") and not c.get("hasFlavorName")):
            out[o] = c
    return out


def card_features(c: dict) -> np.ndarray:
    """Numeric features: mana value, types, colors, color identity, mana produced, pips, Elo, popularity, keywords."""
    t = c.get("type") or ""
    cost = c.get("parsed_cost") or []
    pips = {x: sum(1 for p in cost if x.lower() in str(p).lower().split("-")) for x in COLORS}
    f = [min(float(c.get("cmc") or 0), 10) / 10.0]
    f += [float(x in t) for x in TYPES]
    f += [float(x in (c.get("colors") or [])) for x in COLORS]
    f += [float(x in (c.get("color_identity") or [])) for x in COLORS]
    f += [float(x in (c.get("produced_mana") or [])) for x in COLORS + "C"]
    f += [min(pips[x], 3) / 3.0 for x in COLORS]
    f += [(float(c.get("elo") or 1200) - 1200) / 200.0, float(np.log1p(float(c.get("popularity") or 0)))]
    f += [float("Legendary" in t), float(len(c.get("keywords") or [])) / 5.0]
    return np.array(f, np.float32)


N_FEATS = 1 + len(TYPES) + 5 + 5 + 6 + 5 + 4


def neutral_text(c: dict) -> str:
    name = c.get("name") or ""
    text = f"{c.get('type', '')}. {c.get('oracle_text', '')}"
    for n in {name, name.split(" // ")[0], name.split(",")[0]}:
        if n and len(n) > 3:
            text = text.replace(n, "CARDNAME")
    return _PIP.sub("{M}", text)


def _deck_file(args) -> list[tuple[str, tuple[str, ...]]]:
    path, index_map = args
    out = []
    for d in _load(path):
        mb = d.get("mainboard") or []
        ids = tuple(sorted(index_map[i] for i in mb if isinstance(i, int) and 0 <= i < len(index_map) and index_map[i]))
        out.append((d.get("cube") or "", ids))
    return out


def prepare(workers: int = 10, log=print) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = card_table()
    raw_map = _load(EXPORT / "indexToOracleMap.json")
    index_map = [""] * (max(int(k) for k in raw_map) + 1)
    basic_oracles = {o for o, c in table.items() if c.get("name") in BASICS}
    for k, o in raw_map.items():
        if o in table and o not in basic_oracles and o not in ("custom-card", "voucher"):
            index_map[int(k)] = o
    files = sorted((EXPORT / "decks").glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    log(f"{len(files)} deck files, {len(table)} cards")
    seen, decks, cubes = set(), [], {}
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(_deck_file, [(p, index_map) for p in files], chunksize=8)):
            for cube, ids in res:
                if not MIN_CARDS <= len(ids) <= MAX_CARDS or ids in seen:
                    continue
                seen.add(ids)
                decks.append((cubes.setdefault(cube, len(cubes)), ids))
            if i % 500 == 0:
                log(f"  {i} files, {len(decks)} decks")
    used = sorted({o for _, ids in decks for o in ids})
    vocab = ["<pad>", "<mask>"] + used
    idx = {o: i for i, o in enumerate(vocab)}
    flat = np.array([idx[o] for _, ids in decks for o in ids], np.int32)
    offsets = np.cumsum([0] + [len(ids) for _, ids in decks]).astype(np.int64)
    np.savez_compressed(OUT / "decks.npz", cards=flat, offsets=offsets, cube=np.array([c for c, _ in decks], np.int32))
    log(f"{len(decks)} decks, {len(used)} cards used")
    save_cards(vocab, table, log)


def save_cards(oracles: list[str], table: dict[str, dict], log=print) -> None:
    from cubebot.cardfeatures import embed_texts

    cards = [table.get(o, {}) for o in oracles]
    feats = np.stack([card_features(c) if c else np.zeros(N_FEATS, np.float32) for c in cards])
    texts = [neutral_text(c) if c else "" for c in cards]
    emb = np.asarray(embed_texts(texts, device="cuda"), np.float16)
    emb[:2] = 0
    names = np.array([c.get("name", o) for c, o in zip(cards, oracles)], dtype=object)
    np.savez_compressed(OUT / "cards.npz", names=names, oracle=np.array(oracles, dtype=object), feats=feats, text=emb)
    log(f"cards: {len(oracles)} x ({feats.shape[1]} feats + {emb.shape[1]} text)")


def fix_names() -> None:
    """Rewrite cards.npz names from real-name printings (no re-embedding needed)."""
    table = card_table()
    z = dict(np.load(OUT / "cards.npz", allow_pickle=True))
    z["names"] = np.array([table.get(str(o), {}).get("name", str(n)) for o, n in zip(z["oracle"], z["names"])], dtype=object)
    np.savez_compressed(OUT / "cards.npz", **z)


def name_index() -> dict[str, int]:
    """Every card name in the export (both faces of double-faced cards, flavor-name printings) -> vocab index."""
    path = OUT / "name_index.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    z = np.load(OUT / "cards.npz", allow_pickle=True)
    by_oracle = {str(o): i for i, o in enumerate(z["oracle"])}
    out: dict[str, int] = {}
    for c in _load(EXPORT / "carddict.json").values():
        i = by_oracle.get(c.get("oracle_id"))
        if i is None or c.get("isToken"):
            continue
        for n in {c.get("name") or "", (c.get("name") or "").split(" // ")[0]}:
            if n and (n not in out or not c.get("hasFlavorName")):
                out[n] = i
    for i, n in enumerate(z["names"]):  # the vocab's own display names win
        out[str(n)] = i
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def load_cards():
    z = np.load(OUT / "cards.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def load_decks():
    z = np.load(OUT / "decks.npz")
    return z["cards"], z["offsets"], z["cube"]


if __name__ == "__main__":
    prepare()
