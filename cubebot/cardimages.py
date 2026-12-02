"""Card image URLs from Scryfall's bulk data (``python -m cubebot card-images``).

Pages that look card images up one by one on api.scryfall.com hit Scryfall's rate limit (about
10 requests a second per IP; past it every request gets a 429, CORS-less, for a while), so images
fail at random. This writes ``labeling/card_images.json`` = {name: {"normal", "small", "large"}}
with cards.scryfall.io CDN URLs (not rate limited) for every card in the labeling batches and the
simulator cubes, resolved offline from the local oracle-cards bulk file (no API calls). Arena-only
renames resolve through ``card_names.json`` and the oracle-id aliases. The labeling page and the
draft viewer load it first and only fall back to the API for names it lacks.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from cubebot import config
from cubebot.cards import normalize

VERSIONS = ("small", "normal", "large")


def _uris(card: dict) -> dict | None:
    u = card.get("image_uris") or ((card.get("card_faces") or [{}])[0].get("image_uris"))
    return {v: u[v] for v in VERSIONS if u and v in u} or None


def oracle_index(path: Path) -> dict[str, dict]:
    """normalized name -> image URIs.

    Names are matched in priority order: a card's own name, then its front face, then other faces
    and flavor/printed names. A later tier never overrides an earlier one, so a face that shares a
    name with a real card (Emeritus of Ideation's prepared half is named "Ancestral Recall") can't
    shadow that card."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        text = f.read()
    cards = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    return index_cards(cards)


def index_cards(cards: list[dict]) -> dict[str, dict]:
    tiers: list[dict[str, dict]] = [{}, {}, {}]
    for c in cards:
        if c.get("layout") in ("art_series", "token", "double_faced_token", "emblem"):
            continue
        u = _uris(c)
        if not u:
            continue
        faces = [f.get("name") for f in c.get("card_faces") or [] if f.get("name")]
        tiers[0].setdefault(normalize(c["name"]), u)
        if faces:
            tiers[1].setdefault(normalize(faces[0]), u)
        for n in faces[1:] + [c.get("flavor_name"), c.get("printed_name")]:
            if n:
                tiers[2].setdefault(normalize(n), u)
    out: dict[str, dict] = {}
    for t in tiers:
        for k, v in t.items():
            out.setdefault(k, v)
    return out


def collect_names(root: Path) -> set[str]:
    names: set[str] = set()
    for p in (root / "labeling" / "batches").glob("batch_*.json"):
        if p.name.endswith(".truth.json"):
            continue
        for it in json.loads(p.read_text(encoding="utf-8"))["items"]:
            for side in ("a", "b"):
                for c in (it[side].get("cards") or []) + (it[side].get("sideboard") or []):
                    names.add(c["name"])
    for p in (config.DERIVED_DIR / "sim_cubes").glob("*.json"):
        try:
            names |= {c["name"] for c in json.loads(p.read_text(encoding="utf-8", errors="replace")).get("cards", []) if c.get("name")}
        except (ValueError, KeyError, TypeError):
            continue
    return names


def build(names: set[str], oracle_path: Path, name_map: dict | None = None) -> tuple[dict, list[str]]:
    idx = oracle_index(oracle_path)
    name_map = name_map or {}
    out, missing = {}, []
    for n in sorted(names):
        u = idx.get(normalize(n))
        if u is None and n in name_map:
            u = idx.get(normalize(name_map[n]["scryfall_name"]))
        if u is None:
            missing.append(n)
        else:
            out[n] = u
    return out, missing


def run(log=print) -> Path:
    root = config.ROOT
    nm_path = root / "labeling" / "card_names.json"
    name_map = json.loads(nm_path.read_text(encoding="utf-8"))["names"] if nm_path.exists() else {}
    names = collect_names(root)
    images, missing = build(names, config.RAW_DIR / "scryfall" / "oracle-cards.jsonl.gz", name_map)
    out = root / "labeling" / "card_images.json"
    out.write_text(json.dumps({"note": "Built by cubebot.cardimages from Scryfall bulk data; CDN URLs.",
                               "images": images}, separators=(",", ":")), encoding="utf-8")
    log(f"{len(images)} of {len(names)} card names have CDN image URLs -> {out}; missing: {missing[:20]}")
    return out
