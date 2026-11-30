"""Card features for archetype work: Scryfall oracle data, Tagger tags, text embeddings.

The embedding is meant to capture what a card *does*, not its color, so the
text we embed is color-neutral: the card's own name becomes "CARDNAME" and
colored mana symbols become a generic "{M}".
"""

from __future__ import annotations

import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

from cubebot.config import USER_AGENT

BULK_INDEX = "https://api.scryfall.com/bulk-data"
SEARCH = "https://api.scryfall.com/cards/search?q={q}&unique=cards"
BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"}
COLORS = "WUBRG"
TYPES = ["Creature", "Planeswalker", "Instant", "Sorcery", "Artifact", "Enchantment", "Land", "Battle"]

# Scryfall Tagger oracle tags with a clear archetype meaning. Fetched by search
# (one query per tag); missing tags are simply skipped.
FUNCTION_TAGS = [
    "reanimate", "self-mill", "discard-outlet", "sacrifice-outlet", "death-trigger", "aristocrats",
    "blink", "etb", "ramp", "mana-rock", "mana-dork", "cost-reducer", "ritual", "storm",
    "cantrip", "card-advantage", "draw", "tutor", "counterspell", "removal", "board-wipe", "burn",
    "token-generator", "anthem", "lifegain", "equipment", "evasion", "haste", "pump",
    "landfall", "extra-land", "land-destruction", "discard", "hand-disruption", "graveyard-hate",
    "recursion", "spellslinger", "artifact-payoff", "treasure", "clone", "steal", "extra-turn",
    "big-mana-payoff", "planeswalker-payoff", "counters-matter", "flash", "protection",
]


def _get(url: str, timeout: float = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_oracle_cards(dest_dir: Path, force: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / "oracle-cards.jsonl.gz"
    if path.exists() and not force:
        return path
    meta = json.loads(_get(BULK_INDEX))
    entry = next(d for d in meta["data"] if d["type"] == "oracle_cards")
    url = entry.get("jsonl_download_uri") or entry.get("download_uri")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(_get(url, timeout=600))
    tmp.replace(path)
    return path


def front_name(name: str) -> str:
    return name.split(" // ")[0]


def load_oracle(path: Path, wanted: set[str]) -> dict[str, dict]:
    """Scryfall oracle card objects for the wanted names (front-face names match too)."""
    out: dict[str, dict] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        text = f.read()
    cards = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    for c in cards:
        if c.get("layout") in ("art_series", "token", "double_faced_token", "emblem"):
            continue
        for n in {c["name"], front_name(c["name"])}:
            if n in wanted and n not in out:
                out[n] = c
    return out


_PIP = re.compile(r"\{(?:[WUBRG](?:/[WUBRGP])?|[2C]/[WUBRG]|[WUBRG]/P)\}")


def neutral_text(card: dict) -> str:
    """Type line + oracle text with the name and colored pips neutralized."""
    faces = card.get("card_faces") or [card]
    parts = []
    for face in faces:
        t = f"{face.get('type_line', '')}. {face.get('oracle_text', '')}"
        for n in {card["name"], face.get("name", ""), front_name(card["name"])}:
            if n:
                t = t.replace(n, "CARDNAME")
                short = n.split(",")[0]
                if len(short) > 3:
                    t = t.replace(short, "CARDNAME")
        parts.append(_PIP.sub("{M}", t))
    return " // ".join(parts)


def basic_features(card: dict) -> dict:
    faces = card.get("card_faces") or [card]
    front = faces[0]
    type_line = front.get("type_line") or card.get("type_line", "")
    colors = card.get("colors")
    if colors is None:
        colors = sorted({c for f in faces for c in (f.get("colors") or [])})
    return {
        "name": front_name(card["name"]),
        "oracle_id": card.get("oracle_id"),
        "type_line": type_line,
        "types": [t for t in TYPES if t in type_line],
        "cmc": float(card.get("cmc") or 0),
        "colors": "".join(c for c in COLORS if c in colors),
        "color_identity": "".join(c for c in COLORS if c in (card.get("color_identity") or [])),
        "keywords": card.get("keywords") or [],
        "produced_mana": "".join(c for c in "WUBRGC" if c in (card.get("produced_mana") or [])),
        "oracle_text": " // ".join(f.get("oracle_text", "") for f in faces),
        "text": neutral_text(card),
    }


def _get_retry(url: str, tries: int = 6, wait: float = 2.0) -> bytes:
    """GET with backoff on HTTP 429 (Scryfall rate-limits search harder than card lookups)."""
    import urllib.error

    for i in range(tries):
        try:
            return _get(url)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(wait * (2 ** i))
    raise RuntimeError("unreachable")


def fetch_tags(names: set[str], tags: Iterable[str] = FUNCTION_TAGS, log=print, pause: float = 0.6) -> dict[str, list[str]]:
    """name -> list of Tagger oracle tags (only for ``names``), via Scryfall search ``otag:``."""
    out: dict[str, list[str]] = {}
    for tag in tags:
        url = SEARCH.format(q=urllib.parse.quote(f"otag:{tag}"))
        hits = 0
        try:
            while url:
                time.sleep(pause)
                page = json.loads(_get_retry(url))
                for c in page.get("data", []):
                    n = front_name(c["name"])
                    if n in names:
                        out.setdefault(n, []).append(tag)
                        hits += 1
                url = page.get("next_page") if page.get("has_more") else None
        except Exception as e:  # unknown tag (404) or network trouble: skip the tag
            log(f"  tag {tag}: skipped ({e})")
            continue
        log(f"  tag {tag}: {hits} of our cards")
    return out


def features_from_carddict(name: str, c: dict) -> dict:
    """Fallback for cards Scryfall doesn't have (yet): Cube Cobra's carddict entry."""
    type_line = c.get("type", "")
    colors = "".join(x for x in COLORS if x in (c.get("colors") or []))
    text = f"{type_line}. {c.get('oracle_text', '')}".replace(name, "CARDNAME")
    return {
        "name": name, "oracle_id": c.get("oracle_id"), "type_line": type_line,
        "types": [t for t in TYPES if t in type_line], "cmc": float(c.get("cmc") or 0), "colors": colors,
        "color_identity": "".join(x for x in COLORS if x in (c.get("color_identity") or [])),
        "keywords": [], "produced_mana": "", "oracle_text": c.get("oracle_text", ""), "text": _PIP.sub("{M}", text),
    }


def embed_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    return model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
