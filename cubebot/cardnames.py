"""Card names that Scryfall's ``cards/named?exact=`` can't resolve, and a name -> Scryfall id map.

Arena, 17Lands and Cube Cobra sometimes use a name Scryfall doesn't index as the card's
name: Arena-only Universes Beyond renames from "Through the Omenpaths" (e.g. "Goben,
Gene-Splice Savant" is Scryfall's "Norman Osborn // Green Goblin"), flavor names, and
printed names. ``build_map`` checks every name with ``cards/collection`` (75 per request)
and resolves the misses through Cube Cobra's carddict (it stores the Scryfall id of the
printing), then Scryfall search on exact printed/flavor name, then fuzzy lookup.

Output: labeling/card_names.json = {name: {"id": scryfall id, "scryfall_name": ...,
"how": ...}} for the names that need it; pages use it for images and the Forge exporter
for Forge's name.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

from cubebot.config import USER_AGENT

API = "https://api.scryfall.com"


def _req(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                                          **({"Content-Type": "application/json"} if data else {})})
    for i in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return json.loads(e.read() or b"{}")
            if e.code == 429:
                time.sleep(2 ** i)
                continue
            raise
    raise RuntimeError(f"Scryfall kept refusing {url}")


def unresolved(names: Iterable[str], pause: float = 0.12) -> list[str]:
    """Names (front face) that ``cards/collection`` can't find by exact name."""
    names = sorted({n.split(" // ")[0] for n in names if n})
    missing = []
    for i in range(0, len(names), 75):
        chunk = names[i:i + 75]
        res = _req(f"{API}/cards/collection", {"identifiers": [{"name": n} for n in chunk]})
        missing += [nf.get("name") for nf in res.get("not_found", [])]
        time.sleep(pause)
    return missing


def resolve(name: str, carddict_by_name: dict[str, dict]) -> dict | None:
    c = carddict_by_name.get(name)
    if c and c.get("scryfall_id"):
        card = _req(f"{API}/cards/{c['scryfall_id']}")
        if card.get("object") == "card":
            return {"id": card["id"], "scryfall_name": card["name"], "how": "cube cobra printing"}
    q = urllib.parse.quote(f'!"{name}"')
    res = _req(f"{API}/cards/search?q={q}&include_extras=true&unique=prints")
    if res.get("data"):
        card = res["data"][0]
        return {"id": card["id"], "scryfall_name": card["name"], "how": "search (printed/flavor name)"}
    card = _req(f"{API}/cards/named?fuzzy={urllib.parse.quote(name)}")
    if card.get("object") == "card":
        return {"id": card["id"], "scryfall_name": card["name"], "how": "fuzzy"}
    return None


def build_map(names: Iterable[str], carddict: dict[str, dict] | None, log=print) -> tuple[dict, list[str]]:
    names = list(names)
    miss = unresolved(names)
    log(f"{len(set(names))} names checked, {len(miss)} don't resolve by exact name")
    by_name: dict[str, dict] = {}
    for c in (carddict or {}).values():
        if not c.get("isExtra"):
            by_name.setdefault(c.get("name"), c)
    out, still = {}, []
    for n in miss:
        r = resolve(n, by_name)
        time.sleep(0.12)
        if r:
            out[n] = r
        else:
            still.append(n)
    return out, still


def collect_names(root: Path, cube_lists: dict[str, list[str]]) -> set[str]:
    names: set[str] = set()
    for p in (root / "labeling" / "batches").glob("batch_*.json"):
        if p.name.endswith(".truth.json"):
            continue
        b = json.loads(p.read_text(encoding="utf-8"))
        for it in b["items"]:
            for side in ("a", "b"):
                names |= {c["name"] for c in it[side]["cards"]}
    for lst in cube_lists.values():
        names |= set(lst)
    return names
