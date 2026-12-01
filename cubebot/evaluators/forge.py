"""Forge (github.com/Card-Forge/forge) as an AI-vs-AI evaluator.

``write_dck`` exports a deck in Forge's .dck format ("[metadata] Name=..." then
"[Main]" with "N Card Name" lines; set codes are optional). ``play`` runs a
headless match with ``forge sim`` and parses the match result. Forge's AI is good
with aggro and midrange, weak with control and most combo decks (its own wiki says
so), so its results for those decks are flagged unreliable.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

FORGE_DIR = Path(r"C:\Users\jjgro\Tools\forge")
JAR = "forge-gui-desktop-2.0.16-jar-with-dependencies.jar"
JAVA = Path(r"C:\Program Files\Eclipse Adoptium\jre-17.0.21.10002-hotspot\bin\java.exe")
FRONT = re.compile(r"\s*//.*$")


def name_map() -> dict[str, str]:
    """Arena/Cube Cobra name -> Scryfall's name, for names Forge (like Scryfall) doesn't know
    (labeling/card_names.json, built by cubebot.cardnames)."""
    from cubebot import config

    p = config.ROOT / "labeling" / "card_names.json"
    if not p.exists():
        return {}
    return {k: v["scryfall_name"] for k, v in json.loads(p.read_text(encoding="utf-8"))["names"].items()}


def forge_name(card: str, aliases: dict[str, str] | None = None) -> str:
    """Forge's card name: front face, after mapping Arena-only renames to the Scryfall card."""
    aliases = name_map() if aliases is None else aliases
    name = aliases.get(card) or aliases.get(FRONT.sub("", card)) or card
    return FRONT.sub("", name)


def dck_text(deck: dict[str, int], name: str, aliases: dict[str, str] | None = None) -> str:
    aliases = name_map() if aliases is None else aliases
    lines = ["[metadata]", f"Name={name}", "[Main]"]
    for card, n in sorted(deck.items()):
        lines.append(f"{n} {forge_name(card, aliases)}")
    return "\n".join(lines) + "\n"


def write_dck(deck: dict[str, int], path: Path, name: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dck_text(deck, name or path.stem), encoding="utf-8")
    return path


@dataclass
class MatchResult:
    wins_a: int
    wins_b: int
    games: int
    seconds: float
    turns: list[int]
    errors: list[str]


_RESULT = re.compile(r"Match Result: Ai\(1\)-(.+?): (\d+) Ai\(2\)-(.+?): (\d+)")
_TURN = re.compile(r"Game Outcome: Turn (\d+)")


def parse(out: str) -> tuple[int, int, list[int]]:
    m = None
    for m in _RESULT.finditer(out):
        pass
    if m is None:
        return 0, 0, []
    return int(m.group(2)), int(m.group(4)), [int(t) for t in _TURN.findall(out)]


def play(deck_dir: Path, a: str, b: str, games: int = 10, timeout: int = 1800,
         java: Path = JAVA, forge_dir: Path = FORGE_DIR) -> MatchResult:
    """Run ``games`` AI-vs-AI games of deck a vs deck b (file names in ``deck_dir``)."""
    cmd = [str(java), "-Xmx2048m", "-Dio.netty.tryReflectionSetAccessible=true", "-Dfile.encoding=UTF-8",
           "-jar", JAR, "sim", "-D", str(deck_dir), "-d", a, b, "-n", str(games)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=forge_dir, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        out += "\nTIMEOUT"
    wa, wb, turns = parse(out)
    errs = [ln for ln in out.splitlines() if re.search(r"(?i)unsupported|not found|could not|exception|TIMEOUT", ln)][:10]
    return MatchResult(wa, wb, wa + wb, round(time.time() - t0, 1), turns, errs)


_NAMES: set[str] | None = None


def forge_names(forge_dir: Path = FORGE_DIR) -> set[str]:
    """Every card name in Forge's card database (res/cardsfolder/cardsfolder.zip)."""
    global _NAMES
    if _NAMES is None:
        import zipfile

        names = set()
        with zipfile.ZipFile(forge_dir / "res" / "cardsfolder" / "cardsfolder.zip") as z:
            for n in z.namelist():
                if n.endswith(".txt"):
                    for line in z.read(n).decode("utf-8", "replace").splitlines():
                        if line.startswith("Name:"):
                            names.add(line[5:].strip())
                            break
        _NAMES = names
    return _NAMES


def unsupported(deck: dict[str, int], names: set[str] | None = None) -> list[str]:
    """Cards in the deck Forge doesn't have (front-face names compared)."""
    names = forge_names() if names is None else names
    aliases = name_map()
    return sorted(c for c in deck if forge_name(c, aliases) not in names)
