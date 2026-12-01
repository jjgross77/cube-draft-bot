"""17Lands public data: streaming readers and dataset counts.

The draft file has one row per pick. Card columns are prefixed:
``pack_card_<name>`` (count of that card in the pack) and ``pool_<name>``
(count in the drafter's pool so far). The game file has one row per game,
with ``deck_<name>`` / ``sideboard_<name>`` columns and a ``won`` flag.
Skill lives in ``user_game_win_rate_bucket`` (the plan's chosen skill signal).
"""

from __future__ import annotations

import csv
import gzip
import io
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# sys.maxsize overflows a C long on Windows.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

PACK_PREFIX = "pack_card_"
POOL_PREFIX = "pool_"
DECK_PREFIX = "deck_"
SIDEBOARD_PREFIX = "sideboard_"
SKILL_COLUMN = "user_game_win_rate_bucket"
BASIC_LANDS = frozenset({"Plains", "Island", "Swamp", "Mountain", "Forest"})


def skill_bucket(raw: str | None) -> str:
    """17Lands stores buckets as raw floats ("0.7000000000000001"); round them."""
    if not raw:
        return "unknown"
    try:
        return f"{float(raw):.2f}"
    except ValueError:
        return "unknown"


def open_text(path: Path) -> io.TextIOBase:
    path = Path(path)
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def iter_rows(path: Path) -> Iterator[dict[str, str]]:
    """Yield rows as dicts without loading the file into memory."""
    with open_text(path) as f:
        yield from csv.DictReader(f)


def card_columns(header: list[str], prefix: str) -> list[str]:
    return [c[len(prefix):] for c in header if c.startswith(prefix)]


def read_header(path: Path) -> list[str]:
    with open_text(path) as f:
        return next(csv.reader(f))


@dataclass
class DraftCounts:
    picks: int = 0
    drafts: int = 0
    cards: int = 0
    skill_buckets: Counter = field(default_factory=Counter)
    first_seen: str | None = None
    last_seen: str | None = None

    def as_dict(self) -> dict:
        return {
            "picks": self.picks,
            "drafts": self.drafts,
            "distinct_cards": self.cards,
            "drafts_by_skill_bucket": dict(sorted(self.skill_buckets.items())),
            "first_draft_time": self.first_seen,
            "last_draft_time": self.last_seen,
        }


def count_drafts(path: Path) -> DraftCounts:
    header = read_header(path)
    out = DraftCounts(cards=len(card_columns(header, PACK_PREFIX)))
    seen: set[str] = set()
    for row in iter_rows(path):
        out.picks += 1
        did = row.get("draft_id", "")
        if did not in seen:
            seen.add(did)
            out.skill_buckets[skill_bucket(row.get(SKILL_COLUMN))] += 1
        t = row.get("draft_time")
        if t:
            if out.first_seen is None or t < out.first_seen:
                out.first_seen = t
            if out.last_seen is None or t > out.last_seen:
                out.last_seen = t
    out.drafts = len(seen)
    return out


@dataclass
class GameCounts:
    games: int = 0
    decks: int = 0
    wins: int = 0
    skill_buckets: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {
            "games": self.games,
            "distinct_decks": self.decks,
            "win_rate": round(self.wins / self.games, 4) if self.games else None,
            "games_by_skill_bucket": dict(sorted(self.skill_buckets.items())),
        }


def count_games(path: Path) -> GameCounts:
    out = GameCounts()
    decks: set[tuple[str, str]] = set()
    for row in iter_rows(path):
        out.games += 1
        out.wins += row.get("won", "").strip().lower() in ("true", "1")
        out.skill_buckets[skill_bucket(row.get(SKILL_COLUMN))] += 1
        decks.add((row.get("draft_id", ""), row.get("build_index", "")))
    out.decks = len(decks)
    return out


def card_names(path: Path) -> list[str]:
    """Card names that appear as pack columns in a draft file, minus basic lands."""
    return [c for c in card_columns(read_header(path), PACK_PREFIX) if c not in BASIC_LANDS]
