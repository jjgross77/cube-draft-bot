"""Deck records from the 17Lands game file.

One record per (draft_id, build_index): the maindeck the drafter registered,
its colors, and how it did. 17Lands writes one row per game with the deck in
``deck_<name>`` count columns, so a deck's games are all the rows that share
(draft_id, build_index).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from cubebot.data import seventeenlands as sl



@dataclass
class Deck:
    draft_id: str
    build_index: str
    main_colors: str
    splash_colors: str
    skill: str
    maindeck: dict[str, int]
    sideboard: dict[str, int] = field(default_factory=dict)  # the rest of the pool (17Lands sideboard_ columns)
    games: int = 0
    wins: int = 0
    matches: dict[str, list[int]] = field(default_factory=dict)  # match_number -> [wins, losses]

    @property
    def key(self) -> str:
        return f"{self.draft_id}:{self.build_index}"

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    def record(self) -> dict:
        mw = sum(1 for w, l in self.matches.values() if w > l)
        ml = sum(1 for w, l in self.matches.values() if l > w)
        d = asdict(self)
        d.pop("matches")
        d.update(
            key=self.key,
            losses=self.games - self.wins,
            win_rate=round(self.win_rate, 4),
            match_wins=mw,
            match_losses=ml,
            n_cards=sum(self.maindeck.values()),
        )
        return d


def iter_decks(path: Path) -> Iterator[Deck]:
    """Group game rows into decks. The maindeck and sideboard are taken from the deck's first game."""
    decks: dict[tuple[str, str], Deck] = {}
    with sl.open_text(path) as f:
        rd = csv.reader(f)
        header = next(rd)
        col = {c: i for i, c in enumerate(header)}
        deck_cols = [(i, c[len(sl.DECK_PREFIX):]) for i, c in enumerate(header) if c.startswith(sl.DECK_PREFIX)]
        side_cols = [(i, c[len(sl.SIDEBOARD_PREFIX):]) for i, c in enumerate(header) if c.startswith(sl.SIDEBOARD_PREFIX)]
        for row in rd:
            k = (row[col["draft_id"]], row[col["build_index"]])
            d = decks.get(k)
            if d is None:
                main = {n: int(row[i]) for i, n in deck_cols if row[i] not in ("", "0")}
                side = {n: int(row[i]) for i, n in side_cols if row[i] not in ("", "0")}
                d = decks[k] = Deck(
                    draft_id=k[0], build_index=k[1],
                    main_colors=row[col["main_colors"]], splash_colors=row[col["splash_colors"]],
                    skill=sl.skill_bucket(row[col[sl.SKILL_COLUMN]]), maindeck=main, sideboard=side,
                )
            won = row[col["won"]].strip().lower() in ("true", "1")
            d.games += 1
            d.wins += won
            m = d.matches.setdefault(row[col["match_number"]], [0, 0])
            m[0 if won else 1] += 1
    yield from decks.values()


def build_decks(path: Path, min_games: int = 6) -> tuple[list[dict], dict]:
    """Deck records with at least ``min_games`` games, plus summary stats."""
    kept, all_games = [], Counter()
    for d in iter_decks(path):
        all_games[min(d.games, 20)] += 1
        if d.games >= min_games:
            kept.append(d.record())
    return kept, summarize(kept, all_games, min_games)


RUN_MAX_WINS = 7
RUN_MAX_LOSSES = 3


def build_runs(path: Path) -> tuple[list[dict], dict]:
    """One record per finished Premier Draft run, with its final record.

    A run (one draft_id) ends at 7 wins or 3 losses; runs that never got there
    in the data are unfinished and dropped, and so are the few with impossible
    records (7-3, x-4, 8-x). A run's games can be split across
    rebuilds (build_index); we keep only runs played with a single build so
    the final record belongs to one decklist. Each record is that deck's
    record plus ``run_wins`` / ``run_losses`` / ``final_record`` ("7-1").
    """
    by_draft: dict[str, list[Deck]] = {}
    for d in iter_decks(path):
        by_draft.setdefault(d.draft_id, []).append(d)
    runs, finished, multi_build, anomalous = [], Counter(), 0, Counter()
    for draft_id, ds in by_draft.items():
        wins = sum(d.wins for d in ds)
        losses = sum(d.games - d.wins for d in ds)
        if wins < RUN_MAX_WINS and losses < RUN_MAX_LOSSES:
            continue  # unfinished
        rec = f"{wins}-{losses}"
        if not ((wins == RUN_MAX_WINS and losses < RUN_MAX_LOSSES)
                or (losses == RUN_MAX_LOSSES and wins < RUN_MAX_WINS)):
            anomalous[rec] += 1  # e.g. 7-3, 2-4, 8-2: duplicated or mislabeled games
            continue
        finished[rec] += 1
        if len(ds) > 1:
            multi_build += 1
            continue
        runs.append({**ds[0].record(), "run_wins": wins, "run_losses": losses, "final_record": rec})
    kept = Counter(r["final_record"] for r in runs)
    order = sorted(set(finished), key=lambda r: tuple(int(x) for x in r.split("-")))
    summary = {
        "runs_total": len(by_draft),
        "runs_finished": sum(finished.values()),
        "runs_unfinished": len(by_draft) - sum(finished.values()) - sum(anomalous.values()),
        "runs_impossible_record_dropped": dict(sorted(anomalous.items())),
        "finished_with_rebuilds_dropped": multi_build,
        "runs_kept": len(runs),
        "finished_by_final_record": {r: finished[r] for r in order},
        "kept_by_final_record": {r: kept[r] for r in order if kept[r]},
        "main_colors_top": dict(Counter(r["main_colors"] or "?" for r in runs).most_common(15)),
    }
    return runs, summary


def summarize(decks: list[dict], games_hist: Counter, min_games: int) -> dict:
    wr_hist = Counter(min(int(d["win_rate"] * 10), 9) for d in decks)
    colors = Counter(d["main_colors"] or "?" for d in decks)
    n = len(decks)
    rates = sorted(d["win_rate"] for d in decks)
    return {
        "decks_total": sum(games_hist.values()),
        "games_per_deck_hist": {("20+" if k == 20 else str(k)): v for k, v in sorted(games_hist.items())},
        "min_games": min_games,
        "decks_kept": n,
        "games_in_kept_decks": sum(d["games"] for d in decks),
        "win_rate_mean": round(sum(rates) / n, 4) if n else None,
        "win_rate_quantiles": {q: rates[min(n - 1, int(q * n))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if n else {},
        "win_rate_hist": {f"{k / 10:.1f}-{(k + 1) / 10:.1f}": wr_hist[k] for k in range(10)},
        "main_colors_top": dict(colors.most_common(15)),
    }


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
