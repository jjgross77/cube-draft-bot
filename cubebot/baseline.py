"""Pick-agreement baseline for Cube Cobra's draft model.

For each logged human pick we ask the model which pack card it would take and
report how often it agrees with the human:

- top1 / top3: human pick is the model's best / in its best three.
- popularity_top1: same, for the naive "take the most popular card" heuristic
  (17Lands: pick rate = taken / offered over the non-held-out drafts;
  Cube Cobra: the card's Cube Cobra ELO).
- contested: picks where the human did NOT take the most popular card in the
  pack. contested_top1 / contested_top3 are the model's accuracy on those.

Packs keep only cards the model knows; a pick whose taken card is unknown, or
whose pack has fewer than two known cards, is skipped and counted.
"""

from __future__ import annotations

import csv
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

from cubebot import cards
from cubebot.data import seventeenlands as sl


@dataclass
class PickRecord:
    pool: list[int]            # model indices
    pack: list[int]            # model indices, known cards only
    picked: int                # model index
    popularity: list[float]    # heuristic score per pack card
    pick_in_pack: int          # 1-based
    skill: str = "n/a"
    date: int | None = None    # ms since epoch (Cube Cobra picks)


@dataclass
class Skips:
    picked_unknown: int = 0
    pack_too_small: int = 0
    unknown_pack_cards: int = 0
    unknown_cards: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {
            "picked_card_unknown": self.picked_unknown,
            "fewer_than_two_known_pack_cards": self.pack_too_small,
            "unknown_pack_card_slots_dropped": self.unknown_pack_cards,
            "distinct_unknown_cards": len(self.unknown_cards),
            "unknown_cards_most_seen": [n for n, _ in self.unknown_cards.most_common(50)],
        }


def pick_bucket(n: int) -> str:
    return "1-5" if n <= 5 else "6-10" if n <= 10 else "11+"


# ---------------------------------------------------------------- name -> model index

def name_index(card_dict: dict[str, dict], model_index_of: dict[str, int]) -> dict[str, int]:
    """normalized card name -> model index, preferring oracles the model knows.

    When several known oracles share a name, take the one with the highest ELO.
    """
    best: dict[str, tuple[float, int]] = {}
    for oracle, info in card_dict.items():
        idx = model_index_of.get(oracle)
        name = info.get("name")
        if idx is None or not name:
            continue
        key = cards.normalize(name)
        elo = float(info.get("elo") or 0)
        if key not in best or elo > best[key][0]:
            best[key] = (elo, idx)
    return {k: v[1] for k, v in best.items()}


# ---------------------------------------------------------------- 17Lands

def holdout(draft_id: str, pct: int) -> bool:
    return zlib.crc32(draft_id.encode()) % 100 < pct


def seventeenlands_records(path, name_to_idx: dict[str, int], holdout_pct: int = 10,
                           max_picks: int | None = None) -> tuple[list[PickRecord], Skips, dict]:
    """Held-out 17Lands picks as model-space records. Pick rates come from the other drafts."""
    with sl.open_text(path) as f:
        rd = csv.reader(f)
        header = next(rd)
        col = {c: i for i, c in enumerate(header)}
        pack_cols = [(i, c[len(sl.PACK_PREFIX):]) for i, c in enumerate(header) if c.startswith(sl.PACK_PREFIX)]
        pool_cols = [(i, c[len(sl.POOL_PREFIX):]) for i, c in enumerate(header) if c.startswith(sl.POOL_PREFIX)]
        offered: Counter = Counter()
        taken: Counter = Counter()
        rows = []
        for row in rd:
            pack = [n for i, n in pack_cols if row[i] not in ("", "0")]
            pick = row[col["pick"]]
            if holdout(row[col["draft_id"]], holdout_pct):
                if max_picks is None or len(rows) < max_picks:
                    pool = [n for i, n in pool_cols if row[i] not in ("", "0")]
                    rows.append((pool, pack, pick, int(row[col["pick_number"]]) + 1,
                                 sl.skill_bucket(row[col[sl.SKILL_COLUMN]])))
            else:
                offered.update(pack)
                taken[pick] += 1
    rate = {n: taken[n] / offered[n] for n in offered}
    skips = Skips()
    out = []
    for pool, pack, pick, pnum, skill in rows:
        rec = _to_record(pool, pack, pick, pnum, skill, lambda n: name_to_idx.get(cards.normalize(n)),
                         lambda n: rate.get(n, 0.0), skips)
        if rec:
            out.append(rec)
    return out, skips, {"held_out_picks": len(rows), "pick_rate_cards": len(rate)}


def _to_record(pool, pack, pick, pnum, skill, to_idx: Callable, pop: Callable, skips: Skips) -> PickRecord | None:
    pidx = to_idx(pick)
    known = []
    for c in pack:
        i = to_idx(c)
        if i is None:
            skips.unknown_pack_cards += 1
            skips.unknown_cards[c] += 1
        else:
            known.append((c, i))
    if pidx is None:
        skips.picked_unknown += 1
        skips.unknown_cards[pick] += 1
        return None
    if len(known) < 2:
        skips.pack_too_small += 1
        return None
    return PickRecord(
        pool=[i for i in (to_idx(c) for c in pool) if i is not None],
        pack=[i for _, i in known],
        picked=pidx,
        popularity=[pop(c) for c, _ in known],
        pick_in_pack=pnum,
        skill=skill,
    )


# ---------------------------------------------------------------- Cube Cobra export picks

def pool_before_pick(p: dict) -> list[int]:
    """The drafter's pool *before* this pick.

    Most export picks (about 90% for LSVCube) log the pool after the pick, so it
    already contains the picked card. Feeding that to a model leaks the answer;
    drop one copy of the picked card when it is there.
    """
    pool = [i for i in p.get("pool") or [] if i is not None and i >= 0]
    if p.get("picked") in pool:
        pool.remove(p["picked"])
    return pool


def cubecobra_records(picks: Iterable[dict], export_oracles: Sequence[str], model_index_of: dict[str, int],
                      card_dict: dict[str, dict]) -> tuple[list[PickRecord], Skips, dict]:
    """Export-space picks -> model-space records; popularity = Cube Cobra ELO."""
    def to_idx(i):
        if i is None or i < 0 or i >= len(export_oracles):
            return None
        return model_index_of.get(export_oracles[i])

    def elo(i):
        return float((card_dict.get(export_oracles[i]) or {}).get("elo") or 0)

    def label(i):
        o = export_oracles[i] if 0 <= i < len(export_oracles) else str(i)
        return (card_dict.get(o) or {}).get("name", o)

    by_draft: dict[str, list[dict]] = defaultdict(list)
    for p in picks:
        if p.get("pack"):
            by_draft[p.get("draft")].append(p)
    skips = Skips()
    out = []
    for plist in by_draft.values():
        # Pick-in-pack from pack size: packs shrink by one card per pick.
        first = max(len(p["pack"]) for p in plist)
        for p in plist:
            pnum = first - len(p["pack"]) + 1
            pool = pool_before_pick(p)
            rec = _to_record(pool, p["pack"], p["picked"], pnum, "n/a", to_idx, elo, skips)
            if rec:
                rec.date = p.get("date")
                out.append(rec)
    # unknown cards were counted by export index; report them by name
    named: Counter = Counter()
    for k, v in skips.unknown_cards.items():
        named[label(k)] += v
    skips.unknown_cards = named
    return out, skips, {"drafts": len(by_draft)}


# ---------------------------------------------------------------- scoring

def _summ(rows: list[tuple[bool, bool, bool, bool]]) -> dict:
    n = len(rows)
    if not n:
        return {"picks": 0}
    a = np.array(rows, dtype=bool)
    top1, top3, pop1, contested = a.T
    c = contested.sum()
    return {
        "picks": n,
        "top1": round(float(top1.mean()), 4),
        "top3": round(float(top3.mean()), 4),
        "popularity_top1": round(float(pop1.mean()), 4),
        "contested_picks": int(c),
        "contested_share": round(float(c / n), 4),
        "contested_top1": round(float(top1[contested].mean()), 4) if c else None,
        "contested_top3": round(float(top3[contested].mean()), 4) if c else None,
    }


def evaluate(records: list[PickRecord], scores: list[np.ndarray]) -> dict:
    """Overall, by pick-in-pack bucket, and by skill bucket."""
    rows = []
    for r, s in zip(records, scores):
        order = np.argsort(-s, kind="stable")
        top = [r.pack[j] for j in order[:3]]
        pop_best = r.pack[int(np.argmax(r.popularity))]
        rows.append((top[0] == r.picked, r.picked in top, pop_best == r.picked, pop_best != r.picked))
    by_pick: dict[str, list] = defaultdict(list)
    by_skill: dict[str, list] = defaultdict(list)
    for r, row in zip(records, rows):
        by_pick[pick_bucket(r.pick_in_pack)].append(row)
        by_skill[r.skill].append(row)
    out = {
        "overall": _summ(rows),
        "by_pick_in_pack": {k: _summ(by_pick[k]) for k in ("1-5", "6-10", "11+") if k in by_pick},
    }
    if set(by_skill) != {"n/a"}:
        out["by_skill_bucket"] = {k: _summ(v) for k, v in sorted(by_skill.items())}
    return out
