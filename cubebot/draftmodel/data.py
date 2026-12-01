"""Pick datasets for our draft model, with each seat's history.

Everything is stored as flat numpy arrays so batches are built with a few
slices: per pick we keep its pack (card ids), the human's choice, pick
position, skill and cube; per draft we keep the ordered picks (= the pool) and
the cards that seat saw but passed (= history), each tagged with the pick
index at which it was seen. For pick ``t`` of a draft, the pool is the draft's
picks before ``t`` and the history is the passed cards seen before ``t``.

Card ids index a shared vocabulary (card names; see ``Vocab``). Id 0 is
reserved for padding.
"""

from __future__ import annotations

import csv
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from cubebot import cards as cardnames
from cubebot.data import seventeenlands as sl

ARENA, LSV = 0, 1
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0, 1, 2
SKILL_BINS = [0.0, 0.46, 0.52, 0.56, 0.60, 0.64]  # lower edges; bin index + 1, 0 = unknown


def skill_bin(skill: str | float | None) -> int:
    try:
        v = float(skill)
    except (TypeError, ValueError):
        return 0
    return 1 + max(i for i, lo in enumerate(SKILL_BINS) if v >= lo)


def crc_pct(s: str) -> int:
    return zlib.crc32(s.encode()) % 100


class Vocab:
    """Card name <-> id. Names are matched through ``cards.normalize``; id 0 = padding."""

    def __init__(self, names: Iterable[str]):
        # one entry per canonical card: an Arena-only rename and its paper card share the
        # paper card's entry (cards.normalize maps aliases by oracle id)
        groups: dict[str, list[str]] = {}
        for n in sorted(set(names)):
            groups.setdefault(cardnames.normalize(n), []).append(n)
        rep = {k: next((n for n in g if cardnames._fold(n) == k), g[0]) for k, g in groups.items()}
        self.names = ["<pad>"] + sorted(rep.values())
        self.id_of = {n: i for i, n in enumerate(self.names)}
        self.norm = {cardnames.normalize(n): i for i, n in enumerate(self.names) if i}
        for k, g in groups.items():
            for n in g:
                self.id_of.setdefault(n, self.norm[k])

    def get(self, name: str) -> int | None:
        # canonical key first, so an Arena-only rename and its paper card share one id
        i = self.norm.get(cardnames.normalize(name))
        return i if i is not None else self.id_of.get(name)

    def add(self, name: str) -> int:
        i = self.get(name)
        if i is None:
            i = len(self.names)
            self.names.append(name)
            self.id_of[name] = i
            self.norm[cardnames.normalize(name)] = i
        return i

    def __len__(self) -> int:
        return len(self.names)


@dataclass
class PickSet:
    """Picks + per-draft pool/history, all flat numpy."""

    # per pick
    draft: list[int] = field(default_factory=list)      # index into drafts
    t: list[int] = field(default_factory=list)          # pick index within the seat's draft (0-based)
    pack_no: list[int] = field(default_factory=list)    # 0-based
    pick_no: list[int] = field(default_factory=list)    # 1-based within the pack
    pack_size: list[int] = field(default_factory=list)  # cards in the pack's first pick
    skill: list[int] = field(default_factory=list)      # skill bin, 0 = unknown
    cube: list[int] = field(default_factory=list)
    split: list[int] = field(default_factory=list)
    picked: list[int] = field(default_factory=list)     # card id
    pack_off: list[int] = field(default_factory=lambda: [0])
    pack_cards: list[int] = field(default_factory=list)
    # per draft
    draft_keys: list[str] = field(default_factory=list)
    pool_off: list[int] = field(default_factory=lambda: [0])
    pool_cards: list[int] = field(default_factory=list)
    pool_t: list[int] = field(default_factory=list)
    hist_off: list[int] = field(default_factory=lambda: [0])
    hist_cards: list[int] = field(default_factory=list)
    hist_t: list[int] = field(default_factory=list)
    hist_w: list[float] = field(default_factory=list)   # lateness: how deep into its pack the card was seen

    def add_draft(self, key: str, seq: list[tuple[list[int], int, int, int, int]], *, skill: int, cube: int,
                  split: int) -> None:
        """``seq``: ordered (pack card ids, picked id, pack_no, pick_no, pack_size) for one seat."""
        d = len(self.draft_keys)
        self.draft_keys.append(key)
        for t, (pack, picked, pack_no, pick_no, size) in enumerate(seq):
            self.draft.append(d)
            self.t.append(t)
            self.pack_no.append(pack_no)
            self.pick_no.append(pick_no)
            self.pack_size.append(size)
            self.skill.append(skill)
            self.cube.append(cube)
            self.split.append(split)
            self.picked.append(picked)
            self.pack_cards += pack
            self.pack_off.append(len(self.pack_cards))
            self.pool_cards.append(picked)
            self.pool_t.append(t)
            lateness = (pick_no - 1) / max(size - 1, 1)
            for c in pack:
                if c != picked:
                    self.hist_cards.append(c)
                    self.hist_t.append(t)
                    self.hist_w.append(lateness)
            # a card picked from a pack shows up in history only through the other cards
        self.pool_off.append(len(self.pool_cards))
        self.hist_off.append(len(self.hist_cards))

    def freeze(self) -> "FrozenPicks":
        a = {k: np.asarray(v) for k, v in self.__dict__.items() if k != "draft_keys"}
        return FrozenPicks(draft_keys=list(self.draft_keys), **a)


@dataclass
class FrozenPicks:
    draft: np.ndarray
    t: np.ndarray
    pack_no: np.ndarray
    pick_no: np.ndarray
    pack_size: np.ndarray
    skill: np.ndarray
    cube: np.ndarray
    split: np.ndarray
    picked: np.ndarray
    pack_off: np.ndarray
    pack_cards: np.ndarray
    draft_keys: list[str]
    pool_off: np.ndarray
    pool_cards: np.ndarray
    pool_t: np.ndarray
    hist_off: np.ndarray
    hist_cards: np.ndarray
    hist_t: np.ndarray
    hist_w: np.ndarray

    def __len__(self) -> int:
        return len(self.picked)

    def pack(self, i: int) -> np.ndarray:
        return self.pack_cards[self.pack_off[i]:self.pack_off[i + 1]]

    def pool(self, i: int) -> np.ndarray:
        d, t = self.draft[i], self.t[i]
        lo, hi = self.pool_off[d], self.pool_off[d + 1]
        n = np.searchsorted(self.pool_t[lo:hi], t)  # picks strictly before t
        return self.pool_cards[lo:lo + n]

    def history(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        d, t = self.draft[i], self.t[i]
        lo, hi = self.hist_off[d], self.hist_off[d + 1]
        n = np.searchsorted(self.hist_t[lo:hi], t)
        return self.hist_cards[lo:lo + n], self.hist_w[lo:lo + n]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, draft_keys=np.array(self.draft_keys),
                            **{k: v for k, v in self.__dict__.items() if k != "draft_keys"})

    @classmethod
    def load(cls, path: Path) -> "FrozenPicks":
        z = np.load(path, allow_pickle=False)
        return cls(**{k: (list(z[k]) if k == "draft_keys" else z[k]) for k in z.files})


# ---------------------------------------------------------------- 17Lands


def seventeenlands_drafts(path: Path, vocab: Vocab, *, holdout_pct: int = 10, val_pct: int = 5,
                          out: PickSet | None = None) -> tuple[PickSet, dict]:
    """Group the 17Lands draft file into seats (one draft_id = one seat).

    Split by crc32(draft_id) % 100: < holdout_pct -> test (the baseline's held-out
    drafts), < holdout_pct + val_pct -> val, else train. Rows are ordered by
    (pack_number, pick_number); a draft with a missing pick is kept, its later
    pools then simply lack that card (17Lands does the same).
    """
    out = out or PickSet()
    stats = defaultdict(int)
    by_draft: dict[str, list] = defaultdict(list)
    skill_of: dict[str, int] = {}
    with sl.open_text(path) as f:
        rd = csv.reader(f)
        header = next(rd)
        col = {c: i for i, c in enumerate(header)}
        pack_cols = [(i, vocab.add(c[len(sl.PACK_PREFIX):])) for i, c in enumerate(header) if c.startswith(sl.PACK_PREFIX)]
        for row in rd:
            did = row[col["draft_id"]]
            pack = []
            for i, cid in pack_cols:
                v = row[i]
                if v not in ("", "0"):
                    pack += [cid] * int(v)
            pick = vocab.add(row[col["pick"]])
            by_draft[did].append((int(row[col["pack_number"]]), int(row[col["pick_number"]]), pack, pick))
            skill_of.setdefault(did, skill_bin(row[col[sl.SKILL_COLUMN]]))
    for did, rows in by_draft.items():
        rows.sort(key=lambda r: (r[0], r[1]))
        size_of = {}
        for pn, kn, pack, _ in rows:
            size_of[pn] = max(size_of.get(pn, 0), len(pack) + kn)  # pack size at its first pick
        seq = [(pack, pick, pn, kn + 1, size_of[pn]) for pn, kn, pack, pick in rows if pick in pack]
        stats["picks_dropped_pick_not_in_pack"] += len(rows) - len(seq)
        pct = crc_pct(did)
        split = SPLIT_TEST if pct < holdout_pct else SPLIT_VAL if pct < holdout_pct + val_pct else SPLIT_TRAIN
        out.add_draft(f"17l:{did}", seq, skill=skill_of[did], cube=ARENA, split=split)
        stats[f"drafts_split{split}"] += 1
        stats[f"picks_split{split}"] += len(seq)
    return out, dict(stats)


# ---------------------------------------------------------------- Cube Cobra (LSVCube)


def cubecobra_drafts(picks: Iterable[dict], name_of_index, vocab: Vocab, *, test_after_ms: int,
                     val_pct: int = 10, out: PickSet | None = None) -> tuple[PickSet, dict]:
    """Group export picks into seats: one ``draft`` id whose pool grows by one each pick.

    Drafts with more than one pick per pool size (several seats logged under one
    id, or duplicated rows) are dropped. Split: test = drafts whose first pick
    is after ``test_after_ms`` (the Cube Cobra model's release); val = val_pct%
    of earlier drafts by crc32; train = the rest.
    """
    out = out or PickSet()
    stats = defaultdict(int)
    by_draft: dict[str, list[dict]] = defaultdict(list)
    for p in picks:
        if p.get("pack"):
            by_draft[p["draft"]].append(p)
    for did, ps in by_draft.items():
        # Some exports repeat a seat's picks verbatim (e.g. 8 identical copies of a
        # 45-pick seat); keep one copy of each (pool size, pick, pack).
        uniq = {(len(p.get("pool") or []), p["picked"], tuple(p["pack"])): p for p in ps}
        if len(uniq) < len(ps):
            stats["duplicate_picks_removed"] += len(ps) - len(uniq)
            ps = list(uniq.values())
        ps.sort(key=lambda p: len(p.get("pool") or []))
        sizes = [len(p.get("pool") or []) for p in ps]
        # Older exports log the pool *after* the pick (sizes start at 1); either way
        # the pool is rebuilt from the picks, so we only need one pick per size.
        if len(set(sizes)) != len(sizes) or sizes[0] not in (0, 1):
            stats["drafts_dropped_not_one_seat"] += 1
            continue
        first = max(len(p["pack"]) for p in ps)
        seq = []
        pack_no, prev = 0, None
        for p in ps:
            pack = [vocab.add(n) for n in (name_of_index(i) for i in p["pack"]) if n]
            pick_name = name_of_index(p["picked"])
            if prev is not None and len(p["pack"]) >= prev:
                pack_no += 1  # pack size went back up: a new pack round
            prev = len(p["pack"])
            if not pick_name:
                stats["picks_dropped_unknown_index"] += 1
                continue
            pick = vocab.add(pick_name)
            if pick not in pack:
                stats["picks_dropped_pick_not_in_pack"] += 1
                continue
            seq.append((pack, pick, pack_no, first - len(p["pack"]) + 1, first))
        if not seq:
            continue
        date = min(p.get("date") or 0 for p in ps)
        split = SPLIT_TEST if date > test_after_ms else SPLIT_VAL if crc_pct(did) < val_pct else SPLIT_TRAIN
        out.add_draft(f"cc:{did}", seq, skill=0, cube=LSV, split=split)
        stats[f"drafts_split{split}"] += 1
        stats[f"picks_split{split}"] += len(seq)
    return out, dict(stats)
