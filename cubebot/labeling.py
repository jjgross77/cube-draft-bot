"""Blind deck-comparison batches for human labeling, and scoring of the labels.

A batch file (``labeling/batches/batch_NNN.json``) is what the labeling page
loads. It holds only what a labeler may see: two decklists per item. The
outcomes live in a separate ``batch_NNN.truth.json`` that the page never reads.

Item kinds:
- ``clear``:  win-rate gap >= ``CLEAR_GAP``; the better deck is the truth.
- ``near``:   win-rate gap <= ``NEAR_GAP``; "too close to call" is a fine answer.
- ``repeat``: an item from an earlier batch shown again (sides maybe swapped),
  to measure the labeler's consistency.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

CLEAR_GAP = 0.15
NEAR_GAP = 0.03
COLOR_ORDER = ["White", "Blue", "Black", "Red", "Green", "Multicolored", "Colorless", "Lands"]
TYPE_ORDER = ["Creature", "Planeswalker", "Instant", "Sorcery", "Artifact", "Enchantment", "Battle", "Land"]
BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"}

# ---------------------------------------------------------------- card info


def card_info_from_carddict(carddict: dict[str, dict]) -> dict[str, dict]:
    """name -> {type, cmc, color} from Cube Cobra's carddict.json (front faces, no flavor names)."""
    info: dict[str, dict] = {}
    for c in carddict.values():
        if c.get("isExtra") or c.get("hasFlavorName") or c.get("language", "en") != "en":
            continue
        name = c.get("name")
        if name and name not in info:
            info[name] = {"type": c.get("type", ""), "cmc": c.get("cmc", 0), "color": c.get("colorcategory", "")}
    return info


def main_type(type_line: str) -> str:
    for t in TYPE_ORDER:
        if t in (type_line or ""):
            return t
    return "Other"


def decklist(maindeck: dict[str, int], info: dict[str, dict]) -> dict:
    """Display-ready deck: nonbasic cards sorted by type, cmc, color, name; basics summarized."""
    cards, basics = [], {}
    for name, n in maindeck.items():
        if name in BASICS:
            basics[name] = n
            continue
        i = info.get(name) or info.get(name.split(" // ")[0]) or {}
        cmc = i.get("cmc", 0) or 0
        cards.append({
            "name": name, "count": n, "type": main_type(i.get("type", "")),
            "cmc": int(cmc) if float(cmc).is_integer() else cmc,
            "color": i.get("color") or "Colorless",
        })
    cards.sort(key=lambda c: (TYPE_ORDER.index(c["type"]) if c["type"] in TYPE_ORDER else 99,
                              c["cmc"], _color_rank(c["color"]), c["name"]))
    return {"cards": cards, "basics": dict(sorted(basics.items())), "n_cards": sum(maindeck.values())}


def _color_rank(c: str) -> int:
    return COLOR_ORDER.index(c) if c in COLOR_ORDER else 99


# ---------------------------------------------------------------- sampling


def _truth_side(d: dict) -> dict:
    keys = ("key", "draft_id", "build_index", "main_colors", "splash_colors", "skill",
            "games", "wins", "losses", "win_rate", "match_wins", "match_losses")
    return {k: d[k] for k in keys}


def _pair(a: dict, b: dict, rng: random.Random) -> tuple[dict, dict]:
    return (a, b) if rng.random() < 0.5 else (b, a)


def sample_pairs(decks: list[dict], n_clear: int, n_near: int, rng: random.Random,
                 min_games: int = 6, min_group_share: float = 0.01) -> list[tuple[str, dict, dict]]:
    """Pick (kind, deck_a, deck_b) pairs.

    Deck A is drawn round-robin over main-color groups so pairs spread across
    archetypes; deck B is a random partner (any colors) from a different draft
    that meets the gap rule. No deck appears twice in a batch. Decks with no
    recorded main colors are skipped.
    """
    pool = [d for d in decks if d["games"] >= min_games and d["main_colors"]]
    by_color: dict[str, list[dict]] = defaultdict(list)
    for d in pool:
        by_color[d["main_colors"]].append(d)
    # Round-robin over the common color combinations (>= 1% of decks) so rare
    # 4-5 color piles don't get as many A slots as WR aggro.
    groups = sorted(g for g, ds in by_color.items() if len(ds) >= max(1, min_group_share * len(pool)))
    for g in groups:
        rng.shuffle(by_color[g])
    rng.shuffle(groups)
    used: set[str] = set()
    out: list[tuple[str, dict, dict]] = []

    def partner(a: dict, kind: str) -> dict | None:
        for _ in range(400):
            b = rng.choice(pool)
            if b["key"] in used or b["draft_id"] == a["draft_id"]:
                continue
            gap = abs(a["win_rate"] - b["win_rate"])
            if (kind == "clear" and gap >= CLEAR_GAP - 1e-9) or (kind == "near" and gap <= NEAR_GAP + 1e-9):
                return b
        return None

    wanted = ["clear"] * n_clear + ["near"] * n_near
    rng.shuffle(wanted)
    gi = 0
    attempts = 0
    while wanted and attempts < 50 * (n_clear + n_near + 1):
        attempts += 1
        g = groups[gi % len(groups)]
        gi += 1
        cands = [d for d in by_color[g] if d["key"] not in used]
        if not cands:
            continue
        a = cands[0]
        kind = wanted[-1]
        b = partner(a, kind)
        used.add(a["key"])  # don't retry this deck as A either way
        if b is None:
            continue
        used.add(b["key"])
        wanted.pop()
        out.append((kind, *_pair(a, b, rng)))
    return out


def make_batch(decks: list[dict], info: dict[str, dict], batch_name: str, n: int, *,
               prior: Iterable[tuple[dict, dict]] = (), repeat_share: float = 0.10,
               near_share: float = 0.25, seed: int = 0) -> tuple[dict, dict]:
    """Return (batch, truth). ``prior`` is (batch, truth) pairs from earlier batches."""
    rng = random.Random(seed)
    prior_items = [(item, truth["items"][item["id"]]) for batch, truth in prior for item in batch["items"]
                   if truth["items"].get(item["id"], {}).get("kind") != "repeat"]
    n_rep = min(len(prior_items), round(n * repeat_share)) if prior_items else 0
    n_near = round((n - n_rep) * near_share)
    n_clear = n - n_rep - n_near
    items, truth = [], {}
    for kind, a, b in sample_pairs(decks, n_clear, n_near, rng):
        wr_gap = a["win_rate"] - b["win_rate"]
        better = None if kind == "near" else ("A" if wr_gap > 0 else "B")
        items.append(({"a": decklist(a["maindeck"], info), "b": decklist(b["maindeck"], info)},
                      {"kind": kind, "better": better, "gap": round(abs(wr_gap), 4),
                       "a": _truth_side(a), "b": _truth_side(b)}))
    for item, t in rng.sample(prior_items, n_rep):
        swap = rng.random() < 0.5
        shown = {"a": item["b"], "b": item["a"]} if swap else {"a": item["a"], "b": item["b"]}
        better = t["better"] if not swap or t["better"] is None else {"A": "B", "B": "A"}[t["better"]]
        items.append((shown, {**t, "kind": "repeat", "repeat_of": item["id"], "swapped": swap,
                              "original_kind": t["kind"], "better": better,
                              "a": t["b"] if swap else t["a"], "b": t["a"] if swap else t["b"]}))
    rng.shuffle(items)
    batch = {"batch": batch_name, "kind": "known-outcome", "n": len(items), "items": []}
    tr = {"batch": batch_name, "items": {}}
    for i, (shown, t) in enumerate(items, 1):
        iid = f"{batch_name}-{i:03d}"
        batch["items"].append({"id": iid, **shown})
        tr["items"][iid] = t
    return batch, tr


def next_batch_name(batch_dir: Path) -> str:
    nums = [int(m.group(1)) for p in batch_dir.glob("batch_*.json")
            if (m := re.fullmatch(r"batch_(\d+)\.json", p.name))]
    return f"batch_{max(nums, default=0) + 1:03d}"


def load_prior(batch_dir: Path) -> list[tuple[dict, dict]]:
    out = []
    for p in sorted(batch_dir.glob("batch_*.json")):
        if p.name.endswith(".truth.json"):
            continue
        t = p.with_name(p.stem + ".truth.json")
        if t.exists():
            out.append((json.loads(p.read_text(encoding="utf-8")), json.loads(t.read_text(encoding="utf-8"))))
    return out


# ---------------------------------------------------------------- scoring


def score_labels(labels: list[dict], truth: dict[str, dict]) -> dict:
    """Compare labels ({id, choice: A|B|close, ...}) with truth items keyed by id.

    When an item was labeled more than once (e.g. after undo), the last label wins.
    """
    last: dict[str, dict] = {}
    for lab in sorted(labels, key=lambda x: x.get("timestamp") or ""):
        last[lab["id"]] = lab
    unknown = [i for i in last if i not in truth]
    res: dict = {"labeled": len(last), "unknown_ids": unknown}

    def acc(kind_filter) -> dict:
        rows = [(lab, truth[i]) for i, lab in last.items() if i in truth and kind_filter(truth[i])]
        called = [(lab, t) for lab, t in rows if lab["choice"] in ("A", "B")]
        right = sum(lab["choice"] == t["better"] for lab, t in called)
        return {
            "items": len(rows),
            "called": len(called),
            "too_close": len(rows) - len(called),
            "correct": right,
            "accuracy_when_called": round(right / len(called), 4) if called else None,
            "accuracy_counting_close_as_wrong": round(right / len(rows), 4) if rows else None,
        }

    res["clear"] = acc(lambda t: t["kind"] == "clear")
    res["repeats_of_clear"] = acc(lambda t: t["kind"] == "repeat" and t.get("original_kind") == "clear")
    near = [(lab, truth[i]) for i, lab in last.items() if i in truth and truth[i]["kind"] == "near"]
    res["near"] = {
        "items": len(near),
        "too_close": sum(lab["choice"] == "close" for lab, _ in near),
        "picked_higher_win_rate": sum(
            lab["choice"] in ("A", "B") and _higher(t) == lab["choice"] for lab, t in near),
    }
    # consistency: a repeat agrees with the original if it names the same deck (sides may be swapped)
    pairs = []
    for i, lab in last.items():
        t = truth.get(i)
        if t and t["kind"] == "repeat" and t["repeat_of"] in last:
            orig = last[t["repeat_of"]]["choice"]
            mapped = {"A": "B", "B": "A"}.get(orig, orig) if t.get("swapped") else orig
            pairs.append(mapped == lab["choice"])
    res["repeats"] = {
        "with_original_label": len(pairs),
        "consistent": sum(pairs),
        "consistency": round(sum(pairs) / len(pairs), 4) if pairs else None,
    }
    times = sorted(lab["ms"] for lab in last.values() if isinstance(lab.get("ms"), (int, float)))
    if times:
        res["median_seconds_per_item"] = round(times[len(times) // 2] / 1000, 1)
    return res


def _higher(t: dict) -> str | None:
    a, b = t["a"]["win_rate"], t["b"]["win_rate"]
    return None if a == b else ("A" if a > b else "B")
