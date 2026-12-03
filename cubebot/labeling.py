"""Blind deck-comparison batches for human labeling, and scoring of the labels.

A batch file (``labeling/batches/batch_NNN.json``) is what the labeling page
loads. It holds only what a labeler may see: two decklists per item. The
outcomes live in a separate ``batch_NNN.truth.json`` that the page never reads.

Truth methods:
- ``final-record`` (default): each finished Premier Draft run's final record
  (ends at 7 wins or 3 losses). ``clear`` pairs a 6-7 win run with a 0-1 win
  run; ``near`` pairs two runs with the identical final record.
- ``win-rate`` (original): decks with 6+ games; ``clear`` = win-rate gap >=
  ``CLEAR_GAP``, ``near`` = gap <= ``NEAR_GAP``.

Item kinds:
- ``clear``:  the better deck is the truth.
- ``near``:   "too close to call" is a fine answer.
- ``repeat``: an item from an earlier batch shown again (sides maybe swapped),
  to measure the labeler's consistency.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

CLEAR_GAP = 0.15      # win-rate truth
NEAR_GAP = 0.03
# Archetype class of each lane (lanes.json order) for within-archetype batches.
LANE_CLASS = {1: "synergy/combo", 2: "midrange", 3: "aggro", 4: "control", 5: "aggro", 6: "synergy/combo",
              7: "control", 8: "synergy/combo", 9: "synergy/combo", 10: "synergy/combo", 11: "control",
              12: "synergy/combo", 13: "midrange", 14: "synergy/combo", 15: "aggro"}
# Short readable lane names for the labeling page (lanes.json names are auto-generated).
LANE_LABEL = {1: "Artifact mana", 2: "Black creatures + removal", 3: "White weenie", 4: "Wraths + planeswalker control",
              5: "Burn / red aggro", 6: "Storm / rituals", 7: "Counterspell control", 8: "Reanimator",
              9: "Sorcery combo / card draw", 10: "Big creatures / cheat into play", 11: "Card draw / planeswalkers",
              12: "Green ramp", 13: "Discard", 14: "Artifact synergy", 15: "Evasive midrange"}
HIGH_WINS = 6         # final-record truth: 6-7 win runs ...
LOW_WINS = 1          # ... vs 0-1 win runs that ended at 3 losses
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


_COLOR_NAME = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
_ORACLE_INFO: dict[str, dict] | None = None


def card_info_from_oracle(card: dict) -> dict:
    """{type, cmc, color, cost} for a Scryfall card object, shaped like Cube Cobra's carddict entries (plus the
    front face's mana cost, which places X spells on the curve)."""
    faces = card.get("card_faces") or [card]
    colors = card.get("colors") if card.get("colors") is not None else faces[0].get("colors") or []
    tl = card.get("type_line") or faces[0].get("type_line", "")
    color = ("Multicolored" if len(colors) > 1 else _COLOR_NAME[colors[0]] if colors
             else "Lands" if "Land" in tl.split(" // ")[0] else "Colorless")
    cost = faces[0].get("mana_cost") or card.get("mana_cost") or ""
    return {"type": tl, "cmc": card.get("cmc", 0) or 0, "color": color, "cost": cost}


def oracle_info(name: str) -> dict | None:
    """Fallback for cards newer than the cached Cube Cobra card info (otherwise they show as 0-drops of
    type Other): the local Scryfall oracle file, loaded once."""
    global _ORACLE_INFO
    if _ORACLE_INFO is None:
        _ORACLE_INFO = {}
        try:
            from cubebot import config

            src = config.RAW_DIR / "scryfall" / "oracle-cards.jsonl.gz"
            if src.exists():  # never downloads here
                import gzip

                with gzip.open(src, "rt", encoding="utf-8") as f:
                    text = f.read()
                cards = (json.loads(text) if text.lstrip().startswith("[")
                         else [json.loads(x) for x in text.splitlines() if x.strip()])
                for c in cards:
                    if c.get("layout") in ("art_series", "token", "double_faced_token", "emblem"):
                        continue
                    for n in {c["name"], c["name"].split(" // ")[0]}:
                        _ORACLE_INFO.setdefault(n, card_info_from_oracle(c))
        except Exception as e:  # no oracle file (tests, cloud): leave the card unknown
            print(f"warning: no oracle fallback for card info ({e})")
    return _ORACLE_INFO.get(name) or _ORACLE_INFO.get(name.split(" // ")[0])


def main_type(type_line: str) -> str:
    """The section a card is listed under. Anything whose front face is a land (Urza's Saga,
    artifact lands, Dryad Arbor) goes with the lands; spell // land cards stay spells."""
    if "Land" in (type_line or "").split(" // ")[0]:
        return "Land"
    for t in TYPE_ORDER:
        if t in (type_line or ""):
            return t
    return "Other"


def decklist(maindeck: dict[str, int], info: dict[str, dict], sideboard: dict[str, int] | None = None,
             facts: dict | None = None) -> dict:
    """Display-ready deck: nonbasic cards sorted by type, cmc, color, name; basics summarized.

    ``sideboard`` (the rest of the pool, basics dropped) is shown collapsed under the deck when given."""
    out = _cards(maindeck, info, facts)
    if sideboard:
        sb = _cards({k: v for k, v in sideboard.items() if k not in BASICS and v > 0}, info, facts)
        out["sideboard"] = sb["cards"]
    return out


def x_slot(name: str, type_line: str, cmc: float, facts: dict | None = None) -> float:
    """The curve slot a card is shown at: its main (highest-weight) slot from ``deckfeatures.slot_weights`` when
    card facts are given; otherwise X spells via the oracle mana cost and other cards at their mana value."""
    from cubebot import deckfeatures as dfx

    f = (facts or {}).get(name)
    if f is not None and not f.is_land and not f.mdfc_land:  # usual slot: Force of Will 0, Three Steps Ahead 3
        w = dfx.slot_weights(f)
        return max(w, key=lambda k: (w[k], -k)) if w else cmc
    if f is None:
        cost = (oracle_info(name) or {}).get("cost") or ""
        if "{X}" not in cost:
            return cmc
        f = dfx.CardFacts(name, [t for t in type_line.split(" // ")[0].split() if t[:1].isupper() and t != "—"], cmc, cost=cost)
    w = dfx.x_weights(f)
    return max(w, key=lambda k: (w[k], -k)) if w else cmc


def _cards(maindeck: dict[str, int], info: dict[str, dict], facts: dict | None = None) -> dict:
    cards, basics = [], {}
    for name, n in maindeck.items():
        if name in BASICS:
            basics[name] = n
            continue
        i = info.get(name) or info.get(name.split(" // ")[0]) or oracle_info(name) or {}
        cmc = x_slot(name, i.get("type", ""), i.get("cmc", 0) or 0, facts)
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
            "games", "wins", "losses", "win_rate", "match_wins", "match_losses",
            "run_wins", "run_losses", "final_record")
    return {k: d[k] for k in keys if k in d}


def _pair(a: dict, b: dict, rng: random.Random) -> tuple[dict, dict]:
    return (a, b) if rng.random() < 0.5 else (b, a)


def _color_groups(pool: list[dict], rng: random.Random, min_group_share: float,
                  key=lambda d: d["main_colors"]) -> tuple[list, dict]:
    by_color: dict = defaultdict(list)
    for d in pool:
        by_color[key(d)].append(d)
    # Round-robin over the common groups (>= min_group_share of decks): color combinations by default,
    # so rare 4-5 color piles don't get as many A slots as WR aggro; archetypes for within-archetype
    # batches, so each archetype gets about the same number of pairs whatever its popularity.
    groups = sorted(g for g, ds in by_color.items() if len(ds) >= max(1, min_group_share * len(pool)))
    for g in groups:
        rng.shuffle(by_color[g])
    rng.shuffle(groups)
    return groups, by_color


def _draw(wanted: list, pool: list[dict], rng: random.Random, a_ok, partners,
          min_group_share: float, key=lambda d: d["main_colors"]) -> list[tuple[str, dict, dict]]:
    """Generic pair drawer.

    ``wanted`` is a list of (kind, target) slots. Deck A comes round-robin over
    color groups and must satisfy ``a_ok(slot, a)``; deck B is drawn from
    ``partners(slot, a)``. Decks never repeat within a batch, and the two decks
    of a pair always come from different drafts.
    """
    groups, by_color = _color_groups(pool, rng, min_group_share, key)
    used: set[str] = set()
    out: list[tuple[str, dict, dict]] = []
    wanted = list(wanted)
    rng.shuffle(wanted)
    gi = attempts = 0
    while wanted and groups and attempts < 200 * (len(wanted) + 1):
        attempts += 1
        g = groups[gi % len(groups)]
        gi += 1
        slot = wanted[-1]
        a = next((d for d in by_color[g] if d["key"] not in used and a_ok(slot, d)), None)
        if a is None:
            continue
        used.add(a["key"])  # don't retry this deck as A either way
        cands = [b for b in partners(slot, a) if b["key"] not in used and b["draft_id"] != a["draft_id"]]
        if not cands:
            continue
        b = rng.choice(cands)
        used.add(b["key"])
        wanted.pop()
        out.append((slot[0], *_pair(a, b, rng)))
    return out


def sample_pairs(decks: list[dict], n_clear: int, n_near: int, rng: random.Random,
                 min_games: int = 6, min_group_share: float = 0.01) -> list[tuple[str, dict, dict]]:
    """Win-rate truth (the original method): clear = gap >= CLEAR_GAP, near = gap <= NEAR_GAP.

    Pool: decks with >= ``min_games`` games and recorded main colors.
    """
    pool = [d for d in decks if d["games"] >= min_games and d["main_colors"]]

    def partners(slot, a):
        if slot[0] == "clear":
            return [b for b in pool if abs(a["win_rate"] - b["win_rate"]) >= CLEAR_GAP - 1e-9]
        return [b for b in pool if abs(a["win_rate"] - b["win_rate"]) <= NEAR_GAP + 1e-9]

    wanted = [("clear", None)] * n_clear + [("near", None)] * n_near
    return _draw(wanted, pool, rng, lambda slot, a: True, partners, min_group_share)


def sample_pairs_final(runs: list[dict], n_clear: int, n_near: int, rng: random.Random,
                       min_group_share: float = 0.01, group_of: dict[str, tuple] | None = None,
                       low_wins: tuple[int, int] = (0, LOW_WINS)) -> list[tuple[str, dict, dict]]:
    """Final-record truth: clear = a 6-7 win run vs a 0-1 win (x-3) run (``low_wins`` sets that range,
    e.g. (2, 4) for subtler pairs of competent decks);
    near = two runs with the identical final record, cycling through records.

    Pool: finished runs (``decks.build_runs``) with recorded main colors.
    """
    pool = [r for r in runs if r["main_colors"]]
    high = [r for r in pool if r["run_wins"] >= HIGH_WINS]
    is_low = lambda r: low_wins[0] <= r["run_wins"] <= low_wins[1] and r["run_losses"] >= 3  # noqa: E731
    low = [r for r in pool if is_low(r)]
    by_rec: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        by_rec[r["final_record"]].append(r)
    records = sorted((rec for rec, rs in by_rec.items() if len(rs) >= 2 and int(rec.split("-")[0]) >= low_wins[0]),
                     key=lambda r: tuple(int(x) for x in r.split("-")))

    def a_ok(slot, a):
        if slot[0] == "clear":
            return a["run_wins"] >= HIGH_WINS or is_low(a)
        return a["final_record"] == slot[1]

    def partners(slot, a):
        cands = (low if a["run_wins"] >= HIGH_WINS else high) if slot[0] == "clear" else by_rec[slot[1]]
        if group_of is None:
            return cands
        return same_archetype(a, cands, group_of)

    wanted = [("clear", None)] * n_clear + [("near", records[i % len(records)]) for i in range(n_near)]
    if group_of is not None:  # only decks with a known archetype can be paired within one;
        pool = [r for r in pool if r["key"] in group_of]  # balance pairs across archetypes
        return _draw(wanted, pool, rng, a_ok, partners, min(min_group_share, 0.005), key=lambda r: group_of[r["key"]][0])
    return _draw(wanted, pool, rng, a_ok, partners, min_group_share)


def same_archetype(a: dict, cands: list[dict], group_of: dict[str, tuple], min_lane: int = 5) -> list[dict]:
    """Partners with the same main lane (or, if fewer than ``min_lane``, the same lane class),
    preferring ones that share a main color."""
    lane, _, cls = group_of[a["key"]]
    same_lane = [b for b in cands if b["key"] in group_of and group_of[b["key"]][0] == lane]
    pool = same_lane if len(same_lane) >= min_lane else [b for b in cands if b["key"] in group_of and group_of[b["key"]][2] == cls]
    colors = set(a["main_colors"])
    shared = [b for b in pool if colors & set(b["main_colors"])]
    return shared if len(shared) >= 3 else pool


def make_batch(decks: list[dict], info: dict[str, dict], batch_name: str, n: int, *,
               prior: Iterable[tuple[dict, dict]] = (), repeat_share: float = 0.10,
               near_share: float = 0.25, seed: int = 0, truth: str = "final-record",
               group_of: dict[str, tuple] | None = None, low_wins: tuple[int, int] = (0, 1),
               facts: dict | None = None) -> tuple[dict, dict]:
    """Return (batch, truth).

    ``truth="final-record"``: ``decks`` are finished runs from ``decks.build_runs``.
    ``truth="win-rate"``: ``decks`` are 6+ game decks from ``decks.build_decks``.
    ``prior`` is (batch, truth) pairs from earlier batches, for repeats.
    ``group_of``: deck key -> (lane id, lane name, lane class); when given, both decks of a
    pair share a main lane (or at least a lane class) and the item shows that archetype.
    """
    rng = random.Random(seed)
    prior_items = [(item, t["items"][item["id"]]) for batch, t in prior for item in batch["items"]
                   if t["items"].get(item["id"], {}).get("kind") != "repeat"]
    n_rep = min(len(prior_items), round(n * repeat_share)) if prior_items else 0
    n_near = round((n - n_rep) * near_share)
    n_clear = n - n_rep - n_near
    if truth == "final-record":
        pairs = sample_pairs_final(decks, n_clear, n_near, rng, group_of=group_of, low_wins=low_wins)
        score = lambda d: d["run_wins"]  # noqa: E731
    elif truth == "win-rate":
        pairs = sample_pairs(decks, n_clear, n_near, rng)
        score = lambda d: d["win_rate"]  # noqa: E731
    else:
        raise ValueError(f"unknown truth method: {truth}")
    items = []
    for kind, a, b in pairs:
        diff = score(a) - score(b)
        better = None if kind == "near" else ("A" if diff > 0 else "B")
        shown = {"a": decklist(a["maindeck"], info, a.get("sideboard"), facts),
                 "b": decklist(b["maindeck"], info, b.get("sideboard"), facts)}
        extra = {}
        if group_of is not None:
            la, lb = group_of[a["key"]], group_of[b["key"]]
            same = "lane" if la[0] == lb[0] else "class"
            shown["archetype"] = {"name": la[1] if same == "lane" else la[2], "class": la[2], "same": same}
            extra = {"lane_a": la[1], "lane_b": lb[1], "class": la[2]}
        items.append((shown, {"kind": kind, "better": better, "truth": truth, "gap": round(abs(diff), 4),
                              "a": _truth_side(a), "b": _truth_side(b), **extra}))
    for item, t in rng.sample(prior_items, n_rep):
        swap = rng.random() < 0.5
        shown = {"a": item["b"], "b": item["a"]} if swap else {"a": item["a"], "b": item["b"]}
        better = t["better"] if not swap or t["better"] is None else {"A": "B", "B": "A"}[t["better"]]
        items.append((shown, {**t, "kind": "repeat", "repeat_of": item["id"], "swapped": swap,
                              "original_kind": t["kind"], "better": better,
                              "a": t["b"] if swap else t["a"], "b": t["a"] if swap else t["b"]}))
    rng.shuffle(items)
    batch = {"batch": batch_name, "kind": "within-archetype" if group_of is not None else "known-outcome",
             "ratings": RATING_ATTRS if group_of is not None else None, "n": len(items), "items": []}
    tr = {"batch": batch_name, "truth": truth, "items": {}}
    for i, (shown, t) in enumerate(items, 1):
        iid = f"{batch_name}-{i:03d}"
        batch["items"].append({"id": iid, **shown})
        tr["items"][iid] = t
    return batch, tr


RATING_ATTRS = [
    {"key": "mana", "label": "Mana base", "hint": "colors, fixing, land count"},
    {"key": "curve", "label": "Curve / speed", "hint": "early plays, top end"},
    {"key": "interaction", "label": "Interaction", "hint": "removal, counters, disruption"},
    {"key": "plan", "label": "Plan to win", "hint": "finishers, threat density"},
    {"key": "cohesion", "label": "Cohesion", "hint": "synergy, enabler/payoff balance"},
]


def lane_groups(membership_npz: Path, lanes_json: Path) -> dict[str, tuple]:
    """17Lands run key -> (main lane id, lane name, lane class)."""
    import numpy as np

    z = np.load(membership_npz)
    names = [l["name"].replace(" (provisional)", "") for l in json.loads(lanes_json.read_text(encoding="utf-8"))["lanes"]]
    out = {}
    for k, m in zip(z["arena_keys"], z["arena"]):
        j = int(np.argmax(m)) + 1
        out[str(k)] = (j, LANE_LABEL.get(j, names[j - 1]), LANE_CLASS[j])
    return out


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


# ---------------------------------------------------------------- attribute ratings

# Which measured deck features each rated attribute should track (sign: + means "higher is better").
ATTRIBUTE_FEATURES = {
    "mana": ["castability (−shortfall)", "goldfish: no color screw", "fixers"],
    "curve": ["goldfish: on-curve turns", "goldfish: mana by turn 4", "low curve (−mean cmc)"],
    "interaction": ["interaction count"],
    "plan": ["finishers"],
    "cohesion": ["lane focus", "main-lane enabler/payoff balance"],
    "overall": ["outcome model (0.66 pilot)", "actual game win rate", "actual wins in run"],
}


def spearman(x, y) -> float | None:
    import numpy as np

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return None
    rx, ry = x.argsort().argsort(), y.argsort().argsort()
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


def rating_correlations(labels: list[dict], truth: dict[str, dict], features_of) -> dict:
    """Spearman correlation of each rated attribute with the matching measured features
    (and every attribute with actual wins). ``features_of(deck_key) -> {feature: value}``."""
    last: dict[str, dict] = {}
    for lab in sorted(labels, key=lambda x: x.get("timestamp") or ""):
        last[lab["id"]] = lab
    rows = []  # (attribute ratings, features) per rated deck
    for i, lab in last.items():
        t = truth.get(i)
        if not t or not lab.get("ratings"):
            continue
        for side in ("a", "b"):
            r = lab["ratings"].get(side) or {}
            if r:
                rows.append((r, features_of(t[side]["key"])))
    out = {"rated_decks": len(rows), "attributes": {}}
    for attr, feats in ATTRIBUTE_FEATURES.items():
        pairs = [(r[attr], f) for r, f in rows if attr in r]
        entry = {"n": len(pairs)}
        for feat in feats + (["actual wins in run"] if attr != "overall" else []):
            entry[feat] = spearman([a for a, _ in pairs], [f[feat] for _, f in pairs])
        out["attributes"][attr] = entry
    return out


# ---------------------------------------------------------------- critique of the deck judge


def critique_stats(labels: list[dict], judged: dict[str, dict]) -> dict:
    """How the labeler's choices and ✓/✗ marks line up with the deck judge's take.

    ``judged``: item id -> the item's ``judge`` block. Reports: his A/B/close choice vs the judge's call;
    explicit agree/disagree on the call; and agree/disagree counts per flag id, per score attribute and
    for key cards."""
    from collections import defaultdict

    last: dict[str, dict] = {}
    for lab in sorted(labels, key=lambda x: x.get("timestamp") or ""):
        last[lab["id"]] = lab
    same = n_choice = 0
    call_votes = {"agree": 0, "disagree": 0}
    by: dict[str, dict[str, int]] = defaultdict(lambda: {"agree": 0, "disagree": 0})
    for i, lab in last.items():
        j = judged.get(i)
        if not j:
            continue
        ch = lab.get("choice")
        if ch:
            n_choice += 1
            same += (ch == "C" and j["call"] == "close") or ch == j["call"]
        crit = lab.get("critique") or {}
        if crit.get("call") in call_votes:
            call_votes[crit["call"]] += 1
        for key, v in (crit.get("marks") or {}).items():
            if v not in ("agree", "disagree"):
                continue
            parts = key.split(":", 2)  # side:kind:name
            if len(parts) == 3:
                group = {"score": f"score:{parts[2]}", "flag": f"flag:{parts[2]}", "card": "key_card"}.get(parts[1], parts[1])
                by[group][v] += 1
    rate = lambda d: round(d["agree"] / (d["agree"] + d["disagree"]), 3) if d["agree"] + d["disagree"] else None  # noqa: E731
    return {"items_judged_and_labeled": sum(1 for i in last if i in judged),
            "choice_matches_call": {"n": n_choice, "rate": round(same / n_choice, 3) if n_choice else None},
            "explicit_call_votes": {**call_votes, "agree_rate": rate(call_votes)},
            "marks": {k: {**v, "agree_rate": rate(v)} for k, v in sorted(by.items())}}


# ---------------------------------------------------------------- blind bot-vs-bot batches


def _seats(path: Path) -> dict[tuple[int, int], dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            for st in r["seats"]:
                out[(r["seed"], st["seat"])] = st
    return out


def pods_batch(pods_dir: Path, plan: dict[str, int], info: dict[str, dict], batch_name: str, *,
               bot_a: str = "ours_needs", bot_b: str = "cubecobra", seed: int = 0,
               close_share: float = 0.6, facts: dict | None = None) -> tuple[dict, dict]:
    """Blind pairs from full-table pod runs of two bots on the same seeds: for each cube in ``plan``
    (cube -> pairs), the decks of the same seed and seat, one from each bot, shown as A/B in random
    order. Which bot built which deck is only in the truth file. ``close_share`` of the pairs are drawn
    from seats whose predicted win rates are within 2 pts (the hard cases); the rest at random.
    Pods must log ``deck`` and ``pool`` per seat (``evaluators.e2e``)."""
    rng = random.Random(seed)
    items = []
    for cube, n in plan.items():
        sa = _seats(Path(pods_dir) / f"{cube}_{bot_a}.jsonl")
        sb = _seats(Path(pods_dir) / f"{cube}_{bot_b}.jsonl")
        keys = sorted(k for k in sa.keys() & sb.keys() if "deck" in sa[k] and "deck" in sb[k])
        close = [k for k in keys if abs(sa[k]["score"] - sb[k]["score"]) <= 0.02]
        n_close = min(len(close), round(n * close_share))
        pick = rng.sample(close, n_close)
        rest = [k for k in keys if k not in set(pick)]
        pick += rng.sample(rest, n - n_close)
        for k in pick:
            pair = [(bot_a, sa[k]), (bot_b, sb[k])]
            rng.shuffle(pair)
            items.append((cube, k, pair))
    rng.shuffle(items)
    batch = {"batch": batch_name, "kind": "blind-h2h", "ratings": RATING_ATTRS, "n": len(items), "items": []}
    tr = {"batch": batch_name, "truth": "bot", "items": {}}
    for i, (cube, (sd, seat), pair) in enumerate(items, 1):
        iid = f"{batch_name}-{i:03d}"
        shown, truth = {}, {"kind": "h2h", "better": None, "cube": cube, "seed": sd, "seat": seat}
        for side, (bot, st) in zip("ab", pair):
            main = Counter(st["deck"])
            side_cards = Counter(st.get("pool") or []) - Counter({n: c for n, c in main.items()})
            shown[side] = decklist(dict(main), info, dict(side_cards), facts)
            truth[side] = {"bot": bot, "score": st["score"], "colors": st.get("colors"), "health": st.get("health"),
                           "gate_pass": st.get("gate_pass")}
        batch["items"].append({"id": iid, **shown})
        tr["items"][iid] = truth
    return batch, tr


def h2h_stats(labels: list[dict], truth: dict[str, dict], ours: str | None = None) -> dict | None:
    """Blind bot-vs-bot items (truth kind "h2h"): which bot's deck the labeler picked, and whether the pick
    agrees with the outcome model's predicted win rate (the higher-scored deck)."""
    last: dict[str, dict] = {}
    for lab in sorted(labels, key=lambda x: x.get("timestamp") or ""):
        last[lab["id"]] = lab
    rows = [(lab, truth[i]) for i, lab in last.items() if i in truth and truth[i].get("kind") == "h2h"]
    if not rows:
        return None
    picked = {"ours": 0, "other": 0, "close": 0, "unlabeled": 0}
    agree = n_called = 0
    by_cube: dict[str, dict[str, int]] = defaultdict(lambda: {"ours": 0, "other": 0, "close": 0})
    for lab, t in rows:
        ch = lab.get("choice")
        if ch in ("A", "B"):
            side = ch.lower()
            bot = t[side]["bot"]
            who = "ours" if (bot == ours if ours else bot.startswith("ours")) else "other"  # any of our bots
            picked[who] += 1
            by_cube[t.get("cube", "?")][who] += 1
            other = "b" if side == "a" else "a"
            n_called += 1
            agree += t[side]["score"] >= t[other]["score"]
        elif ch in ("C", "close"):
            picked["close"] += 1
            by_cube[t.get("cube", "?")]["close"] += 1
        else:
            picked["unlabeled"] += 1
    called = picked["ours"] + picked["other"]
    return {"items": len(rows), "picked": picked,
            "ours_share_of_calls": round(picked["ours"] / called, 3) if called else None,
            "agrees_with_predicted_win_rate": round(agree / n_called, 3) if n_called else None,
            "by_cube": dict(by_cube)}
