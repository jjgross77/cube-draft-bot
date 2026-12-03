"""Pick the builder's FIT_WEIGHT and check the encoder fit against the hand rules and Jonathan's notes.

Decisions are the builder's: keep a card A or swap it for the best sideboard card r (castable in the deck's colors,
not itself lacking rule support, not a cheat):  cut  iff  v_A + w adj(z_A) < v_r + w adj(z_r)  with builder card
values v (z-scored power + 0.5 x draft model, over the pool = maindeck + sideboard) and fit z from the encoder.

- Rule families (evaluators.support) on real 17Lands decks: anchors the rule calls unsupported should be cut (1),
  supported ones kept (0). Balanced accuracy per family.
- Jonathan's batch_007 notes: cards he said to cut (1) / keep (0), and sideboard cards he said to add (scored as
  "add r for the lowest adjusted card in the deck"). Accuracy.

Weight: leave-one-family-out (the notes are one family), each held-out family scored at the weight that's best on
the others. ``python -m cubebot.setmodel.fit_eval`` writes fit_eval.json.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict

import numpy as np

from cubebot.setmodel import data as D
from cubebot.setmodel import fit as FT

GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
MAX_PER_GROUP = 250
SKIP_RULES = {"flashback_targets"}

# batch_007 notes (labels on origin/labels): (item, side) -> cut / keep / add. Lands are out of scope (the fit pass
# only swaps spells).
NOTES = {
    ("batch_007-001", "a"): {"cut": ["Stoneforge Mystic"]},
    ("batch_007-001", "b"): {"cut": ["Winds of Abandon", "Batterskull"]},
    ("batch_007-002", "a"): {"add": ["Containment Priest"]},
    ("batch_007-002", "b"): {"add": ["Containment Priest", "Samut, Voice of Dissent"]},
    ("batch_007-003", "a"): {"cut": ["Questing Beast", "Ulvenwald Oddity"], "keep": ["Quantum Riddler", "Three Steps Ahead"],
                             "add": ["Atraxa, Grand Unifier", "Worldspine Wurm"]},
    ("batch_007-003", "b"): {"cut": ["Questing Beast", "Ulvenwald Oddity"], "keep": ["Quantum Riddler", "Three Steps Ahead"],
                             "add": ["Atraxa, Grand Unifier", "Worldspine Wurm"]},
    ("batch_007-004", "a"): {"cut": ["Zuran Orb", "Mana Vault", "Lightning Greaves", "Surrak, Elusive Hunter"]},
    ("batch_007-004", "b"): {"cut": ["Mana Vault", "Mana Drain"], "add": ["Atraxa, Grand Unifier"]},
    ("batch_007-006", "a"): {"cut": ["Memory Jar", "Shadowspear", "Vampiric Tutor", "Vampire Hexmage"],
                             "add": ["Tishana's Tidebinder", "Counterspell", "Brazen Borrower"]},
    ("batch_007-006", "b"): {"cut": ["Flash", "Emrakul, the Aeons Torn"]},
    ("batch_007-007", "a"): {"cut": ["Lion's Eye Diamond", "Echo of Eons", "Timetwister", "Dark Ritual", "Solitude"]},
    ("batch_007-007", "b"): {"cut": ["Kaldra Compleat", "Nexus of Becoming", "Timetwister", "Echo of Eons"]},
    ("batch_007-008", "a"): {"cut": ["Witch's Oven", "Spellseeker", "Thassa's Oracle"], "add": ["Kaito Shizuki"]},
    ("batch_007-008", "b"): {"cut": ["Witch's Oven", "Spellseeker", "Thassa's Oracle"]},
    ("batch_007-009", "b"): {"cut": ["Barrowgoyf", "Unlicensed Hearse", "Umezawa's Jitte", "Kappa Cannoneer", "Upheaval"]},
    ("batch_007-010", "b"): {"cut": ["Monastery Swiftspear"], "add": ["Wheel of Fortune", "Mind Twist"]},
}


class Ctx:
    def __init__(self):
        from cubebot.__main__ import _raw_17l
        from cubebot.evaluators.context import load_or_build

        self.ctx = load_or_build(_raw_17l("game"))
        self.F = FT.get()
        self._cube = None

    def values(self, pool: list[str], cube: str = "arena") -> dict[str, float]:
        from cubebot.evaluators import builder as B

        if cube != self._cube:
            from cubebot.draftmodel.bot import add_cube_cards, load_model
            from cubebot.draftmodel.run import OUT as MODEL_DIR
            from cubebot.sim.cube import Cube
            from cubebot.sim.server import CUBES_DIR

            model, ids, _, _ = load_model(MODEL_DIR)
            p = CUBES_DIR / f"{cube}.json"
            if p.exists():
                add_cube_cards(model, ids, Cube.load(p), lambda *a: None)
            self._cube = cube
        return B.card_values(pool, self.ctx, 1 if cube.startswith("lsv") else 0)

    def replacement(self, deck: Counter, side: list[str], colors: set[str], values, drop: str | None):
        from cubebot.evaluators import builder as B, cohesion, support

        facts, power = self.ctx.facts, self.ctx.power
        rest = deck - Counter({drop: 1}) if drop else deck
        cands = [n for n in side if n in facts and not facts[n].is_land and n not in deck and B.castable_in(facts[n], colors)
                 and n not in cohesion.CHEATS and not support.needs_help(n, rest + Counter([n]), facts, power)]
        return sorted(cands, key=lambda n: -values.get(n, 0.0))[:5]


def _colors(deck: Counter, facts) -> set[str]:
    return {c for n in deck if n in facts and not facts[n].is_land for c in facts[n].pips} or set("WUBRG")


def decisions_cut(E: Ctx, deck: Counter, side: list[str], anchor: str, values) -> dict | None:
    """Everything needed to decide, for any weight, whether the builder would swap ``anchor`` out."""
    facts = E.ctx.facts
    reps = E.replacement(deck, side, _colors(deck, facts), values, anchor)
    if not reps:
        return None
    flat = [n for n, k in deck.items() for _ in range(k)]
    za = E.F.z(flat, [anchor])[anchor]
    rest = list(flat)
    rest.remove(anchor)
    zr = E.F.z(rest, reps)
    return {"vA": values.get(anchor, 0.0), "zA": za, "vr": [values.get(r, 0.0) for r in reps], "zr": [zr[r] for r in reps],
            "reps": reps}


def cut_at(d: dict, w: float) -> bool:
    a = d["vA"] + w * float(FT.adjustment(d["zA"]))
    r = max(v + w * float(FT.adjustment(z)) for v, z in zip(d["vr"], d["zr"]))
    return r > a


def add_at(d: dict, w: float) -> bool:
    b = d["vB"] + w * float(FT.adjustment(d["zB"]))
    worst = min(v + w * float(FT.adjustment(z)) for v, z in zip(d["vc"], d["zc"]))
    return b > worst


def rule_instances(E: Ctx, log=print, seed: int = 0) -> list[dict]:
    from cubebot import config, deckfeatures as dfx
    from cubebot.decks import read_jsonl
    from cubebot.evaluators import support as S

    facts, power = E.ctx.facts, E.ctx.power
    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i in rng.permutation(len(runs)):
        d = runs[i]["maindeck"]
        for a in d:
            r = S.rule_for(facts.get(a))
            if r is None or r.id in SKIP_RULES:
                continue
            cnt = S.support_count(r, d, facts, a, power)
            if r.partial is not None and cnt < r.need and r.partial(d, facts, a) >= 1:
                continue
            lab = int(cnt < r.need)
            if len(groups[(r.id, lab)]) < MAX_PER_GROUP:
                groups[(r.id, lab)].append((i, a, lab))
    out = []
    for (rid, lab), items in groups.items():
        for i, a, lab in items:
            r = runs[i]
            deck = Counter({n: k for n, k in r["maindeck"].items() if n not in dfx.BASIC_COLOR})
            side = list(r.get("sideboard") or {})
            pool = list(deck) + side
            v = E.values(pool, "vintage")
            d = decisions_cut(E, deck, side, a, v)
            if d is not None:
                out.append({"family": rid, "kind": "cut", "label": lab, "card": a, "deck": r["key"], **d})
    log(f"rule instances: {len(out)}")
    return out


def note_instances(E: Ctx, log=print) -> list[dict]:
    from cubebot import config

    items = {it["id"]: it for it in json.load(open(config.ROOT / "labeling" / "batches" / "batch_007.json", encoding="utf-8"))["items"]}
    truth = json.load(open(config.ROOT / "labeling" / "batches" / "batch_007.truth.json", encoding="utf-8"))["items"]
    out = []
    for (iid, side), spec in NOTES.items():
        s = items[iid][side]
        deck = Counter({c["name"]: c.get("count", 1) for c in s["cards"]})
        sb = [c["name"] for c in s.get("sideboard") or []]
        cube = truth.get(iid, {}).get("cube", "arena")
        v = E.values(list(deck) + sb, cube)
        for kind, lab in (("cut", 1), ("keep", 0)):
            for a in spec.get(kind, []):
                if a not in deck:
                    continue
                d = decisions_cut(E, deck, sb, a, v)
                if d is not None:
                    out.append({"family": "notes_batch_007", "kind": "cut", "label": lab, "card": a, "deck": f"{iid}{side}", **d})
        for b in spec.get("add", []):
            if b not in sb or b not in E.ctx.facts:
                continue
            flat = [n for n, k in deck.items() for _ in range(k)]
            spells = [n for n in deck if n in E.ctx.facts and not E.ctx.facts[n].is_land]
            zc = E.F.z(flat, spells)
            out.append({"family": "notes_batch_007", "kind": "add", "label": 1, "card": b, "deck": f"{iid}{side}",
                        "vB": v.get(b, 0.0), "zB": E.F.z(flat, [b])[b],
                        "vc": [v.get(n, 0.0) for n in spells], "zc": [zc[n] for n in spells]})
    log(f"note instances: {len(out)} (cut {sum(i['kind'] == 'cut' and i['label'] == 1 for i in out)}, "
        f"keep {sum(i['kind'] == 'cut' and i['label'] == 0 for i in out)}, add {sum(i['kind'] == 'add' for i in out)})")
    return out


def _agree(inst: dict, w: float) -> bool:
    return (cut_at(inst, w) if inst["kind"] == "cut" else add_at(inst, w)) == bool(inst["label"])


def family_score(insts: list[dict], w: float) -> float:
    """Rule families: balanced accuracy (mean of the cut / keep agreement rates). Jonathan's notes: plain accuracy
    (only 2 of his calls are keeps)."""
    if insts and insts[0]["family"] == "notes_batch_007":
        return float(np.mean([_agree(i, w) for i in insts]))
    by = defaultdict(list)
    for i in insts:
        by[(i["kind"], i["label"])].append(_agree(i, w))
    return float(np.mean([np.mean(v) for v in by.values()]))


def run(log=print) -> dict:
    import pickle

    cache = D.OUT / f"fit_eval_instances_{FT.ENCODER}.pkl"
    if cache.exists():
        insts = pickle.load(open(cache, "rb"))
    else:
        E = Ctx()
        insts = rule_instances(E, log) + note_instances(E, log)
        pickle.dump(insts, open(cache, "wb"))
    fams = defaultdict(list)
    for i in insts:
        fams[i["family"]].append(i)
    fams = {f: v for f, v in fams.items() if len({(i["kind"], i["label"]) for i in v}) >= 1 and len(v) >= 10}
    table = {f: {w: family_score(v, w) for w in GRID} for f, v in fams.items()}
    lofo = {}
    for f in fams:
        others = [g for g in fams if g != f]
        w_star = max(GRID, key=lambda w: np.mean([table[g][w] for g in others]))
        lofo[f] = {"w": w_star, "held_out_score": round(table[f][w_star], 3), "no_fit_score": round(table[f][0.0], 3),
                   "n": len(fams[f]), "labels": dict(Counter(f"{i['kind']}:{i['label']}" for i in fams[f]))}
    w_all = max(GRID, key=lambda w: np.mean([table[f][w] for f in fams]))
    from cubebot.setmodel.exam import HELD_OUT_RULES

    res = {"grid_mean": {w: round(float(np.mean([table[f][w] for f in fams])), 4) for w in GRID},
           "weight": w_all, "lofo": lofo,
           "lofo_mean": round(float(np.mean([v["held_out_score"] for v in lofo.values()])), 4),
           "no_fit_mean": round(float(np.mean([v["no_fit_score"] for v in lofo.values()])), 4),
           "families_better": sum(v["held_out_score"] > v["no_fit_score"] for v in lofo.values()),
           "families_worse": sum(v["held_out_score"] < v["no_fit_score"] for v in lofo.values()),
           "held_out_families": {f: lofo[f] for f in lofo if f in HELD_OUT_RULES}}
    # agreement with the hand rules: of the anchors the rule calls unsupported, how many does the builder cut; of the
    # supported ones, how many (fewer is better)
    rule = [i for i in insts if i["family"] != "notes_batch_007"]
    res["vs_rules_by_weight"] = {w: {"unsupported_cut": round(float(np.mean([cut_at(i, w) for i in rule if i["label"] == 1])), 3),
                                     "supported_cut": round(float(np.mean([cut_at(i, w) for i in rule if i["label"] == 0])), 3),
                                     "notes_agree": f"{sum(_agree(i, w) for i in insts if i['family'] == 'notes_batch_007')}/"
                                                    f"{sum(i['family'] == 'notes_batch_007' for i in insts)}"} for w in GRID}
    res["vs_rules"] = {
        "unsupported_cut_no_fit": round(float(np.mean([cut_at(i, 0) for i in rule if i["label"] == 1])), 3),
        "unsupported_cut_fit": round(float(np.mean([cut_at(i, w_all) for i in rule if i["label"] == 1])), 3),
        "supported_cut_no_fit": round(float(np.mean([cut_at(i, 0) for i in rule if i["label"] == 0])), 3),
        "supported_cut_fit": round(float(np.mean([cut_at(i, w_all) for i in rule if i["label"] == 0])), 3)}
    notes = [i for i in insts if i["family"] == "notes_batch_007"]
    res["notes_detail"] = [{"deck": i["deck"], "card": i["card"], "jonathan": ("cut" if i["label"] else "keep") if i["kind"] == "cut" else "add",
                            "z": round(i["zA"] if i["kind"] == "cut" else i["zB"], 2),
                            "no_fit_agrees": _agree(i, 0.0), "fit_agrees": _agree(i, w_all)} for i in notes]
    (D.OUT / "fit_eval.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    log(json.dumps({k: res[k] for k in ("grid_mean", "weight", "lofo_mean", "no_fit_mean", "families_better", "families_worse", "vs_rules")}, indent=1))
    return res


if __name__ == "__main__":
    run(log=lambda s: print(s, flush=True))
