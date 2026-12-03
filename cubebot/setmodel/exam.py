"""Held-out exam for the set model: Jonathan's notes and the hand rules (evaluators.support) are the answer key,
never an input to training.

- ``rule_exam``: counterfactual swaps on real 17Lands decks. For each card a support rule covers (the anchor), in decks
  where the rule is met, remove support until it isn't; in decks where it isn't, add support cards seen in other decks
  until it is. Compare with a control that removes / adds the same number of non-support cards. A model that learned
  the dependency moves the anchor's value in the rule's direction. Three readouts: the encoder's masked log-likelihood
  of the anchor, the stage-2 anchor value v_A, and the deck-score interaction S(D) - S(D - A) (also for the current
  outcome model, which scores cards additively and should sit near 0). Sign accuracy with Wilson CIs, standardized
  effect size; families split into the ones probed during development and the held-out ones.
- ``led_partial``: Lion's Eye Diamond in stripped decks plus storm (Brain Freeze, Underworld Breach), draw-sevens,
  a discard package, Upheaval, or random cards: partial cases should land between unsupported and storm.
- ``top_pairs``: card pairs where removing j most changes v_i, excluding the hand rules' pairs.
- ``labels``: agreement with Jonathan's decided A/B labels (batches 002-007) vs the current model.
- ``telling``: per-card values in decks Jonathan commented on.

``python -m cubebot.setmodel.exam NAME`` writes exam_{NAME}.json.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections import defaultdict

import numpy as np
import torch

from cubebot.setmodel import data as D

HELD_OUT_RULES = {"depths", "oracle", "crop_targets", "draw7"}  # never looked at while choosing models or settings
PROBED_RULES = {"equipment", "storm", "artifacts", "spellseeker", "led"}  # pilot probe families (sanity check only)
SKIP_RULES = {"flashback_targets"}
MAX_PER_RULE = 300
MAX_ADD = 6


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(p, 3), round(c - h, 3), round(c + h, 3)]


class Env:
    def __init__(self, name: str):
        from cubebot import config
        from cubebot.__main__ import _raw_17l
        from cubebot.decks import read_jsonl
        from cubebot.evaluators.context import load_or_build
        from cubebot.evaluators.outcome import OutcomeModel
        from cubebot.setmodel.scorer import SetScorer

        self.ctx = load_or_build(_raw_17l("game"))
        self.om = OutcomeModel.load()
        self.sc = SetScorer.load(name)
        self.runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
        self.facts = self.ctx.facts
        self.vidx = self.sc.vidx
        self._vocab = None

    # ---- readouts
    def cur(self, decks):
        return np.array([self.om.score_deck(d, self.ctx) for d in decks])

    def setm(self, decks):
        return self.sc.score_batch(decks, self.ctx)

    @torch.no_grad()
    def logp(self, decks, targets, bs: int = 256):
        """log p(target | deck without one copy of target) at a masked slot."""
        enc = self.sc.enc
        if self._vocab is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self._vocab = enc.vocab()
        out = []
        from cubebot import deckfeatures as dfx

        for s0 in range(0, len(decks), bs):
            rows, tg = [], []
            for d, t in zip(decks[s0:s0 + bs], targets[s0:s0 + bs]):
                ids = []
                for n, k in d.items():
                    if n in dfx.BASIC_COLOR:
                        continue
                    i = self.vidx.get(n) or self.vidx.get(n.split(" // ")[0])
                    if i is not None:
                        ids += [i] * (k - (n == t))
                rows.append(ids[:D.MAX_CARDS - 1] + [D.MASK])
                tg.append(self.vidx.get(t) or self.vidx.get(t.split(" // ")[0]))
            L = max(len(r) for r in rows)
            x = torch.zeros((len(rows), L), dtype=torch.long, device="cuda")
            for b, r in enumerate(rows):
                x[b, :len(r)] = torch.tensor(r, device="cuda")
            pos = torch.tensor([len(r) - 1 for r in rows], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = enc(x)[torch.arange(len(rows), device="cuda"), pos]
                lg = enc.masked_logits(h, self._vocab).float()
            lp = torch.log_softmax(lg, -1)[torch.arange(len(rows), device="cuda"), torch.tensor(tg, device="cuda")]
            out.append(lp.cpu().numpy())
        return np.concatenate(out)

    def readouts(self, variants: list[tuple[dict, str]]) -> dict[str, np.ndarray]:
        """For each (deck, anchor): encoder log p(anchor), set-model v_anchor, and S(D) - S(D - anchor) for both models."""
        decks = [d for d, _ in variants]
        anchors = [a for _, a in variants]
        minus = [{n: k for n, k in d.items() if n != a} for d, a in variants]
        s_set, v = self.setm(decks)
        s_set_m, _ = self.setm(minus)
        return {"encoder_logp": self.logp(decks, anchors),
                "set_v": np.array([vv.get(a, np.nan) for vv, a in zip(v, anchors)]),
                # relative to the deck's median card (a deck-wide shift isn't a dependency)
                "set_v_rel": np.array([vv.get(a, np.nan) - np.median([x for n, x in vv.items() if n != a] or [0.0])
                                       for vv, a in zip(v, anchors)]),
                "set_interaction": s_set - s_set_m,
                "current_interaction": self.cur(decks) - self.cur(minus)}


def _without(d, names):
    return {n: k for n, k in d.items() if n not in names}


def rule_exam(env: Env, log=print, seed: int = 0) -> dict:
    from cubebot import deckfeatures as dfx
    from cubebot.evaluators import support as S

    rng = np.random.default_rng(seed)
    facts, power = env.facts, env.ctx.power
    nonland_pool = defaultdict(int)
    for r in env.runs:
        for n in r["maindeck"]:
            if n in facts and not facts[n].is_land:
                nonland_pool[n] += 1
    pool_names = np.array(list(nonland_pool))
    pool_p = np.array([nonland_pool[n] for n in pool_names], float)
    pool_p /= pool_p.sum()

    inst = defaultdict(lambda: {"supported": [], "unsupported": []})
    support_pool = defaultdict(lambda: defaultdict(int))
    rule_pairs = set()
    order = rng.permutation(len(env.runs))
    for i in order:
        d = env.runs[i]["maindeck"]
        for a in d:
            r = S.rule_for(facts.get(a))
            if r is None or r.id in SKIP_RULES:
                continue
            cnt = S.support_count(r, d, facts, a, power)
            sup = [m for m in d if m != a and m not in dfx.BASIC_COLOR
                   and S.support_count(r, _without(d, {m}), facts, a, power) < cnt]
            for m in sup:
                support_pool[r.id][m] += 1
                rule_pairs.add((a, m))
            if cnt >= r.need and sup:
                inst[r.id]["supported"].append((i, a, sup))
            elif cnt < r.need and not (r.partial and r.partial(d, facts, a) >= 1):
                inst[r.id]["unsupported"].append((i, a, cnt))
    variants, meta = [], []
    for rid, groups in inst.items():
        rule = next(r for r in S.RULES if r.id == rid)
        for i, a, sup in groups["supported"][:MAX_PER_RULE]:
            d = env.runs[i]["maindeck"]
            sup = list(rng.permutation(sup))
            removed, d2 = [], dict(d)
            while sup and S.support_count(rule, d2, facts, a, power) >= rule.need:
                m = sup.pop()
                removed.append(m)
                d2 = _without(d2, {m})
            if S.support_count(rule, d2, facts, a, power) >= rule.need or len(removed) > 8:
                continue
            others = [n for n in d if n != a and n not in removed and n in facts and not facts[n].is_land]
            if len(others) < len(removed):
                continue
            ctrl = _without(d, set(rng.choice(others, len(removed), replace=False)))
            variants += [(d2, a), (ctrl, a)]
            meta.append((rid, "remove", -1, len(removed)))
        sp = support_pool[rid]
        sp_names = [n for n in sp if sp[n] >= 2]
        if not sp_names:
            continue
        sp_p = np.array([sp[n] for n in sp_names], float)
        sp_p /= sp_p.sum()
        for i, a, cnt in groups["unsupported"][:MAX_PER_RULE]:
            d = env.runs[i]["maindeck"]
            d2, added = dict(d), []
            for _ in range(MAX_ADD * 3):
                if S.support_count(rule, d2, facts, a, power) >= rule.need or len(added) >= MAX_ADD:
                    break
                m = str(rng.choice(sp_names, p=sp_p))
                if m in d2:
                    continue
                before = S.support_count(rule, d2, facts, a, power)
                d2[m] = 1
                if S.support_count(rule, d2, facts, a, power) > before:
                    added.append(m)
                else:
                    del d2[m]
            if S.support_count(rule, d2, facts, a, power) < rule.need:
                continue
            ctrl, n_add = dict(d), 0
            for _ in range(200):
                if n_add == len(added):
                    break
                m = str(rng.choice(pool_names, p=pool_p))
                if m in ctrl or m == a:
                    continue
                before = S.support_count(rule, ctrl, facts, a, power)
                ctrl[m] = 1
                if S.support_count(rule, ctrl, facts, a, power) > before:
                    del ctrl[m]
                else:
                    n_add += 1
            if n_add < len(added):
                continue
            variants += [(d2, a), (ctrl, a)]
            meta.append((rid, "add", +1, len(added)))
    log(f"rule exam: {len(meta)} counterfactuals over {len({m[0] for m in meta})} rule families")
    ro = env.readouts(variants)
    out = {"families": {}, "pooled": {}}
    dirs = np.array([m[2] for m in meta], float)
    nets = {k: dirs * (v[0::2] - v[1::2]) for k, v in ro.items()}
    rids = np.array([m[0] for m in meta])
    kinds = np.array([m[1] for m in meta])

    def summ(mask):
        res = {"n": int(mask.sum()), "n_remove": int((mask & (kinds == "remove")).sum()),
               "n_add": int((mask & (kinds == "add")).sum())}
        for k, v in nets.items():
            x = v[mask & ~np.isnan(v)]
            nz = x[x != 0]
            res[k] = {"sign_acc": wilson(int((nz > 0).sum()), len(nz)),
                      "effect_size": round(float(x.mean() / (x.std() + 1e-12)), 3) if len(x) > 1 else None,
                      "mean": round(float(x.mean()), 5) if len(x) else None,
                      "ties": int((x == 0).sum())}
        return res

    for rid in sorted(set(rids)):
        out["families"][rid] = summ(rids == rid) | {"held_out": rid in HELD_OUT_RULES, "probed": rid in PROBED_RULES}
    # pooled: equal weight per family (macro mean of sign accuracy), split held-out / probed / other
    for grp, sel in (("all", lambda r: True), ("held_out", lambda r: r in HELD_OUT_RULES),
                     ("probed_in_pilot", lambda r: r in PROBED_RULES),
                     ("other", lambda r: r not in HELD_OUT_RULES and r not in PROBED_RULES)):
        fams = [r for r in out["families"] if sel(r) and out["families"][r]["n"] >= 10]
        g = {"families": fams}
        for k in nets:
            accs = [out["families"][r][k]["sign_acc"][0] for r in fams if out["families"][r][k]["sign_acc"][0] is not None]
            es = [out["families"][r][k]["effect_size"] for r in fams if out["families"][r][k]["effect_size"] is not None]
            g[k] = {"macro_sign_acc": round(float(np.mean(accs)), 3) if accs else None,
                    "families_right_direction": f"{sum(a > 0.5 for a in accs)}/{len(accs)}",
                    "macro_effect_size": round(float(np.mean(es)), 3) if es else None}
        out["pooled"][grp] = g
    return out, rule_pairs


LED = "Lion's Eye Diamond"
LED_CONDITIONS = {
    "unsupported (2 random cards)": None,
    "draw-sevens (Timetwister, Wheel of Fortune)": ["Timetwister", "Wheel of Fortune"],
    "discard (Hollow One, Bazaar of Baghdad)": ["Hollow One", "Bazaar of Baghdad"],
    "Upheaval (+1 random card)": ["Upheaval"],
    "storm (Brain Freeze, Underworld Breach)": ["Brain Freeze", "Underworld Breach"],
}


def led_partial(env: Env, log=print, seed: int = 1) -> dict:
    from cubebot.evaluators import support as S

    rng = np.random.default_rng(seed)
    facts = env.facts
    strip = set(S.STORM_FINISHERS) | set(S.STORM_ENGINES) | {"Upheaval", "Hollow One", "Bazaar of Baghdad"} | set(S.ORACLE_WINS)
    bases = []
    for r in env.runs:
        d = r["maindeck"]
        if LED not in d:
            continue
        bad = {n for n in d if n in strip or (n in facts and (S.DRAW7_RE.search(facts[n].text or "")
                                                            or S.STORM_RE.search(facts[n].text or "")))}
        bases.append(_without(d, bad))
    pool = [n for n in {n for r in env.runs for n in r["maindeck"]} if n in facts and not facts[n].is_land
            and n not in strip and not S.DRAW7_RE.search(facts[n].text or "")]
    variants, cond = [], []
    for b in bases:
        fill = [str(x) for x in rng.choice(pool, 4, replace=False) if x not in b][:2]
        for c, cards in LED_CONDITIONS.items():
            add = list(cards or [])
            add += fill[:2 - len(add)]
            variants.append(({**b, **{n: 1 for n in add}}, LED))
            cond.append(c)
    log(f"LED partial: {len(bases)} decks x {len(LED_CONDITIONS)} conditions")
    ro = env.readouts(variants)
    cond = np.array(cond)
    out = {"n_decks": len(bases), "conditions": {}}
    for k, v in ro.items():
        m = {c: v[cond == c] for c in LED_CONDITIONS}
        lo, hi = m["unsupported (2 random cards)"], m["storm (Brain Freeze, Underworld Breach)"]
        for c in LED_CONDITIONS:
            x = m[c]
            se = x.std() / math.sqrt(len(x)) if len(x) > 1 else float("nan")
            e = out["conditions"].setdefault(c, {})
            e[k] = {"mean": round(float(x.mean()), 5), "ci": [round(float(x.mean() - 1.96 * se), 5), round(float(x.mean() + 1.96 * se), 5)]}
            if c not in ("unsupported (2 random cards)", "storm (Brain Freeze, Underworld Breach)"):
                e[k]["share_between"] = round(float(np.mean((x > lo) & (x < hi))), 3)
                e[k]["share_above_unsupported"] = round(float(np.mean(x > lo)), 3)
                e[k]["share_below_storm"] = round(float(np.mean(x < hi)), 3)
        out.setdefault("storm_above_unsupported", {})[k] = round(float(np.mean(hi > lo)), 3)
    return out


def top_pairs(env: Env, rule_pairs: set, log=print, n_decks: int = 8000, min_count: int = 25, k: int = 20,
              seed: int = 2) -> dict:
    from cubebot import deckfeatures as dfx
    from cubebot.evaluators.cohesion import CHEATS, is_cheat_target

    rng = np.random.default_rng(seed)
    sel = rng.choice(len(env.runs), min(n_decks, len(env.runs)), replace=False)
    decks, owner, drop = [], [], []
    for i in sel:
        d = {n: c for n, c in env.runs[i]["maindeck"].items() if n not in dfx.BASIC_COLOR}
        decks.append(d); owner.append(i); drop.append(None)
        for j in d:
            decks.append(_without(d, {j})); owner.append(i); drop.append(j)
    log(f"pairs: {len(decks)} deck variants")
    vals = env.sc.card_values_batch(decks, env.ctx, bs=1024)
    acc = defaultdict(list)
    base = None
    for v, o, j in zip(vals, owner, drop):
        if j is None:
            base = v
            continue
        # net of the deck-wide shift (removing a Mox lowers every card's value a little): what j does to i in particular
        drops = {i_name: bv - v[i_name] for i_name, bv in base.items() if i_name in v}
        shift = float(np.median(list(drops.values()))) if drops else 0.0
        for i_name, x in drops.items():
            acc[(i_name, j)].append(x - shift)
    facts = env.facts

    def is_rule_pair(i, j):
        if (i, j) in rule_pairs or (j, i) in rule_pairs:
            return True
        for x, y in ((i, j), (j, i)):
            if x in CHEATS and facts.get(y) is not None and is_cheat_target(CHEATS[x], facts.get(y)):
                return True
        return False

    rows = [(i, j, float(np.mean(x)), len(x)) for (i, j), x in acc.items() if len(x) >= min_count]
    all_d = np.array([r[2] for r in rows])
    sd = float(all_d.std())
    rows.sort(key=lambda r: -r[2])
    learned = [r for r in rows if not is_rule_pair(r[0], r[1])]
    fmt = lambda r: {"card": r[0], "needs": r[1], "value_drop_without": round(r[2], 4), "z": round(r[2] / sd, 1), "n": r[3]}  # noqa: E731
    neg = sorted(learned, key=lambda r: r[2])
    nonland = [r for r in learned if not (facts.get(r[1]) is not None and facts[r[1]].is_land)]
    return {"n_pairs_scored": len(rows), "sd_of_pair_effects": round(sd, 5),
            "top_learned_not_in_rules": [fmt(r) for r in learned[:k]],
            "top_learned_nonland_needs": [fmt(r) for r in nonland[:k]],
            "top_including_rule_pairs": [fmt(r) | {"rule_pair": is_rule_pair(r[0], r[1])} for r in rows[:k]],
            "top_anti_synergy": [fmt(r) for r in neg[:10]]}


@torch.no_grad()
def encoder_pairs(env: Env, rule_pairs: set, log=print, n_decks: int = 2000, min_count: int = 20, k: int = 20,
                  seed: int = 4, bs: int = 768) -> dict:
    """Pairs from the pretrained encoder alone: how much removing j lowers log p(i | rest of the deck) at a masked
    slot, net of the median effect on the deck's other cards."""
    from cubebot import deckfeatures as dfx
    from cubebot.evaluators.cohesion import CHEATS, is_cheat_target

    enc = env.sc.enc
    with torch.autocast("cuda", dtype=torch.bfloat16):
        voc = enc.vocab()
    rng = np.random.default_rng(seed)
    runs = [env.runs[i]["maindeck"] for i in rng.choice(len(env.runs), n_decks, replace=False)]
    acc = defaultdict(list)
    rows, meta = [], []

    def flush():
        L = max(len(r) for r in rows)
        x = torch.zeros((len(rows), L), dtype=torch.long, device="cuda")
        for b, r in enumerate(rows):
            x[b, :len(r)] = torch.tensor(r, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = enc(x)[:, 0]
            lp = torch.log_softmax(enc.masked_logits(h, voc).float(), -1)
        tg = torch.tensor([m[1] for m in meta], device="cuda")
        res = lp[torch.arange(len(rows), device="cuda"), tg].cpu().numpy()
        rows.clear()
        out = list(zip(meta, res))
        meta.clear()
        return out

    names = {}
    for d in runs:
        cards = [(n, env.vidx.get(n) or env.vidx.get(n.split(" // ")[0])) for n in d if n not in dfx.BASIC_COLOR]
        cards = [(n, i) for n, i in cards if i is not None][:D.MAX_CARDS - 1]
        for n, i in cards:
            names[i] = n
        res = []
        for a, (na, ia) in enumerate(cards):
            rest = [c for b, (_, c) in enumerate(cards) if b != a]
            rows.append([D.MASK] + rest); meta.append((None, ia))
            for b, (nb, ib) in enumerate(cards):
                if b == a:
                    continue
                rows.append([D.MASK] + [c for c in rest if c != ib]); meta.append((ib, ia))
            if len(rows) >= bs:
                res += flush()
        if rows:
            res += flush()
        base = {ia: v for (j, ia), v in res if j is None}
        by_j = defaultdict(dict)
        for (j, ia), v in res:
            if j is not None:
                by_j[j][ia] = base[ia] - v
        for j, drops in by_j.items():
            shift = float(np.median(list(drops.values())))
            for ia, x in drops.items():
                acc[(names[ia], names[j])].append(x - shift)
    facts = env.facts

    def is_rule_pair(i, j):
        if (i, j) in rule_pairs or (j, i) in rule_pairs:
            return True
        return any(x in CHEATS and facts.get(y) is not None and is_cheat_target(CHEATS[x], facts.get(y))
                   for x, y in ((i, j), (j, i)))

    rows_ = [(i, j, float(np.mean(x)), len(x)) for (i, j), x in acc.items() if len(x) >= min_count]
    sd = float(np.std([r[2] for r in rows_]))
    rows_.sort(key=lambda r: -r[2])
    fmt = lambda r: {"card": r[0], "needs": r[1], "logp_drop_without": round(r[2], 3), "z": round(r[2] / sd, 1), "n": r[3]}  # noqa: E731
    learned = [r for r in rows_ if not is_rule_pair(r[0], r[1])]
    nonland = [r for r in learned if not (facts.get(r[1]) is not None and facts[r[1]].is_land)
               and not (facts.get(r[0]) is not None and facts[r[0]].is_land)]
    log(f"encoder pairs: {len(rows_)} pairs")
    return {"n_pairs_scored": len(rows_), "top_learned_not_in_rules": [fmt(r) for r in learned[:k]],
            "top_learned_nonland": [fmt(r) for r in nonland[:k]],
            "top_rule_pairs": [fmt(r) for r in rows_ if is_rule_pair(r[0], r[1])][:10]}


LABEL_FILES = {"batch_002": "labeling/labels/labels_batch_002_20261201T044812.json",
               "batch_003": "labeling/labels/batch_003.json", "batch_005": "labeling/labels/batch_005.json",
               "batch_006": "labeling/labels/batch_006.json", "batch_007": "labeling/labels/batch_007.json"}


def _deck(side: dict) -> dict[str, int]:
    d = {c["name"]: c.get("count", 1) for c in side["cards"]}
    for n, k in (side.get("basics") or {}).items():
        d[n] = d.get(n, 0) + k
    return d


def labels(env: Env, log=print, seed: int = 3) -> dict:
    from cubebot import config

    rows = []
    for b, path in LABEL_FILES.items():
        lab = json.loads(subprocess.check_output(["git", "show", f"origin/labels:{path}"], cwd=config.ROOT))
        items = {it["id"]: it for it in json.load(open(config.ROOT / "labeling" / "batches" / f"{b}.json", encoding="utf-8"))["items"]}
        for l in lab["labels"]:
            if l.get("choice") in ("A", "B") and l["id"] in items:
                it = items[l["id"]]
                rows.append((b, l["choice"], _deck(it["a"]), _deck(it["b"])))
    decks = [r[2] for r in rows] + [r[3] for r in rows]
    cur = env.cur(decks)
    sm = env.setm(decks)[0]
    z = lambda a: (a - a.mean()) / a.std()  # noqa: E731
    ens = (z(cur) + z(sm)) / 2
    n = len(rows)
    truth = np.array([r[1] == "A" for r in rows])
    res = {"n_decided": n, "by_batch": {}}
    agree = {}
    for name, s in (("current", cur), ("set_model", sm), ("ensemble", ens)):
        diff = s[:n] - s[n:]
        agree[name] = np.where(diff == 0, 0.5, (diff > 0) == truth)
        res[name] = wilson(int(round(agree[name].sum())), n)
    for b in LABEL_FILES:
        m = np.array([r[0] == b for r in rows])
        res["by_batch"][b] = {k: f"{int(round(agree[k][m].sum()))}/{int(m.sum())}" for k in agree}
    rng = np.random.default_rng(seed)
    for k in ("set_model", "ensemble"):
        bs = [np.mean(agree[k][ix] - agree["current"][ix]) for ix in (rng.integers(0, n, n) for _ in range(2000))]
        res[f"{k}_minus_current"] = [round(float(np.mean(agree[k] - agree["current"])), 3),
                                     round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    return res


def telling(env: Env, log=print) -> dict:
    """Card values in decks Jonathan commented on: Stoneforge without good equipment, LED without a win route, the
    batch_007-006 Flash / Emrakul deck. Each card's value and its rank in the deck (1 = most valuable)."""
    from cubebot import config
    from cubebot.evaluators import support as S

    out = {}
    targets = {"Stoneforge Mystic", LED, "Flash", "Emrakul, the Aeons Torn", "Echo of Eons", "Timetwister"}
    for b in ("batch_005", "batch_006", "batch_007", "batch_008"):
        p = config.ROOT / "labeling" / "batches" / f"{b}.json"
        if not p.exists():
            continue
        for it in json.load(open(p, encoding="utf-8"))["items"]:
            for side in ("a", "b"):
                d = _deck(it[side])
                hits = targets & set(d)
                if not hits:
                    continue
                v = env.sc.card_values(d, env.ctx)
                rank = {n: i + 1 for i, (n, _) in enumerate(v)}
                key = f"{it['id']}{side}"
                out[key] = {"cards": len(v), "unsupported_by_rules": S.unsupported(d, env.facts, env.ctx.power),
                            "targets": {n: {"v": round(dict(v)[n], 4), "rank": rank[n]} for n in hits if n in rank},
                            "bottom5": [(n, round(x, 4)) for n, x in v[-5:]], "top5": [(n, round(x, 4)) for n, x in v[:5]]}
    return out


def main(name: str = "stage1", log=print) -> dict:
    env = Env(name)
    res = {"encoder": name}
    res["labels"] = labels(env, log)
    log(json.dumps(res["labels"]))
    res["rule_exam"], rule_pairs = rule_exam(env, log)
    log(json.dumps(res["rule_exam"]["pooled"], indent=1))
    res["led_partial"] = led_partial(env, log)
    log(json.dumps(res["led_partial"], indent=1))
    res["top_pairs"] = top_pairs(env, rule_pairs, log)
    log(json.dumps(res["top_pairs"]["top_learned_not_in_rules"], indent=1))
    res["encoder_pairs"] = encoder_pairs(env, rule_pairs, log)
    res["telling"] = telling(env, log)
    (D.OUT / f"exam_{name}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "stage1", log=lambda s: print(s, flush=True))
