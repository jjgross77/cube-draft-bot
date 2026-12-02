"""Pick accuracy of the need-aware bonus vs the plain model (``python -m cubebot needs-eval``).

Scores a sample of each cube's test picks (v2 pick set, as deployed: Arena at the fixed skill bin)
with model logits + lambda * schedule(pack) * need bonus, for a sweep of lambda, and reports top-1
and contested top-1 against the human picks.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from cubebot import config


def run(lambdas=(0.0, 0.1, 0.25, 0.5, 1.0, 2.0), n_per_cube: int = 20000, log=print) -> dict:
    from cubebot.__main__ import _raw_17l
    from cubebot.draftmodel import train as T
    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.data import SPLIT_TEST, FrozenPicks
    from cubebot.draftmodel.retrain import SOURCES
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT
    from cubebot.evaluators.context import load_or_build
    from cubebot.needs import Needs, schedule

    model, _, _, device = load_model(OUT)
    fp = FrozenPicks.load(OUT / "picks.npz")
    names = json.loads((OUT / "vocab.json").read_text(encoding="utf-8"))
    src = np.load(config.DERIVED_DIR / "draftmodel" / "v2" / "draft_source.npy")[fp.draft]
    pop = np.load(OUT / "popularity.npz")
    needs = Needs(load_or_build(_raw_17l("game")))
    ix = T.build_index(fp)
    multi = np.diff(fp.pack_off) >= 2
    rng = np.random.default_rng(0)
    res = {}
    for code, key in enumerate(SOURCES):
        if key == "synergy":
            continue
        sel = np.flatnonzero((fp.split == SPLIT_TEST) & (src == code) & multi)
        sel = np.sort(rng.choice(sel, min(n_per_cube, len(sel)), replace=False))
        skill = HIGH_SKILL_BIN if key == "arena" else None
        logits, lanes = [], []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(sel), 4096):
                part = sel[s:s + 4096]
                b = T.collate(fp, ix, part, device, skill_override=skill)
                lg, ll = model(b)
                lg = lg.float().cpu().numpy()
                lanes.append(torch.softmax(ll, 1).cpu().numpy())
                logits += [lg[i, :ix.pack_n[j]] for i, j in enumerate(part)]
        lanes = np.concatenate(lanes)
        bonus = []
        for i, lp in zip(sel, lanes):
            pack = [names[c] for c in fp.pack(i)]
            pool = [names[c] for c in fp.pool_cards[ix.pool_lo[i]:ix.pool_lo[i] + ix.pool_n[i]]]
            bonus.append(needs.bonus(pack, pool, lp, len(pool)) * schedule(int(fp.pack_no[i])))
        popularity = pop["arena_pick_rate"] if key == "arena" else pop["cubecobra_elo"]
        res[key] = {"picks": int(len(sel)), "lambda": {}}
        for lam in lambdas:
            scores = [lg + lam * bn for lg, bn in zip(logits, bonus)]
            m = T.metrics(T.score_rows(fp, sel, scores, popularity))
            changed = float(np.mean([np.argmax(sc) != np.argmax(lg) for sc, lg in zip(scores, logits)]))
            res[key]["lambda"][str(lam)] = {"top1": m["top1"], "contested_top1": m["contested_top1"], "pick_changed": round(changed, 4)}
            if key == "arena":  # drafters in the 60%+ skill buckets (bins 5-6)
                hi = fp.skill[sel] >= 5
                mh = T.metrics(T.score_rows(fp, sel[hi], [sc for sc, h in zip(scores, hi) if h], popularity))
                res[key]["lambda"][str(lam)]["skill_60plus"] = {"picks": mh["picks"], "top1": mh["top1"],
                                                               "contested_top1": mh["contested_top1"]}
            log(f"{key} lambda={lam}: top1={m['top1']} contested={m['contested_top1']} changed={changed:.3f}")
    (config.DERIVED_DIR / "needs_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def expert_check(lambdas=(0.0, 0.25, 0.5, 1.0, 2.0), name: str = "jonathan", log=print) -> dict:
    """Agreement with an expert's own picks (local, gitignored data) with and without the need bonus."""
    from cubebot import expert
    from cubebot.__main__ import _raw_17l
    from cubebot.evaluators.context import load_or_build
    from cubebot.expert_report import _kind, _metrics, score_picks
    from cubebot.needs import Needs, schedule

    drafts = [d for d in expert.load(name) if _kind(d["expansion"]) == "powered" and d["picks"]]
    sc = score_picks(drafts, log)
    rows, pop = sc["rows"], sc["pop"]
    needs = Needs(load_or_build(_raw_17l("game")))
    bonus = [needs.bonus(pk["pack"], pk["pool"], lp, len(pk["pool"])) * schedule(pk["pack_no"]) for _, pk, _, _, _, lp in rows]
    out = {"drafts": len(drafts), "picks": len(rows), "lambda": {}}
    for lam in lambdas:
        adj = [(d, pk, s + lam * bn, known, pack, lp) for (d, pk, s, known, pack, lp), bn in zip(rows, bonus)]
        out["lambda"][str(lam)] = {"all": _metrics(adj, pop), "known_packs": _metrics([r for r in adj if r[3].all()], pop)}
        m = out["lambda"][str(lam)]["all"]
        log(f"expert lambda={lam}: top1={m['top1']} contested={m['contested_top1']}")
    return out
