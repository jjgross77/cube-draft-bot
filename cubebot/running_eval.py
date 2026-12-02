"""Agreement of the running-deck bot with human picks (``python -m cubebot running-eval``).

Scores 17Lands test picks (Arena, Arena 60%+, LSV, Vintage) and an expert's own drafts (local, gitignored)
under: the model alone; ours_needs (model + lambda * schedule * needs bonus); ours_running (ours_needs + mu *
running-deck value) for a sweep of mu; and, for the expert set, Cube Cobra's model. Reports top-1 and
contested top-1 overall, and for picks 1-5.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from cubebot import config


def _rows_17lands(n_per: int = 20000, log=print):
    from cubebot.draftmodel import train as T
    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.data import SPLIT_TEST, FrozenPicks
    from cubebot.draftmodel.retrain import SOURCES
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT

    model, _, _, device = load_model(OUT)
    fp = FrozenPicks.load(OUT / "picks.npz")
    names = json.loads((OUT / "vocab.json").read_text(encoding="utf-8"))
    src = np.load(config.DERIVED_DIR / "draftmodel" / "v2" / "draft_source.npy")[fp.draft]
    pop = np.load(OUT / "popularity.npz")
    ix = T.build_index(fp)
    multi = np.diff(fp.pack_off) >= 2
    rng = np.random.default_rng(0)
    out = {}
    for code, key in enumerate(SOURCES):
        if key == "synergy":
            continue
        sel = np.flatnonzero((fp.split == SPLIT_TEST) & (src == code) & multi)
        sel = np.sort(rng.choice(sel, min(n_per, len(sel)), replace=False))
        skill = HIGH_SKILL_BIN if key == "arena" else None
        rows = []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(sel), 4096):
                part = sel[s:s + 4096]
                b = T.collate(fp, ix, part, device, skill_override=skill)
                lg, ll = model(b)
                lg, ll = lg.float().cpu().numpy(), ll.float().cpu().numpy()
                for r, i in enumerate(part):
                    pack = [names[c] for c in fp.pack(i)]
                    pool = [names[c] for c in fp.pool_cards[ix.pool_lo[i]:ix.pool_lo[i] + ix.pool_n[i]]]
                    rows.append({"pack": pack, "pool": pool, "picked": names[fp.picked[i]], "logits": lg[r, :len(pack)],
                                 "lane_logits": ll[r], "pack_no": int(fp.pack_no[i]), "hi": bool(fp.skill[i] >= 5)})
        popularity = pop["arena_pick_rate"] if key == "arena" else pop["cubecobra_elo"]
        pop_of = {names[i]: float(popularity[i]) for i in range(len(names))}
        out[key] = (rows, pop_of)
    return out


def _metrics(rows, scores, pop_of, sel=None):
    idx = range(len(rows)) if sel is None else [i for i in range(len(rows)) if sel(rows[i])]
    top1, con, con_hit = [], 0, 0
    for i in idx:
        r, s = rows[i], scores[i]
        y = r["pack"].index(r["picked"])
        hit = int(np.argmax(s)) == y
        top1.append(hit)
        pb = max(range(len(r["pack"])), key=lambda j: pop_of.get(r["pack"][j], 0.0))
        if r["pack"][pb] != r["picked"]:
            con += 1
            con_hit += hit
    return {"picks": len(top1), "top1": round(float(np.mean(top1)), 4) if top1 else None,
            "contested_top1": round(con_hit / con, 4) if con else None}


def run(mus=(0.0, 0.05, 0.1, 0.2, 0.4), lam: float = 0.5, expert_name: str = "jonathan", log=print) -> dict:
    from cubebot.__main__ import _raw_17l
    from cubebot.evaluators.context import load_or_build
    from cubebot.needs import Needs, schedule
    from cubebot.running import Running

    ctx = load_or_build(_raw_17l("game"))
    needs, running = Needs(ctx), Running(ctx)
    sets = _rows_17lands(log=log)
    # expert set
    try:
        from cubebot import expert
        from cubebot.expert_report import _kind, score_picks

        D = [d for d in expert.load(expert_name) if _kind(d["expansion"]) == "powered" and d["picks"]]
        sc = score_picks(D, lambda *a: None)
        rows = [{"pack": pk["pack"], "pool": pk["pool"], "picked": pk["picked"], "logits": s,
                 "lane_logits": np.log(np.maximum(lp, 1e-12)), "pack_no": pk["pack_no"], "hi": True}
                for d, pk, s, known, pack, lp in sc["rows"]]
        pop = np.load(config.DERIVED_DIR / "draftmodel" / "popularity.npz")["arena_pick_rate"]
        names = json.loads((config.DERIVED_DIR / "draftmodel" / "vocab.json").read_text(encoding="utf-8"))
        from cubebot import cards as cn

        pidx = {cn.normalize(n): float(pop[i]) for i, n in enumerate(names)}
        sets["expert"] = (rows, {n: pidx.get(cn.normalize(n), 0.0) for r in rows for n in r["pack"]})
    except Exception as e:  # noqa: BLE001 - expert data is optional and local
        log(f"no expert set: {e}")
    res, timing = {}, []
    for key, (rows, pop_of) in sets.items():
        need, run_v = [], []
        for r in rows:
            k = len(r["pool"])
            lp = np.exp(r["lane_logits"] - r["lane_logits"].max()); lp /= lp.sum()
            need.append(needs.bonus(r["pack"], r["pool"], lp, k) * schedule(r["pack_no"]))
            t0 = time.perf_counter()
            run_v.append(running.delta(r["pack"], r["pool"], r["lane_logits"]) + running.splash(r["pack"], r["pool"]))
            timing.append(time.perf_counter() - t0)
        early = lambda r: len(r["pool"]) < 5  # noqa: E731
        hi = lambda r: r["hi"]  # noqa: E731
        out = {"model": _metrics(rows, [r["logits"] for r in rows], pop_of),
               "ours_needs": _metrics(rows, [r["logits"] + lam * n for r, n in zip(rows, need)], pop_of)}
        if key == "arena":
            out["ours_needs_60plus"] = _metrics(rows, [r["logits"] + lam * n for r, n in zip(rows, need)], pop_of, hi)
        out["ours_needs_picks_1_5"] = _metrics(rows, [r["logits"] + lam * n for r, n in zip(rows, need)], pop_of, early)
        for mu in mus:
            sc_ = [r["logits"] + lam * n + mu * v for r, n, v in zip(rows, need, run_v)]
            out[f"running_mu{mu}"] = _metrics(rows, sc_, pop_of)
            out[f"running_mu{mu}_picks_1_5"] = _metrics(rows, sc_, pop_of, early)
            if key == "arena":
                out[f"running_mu{mu}_60plus"] = _metrics(rows, sc_, pop_of, hi)
        if key == "expert":
            out["cubecobra"] = _cubecobra_metrics(rows, pop_of)
        res[key] = out
        log(f"{key}: " + json.dumps({k: (v.get("top1"), v.get("contested_top1")) if "top1" in v else v for k, v in out.items() if v}))
    res["ms_per_pick_running"] = round(1000 * float(np.mean(timing)), 3)
    (config.DERIVED_DIR / "running_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _cubecobra_metrics(rows, pop_of):
    from cubebot import config as C
    from cubebot.cubecobra_model import DraftModel
    from cubebot.sim.bots import _model_cache, _model_name_index
    from cubebot import cards as cn

    if "model" not in _model_cache:
        _model_cache["model"] = DraftModel(C.CUBE_COBRA_MODEL_DIR)
    model = _model_cache["model"]
    by_name = _model_name_index(model)
    scores, early = [], []
    for r in rows:
        idx = [by_name.get(cn.normalize(n)) for n in r["pack"]]
        pool = [x for x in (by_name.get(cn.normalize(n)) for n in r["pool"]) if x is not None]
        known = [i for i, x in enumerate(idx) if x is not None]
        s = np.full(len(r["pack"]), -1e9)
        if known:
            lg = model.score_packs([pool], [[idx[i] for i in known]])[0]
            for j, i in enumerate(known):
                s[i] = float(lg[j])
        scores.append(s)
    return {"all": _metrics(rows, scores, pop_of), "picks_1_5": _metrics(rows, scores, pop_of, lambda r: len(r["pool"]) < 5)}
