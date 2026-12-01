"""Unseen-card calibration experiment (``python -m cubebot unseen-cards``).

Vocab-level holdout: hide ~10% of cards from training entirely (they are removed
from every training pack, pool and history, and picks of them are dropped), then
score test picks whose pack contains one of them. Compares:

- holdout, no offset dropout (cards never seen score from content only, as today)
- holdout + offset dropout (content path trained to stand on its own)
- holdout + offset dropout + content prior (ridge from content to learned offsets,
  used for the unseen cards)
- the current production model (saw every card; an upper reference)
- Cube Cobra's model (reference; it knows most of these cards)
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from cubebot.draftmodel import train as T
from cubebot.draftmodel.data import ARENA, LSV, SPLIT_TEST
from cubebot.draftmodel.model import DraftNet
from cubebot.draftmodel.run import OUT, cubecobra_scores, load


def holdout_cards(fp, names: list[str], share: float = 0.10, seed: int = 0) -> np.ndarray:
    basics = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes", "<pad>"}
    test = (fp.split == SPLIT_TEST)
    seen = np.zeros(len(names), bool)
    for i in np.flatnonzero(test):
        seen[fp.pack(i)] = True
    cand = [i for i in np.flatnonzero(seen) if names[i] not in basics]
    rng = np.random.default_rng(seed)
    pick = rng.choice(cand, int(share * len(cand)), replace=False)
    ex = np.zeros(len(names), bool)
    ex[pick] = True
    return ex


def apply_content_prior(model: DraftNet, exclude: np.ndarray, shrink: float = 0.5) -> None:
    """Set unseen cards' offsets to a ridge prediction from content (fit on seen cards)."""
    from sklearn.linear_model import Ridge

    X = model.content.detach().cpu().numpy()
    off = model.offset.weight.detach().cpu().numpy()
    q = model.qoffset.weight.detach().cpu().numpy()
    Y = np.hstack([off, q])
    seen = ~exclude
    seen[0] = False
    reg = Ridge(alpha=10.0).fit(X[seen], Y[seen])
    pred = reg.predict(X[exclude]) * shrink
    with torch.no_grad():
        model.offset.weight[torch.as_tensor(np.flatnonzero(exclude))] = torch.as_tensor(pred[:, :-1], dtype=torch.float32, device=model.offset.weight.device)
        model.qoffset.weight[torch.as_tensor(np.flatnonzero(exclude))] = torch.as_tensor(pred[:, -1:], dtype=torch.float32, device=model.qoffset.weight.device)


def evaluate(models: dict, fp, ix, names, exclude, popularity, device, log=print) -> dict:
    from cubebot.draftmodel.run import HIGH_SKILL_BIN

    res = {}
    multi = np.diff(fp.pack_off) >= 2
    for set_name, cube in (("17lands", ARENA), ("lsvcube", LSV)):
        sel = np.flatnonzero((fp.split == SPLIT_TEST) & (fp.cube == cube) & multi)
        involves = np.array([exclude[fp.pack(i)].any() for i in sel])
        took = exclude[fp.picked[sel]]
        sel_inv = sel[involves]
        pop = popularity[set_name]
        out = {"test_picks": int(len(sel)), "picks_with_unseen_card": int(involves.sum()),
               "picks_where_human_took_unseen": int(took.sum())}
        cc, _ = cubecobra_scores(fp, names, sel_inv, log)
        variants = {"cubecobra": cc}
        for name, m in models.items():
            # as deployed: fixed skill (high for Arena, unknown for LSV)
            variants[name] = T.predict(m, fp, ix, sel_inv, device,
                                       skill_override=HIGH_SKILL_BIN if cube == ARENA else None)
        took_inv = exclude[fp.picked[sel_inv]]
        for name, scores in variants.items():
            rows = T.score_rows(fp, sel_inv, scores, pop)
            entry = {"all_picks_with_unseen_card": T.metrics(rows),
                     "human_took_unseen": T.metrics([r for r, k in zip(rows, took_inv) if k])}
            # calibration: mean model probability on the unseen card(s) in packs 1-5 vs how often humans took them
            probs, taken = [], []
            for i, s in zip(sel_inv, scores):
                if fp.pick_no[i] > 5 or not np.isfinite(s).any():
                    continue
                pack = fp.pack(i)
                z = np.exp(s - np.nanmax(s[np.isfinite(s)]))
                z = np.where(np.isfinite(s), z, 0.0)
                z = z / z.sum()
                for j, c in enumerate(pack):
                    if exclude[c]:
                        probs.append(z[j])
                        taken.append(float(fp.picked[i] == c))
            entry["picks_1_5_mean_prob_on_unseen"] = round(float(np.mean(probs)), 4) if probs else None
            entry["picks_1_5_human_take_rate_unseen"] = round(float(np.mean(taken)), 4) if taken else None
            out[name] = entry
        res[set_name] = out
        log(f"{set_name}: " + ", ".join(f"{k} top1={v['all_picks_with_unseen_card']['top1']} "
                                        f"took-unseen top1={v['human_took_unseen'].get('top1')}"
                                        for k, v in out.items() if isinstance(v, dict)))
    return res


def run(epochs: int = 8, d: int = 128, dropout: float = 0.15, log=print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp, names, content, pop, lanes, lane_mask, ix = load(log)
    exclude = holdout_cards(fp, names)
    log(f"holding out {exclude.sum()} cards, e.g. {[names[i] for i in np.flatnonzero(exclude)[:8]]}")
    popularity = {"17lands": pop["arena_pick_rate"], "lsvcube": pop["cubecobra_elo"]}
    models = {}
    for name, p in (("holdout_no_dropout", 0.0), ("holdout_dropout", dropout)):
        t0 = time.time()
        torch.manual_seed(0)
        m = DraftNet(content, n_lanes=lanes.shape[1], d=d, offset_dropout=p)
        T.train(m, fp, ix, lanes=lanes, lane_mask=lane_mask, epochs=epochs, device=device, exclude=exclude,
                ckpt_path=OUT / "ckpt" / f"unseen_{name}_d{d}_e{epochs}.pt", resume=True, log=log)
        models[name] = m
        log(f"trained {name} in {time.time() - t0:.0f}s")
    prior = DraftNet(content, n_lanes=lanes.shape[1], d=d, offset_dropout=dropout).to(device)
    prior.load_state_dict(models["holdout_dropout"].state_dict())
    apply_content_prior(prior, exclude)
    models["holdout_dropout_prior"] = prior
    ck = torch.load(OUT / "model_full.pt", map_location="cpu")
    prod = DraftNet(content, n_lanes=ck["n_lanes"], d=ck.get("d", 128))
    prod.load_state_dict(ck["state"])
    models["production_saw_all_cards"] = prod.to(device)
    res = {"held_out_cards": [names[i] for i in np.flatnonzero(exclude)], "epochs": epochs, "d": d,
           "offset_dropout": dropout, **evaluate(models, fp, ix, names, exclude, popularity, device, log)}
    T.save_json(res, OUT / "unseen_eval.json")
    return res
