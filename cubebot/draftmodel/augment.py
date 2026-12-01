"""Does adding another cube's picks to training help Arena/LSV? (``python -m cubebot augment-test``)

Trains two models of the same size and schedule: the usual Arena + LSV training set,
and the same plus a sample of another cube's pre-release picks (e.g. MTGO Vintage).
Both are scored on the usual Arena and LSV test sets, as deployed (fixed skill).
"""

from __future__ import annotations

import json

import numpy as np
import torch

from cubebot import config
from cubebot.draftmodel import train as T
from cubebot.draftmodel.data import ARENA, LSV, SPLIT_TEST, SPLIT_TRAIN, FrozenPicks

OTHER = 2  # split code for picks that are neither train nor evaluated


def concat(a: FrozenPicks, b: FrozenPicks) -> FrozenPicks:
    """Append b's drafts and picks after a's (card ids must share one vocabulary)."""
    nd = len(a.draft_keys)
    cat = np.concatenate
    return FrozenPicks(
        draft=cat([a.draft, b.draft + nd]), t=cat([a.t, b.t]), pack_no=cat([a.pack_no, b.pack_no]),
        pick_no=cat([a.pick_no, b.pick_no]), pack_size=cat([a.pack_size, b.pack_size]),
        skill=cat([a.skill, b.skill]), cube=cat([a.cube, b.cube]), split=cat([a.split, b.split]),
        picked=cat([a.picked, b.picked]),
        pack_off=cat([a.pack_off, b.pack_off[1:] + a.pack_off[-1]]), pack_cards=cat([a.pack_cards, b.pack_cards]),
        draft_keys=list(a.draft_keys) + list(b.draft_keys),
        pool_off=cat([a.pool_off, b.pool_off[1:] + a.pool_off[-1]]), pool_cards=cat([a.pool_cards, b.pool_cards]),
        pool_t=cat([a.pool_t, b.pool_t]),
        hist_off=cat([a.hist_off, b.hist_off[1:] + a.hist_off[-1]]), hist_cards=cat([a.hist_cards, b.hist_cards]),
        hist_t=cat([a.hist_t, b.hist_t]), hist_w=cat([a.hist_w, b.hist_w]),
    )


def run(key: str = "vintage", max_extra_picks: int = 600_000, epochs: int = 8, d: int = 128, log=print) -> dict:
    import pandas as pd

    from cubebot.draftmodel import cube_eval
    from cubebot.draftmodel.model import DraftNet, content_matrix
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT, load

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp, names, _, pop, lanes, lane_mask, _ = load(log)
    extra, vocab, n_model, _, stats = cube_eval.build_picks(key, log)
    # only the extra cube's pre-release training drafts are used, up to max_extra_picks
    ex_split = extra.split.copy()
    rng = np.random.default_rng(0)
    train_drafts = np.unique(extra.draft[ex_split == SPLIT_TRAIN])
    rng.shuffle(train_drafts)
    keep, n = set(), 0
    sizes = np.bincount(extra.draft, minlength=len(extra.draft_keys))
    for dd in train_drafts:
        if n >= max_extra_picks:
            break
        keep.add(int(dd))
        n += sizes[dd]
    extra.split = np.where(np.isin(extra.draft, list(keep)), SPLIT_TRAIN, OTHER).astype(extra.split.dtype)
    both = concat(fp, extra)
    all_names = list(vocab.names)  # model vocab + the extra cube's new cards
    content, _ = content_matrix(all_names, pd.read_parquet(config.DERIVED_DIR / "card_features.parquet"))
    lanes_b = np.vstack([lanes, np.zeros((len(extra.draft_keys), lanes.shape[1]), np.float32)])
    mask_b = np.concatenate([lane_mask, np.zeros(len(extra.draft_keys), bool)])
    log(f"{key}: adding {int((extra.split == SPLIT_TRAIN).sum())} picks from {len(keep)} pre-release drafts")
    multi = np.diff(both.pack_off) >= 2
    tests = {"17lands": np.flatnonzero((both.split == SPLIT_TEST) & (both.cube == ARENA) & multi & (np.arange(len(both)) < len(fp))),
             "lsvcube": np.flatnonzero((both.split == SPLIT_TEST) & (both.cube == LSV) & multi & (np.arange(len(both)) < len(fp)))}
    popularity = {"17lands": np.concatenate([pop["arena_pick_rate"], np.zeros(len(all_names) - len(names))]),
                  "lsvcube": np.concatenate([pop["cubecobra_elo"], np.zeros(len(all_names) - len(names))])}
    ix = T.build_index(both)
    res = {"cube": key, "extra_picks": int((extra.split == SPLIT_TRAIN).sum()), "epochs": epochs, "d": d, "variants": {}}
    for variant, train_mask in (("arena_lsv_only", np.arange(len(both)) < len(fp)), (f"plus_{key}", None)):
        sub = both
        if train_mask is not None:  # hide the extra picks by moving them out of the training split
            sub = FrozenPicks(**{**both.__dict__, "split": np.where(train_mask, both.split, OTHER)})
        torch.manual_seed(0)
        m = DraftNet(content, n_lanes=lanes.shape[1], d=d, offset_dropout=0.15)
        T.train(m, sub, ix, lanes=lanes_b, lane_mask=mask_b, epochs=epochs, device=device,
                ckpt_path=OUT / "ckpt" / f"augment_{variant}_d{d}_e{epochs}.pt", resume=True, log=log)
        out = {}
        for set_name, sel in tests.items():
            s = T.predict(m, sub, ix, sel, device, skill_override=HIGH_SKILL_BIN if set_name == "17lands" else None)
            out[set_name] = T.metrics(T.score_rows(sub, sel, s, popularity[set_name]))
        res["variants"][variant] = out
        log(f"{variant}: " + ", ".join(f"{k} top1={v['top1']} contested={v['contested_top1']}" for k, v in out.items()))
    T.save_json(res, OUT / f"augment_{key}.json")
    return res
