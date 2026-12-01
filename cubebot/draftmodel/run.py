"""End-to-end: train our model (+ ablations), score the held-out picks with it and with
Cube Cobra's model on the same picks, and write data/derived/draftmodel/eval.json."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from cubebot import config
from cubebot.draftmodel import train as T
from cubebot.draftmodel.data import ARENA, LSV, SPLIT_TEST, FrozenPicks
from cubebot.draftmodel.model import DraftNet, content_matrix

OUT = config.DERIVED_DIR / "draftmodel"
HIGH_SKILL_BIN = 6  # 17Lands drafters with a 64%+ game win rate


def load(log=print):
    import pandas as pd

    fp = FrozenPicks.load(OUT / "picks.npz")
    names = json.loads((OUT / "vocab.json").read_text(encoding="utf-8"))
    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    content, tags = content_matrix(names, feats)
    pop = np.load(OUT / "popularity.npz")
    lanes, lane_mask = T.lane_targets(fp, config.DERIVED_DIR / "lane_membership.npz")
    t0 = time.time()
    ix = T.build_index(fp)
    log(f"{len(fp)} picks, vocab {len(names)}, content dim {content.shape[1]}, "
        f"lane targets for {lane_mask.sum()} of {len(lane_mask)} drafts, index {time.time() - t0:.0f}s")
    return fp, names, content, pop, lanes, lane_mask, ix


def cubecobra_scores(fp: FrozenPicks, names: list[str], sel: np.ndarray, log=print) -> tuple[list[np.ndarray], np.ndarray]:
    """Cube Cobra model logits on our test picks; cards it doesn't know get -inf."""
    from cubebot import baseline as bl
    from cubebot.cubecobra_model import DraftModel
    from cubebot.data import cubecobra_export as ce

    model = DraftModel(config.CUBE_COBRA_MODEL_DIR)
    exp = config.CUBE_COBRA_EXPORT_DIR
    cd = ce.canonical_card_dict(ce.load_json(exp / "simpleCardDict.json"), ce.load_json(exp / "carddict.json"))
    by_name = bl.name_index(cd, model.index_of)
    from cubebot import cards as cn

    cc_of = np.array([by_name.get(cn.normalize(n), -1) if i else -1 for i, n in enumerate(names)])
    pools, packs, keep = [], [], []
    for i in sel:
        pk = cc_of[fp.pack(i)]
        pools.append([int(x) for x in cc_of[fp.pool(i)] if x >= 0])
        known = pk >= 0
        keep.append(known)
        packs.append([int(x) for x in pk[known]] or [0])
    raw = model.score_packs(pools, packs)
    out = []
    for k, r in zip(keep, raw):
        s = np.full(len(k), -np.inf, dtype=np.float32)
        if k.any():
            s[k] = r[:k.sum()]
        out.append(s)
    log(f"Cube Cobra model scored {len(sel)} picks; {int((cc_of[1:] < 0).sum())} of our {len(names) - 1} cards unknown to it")
    return out, cc_of


def run(epochs: int = 4, ablations: bool = True, d: int = 128, resume: bool = False,
        offset_dropout: float = 0.0, log=print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp, names, content, pop, lanes, lane_mask, ix = load(log)
    n_lanes = lanes.shape[1]
    multi = np.diff(fp.pack_off) >= 2  # skip forced last picks, like the baseline
    tests = {
        "17lands": np.flatnonzero((fp.split == SPLIT_TEST) & (fp.cube == ARENA) & multi),
        "lsvcube": np.flatnonzero((fp.split == SPLIT_TEST) & (fp.cube == LSV) & multi),
    }
    popularity = {"17lands": pop["arena_pick_rate"], "lsvcube": pop["cubecobra_elo"]}

    variants = {"full": dict(use_history=True, use_offsets=True)}
    if ablations:
        variants["no_history"] = dict(use_history=False, use_offsets=True)
        variants["no_offsets"] = dict(use_history=True, use_offsets=False)
    models, train_logs = {}, {}
    for name, kw in variants.items():
        log(f"training {name} ...")
        torch.manual_seed(0)
        m = DraftNet(content, n_lanes=n_lanes, d=d, offset_dropout=offset_dropout if kw.get('use_offsets', True) else 0.0, **kw)
        tag = f"_od{offset_dropout:g}" if offset_dropout else ""
        ckpt = OUT / "ckpt" / f"{name}_d{d}_e{epochs}{tag}.pt"
        train_logs[name] = T.train(m, fp, ix, lanes=lanes, lane_mask=lane_mask, epochs=epochs, device=device,
                                   ckpt_path=ckpt, resume=resume, log=log)
        models[name] = m
    T.save_atomic({"state": models["full"].state_dict(), "names": names, "n_lanes": n_lanes, "d": d,
                "content_dim": content.shape[1], "offset_dropout": offset_dropout},
                  OUT / f"model_d{d}_e{epochs}{'_od%g' % offset_dropout if offset_dropout else ''}.pt")

    result = {"d": d, "epochs": epochs, "train": train_logs, "params": sum(p.numel() for p in models["full"].parameters()),
              "params_trainable_no_content": sum(p.numel() for n, p in models["full"].named_parameters()),
              "sets": {}}
    for set_name, sel in tests.items():
        cc, cc_of = cubecobra_scores(fp, names, sel, log)
        rows_cc = T.score_rows(fp, sel, cc, popularity[set_name])
        # the baseline's own filter: Cube Cobra knows the picked card and >= 2 pack cards
        base_mask = np.array([cc_of[fp.picked[i]] >= 0 and (cc_of[fp.pack(i)] >= 0).sum() >= 2 for i in sel])
        unk_mask = np.array([(cc_of[fp.pack(i)] < 0).any() for i in sel])
        unk_pick_mask = np.array([cc_of[fp.picked[i]] < 0 for i in sel])
        res = {"picks": int(len(sel)), "picks_baseline_subset": int(base_mask.sum()),
               "picks_with_card_unknown_to_cubecobra": int(unk_mask.sum()),
               "picks_where_human_took_unknown_card": int(unk_pick_mask.sum())}
        with_skill = set_name == "17lands"

        def block(rows):
            return {"all": T.breakdown(fp, sel, rows, with_skill),
                    "baseline_subset": T.metrics([r for r, k in zip(rows, base_mask) if k]),
                    "pack_has_unknown_card": T.metrics([r for r, k in zip(rows, unk_mask) if k]),
                    "human_took_unknown_card": T.metrics([r for r, k in zip(rows, unk_pick_mask) if k])}

        res["cubecobra"] = block(rows_cc)
        for name, m in models.items():
            s = T.predict(m, fp, ix, sel, device)
            res[name] = block(T.score_rows(fp, sel, s, popularity[set_name]))
        if with_skill:
            s = T.predict(models["full"], fp, ix, sel, device, skill_override=HIGH_SKILL_BIN)
            res["full_served_at_high_skill"] = {"all": {"overall": T.metrics(T.score_rows(fp, sel, s, popularity[set_name]))}}
        result["sets"][set_name] = res
        log(f"{set_name}: " + ", ".join(
            f"{k} top1={v['all']['overall']['top1']} contested={v['all']['overall']['contested_top1']}"
            for k, v in res.items() if isinstance(v, dict) and "all" in v))
    T.save_json(result, OUT / ("eval.json" if ablations else
                               f"eval_d{d}_e{epochs}{'_od%g' % offset_dropout if offset_dropout else ''}.json"))
    return result
