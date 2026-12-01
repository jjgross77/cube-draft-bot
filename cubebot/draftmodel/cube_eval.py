"""Out-of-cube evaluation (``python -m cubebot cube-baseline --cube synergy``).

Our draft model was trained on Arena (17Lands) and LSVCube picks only. For another
Cube Cobra cube with picks in the export, build its seats the same way as LSV
(pool rebuilt from earlier picks; test = drafts started after the Cube Cobra
model's release, val = 10% of earlier drafts), then score test picks with:
- Cube Cobra's model;
- ours as deployed (cube id = Cube Cobra, skill unknown; cards it never saw get
  content-only vectors);
- optionally ours fine-tuned on the cube's pre-release picks.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from cubebot import config
from cubebot.draftmodel import train as T
from cubebot.draftmodel.data import LSV, SPLIT_TEST, SPLIT_TRAIN, PickSet, Vocab, cubecobra_drafts


def model_vocab() -> Vocab:
    names = json.loads((config.DERIVED_DIR / "draftmodel" / "vocab.json").read_text(encoding="utf-8"))
    v = Vocab([])
    v.names = list(names)
    v.id_of = {n: i for i, n in enumerate(names)}
    from cubebot import cards as cn

    v.norm = {cn.normalize(n): i for i, n in enumerate(names) if i}
    return v


def build_picks(key: str, log=print):
    from cubebot.data import cubecobra_export as ce

    exp = config.CUBE_COBRA_EXPORT_DIR
    oracles = ce.index_to_oracle(exp / "indexToOracleMap.json")
    cd = ce.canonical_card_dict(ce.load_json(exp / "simpleCardDict.json"), ce.load_json(exp / "carddict.json"))

    def name_of_index(i):
        if isinstance(i, int) and 0 <= i < len(oracles) and oracles[i] in cd:
            return cd[oracles[i]]["name"]
        return None

    vocab = model_vocab()
    n_model = len(vocab)
    ps, stats = cubecobra_drafts(ce.iter_jsonl(config.CUBE_COBRA_SCAN_DIR / f"picks_{key}.jsonl"), name_of_index, vocab,
                                 test_after_ms=config.CUBE_COBRA_MODEL_RELEASE_MS, out=PickSet())
    fp = ps.freeze()
    elo_by_name = {v["name"]: float(v.get("elo") or 0) for v in cd.values()}
    elo = np.array([elo_by_name.get(n, 0.0) for n in vocab.names])
    log(f"{key}: {stats}; {len(vocab) - n_model} cards new to our model")
    return fp, vocab, n_model, elo, stats


def extend_model(model, vocab: Vocab, n_model: int, log=print) -> list[str]:
    """Content-only vectors for the cube's cards our model never saw."""
    import pandas as pd

    from cubebot.draftmodel.bot import extend_vocab
    from cubebot.draftmodel.model import content_matrix

    new = vocab.names[n_model:]
    if not new:
        return []
    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    X, _ = content_matrix(new, feats)
    missing = [n for n in new if n not in set(feats.name)]
    extend_vocab(model, X)
    log(f"extended vocab by {len(new)} cards ({len(missing)} without card features: {missing[:8]})")
    return missing


def run(key: str, finetune_epochs: int = 3, log=print) -> dict:
    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.run import OUT, cubecobra_scores

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp, vocab, n_model, elo, stats = build_picks(key, log)
    model, _, _, _ = load_model(OUT)
    # a private copy so the cached simulator model is untouched
    import copy

    model = copy.deepcopy(model)
    missing = extend_model(model, vocab, n_model, log)
    ix = T.build_index(fp)
    multi = np.diff(fp.pack_off) >= 2
    sel = np.flatnonzero((fp.split == SPLIT_TEST) & multi)
    unknown_model = np.zeros(len(vocab), bool)
    unknown_model[n_model:] = True
    res = {"cube": key, "picks": stats, "test_picks": int(len(sel)),
           "cards_new_to_our_model": vocab.names[n_model:], "new_cards_without_features": missing}
    cc, cc_of = cubecobra_scores(fp, vocab.names, sel, log)
    variants = {"cubecobra": cc, "ours_as_deployed": T.predict(model, fp, ix, sel, device)}
    train_sel = np.flatnonzero((fp.split == SPLIT_TRAIN) & multi)
    if finetune_epochs and len(train_sel) > 20000:
        ft = copy.deepcopy(model)
        T.train(ft, fp, ix, epochs=finetune_epochs, lr=5e-4, device=device, log=log)
        variants["ours_finetuned_on_prerelease"] = T.predict(ft, fp, ix, sel, device)
        res["finetune"] = {"epochs": finetune_epochs, "train_picks": int(len(train_sel))}
    unk_cc = np.array([(cc_of[fp.pack(i)] < 0).any() for i in sel])
    unk_ours = np.array([unknown_model[fp.pack(i)].any() for i in sel])
    for name, scores in variants.items():
        rows = T.score_rows(fp, sel, scores, elo)
        res[name] = {"all": T.breakdown(fp, sel, rows, with_skill=False),
                     "pack_has_card_unknown_to_cubecobra": T.metrics([r for r, k in zip(rows, unk_cc) if k]),
                     "pack_has_card_new_to_ours": T.metrics([r for r, k in zip(rows, unk_ours) if k])}
        o = res[name]["all"]["overall"]
        log(f"{key} {name}: top1={o.get('top1')} top3={o.get('top3')} contested={o.get('contested_top1')}")
    T.save_json(res, config.DERIVED_DIR / "draftmodel" / f"cube_eval_{key}.json")
    return res
