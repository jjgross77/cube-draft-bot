"""Production retrain on every cube's picks (``python -m cubebot retrain``).

Builds a fresh pick set in ``data/derived/draftmodel/v2/`` from 17Lands Arena drafts,
LSVCube, MTGO Vintage and Caleb Gannon's Synergy cube (Cube Cobra export), with card
names canonicalized by oracle id (``cards.normalize``), and card features covering every
card in those packs (``card-features --out v2/card_features.parquet``). Trains the
production configuration (d=192, 12 epochs, offset dropout 0.15) on the train split of
all four, then scores each cube's test picks with the new model and with the deployed
one (``model_full.pt``, as deployed: Arena at the fixed high-skill bin, new cards from
content only).

Cube Cobra splits are by date: drafts after the Cube Cobra model's release are test for
every Cube Cobra cube, so the Vintage and Synergy test picks stay unseen.

Nothing in the deployed files changes; ``promote`` copies v2 over them after backing
them up in ``draftmodel/v1/``.
"""

from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from cubebot import cards as cn
from cubebot import config
from cubebot.draftmodel import train as T
from cubebot.draftmodel.data import (ARENA, SPLIT_TEST, SPLIT_TRAIN, FrozenPicks, PickSet, Vocab, cubecobra_drafts,
                                     seventeenlands_drafts)

OUT = config.DERIVED_DIR / "draftmodel"
V2 = OUT / "v2"
SOURCES = ("arena", "lsv", "vintage", "synergy")  # per-draft source code = index here
D, EPOCHS, OFFSET_DROPOUT = 192, 12, 0.15
DEPLOYED_FILES = ("model_full.pt", "vocab.json", "picks.npz", "popularity.npz", "data_summary.json")


def build(draft_17l: Path, log=print) -> dict:
    import pandas as pd

    from cubebot.data import cubecobra_export as ce

    t0 = time.time()
    feats = pd.read_parquet(V2 / "card_features.parquet")
    vocab = Vocab(feats.name)
    n_feat_vocab = len(vocab)
    ps = PickSet()
    _, s17 = seventeenlands_drafts(draft_17l, vocab, out=ps)
    source = [0] * len(ps.draft_keys)
    stats = {"arena": s17}
    log(f"17Lands: {s17} ({time.time() - t0:.0f}s)")
    exp = config.CUBE_COBRA_EXPORT_DIR
    oracles = ce.index_to_oracle(exp / "indexToOracleMap.json")
    cd = ce.canonical_card_dict(ce.load_json(exp / "simpleCardDict.json"), ce.load_json(exp / "carddict.json"))

    def name_of_index(i):
        if isinstance(i, int) and 0 <= i < len(oracles) and oracles[i] in cd:
            return cd[oracles[i]]["name"]
        return None

    for code, key in enumerate(SOURCES[1:], start=1):
        _, s = cubecobra_drafts(ce.iter_jsonl(config.CUBE_COBRA_SCAN_DIR / f"picks_{key}.jsonl"), name_of_index, vocab,
                                test_after_ms=config.CUBE_COBRA_MODEL_RELEASE_MS, out=ps)
        source += [code] * (len(ps.draft_keys) - len(source))
        stats[key] = s
        log(f"{key}: {s} ({time.time() - t0:.0f}s)")
    fp = ps.freeze()
    V2.mkdir(parents=True, exist_ok=True)
    fp.save(V2 / "picks.npz")
    np.save(V2 / "draft_source.npy", np.array(source, np.int8))
    offered, taken = np.zeros(len(vocab)), np.zeros(len(vocab))
    arena_train = (fp.cube == ARENA) & (fp.split == SPLIT_TRAIN)
    for i in np.flatnonzero(arena_train):
        np.add.at(offered, fp.pack(i), 1)
        taken[fp.picked[i]] += 1
    rate = np.divide(taken, offered, out=np.zeros_like(taken), where=offered > 0)
    elo_by_name = {v["name"]: float(v.get("elo") or 0) for v in cd.values()}
    elo = np.array([elo_by_name.get(n, 0.0) for n in vocab.names])
    (V2 / "vocab.json").write_text(json.dumps(vocab.names), encoding="utf-8")
    np.savez(V2 / "popularity.npz", arena_pick_rate=rate, cubecobra_elo=elo)
    src = np.array(source)[fp.draft]
    summary = {"vocab": len(vocab), "vocab_without_features": len(vocab) - n_feat_vocab, "picks": len(fp),
               "picks_by_source": {k: {"train": int(((src == c) & (fp.split == SPLIT_TRAIN)).sum()),
                                       "test": int(((src == c) & (fp.split == SPLIT_TEST)).sum())}
                                   for c, k in enumerate(SOURCES)},
               "stats": stats, "cards_without_features": vocab.names[n_feat_vocab:]}
    (V2 / "data_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"done: {len(fp)} picks, vocab {len(vocab)} ({time.time() - t0:.0f}s)")
    return summary


def _remap(fp: FrozenPicks, m: np.ndarray) -> FrozenPicks:
    """The same picks with card ids mapped through ``m`` (new vocab id -> another model's id)."""
    return FrozenPicks(**{**fp.__dict__, "pack_cards": m[fp.pack_cards], "picked": m[fp.picked],
                          "pool_cards": m[fp.pool_cards], "hist_cards": m[fp.hist_cards]})


def deployed_on(names: list[str], device: str, log=print):
    """The deployed model, extended with content-only vectors for cards it never saw, and
    the id map from ``names`` (v2 vocab) into it."""
    import pandas as pd

    from cubebot.draftmodel.bot import extend_vocab
    from cubebot.draftmodel.model import DraftNet, content_matrix

    ckpt = torch.load(OUT / "model_full.pt", map_location="cpu")
    old = ckpt["names"]
    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    content, _ = content_matrix(old, feats)
    model = DraftNet(content, n_lanes=ckpt["n_lanes"], d=ckpt.get("d", 128))
    model.load_state_dict(ckpt["state"])
    model.to(device).eval()
    ids = {cn.normalize(n): i for i, n in enumerate(old) if i}
    m = np.zeros(len(names), np.int64)
    new = []
    for i, n in enumerate(names[1:], start=1):
        j = ids.get(cn.normalize(n))
        if j is None:
            new.append(i)
        else:
            m[i] = j
    X, _ = content_matrix([names[i] for i in new], feats)
    r = extend_vocab(model, X)
    m[new] = np.array(list(r), np.int64)
    log(f"deployed model: {len(old)} cards, extended by {len(new)} it never saw")
    return model, m


def run(draft_17l: Path, rebuild: bool = False, resume: bool = True, log=print) -> dict:
    import pandas as pd

    from cubebot.draftmodel.model import DraftNet, content_matrix
    from cubebot.draftmodel.run import HIGH_SKILL_BIN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if rebuild or not (V2 / "picks.npz").exists():
        build(draft_17l, log)
    fp = FrozenPicks.load(V2 / "picks.npz")
    names = json.loads((V2 / "vocab.json").read_text(encoding="utf-8"))
    source = np.load(V2 / "draft_source.npy")[fp.draft]
    pop = np.load(V2 / "popularity.npz")
    content, _ = content_matrix(names, pd.read_parquet(V2 / "card_features.parquet"))
    lanes, lane_mask = T.lane_targets(fp, config.DERIVED_DIR / "lane_membership.npz")
    ix = T.build_index(fp)
    log(f"{len(fp)} picks ({int((fp.split == SPLIT_TRAIN).sum())} train), vocab {len(names)}")

    torch.manual_seed(0)
    model = DraftNet(content, n_lanes=lanes.shape[1], d=D, offset_dropout=OFFSET_DROPOUT)
    train_log = T.train(model, fp, ix, lanes=lanes, lane_mask=lane_mask, epochs=EPOCHS, device=device,
                        ckpt_path=V2 / "ckpt" / f"full_d{D}_e{EPOCHS}_od{OFFSET_DROPOUT:g}.pt", resume=resume, log=log)
    T.save_atomic({"state": model.state_dict(), "names": names, "n_lanes": lanes.shape[1], "d": D,
                   "content_dim": content.shape[1], "offset_dropout": OFFSET_DROPOUT}, V2 / "model_full.pt")

    deployed, id_map = deployed_on(names, device, log)
    fp_old = _remap(fp, id_map)
    multi = np.diff(fp.pack_off) >= 2
    res = {"train": train_log, "sets": {}}
    for code, key in enumerate(SOURCES):
        sel = np.flatnonzero((fp.split == SPLIT_TEST) & (source == code) & multi)
        popularity = pop["arena_pick_rate"] if key == "arena" else pop["cubecobra_elo"]
        skill = HIGH_SKILL_BIN if key == "arena" else None
        out = {"test_picks": int(len(sel))}
        for name, m, f in (("deployed", deployed, fp_old), ("retrained", model, fp)):
            s = T.predict(m, f, ix, sel, device, skill_override=skill)
            out[name] = T.metrics(T.score_rows(fp, sel, s, popularity))
        res["sets"][key] = out
        log(f"{key} ({len(sel)} test picks): " + ", ".join(
            f"{n} top1={out[n]['top1']} contested={out[n]['contested_top1']}" for n in ("deployed", "retrained")))
    a, l = res["sets"]["arena"], res["sets"]["lsv"]
    res["no_worse_on_arena_and_lsv"] = bool(all(
        s["retrained"][k] >= s["deployed"][k] - 0.002 for s in (a, l) for k in ("top1", "contested_top1")))
    T.save_json(res, V2 / "eval_retrain.json")
    return res


def promote(log=print) -> None:
    """Back up the deployed model files to draftmodel/v1/ and copy the v2 ones over them."""
    backup = OUT / "v1"
    backup.mkdir(exist_ok=True)
    for f in DEPLOYED_FILES:
        if (OUT / f).exists():
            shutil.copy2(OUT / f, backup / f)
        shutil.copy2(V2 / f, OUT / f)
    feats = config.DERIVED_DIR / "card_features.parquet"
    shutil.copy2(feats, backup / "card_features.parquet")
    shutil.copy2(V2 / "card_features.parquet", feats)
    log(f"promoted v2; previous files are in {backup}")
