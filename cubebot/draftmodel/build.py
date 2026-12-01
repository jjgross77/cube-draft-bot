"""Build the pick datasets (``python -m cubebot model-data``)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from cubebot import config
from cubebot.data import cubecobra_export as ce
from cubebot.draftmodel.data import PickSet, Vocab, cubecobra_drafts, seventeenlands_drafts

OUT_DIR = config.DERIVED_DIR / "draftmodel"


def build(draft_17l: Path, log=print) -> dict:
    import pandas as pd

    t0 = time.time()
    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    vocab = Vocab(feats.name)
    ps = PickSet()
    _, s17 = seventeenlands_drafts(draft_17l, vocab, out=ps)
    log(f"17Lands: {s17} ({time.time() - t0:.0f}s)")
    exp = config.CUBE_COBRA_EXPORT_DIR
    oracles = ce.index_to_oracle(exp / "indexToOracleMap.json")
    cd = ce.canonical_card_dict(ce.load_json(exp / "simpleCardDict.json"), ce.load_json(exp / "carddict.json"))

    def name_of_index(i):
        if isinstance(i, int) and 0 <= i < len(oracles) and oracles[i] in cd:
            return cd[oracles[i]]["name"]
        return None

    _, scc = cubecobra_drafts(ce.iter_jsonl(config.CUBE_COBRA_SCAN_DIR / "picks_lsv.jsonl"), name_of_index, vocab,
                              test_after_ms=config.CUBE_COBRA_MODEL_RELEASE_MS, out=ps)
    log(f"LSVCube: {scc} ({time.time() - t0:.0f}s)")
    fp = ps.freeze()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp.save(OUT_DIR / "picks.npz")
    # popularity for contested picks: 17Lands pick rate on train drafts, Cube Cobra ELO for LSV
    offered = np.zeros(len(vocab))
    taken = np.zeros(len(vocab))
    arena_train = (fp.cube == 0) & (fp.split == 0)
    for i in np.flatnonzero(arena_train):
        np.add.at(offered, fp.pack(i), 1)
        taken[fp.picked[i]] += 1
    rate = np.divide(taken, offered, out=np.zeros_like(taken), where=offered > 0)
    elo_by_name = {v["name"]: float(v.get("elo") or 0) for v in cd.values()}
    elo = np.array([elo_by_name.get(n, 0.0) for n in vocab.names])
    (OUT_DIR / "vocab.json").write_text(json.dumps(vocab.names), encoding="utf-8")
    np.savez(OUT_DIR / "popularity.npz", arena_pick_rate=rate, cubecobra_elo=elo)
    summary = {"vocab": len(vocab), "picks": len(fp), "17lands": s17, "lsvcube": scc,
               "cards_without_features": [n for n in vocab.names[1:] if n not in set(feats.name)]}
    (OUT_DIR / "data_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"done: {len(fp)} picks, vocab {len(vocab)} ({time.time() - t0:.0f}s)")
    return summary
