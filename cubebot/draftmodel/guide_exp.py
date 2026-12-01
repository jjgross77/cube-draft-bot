"""Guide-driven drafting experiment (``python -m cubebot guide-exp``); design in docs/guide_driven_drafting.md.

Trains two models of the production size on Arena + LSV + Vintage picks from the v2 pick set
(``cubebot.draftmodel.retrain``), with no Synergy picks at all:

- ``base``: the current architecture;
- ``sheet``: the same plus the sheet-conditioned synergy term, trained with the auto-generated
  sheets (``cube_sheets/{arena,lsv,vintage}.yaml``) and anchor / sheet dropout.

Then scores held-out Synergy test picks (post Cube Cobra model release) under: base; sheet model
without a sheet; sheet model with the guide sheet (``synergy.yaml``); and any extra sheet files
given (e.g. a card-list-only sheet). Arena, LSV and Vintage test picks are scored too, as deployed
(Arena at the fixed high-skill bin), to check for regressions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cubebot import cards as cn
from cubebot import config, cubesheet
from cubebot.draftmodel import train as T
from cubebot.draftmodel.data import SPLIT_TEST, FrozenPicks
from cubebot.draftmodel.retrain import SOURCES, V2

OUT = config.DERIVED_DIR / "draftmodel" / "guide"
OTHER = 3  # split code: neither train, val nor test
SYNERGY = SOURCES.index("synergy")
KMAX = 20


def _sheet_arrays(names, sheet_spec, cache: dict) -> dict:
    from cubebot.draftmodel.sheet_synergy import sheet_arrays

    if sheet_spec not in cache:
        cache[sheet_spec] = sheet_arrays(cubesheet.load(sheet_spec), names, KMAX)
    return cache[sheet_spec]


def run(epochs: int = 12, d: int = 192, offset_dropout: float = 0.15, extra_sheets: list[str] | None = None,
        resume: bool = True, aux_weight: float = 0.0, tag: str = "", log=print) -> dict:
    """``offset_dropout`` high (e.g. 0.5) makes many cards content-only in each batch, so their auto-sheet
    anchors carry information the model can't get from their offsets (option 1); ``aux_weight`` adds the
    sheet-belief-vs-final-lanes loss (option 3). ``tag`` keeps runs apart."""
    import pandas as pd

    from cubebot.draftmodel.model import DraftNet, content_matrix
    from cubebot.draftmodel.run import HIGH_SKILL_BIN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp = FrozenPicks.load(V2 / "picks.npz")
    names = json.loads((V2 / "vocab.json").read_text(encoding="utf-8"))
    draft_src = np.load(V2 / "draft_source.npy").astype(np.int64)
    source = draft_src[fp.draft]
    pop = np.load(V2 / "popularity.npz")
    content, _ = content_matrix(names, pd.read_parquet(V2 / "card_features.parquet"))
    lanes, lane_mask = T.lane_targets(fp, config.DERIVED_DIR / "lane_membership.npz")
    ix = T.build_index(fp)
    # no Synergy picks anywhere in training or validation
    train_fp = FrozenPicks(**{**fp.__dict__, "split": np.where(source == SYNERGY, OTHER, fp.split).astype(fp.split.dtype)})
    cache: dict = {}
    train_sheets = [_sheet_arrays(names, c, cache) for c in ("arena", "lsv", "vintage")]
    train_draft_sheet = np.where(draft_src == SYNERGY, -1, draft_src)

    models = {}
    for variant, sheet in (("base", False), ("sheet", True)):
        torch.manual_seed(0)
        np.random.seed(0)
        m = DraftNet(content, n_lanes=lanes.shape[1], d=d, offset_dropout=offset_dropout, sheet=sheet, kmax=KMAX)
        if sheet:
            m.syn.set_sheets(train_sheets, train_draft_sheet, device="cpu")
        log(f"training {variant} ...")
        T.train(m, train_fp, ix, lanes=lanes, lane_mask=lane_mask, epochs=epochs, device=device,
                ckpt_path=OUT / "ckpt" / f"{variant}_d{d}_e{epochs}{tag}.pt", resume=resume,
                aux_weight=aux_weight if sheet else 0.0, log=log)
        T.save_atomic({"state": m.state_dict(), "names": names, "n_lanes": lanes.shape[1], "d": d, "sheet": sheet,
                       "kmax": KMAX, "content_dim": content.shape[1], "offset_dropout": offset_dropout},
                      OUT / f"model_{variant}{tag}.pt")
        models[variant] = m

    multi = np.diff(fp.pack_off) >= 2
    res = {"epochs": epochs, "d": d, "sets": {}}
    guide = cubesheet.load("synergy")
    anchors = {i for i, n in enumerate(names) if i and cn.normalize(n) in guide.membership()}
    for code, key in enumerate(SOURCES):
        sel = np.flatnonzero((fp.split == SPLIT_TEST) & (source == code) & multi)
        popularity = pop["arena_pick_rate"] if key == "arena" else pop["cubecobra_elo"]
        skill = HIGH_SKILL_BIN if key == "arena" else None
        conds = {"base": ("base", None)}
        if key == "synergy":
            conds["sheet_model_no_sheet"] = ("sheet", -1)
            conds["sheet_model_guide_sheet"] = ("sheet", "synergy")
            for extra in extra_sheets or []:
                conds[f"sheet_model_{Path(extra).stem}"] = ("sheet", extra)
        else:
            conds["sheet_model_auto_sheet"] = ("sheet", key)
        out = {"test_picks": int(len(sel))}
        took_anchor = np.isin(fp.picked[sel], list(anchors)) if key == "synergy" else None
        for cname, (variant, spec) in conds.items():
            m = models[variant]
            if m.syn is not None:
                sheets = list(train_sheets)
                ds = train_draft_sheet.copy()
                if spec == -1:
                    ds[draft_src == SYNERGY] = -1
                elif key == "synergy":
                    sheets.append(_sheet_arrays(names, spec, cache))
                    ds[draft_src == SYNERGY] = len(sheets) - 1
                m.syn.set_sheets(sheets, ds, device=device)
            rows = T.score_rows(fp, sel, T.predict(m, fp, ix, sel, device, skill_override=skill), popularity)
            out[cname] = {"all": T.metrics(rows)}
            if took_anchor is not None:
                out[cname]["human_took_guide_anchor"] = T.metrics([r for r, k in zip(rows, took_anchor) if k])
            o = out[cname]["all"]
            log(f"{key} {cname}: top1={o['top1']} top3={o['top3']} contested={o['contested_top1']}")
        res["sets"][key] = out
    res.update({"offset_dropout": offset_dropout, "aux_weight": aux_weight})
    T.save_json(res, OUT / f"guide_exp{tag}.json")
    return res
