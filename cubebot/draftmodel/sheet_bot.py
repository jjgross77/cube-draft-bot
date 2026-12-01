"""Simulator bot for the sheet-conditioned model (``ours_sheet``; guide-driven drafting).

Loads ``draftmodel/guide/model_sheet.pt`` (from ``python -m cubebot guide-exp``) and the cube's
sheet: ``cube_sheets/<cube key>.yaml``, or the file in ``$CUBEBOT_SHEET`` to try another sheet
(e.g. a card-list-only one). Cards the model never saw get content-only vectors, as for ``ours``.
"""

from __future__ import annotations

import os

import numpy as np

from cubebot.draftmodel.bot import OurBot

_cache: dict = {}


def load(device: str | None = None):
    if "model" in _cache:
        return _cache["model"]
    import pandas as pd
    import torch

    from cubebot import cards as cn
    from cubebot.draftmodel.guide_exp import OUT
    from cubebot.draftmodel.model import DraftNet, content_matrix
    from cubebot.draftmodel.retrain import V2

    ckpt = torch.load(OUT / "model_sheet.pt", map_location="cpu")
    names = ckpt["names"]
    feats = pd.read_parquet(V2 / "card_features.parquet")
    content, _ = content_matrix(names, feats)
    model = DraftNet(content, n_lanes=ckpt["n_lanes"], d=ckpt["d"], sheet=True, kmax=ckpt["kmax"])
    model.load_state_dict(ckpt["state"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ids = {cn.normalize(n): i for i, n in enumerate(names) if i}
    _cache["model"] = (model, ids, list(names), feats, device)
    return _cache["model"]


class SheetBot(OurBot):
    name = "ours_sheet"

    def batch(self, view):
        import torch

        b = super().batch(view)
        b["draft"] = torch.zeros(1, dtype=torch.long, device=self.device)
        return b


def factory(cube, rng):
    import pandas as pd

    from cubebot import cards as cn
    from cubebot import cubesheet
    from cubebot.cardfeatures import BASICS
    from cubebot.draftmodel.bot import extend_vocab, feature_rows
    from cubebot.draftmodel.model import content_matrix
    from cubebot.draftmodel.run import HIGH_SKILL_BIN
    from cubebot.draftmodel.sheet_synergy import sheet_arrays

    model, ids, names, feats, device = load()
    todo = [c for c in cube.cards if cn.normalize(c.name) not in ids and c.name not in BASICS and (c.text or c.custom)]
    todo = list({cn.normalize(c.name): c for c in todo}.values())
    if todo:
        rows = feature_rows(todo)
        new = [r["name"] for r in rows]
        X, _ = content_matrix(new, pd.concat([feats, pd.DataFrame(rows)], ignore_index=True))
        for k, i in zip(new, extend_vocab(model, X)):
            ids[cn.normalize(k)] = i
            names.append(k)
    key = cube.key.lower()
    spec = os.environ.get("CUBEBOT_SHEET") or next((k for k in ("synergy", "vintage", "lsv", "arena", "friend")
                                                    if key.startswith(k)), None)
    if spec and (spec.endswith(".yaml") or (cubesheet.SHEETS_DIR / f"{spec}.yaml").exists()):
        ck = (spec, len(names))
        if ck not in _cache:  # embedding the descriptions loads MiniLM: once per sheet, not per seat
            _cache[ck] = sheet_arrays(cubesheet.load(spec), names, model.syn.kmax)
        model.syn.set_sheets([_cache[ck]], np.array([0]), device=device)
    else:
        model.syn.set_sheets([], np.array([-1]), device=device)
    is_arena = key.startswith("arena")
    return SheetBot(model, ids, [f"lane {i}" for i in range(model.lane_head.out_features)], device,
                    cube_id=0 if is_arena else 1, skill_bin=HIGH_SKILL_BIN if is_arena else 0)
