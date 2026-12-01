"""Our draft model as a simulator bot (``BOTS["ours"]``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cubebot.sim.bots import Pick, PickView, _scores, softmax

_cache: dict = {}


def load_model(model_dir: Path, device: str | None = None):
    """(model, vocab id lookup, lane names), cached per process."""
    if "model" in _cache:
        return _cache["model"]
    import pandas as pd
    import torch

    from cubebot import cards as cn
    from cubebot import config
    from cubebot.draftmodel.model import DraftNet, content_matrix

    ckpt = torch.load(model_dir / "model_full.pt", map_location="cpu")
    names = ckpt["names"]
    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    _cache["feats"] = feats
    content, _ = content_matrix(names, feats)
    model = DraftNet(content, n_lanes=ckpt["n_lanes"], d=ckpt.get("d", 128))
    model.load_state_dict(ckpt["state"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ids = {cn.normalize(n): i for i, n in enumerate(names) if i}
    lanes_path = config.DERIVED_DIR / "lanes.json"
    lane_names = ([l["name"].replace(" (provisional)", "") for l in json.loads(lanes_path.read_text(encoding="utf-8"))["lanes"]]
                  if lanes_path.exists() else [f"lane {i}" for i in range(ckpt["n_lanes"])])
    _cache["model"] = (model, ids, lane_names, device)
    return _cache["model"]


class OurBot:
    name = "ours"

    def __init__(self, model, ids: dict[str, int], lane_names: list[str], device: str, cube_id: int, skill_bin: int):
        self.model, self.ids, self.lane_names, self.device = model, ids, lane_names, device
        self.cube_id, self.skill_bin = cube_id, skill_bin

    def _id(self, name: str) -> int:
        from cubebot import cards as cn

        return self.ids.get(cn.normalize(name), 0)

    def batch(self, view: PickView) -> dict:
        import torch

        pack = [self._id(c.name) for c in view.pack]
        pool = [self._id(c.name) for c in view.pool] or [0]
        hist, w = [], []
        for sp in view.history:
            late = (sp.pick_no - 1) / max(view.pack_size - 1, 1)
            for c in sp.cards:
                if c is not sp.picked:
                    hist.append(self._id(c.name))
                    w.append(late)
        if not hist:
            hist, w = [0], [0.0]
        t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt, device=self.device)  # noqa: E731
        return {
            "pack": t(pack), "pack_mask": t([True] * len(pack), torch.bool),
            "pool": t(pool), "pool_mask": t([bool(view.pool)] * len(pool), torch.bool),
            "hist": t(hist), "hist_mask": t([bool(view.history)] * len(hist), torch.bool),
            "hist_w": t(w, torch.float32), "skill": t(self.skill_bin), "cube": t(self.cube_id),
            "pick_frac": t((view.pick_no - 1) / max(view.pack_size - 1, 1), torch.float32),
            "pack_frac": t((view.pack_no - 1) / 2.0, torch.float32), "pack_no": t(view.pack_no - 1),
        }

    def pick(self, view: PickView) -> Pick:
        import torch

        with torch.no_grad():
            b = self.batch(view)
            for k in ("skill", "cube", "pick_frac", "pack_frac", "pack_no"):
                b[k] = b[k].reshape(1)
            logits, lane_logits = self.model(b)
        s = logits[0].float().cpu().numpy()
        probs = softmax([float(x) for x in s])
        best = int(np.argmax(s))
        lp = torch.softmax(lane_logits[0], 0).cpu().numpy()
        top = np.argsort(-lp)[:4]
        beliefs = {self.lane_names[j]: round(float(lp[j]), 3) for j in top}
        unknown = [c.name for c in view.pack if self._id(c.name) == 0]
        lead = self.lane_names[top[0]]
        note = f"{probs[best]:.0%} on this pick; leaning {lead.split(':')[0]} ({lp[top[0]]:.0%})"
        info = {"lane_beliefs": beliefs}
        if unknown:
            info["unknown_cards"] = unknown
        return Pick(best, _scores(view.pack, probs), note=note, info=info)


# ---------------------------------------------------------------- cards outside the vocabulary

def feature_rows(cards, device: str = "cpu") -> list[dict]:
    """card_features rows for sim Cards (custom or new cards), built exactly like the
    training rows: Scryfall-shaped dict -> basic_features (neutral_text) -> MiniLM."""
    from cubebot import cardfeatures as cf
    from cubebot.sim.custom import scryfall_like

    rows = [cf.basic_features(scryfall_like(c)) | {"name": c.name, "tags": []} for c in cards]
    if rows:
        emb = cf.embed_texts([r["text"] for r in rows], device=device)
        for r, e in zip(rows, emb):
            r["embedding"] = np.asarray(e, dtype=np.float32)
    return rows


def extend_vocab(model, content_rows: np.ndarray) -> range:
    """Append content rows to the model's vocabulary; returns the new ids.

    The learned per-card offsets of new cards are zero, so they score from content alone.
    """
    import torch
    import torch.nn as nn

    n = int(content_rows.shape[0])
    dev = model.content.device
    start = model.content.shape[0]
    if n == 0:
        return range(start, start)
    model.content = torch.cat([model.content, torch.as_tensor(content_rows, dtype=model.content.dtype, device=dev)])
    for attr in ("offset", "qoffset"):
        old = getattr(model, attr)
        new = nn.Embedding(old.num_embeddings + n, old.embedding_dim).to(dev)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:old.num_embeddings] = old.weight
        setattr(model, attr, new)
    return range(start, start + n)


def add_cube_cards(model, ids: dict[str, int], cube, log=print) -> list[str]:
    """Give cube cards the model has never seen (custom cards, newer cards) content-only vectors."""
    import pandas as pd

    from cubebot import cards as cn
    from cubebot.cardfeatures import BASICS
    from cubebot.draftmodel.model import content_matrix

    todo, seen = [], set()
    for c in cube.cards:
        k = cn.normalize(c.name)
        if k in ids or k in seen or c.name in BASICS or not (c.text or c.custom):
            continue
        seen.add(k)
        todo.append(c)
    if not todo:
        return []
    rows = feature_rows(todo)
    new_names = [r["name"] for r in rows]
    X, _ = content_matrix(new_names, pd.concat([_cache["feats"], pd.DataFrame(rows)], ignore_index=True))
    for k, i in zip(new_names, extend_vocab(model, X)):
        ids[cn.normalize(k)] = i
    log(f"ours: added {len(new_names)} card(s) the model hasn't seen: {', '.join(new_names[:10])}"
        + (" ..." if len(new_names) > 10 else ""))
    return new_names


CUBECOBRA_CONTEXT = ("lsv", "synergy")  # cubes drafted with the Cube Cobra cube context and unknown skill


def factory(cube, rng):
    from cubebot import config
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT

    if not (OUT / "model_full.pt").exists():
        raise RuntimeError(f"our draft model not found in {OUT}; run `python -m cubebot train-model` first")
    model, ids, lane_names, device = load_model(OUT)
    add_cube_cards(model, ids, cube)
    import os

    # cube context: Arena (17Lands drafters, fixed high skill) or Cube Cobra (Cube Cobra cubes' picks).
    # Default: CUBECOBRA_CONTEXT cubes use Cube Cobra's, the rest Arena's (chosen by pods);
    # CUBEBOT_CUBE_CONTEXT=arena|cubecobra overrides for experiments.
    mode = os.environ.get("CUBEBOT_CUBE_CONTEXT", "")
    key = cube.key.lower()
    # Synergy pods: Cube Cobra context +0.47 pts (closes the gap to Cube Cobra's bot); Friend and
    # Vintage are better with the Arena context (-0.47 / -0.23 pts with Cube Cobra's), so they keep it.
    cc = key.startswith(CUBECOBRA_CONTEXT) if not mode else (mode == "cubecobra" and not key.startswith("arena"))
    return OurBot(model, ids, lane_names, device, cube_id=1 if cc else 0, skill_bin=0 if cc else HIGH_SKILL_BIN)
