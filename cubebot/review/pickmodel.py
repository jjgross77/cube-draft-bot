"""Our draft model's pick scores with numpy alone (so draft review runs in the browser too).

``export`` (desktop, needs torch) folds the trained ``DraftNet`` into per-card arrays for a chosen set of
cards (card vector, its pool/history transforms, its quality) plus the context network's weights, at the
high-skill bucket and the Arena cube id. ``PickModel.logits`` then reproduces ``DraftNet.forward`` for one
pick; the export checks it against torch.
"""

from __future__ import annotations

import base64
import math

import numpy as np

from cubebot import cards as cn

GELU_C = 1 / math.sqrt(2)


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz & Stegun 7.1.26 refined (max error about 1e-7): numpy has no erf and Pyodide has no scipy
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x * GELU_C))


def _enc(a: np.ndarray, dtype: str = "f4") -> dict:
    a = np.ascontiguousarray(a, dtype=dtype)
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


def _dec(d: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=d.get("dtype", "f4")).reshape(d["shape"]).astype(np.float64)


def export(model, ids: dict[str, int], names: list[str], skill_bin: int, cube_id: int = 0) -> dict:
    """``names``: the cards to include (others score as the model's unknown card, row 0)."""
    import torch

    keep = sorted({0} | {ids[k] for n in names if (k := cn.normalize(n)) in ids})
    with torch.no_grad():
        model._keep = None
        cv_all = model.all_card_vecs()
        idx = torch.as_tensor(keep, dtype=torch.long, device=cv_all.device)
        cv = cv_all[idx]
        q = model.quality(cv).squeeze(-1) + (model.qoffset(idx).squeeze(-1) if model.use_offsets else 0)
        arr = lambda t: t.detach().float().cpu().numpy()
        lin = lambda m: {"w": _enc(arr(m.weight)), "b": _enc(arr(m.bias)) if m.bias is not None else None}
        dev = cv_all.device
        out = {
            "names": [n for n in names if cn.normalize(n) in ids],
            "row": {},
            # per-card arrays in float16 (half the download); the export check covers the rounding
            "cv": _enc(arr(cv), "f2"), "pool_phi": _enc(arr(model.pool_phi(cv)), "f2"), "q": _enc(arr(q)),
            "hist_phi": _enc(arr(model.hist_phi(cv)), "f2") if model.use_history else None,
            "ctx1": lin(model.ctx[0]), "ctx2": lin(model.ctx[2]),
            "lane_head": lin(model.lane_head), "lane_back": lin(model.lane_back), "W": lin(model.W),
            "pair1": lin(model.pair[0]), "pair2": lin(model.pair[2]),
            "skill": _enc(arr(model.skill(torch.tensor([skill_bin], device=dev))[0])),
            "cube": _enc(arr(model.cube(torch.tensor([cube_id], device=dev))[0])),
        }
    pos = {i: r for r, i in enumerate(keep)}
    out["row"] = {k: pos[ids[k]] for n in names if (k := cn.normalize(n)) in ids}
    return out


class PickModel:
    def __init__(self, data: dict):
        self.row = data["row"]
        self.cv, self.pool_phi, self.q = _dec(data["cv"]), _dec(data["pool_phi"]), _dec(data["q"])
        self.hist_phi = _dec(data["hist_phi"]) if data.get("hist_phi") else None
        L = lambda d: (_dec(d["w"]), _dec(d["b"]) if d.get("b") else None)
        self.ctx1, self.ctx2 = L(data["ctx1"]), L(data["ctx2"])
        self.lane_head, self.lane_back, self.W = L(data["lane_head"]), L(data["lane_back"]), L(data["W"])
        self.pair1, self.pair2 = L(data["pair1"]), L(data["pair2"])
        self.skill, self.cube = _dec(data["skill"]), _dec(data["cube"])

    @staticmethod
    def _lin(p, x):
        w, b = p
        y = x @ w.T
        return y + b if b is not None else y

    def rows(self, names: list[str]) -> np.ndarray:
        return np.array([self.row.get(cn.normalize(n), 0) for n in names], dtype=int)

    def known(self, name: str) -> bool:
        return cn.normalize(name) in self.row

    def logits(self, pack: list[str], pool: list[str], hist: list[tuple[str, float]], pick_no: int, pack_no: int,
               pack_size: int = 15) -> tuple[np.ndarray, np.ndarray]:
        """Pick logits for ``pack`` and lane logits. ``hist``: (card passed, lateness 0-1) from earlier packs seen."""
        d = self.cv.shape[1]
        pr = self.rows(pack)
        pool_v = self.pool_phi[self.rows(pool)].mean(0) if pool else np.zeros(d)
        if self.hist_phi is not None and hist:
            hr = self.rows([h for h, _ in hist])
            w = np.array([x for _, x in hist])
            hp = self.hist_phi[hr]
            hist_w = (w[:, None] * hp).sum(0) / max(w.sum(), 1e-3)
            hist_m = hp.mean(0)
        else:
            hist_w = hist_m = np.zeros(d)
        pos = np.array([(pick_no - 1) / max(pack_size - 1, 1), pack_no / 2.0, len(pool) / 45.0])
        pack_oh = np.eye(3)[min(pack_no, 2)]
        pack_mean = self.pool_phi[pr].mean(0)
        x = np.concatenate([pool_v, hist_w, hist_m, pack_mean, self.skill, self.cube, pos, pack_oh])
        c = self._lin(self.ctx2, gelu(self._lin(self.ctx1, x)))
        lane = self._lin(self.lane_head, c)
        e = np.exp(lane - lane.max())
        c = c + self._lin(self.lane_back, e / e.sum())
        pv = self.cv[pr]
        wc = self._lin(self.W, c)
        ce = np.broadcast_to(c, pv.shape)
        pair = self._lin(self.pair2, gelu(self._lin(self.pair1, np.concatenate([ce, pv, ce * pv], axis=1)))).ravel()
        return pv @ wc + self.q[pr] + pair, lane


class ModelScorer:
    """Draft-review scorer on the exported model: values are log pick probabilities."""

    name = "our draft model (trained on strong 17Lands and Cube Cobra drafters)"
    scale = "model"

    def __init__(self, pm: PickModel):
        self.pm = pm
        self._hist: list[tuple[str, float]] = []
        self._last = None

    def reset(self):
        self._hist, self._last = [], None

    def values(self, pack: list[str], pool: list[str], pick_index: int, pk: dict | None = None) -> np.ndarray:
        pick_no = (pk or {}).get("pick_no", pick_index % 15 + 1)
        pack_no = (pk or {}).get("pack_no", pick_index // 15)
        s, _ = self.pm.logits(pack, pool, self._hist, pick_no, pack_no)
        s = s - s.max()
        logp = s - np.log(np.exp(s).sum())
        late = (pick_no - 1) / 14
        picked = (pk or {}).get("picked")
        self._hist += [(n, late) for n in pack if n != picked]
        return logp
