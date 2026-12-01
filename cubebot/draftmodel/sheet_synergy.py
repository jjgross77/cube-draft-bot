"""Sheet-conditioned synergy term for the draft model (see docs/guide_driven_drafting.md).

A cube sheet (``cubebot.cubesheet``) names K archetypes, each with a class, a description and anchor
cards by role. This module turns a sheet into tensors over the model's vocabulary and scores each pack
card against the drafter's archetype state:

- archetype vector ``e_k`` = MLP(MiniLM(description)) + anchor-weighted mean of the anchors' content
  vectors (the card content tower, so anchors and unseen cards share a space);
- card affinity ``A_ck`` = role weight for an anchor, else sigmoid(tau * cos(proj h_c, e_k) + beta);
- pool belief ``b_k`` (affinity mass of the pool / pool size), enabler / payoff / support anchor counts
  in the pool, and openness ``o_k`` (late-seen weighted affinity of passed cards): only the drafter's
  own information;
- synergy(c) = sum_k softmax(b)_k * MLP([b_k, A_ck, role_ck, counts_k, class_k, o_k, position]).

Everything over archetypes uses shared weights, so K can differ by cube. In training, a random 30-50%
of anchors are dropped per cube per batch, and with probability 0.2 a cube's whole sheet is dropped
(the term is then zero for its drafts), so the model learns to use text affinity and to work without
a sheet.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cubebot import cards as cn
from cubebot.cubesheet import CLASSES, ROLE_WEIGHT, CubeSheet

ROLE_ID = {"enablers": 1, "payoffs": 2, "support": 3}
EMB = 384  # MiniLM


def sheet_arrays(sheet: CubeSheet, names: list[str], kmax: int, desc_emb: np.ndarray | None = None) -> dict:
    """Sheet -> arrays over the vocabulary ``names`` (id 0 = padding), padded to ``kmax`` archetypes."""
    V, K = len(names), len(sheet.archetypes)
    assert K <= kmax, f"{sheet.cube}: {K} archetypes > kmax {kmax}"
    idx = {cn.normalize(n): i for i, n in enumerate(names) if i}
    aw = np.zeros((V, kmax), np.float32)
    role = np.zeros((V, kmax), np.int64)
    for k, a in enumerate(sheet.archetypes):
        for n, r in a.anchors().items():
            i = idx.get(n)
            if i is not None:
                aw[i, k] = ROLE_WEIGHT[r]
                role[i, k] = ROLE_ID[r]
    cls = np.zeros(kmax, np.int64)
    cls[:K] = [CLASSES.index(a.cls) for a in sheet.archetypes]
    kmask = np.zeros(kmax, bool)
    kmask[:K] = True
    if desc_emb is None:
        from cubebot.cardfeatures import embed_texts

        desc_emb = embed_texts([a.text() for a in sheet.archetypes])
    desc = np.zeros((kmax, desc_emb.shape[1]), np.float32)
    desc[:K] = desc_emb
    # auto-lane sheets list archetypes in lane order, so their pool belief can be supervised by the
    # final deck's lanes (auxiliary loss)
    aligned = np.array(sheet.source == "auto-lanes" and K == kmax_lanes(sheet))
    return {"aw": aw, "role": role, "cls": cls, "kmask": kmask, "desc": desc, "aligned": aligned}


def kmax_lanes(sheet: CubeSheet) -> int:
    return len(sheet.archetypes) if all(a.id.startswith("lane_") for a in sheet.archetypes) else -1


class SheetSynergy(nn.Module):
    def __init__(self, d: int, kmax: int = 20, hidden: int = 64, anchor_drop=(0.3, 0.5), sheet_drop: float = 0.2):
        super().__init__()
        self.kmax = kmax
        self.anchor_drop, self.sheet_drop = anchor_drop, sheet_drop
        self.desc_mlp = nn.Sequential(nn.Linear(EMB, d), nn.GELU(), nn.Linear(d, d))
        self.proj = nn.Linear(d, d)
        self.tau = nn.Parameter(torch.tensor(5.0))
        self.beta = nn.Parameter(torch.tensor(-2.0))
        self.belief_temp = nn.Parameter(torch.tensor(5.0))
        n_in = 1 + 1 + 4 + 3 + len(CLASSES) + 1 + 2
        self.g = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                               nn.Linear(hidden, 1))
        nn.init.zeros_(self.g[-1].weight)
        nn.init.zeros_(self.g[-1].bias)
        # sheets are data, not weights: kept out of the state dict and set with set_sheets()
        self.sheets: list[dict[str, torch.Tensor]] = []
        self.draft_sheet: torch.Tensor | None = None
        self.aux: list[tuple[torch.Tensor, torch.Tensor]] = []  # (sample mask, belief logits) for lane-aligned sheets

    def set_sheets(self, sheets: list[dict], draft_sheet: np.ndarray, device=None) -> None:
        """``sheets``: sheet_arrays() per sheet index; ``draft_sheet``: sheet index per draft (-1 = none)."""
        device = device or self.tau.device
        self.sheets = [{k: torch.as_tensor(v, device=device) for k, v in s.items()} for s in sheets]
        self.draft_sheet = torch.as_tensor(np.asarray(draft_sheet), dtype=torch.long, device=device)

    def extend_vocab(self, n: int) -> None:
        """Cards appended to the model vocabulary are not anchors of any loaded sheet."""
        for s in self.sheets:
            for k in ("aw", "role"):
                s[k] = torch.cat([s[k], torch.zeros(n, s[k].shape[1], dtype=s[k].dtype, device=s[k].device)])

    def _apply(self, fn, *args, **kwargs):  # keep sheet tensors on the module's device
        out = super()._apply(fn, *args, **kwargs)
        self.sheets = [{k: fn(v) for k, v in s.items()} for s in self.sheets]
        if self.draft_sheet is not None:
            self.draft_sheet = fn(self.draft_sheet)
        return out

    def affinity(self, h: torch.Tensor, s: dict, aw: torch.Tensor) -> torch.Tensor:
        """[V, K] card x archetype affinity for one sheet (anchors from ``aw``, others from text)."""
        e = self.desc_mlp(s["desc"]) + (aw.t() @ h) / aw.sum(0).clamp(min=1e-6).unsqueeze(1)
        cos = F.normalize(self.proj(h), dim=1) @ F.normalize(e, dim=1).t()
        a = torch.where(aw > 0, aw, torch.sigmoid(self.tau * cos + self.beta))
        return a * s["kmask"].float()

    def forward(self, h: torch.Tensor, b: dict, pool_sum: torch.Tensor, hist_w: torch.Tensor) -> torch.Tensor:
        """h: [V, d] content vectors; pool_sum: [B, V] pool card counts; hist_w: [B, V] late-seen weights
        (normalized). Returns [B, P] synergy scores (0 for drafts without a sheet)."""
        B, P = b["pack"].shape
        out = torch.zeros(B, P, device=h.device)
        if not self.sheets or self.draft_sheet is None:
            return out
        sid = self.draft_sheet[b["draft"]]
        self.aux = []
        n_pool = b["pool_mask"].sum(1).float()
        for si in torch.unique(sid).tolist():
            if si < 0:
                continue
            s = self.sheets[si]
            aw, role = s["aw"], s["role"]
            if self.training:
                if np.random.random() < self.sheet_drop:
                    continue
                rate = np.random.uniform(*self.anchor_drop)
                keep = (torch.rand_like(aw) >= rate)
                aw, role = aw * keep, role * keep
            m = sid == si
            A = self.affinity(h, s, aw)                                  # [V, K]
            ps = pool_sum[m]
            np_ = n_pool[m].clamp(min=1).unsqueeze(1)
            belief = ps @ A / np_                                         # [b, K]
            counts = torch.stack([ps @ (role == r).float() for r in (1, 2, 3)], -1) / 5.0  # [b, K, 3]
            openness = hist_w[m] @ A                                      # [b, K]
            pack = b["pack"][m]
            Ap = A[pack]                                                  # [b, P, K]
            Rp = F.one_hot(role[pack], 4).float()                         # [b, P, K, 4]
            K = A.shape[1]
            bb = pack.shape[0]
            cls = F.one_hot(s["cls"], len(CLASSES)).float().expand(bb, P, K, -1)
            pos = torch.stack([b["pick_frac"][m], n_pool[m] / 45.0], 1)[:, None, None, :].expand(bb, P, K, 2)
            x = torch.cat([belief[:, None, :, None].expand(bb, P, K, 1), Ap.unsqueeze(-1), Rp,
                           counts[:, None].expand(bb, P, K, 3), cls, openness[:, None, :, None].expand(bb, P, K, 1),
                           pos], -1)
            g = self.g(x).squeeze(-1)                                     # [b, P, K]
            bl = (self.belief_temp * belief).masked_fill(~s["kmask"], float("-inf"))
            if self.training and bool(s.get("aligned", torch.tensor(False))):
                self.aux.append((m, bl))
            w = torch.softmax(bl, 1)
            out[m] = (g * w[:, None, :]).sum(-1)
        return out
