"""Our draft model.

Scores each card in the pack given the seat's context:

- Card vectors: a small MLP over content features (text embedding, types, mana
  value, colors, produced mana, tags) plus a learned per-card offset that starts
  at zero and is L2-shrunk. A card the model never saw in training still gets a
  sensible content-only vector.
- Pool encoder: mean of transformed card vectors of the cards taken so far.
- History encoder: cards seen but passed, weighted by how late in their pack
  they were seen (a card still there late is a signal that its lane is open),
  plus an unweighted mean.
- Context: pool + history + skill bucket + cube + pick position -> context vector,
  a lane-belief head (soft lanes, supervised by the final deck's lanes when
  known) feeds back into the context.
- Score(card) = <context, W card> + quality(card) + per-card quality offset.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SKILL = 7  # 0 = unknown, 1..6 = buckets
N_CUBES = 2


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


def bag_mean(ids: torch.Tensor, weights: torch.Tensor, V: int, eps: float = 1.0) -> torch.Tensor:
    """[B, L] ids + weights -> [B, V] weighted bag normalized by total weight (>= eps)."""
    bag = torch.zeros(ids.shape[0], V, device=ids.device, dtype=weights.dtype).scatter_add_(1, ids, weights)
    return bag / weights.sum(1, keepdim=True).clamp(min=eps)


class DraftNet(nn.Module):
    def __init__(self, content: np.ndarray, n_lanes: int = 15, d: int = 128, use_history: bool = True,
                 use_offsets: bool = True, offset_dropout: float = 0.0, sheet: bool = False, kmax: int = 20):
        super().__init__()
        V, F_in = content.shape
        self.register_buffer("content", torch.as_tensor(content, dtype=torch.float32))
        self.card_mlp = nn.Sequential(nn.Linear(F_in, 256), nn.GELU(), nn.Linear(256, d))
        self.offset = nn.Embedding(V, d)
        self.qoffset = nn.Embedding(V, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.qoffset.weight)
        self.use_history = use_history
        self.use_offsets = use_offsets
        # Offset dropout: in training, a random share of cards score from content alone
        # each batch, so the content path is calibrated for cards the model never saw.
        self.offset_dropout = offset_dropout
        self._keep: torch.Tensor | None = None
        self.pool_phi = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.hist_phi = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.skill = nn.Embedding(N_SKILL, 16)
        self.cube = nn.Embedding(N_CUBES, 8)
        ctx_in = d + 2 * d + d + 16 + 8 + 3 + 3  # pool, history (weighted, mean), pack mean, skill, cube, position
        self.ctx = nn.Sequential(nn.Linear(ctx_in, 256), nn.GELU(), nn.Linear(256, d))
        self.lane_head = nn.Linear(d, n_lanes)
        self.lane_back = nn.Linear(n_lanes, d)
        self.W = nn.Linear(d, d, bias=False)
        self.quality = nn.Linear(d, 1)
        # non-linear fit of each pack card to the context (cheap: at most ~15 cards per pick)
        self.pair = nn.Sequential(nn.Linear(3 * d, 128), nn.GELU(), nn.Linear(128, 1))
        # optional cube-sheet synergy term (guide-driven drafting); sheets are loaded with syn.set_sheets()
        self.syn = None
        if sheet:
            from cubebot.draftmodel.sheet_synergy import SheetSynergy

            self.syn = SheetSynergy(d, kmax=kmax)

    def _offset_keep(self, ids: torch.Tensor) -> torch.Tensor:
        if self._keep is None:
            return torch.ones_like(ids, dtype=torch.float32)
        return self._keep[ids]

    def card_vecs(self, ids: torch.Tensor) -> torch.Tensor:
        v = self.card_mlp(self.content[ids])
        if self.use_offsets:
            v = v + self.offset(ids) * self._offset_keep(ids).unsqueeze(-1)
        return v

    def all_card_vecs(self) -> torch.Tensor:
        return self.card_vecs(torch.arange(self.content.shape[0], device=self.content.device))

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pack logits [B, P] with -inf on padding, lane logits [B, K])."""
        V = self.content.shape[0]
        if self.training and self.offset_dropout > 0:
            self._keep = (torch.rand(V, device=self.content.device) >= self.offset_dropout).float()
        else:
            self._keep = None
        h0 = self.card_mlp(self.content)
        cv = h0
        if self.use_offsets:
            cv = cv + self.offset.weight * self._offset_keep(torch.arange(V, device=h0.device)).unsqueeze(-1)
        # Set encoders as (bag-of-cards matrix) @ (per-card transform): the transform runs
        # once per vocabulary card instead of once per card slot in the batch.
        pool_phi = self.pool_phi(cv)
        pool = bag_mean(b["pool"], b["pool_mask"].float(), V) @ pool_phi
        n_pool = b["pool_mask"].sum(1, keepdim=True).float()
        if self.use_history:
            hist_phi = self.hist_phi(cv)
            hm = b["hist_mask"].float()
            hist_w = bag_mean(b["hist"], b["hist_w"] * hm, V, eps=1e-3) @ hist_phi
            hist_m = bag_mean(b["hist"], hm, V) @ hist_phi
        else:
            hist_w = hist_m = torch.zeros_like(pool)
        pos = torch.stack([b["pick_frac"], b["pack_frac"], n_pool.squeeze(1) / 45.0], dim=1)
        pack_oh = F.one_hot(b["pack_no"].clamp(max=2), 3).float()
        pv = cv[b["pack"]]                                   # [B, P, d]
        pack_mean = bag_mean(b["pack"], b["pack_mask"].float(), V) @ pool_phi
        x = torch.cat([pool, hist_w, hist_m, pack_mean, self.skill(b["skill"]), self.cube(b["cube"]), pos, pack_oh], dim=1)
        c = self.ctx(x)
        lane_logits = self.lane_head(c)
        c = c + self.lane_back(torch.softmax(lane_logits, dim=1))
        ce = c.unsqueeze(1).expand_as(pv)
        s = (torch.einsum("bd,bpd->bp", self.W(c), pv) + self.quality(pv).squeeze(-1)
             + self.pair(torch.cat([ce, pv, ce * pv], dim=-1)).squeeze(-1))
        if self.use_offsets:
            s = s + self.qoffset(b["pack"]).squeeze(-1) * self._offset_keep(b["pack"])
        if self.syn is not None and "draft" in b:
            pool_sum = torch.zeros(len(s), V, device=s.device).scatter_add_(1, b["pool"], b["pool_mask"].float())
            hm = b["hist_mask"].float()
            hist_late = bag_mean(b["hist"], b["hist_w"] * hm, V, eps=1e-3)
            s = s + self.syn(h0, b, pool_sum, hist_late)
        s = s.masked_fill(~b["pack_mask"], float("-inf"))
        return s, lane_logits

    def aux_loss(self, b: dict) -> torch.Tensor | float:
        """Sheet belief vs the final deck's lanes, for drafts whose sheet is lane-aligned (auto sheets)."""
        if self.syn is None or not self.syn.aux or "lanes" not in b:
            return 0.0
        total, n = 0.0, 0
        for m, bl in self.syn.aux:
            lm = b["lane_mask"][m]
            if not lm.any():
                continue
            K = bl.shape[1]
            tgt = b["lanes"][m][lm][:, :K]
            x = bl[lm][:, :tgt.shape[1]]
            logp = F.log_softmax(x.masked_fill(~torch.isfinite(x), -1e4), 1)
            total = total + -(tgt * logp).sum(1).sum()
            n += int(lm.sum())
        return total / n if n else 0.0

    def offset_l2(self) -> torch.Tensor:
        return self.offset.weight.pow(2).sum(1).mean() + self.qoffset.weight.pow(2).mean()


# ---------------------------------------------------------------- content features


def content_matrix(names: list[str], feats) -> tuple[np.ndarray, list[str]]:
    """Per-vocab-id content features. Cards without features (basics, a few new
    cards) get zeros plus a 'no features' flag."""
    from cubebot.cardfeatures import TYPES

    rows = {r["name"]: r for r in feats.to_dict("records")}
    tags = sorted({t for r in rows.values() for t in r["tags"]})
    dim_e = len(next(iter(rows.values()))["embedding"])
    cols = dim_e + len(TYPES) + 8 + 5 + 6 + len(tags) + 2
    X = np.zeros((len(names), cols), dtype=np.float32)
    basics = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}
    for i, n in enumerate(names):
        r = rows.get(n)
        if r is None:
            X[i, -1] = 1.0  # no features
            if n in basics:  # basics: a land producing one color
                o = dim_e + TYPES.index("Land")
                X[i, o] = 1
                X[i, dim_e + len(TYPES) + 8 + 5 + "WUBRGC".index(basics[n])] = 1
            continue
        o = 0
        X[i, :dim_e] = r["embedding"]
        o = dim_e
        for t in r["types"]:
            X[i, o + TYPES.index(t)] = 1
        o += len(TYPES)
        X[i, o + min(int(r["cmc"]), 7)] = 1
        o += 8
        for c in r["colors"]:
            X[i, o + "WUBRG".index(c)] = 1
        o += 5
        for c in r["produced_mana"]:
            X[i, o + "WUBRGC".index(c)] = 1
        o += 6
        for t in r["tags"]:
            X[i, o + tags.index(t)] = 1
        o += len(tags)
        X[i, o] = 1.0  # has features
    return X, tags
