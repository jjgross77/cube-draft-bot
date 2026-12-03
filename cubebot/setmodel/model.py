"""Set Transformer over a deck: each card's representation attends to the rest of the deck (no positions).

- ``CardEncoder``: card -> vector from its text embedding and numeric features, plus a learned ID embedding that is
  dropped out during training (so the model leans on what a card does and new cards still work).
- ``DeckEncoder``: a stack of self-attention layers over the deck's cards (padding masked).
- Stage 1 (``masked_logits``): masked cards are predicted by dot product with every vocab card's encoding.
- Stage 2 (``ValueHead``): per-card contextual value v_i from card i's contextual embedding and its base power;
  the deck score is mean(v_i) plus a deck-level term from extra deck features (skill, curve, mana).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from cubebot.setmodel.data import MASK, PAD


@dataclass
class Config:
    n_cards: int
    n_feats: int
    text_dim: int = 384
    d: int = 192
    heads: int = 6
    layers: int = 3
    dropout: float = 0.1
    id_dropout: float = 0.5      # chance a card's ID embedding is zeroed in training
    temperature: float = 0.07


class CardEncoder(nn.Module):
    def __init__(self, cfg: Config, text: torch.Tensor, feats: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("text", text.float(), persistent=False)
        self.register_buffer("feats", feats.float(), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(cfg.text_dim + cfg.n_feats, cfg.d * 2), nn.GELU(), nn.Linear(cfg.d * 2, cfg.d))
        self.ids = nn.Embedding(cfg.n_cards, cfg.d)
        nn.init.normal_(self.ids.weight, std=0.02)
        self.mask_vec = nn.Parameter(torch.zeros(cfg.d))
        self.norm = nn.LayerNorm(cfg.d)

    def forward(self, idx: torch.Tensor, use_ids: bool = True) -> torch.Tensor:
        x = self.mlp(torch.cat([self.text[idx], self.feats[idx]], -1))
        if use_ids:
            e = self.ids(idx)
            if self.training and self.cfg.id_dropout > 0:
                keep = (torch.rand(idx.shape, device=idx.device) >= self.cfg.id_dropout).unsqueeze(-1)
                e = e * keep
            x = x + e
        x = torch.where((idx == MASK).unsqueeze(-1), self.mask_vec.expand_as(x), x)
        return self.norm(x)


class DeckEncoder(nn.Module):
    def __init__(self, cfg: Config, text: torch.Tensor, feats: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.cards = CardEncoder(cfg, text, feats)
        layer = nn.TransformerEncoderLayer(cfg.d, cfg.heads, cfg.d * 4, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.out = nn.LayerNorm(cfg.d)
        self.pred = nn.Linear(cfg.d, cfg.d)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, L) vocab indices, PAD = 0. Returns contextual embeddings (B, L, d)."""
        h = self.tf(self.cards(idx), src_key_padding_mask=idx == PAD)
        return self.out(h)

    def vocab(self, use_ids: bool = True) -> torch.Tensor:
        all_idx = torch.arange(self.cfg.n_cards, device=self.cards.text.device)
        was = self.cards.training
        self.cards.eval()  # candidates always get their full encoding
        v = self.cards(all_idx, use_ids)
        self.cards.train(was)
        return v

    def masked_logits(self, h: torch.Tensor, vocab: torch.Tensor) -> torch.Tensor:
        """Logits over the vocab for contextual embeddings h (..., d)."""
        q = nn.functional.normalize(self.pred(h), dim=-1)
        k = nn.functional.normalize(vocab, dim=-1)
        logits = q @ k.T / self.cfg.temperature
        logits[..., PAD] = -1e4
        logits[..., MASK] = -1e4
        return logits


class ValueHead(nn.Module):
    """Stage 2: v_i = f(contextual embedding_i, base power_i); score = mean_i v_i + g(deck features)."""

    def __init__(self, d: int, n_deck: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.card = nn.Sequential(nn.Linear(d + 1, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.deck = nn.Sequential(nn.Linear(n_deck, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.bias = nn.Parameter(torch.tensor(0.55))

    def card_values(self, h: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
        return self.card(torch.cat([h, power.unsqueeze(-1)], -1)).squeeze(-1)

    def forward(self, h, power, mask, deck_feats):
        v = self.card_values(h, power) * mask
        return self.bias + v.sum(1) / mask.sum(1).clamp(min=1) * 0.1 + 0.1 * self.deck(deck_feats).squeeze(-1), v


def save(model: DeckEncoder, path) -> None:
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict()}, path)


def load(path, text: torch.Tensor, feats: torch.Tensor, device="cpu") -> DeckEncoder:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = DeckEncoder(Config(**ck["cfg"]), text, feats)
    m.load_state_dict(ck["state"])
    return m.to(device)
