"""Deck fit from the pretrained set encoder: how well the rest of a deck supports a card.

fit z = (log P(card | rest of the deck) - mu_card) / sd_card, where mu / sd are that card's masked log-likelihood
over held-out Cube Cobra decks that play it (the encoder's validation split). Subtracting the card's own typical
fit cancels raw popularity: a z of -2 means this deck supports the card much less than decks that usually play it
(Stoneforge without equipment, LED without a storm finisher), +2 much more.

The builder (``evaluators.builder``, behind ``CUBEBOT_BUILDER_FIT=1``) adds ``weight * adjustment(z)`` to card
values: a penalty below -T, a small bonus above +T.

``python -m cubebot.setmodel.fit stats [ENCODER]`` computes the per-card statistics (fit_stats_{ENCODER}.npz).
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch

from cubebot.setmodel import data as D

ENCODER = os.environ.get("CUBEBOT_FIT_ENCODER", "stage1")
THRESHOLD = 1.0      # |z| below this: no adjustment
BONUS_RATIO = 0.25   # a strongly positive fit earns a quarter of the penalty slope
PRIOR_N = 20         # shrink each card's mean / sd toward the global ones with this many pseudo-decks


def adjustment(z: float | np.ndarray, threshold: float = THRESHOLD, bonus_ratio: float = BONUS_RATIO):
    """Penalty for z below -threshold, small bonus above +threshold (multiply by the weight)."""
    return np.minimum(0.0, np.asarray(z) + threshold) + bonus_ratio * np.maximum(0.0, np.asarray(z) - threshold)


class Fit:
    def __init__(self, name: str = ENCODER, device: str | None = None):
        from cubebot.setmodel.model import load

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = D.load_cards()
        text = torch.tensor(c["text"].astype(np.float32), device=self.device)
        feats = torch.tensor(c["feats"], device=self.device)
        self.enc = load(D.OUT / f"encoder_{name}.pt", text, feats, self.device).eval()
        self.vidx = D.name_index()
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            self.voc = self.enc.vocab()
        sp = D.OUT / f"fit_stats_{name}.npz"
        if sp.exists():
            z = np.load(sp)
            self.mu, self.sd = z["mu"], z["sd"]
        else:
            self.mu = self.sd = None
        self._cache: dict = {}

    def idx(self, name: str) -> int | None:
        return self.vidx.get(name) or self.vidx.get(name.split(" // ")[0])

    @torch.no_grad()
    def logp_ids(self, rows: list[tuple[list[int], int]], bs: int = 1024) -> np.ndarray:
        """rows: (context vocab ids, target id) -> log P(target at a masked slot | context)."""
        out = []
        for s0 in range(0, len(rows), bs):
            chunk = rows[s0:s0 + bs]
            L = 1 + max(len(c) for c, _ in chunk)
            x = np.zeros((len(chunk), L), np.int64)
            x[:, 0] = D.MASK
            for b, (c, _) in enumerate(chunk):
                x[b, 1:1 + len(c)] = c
            xt = torch.tensor(x, device=self.device)
            tg = torch.tensor([t for _, t in chunk], device=self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                h = self.enc(xt)[:, 0]
                lg = self.enc.masked_logits(h, self.voc).float()
            ar = torch.arange(len(chunk), device=self.device)
            out.append((lg[ar, tg] - torch.logsumexp(lg, -1)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def _context(self, deck, target: str) -> list[int]:
        from cubebot import deckfeatures as dfx

        ids, dropped = [], False
        for n in deck:
            if n in dfx.BASIC_COLOR:
                continue
            if n == target and not dropped:
                dropped = True
                continue
            i = self.idx(n)
            if i is not None:
                ids.append(i)
        return ids[:D.MAX_CARDS - 1]

    def z(self, deck: list[str], targets: list[str]) -> dict[str, float]:
        """Fit z of each target with the rest of ``deck`` (a list of card names, copies repeated; the target need
        not be in the deck). Cards the encoder doesn't know get 0."""
        if self.mu is None:
            raise FileNotFoundError(f"fit stats missing: python -m cubebot.setmodel.fit stats {ENCODER}")
        key_deck = tuple(sorted(deck))
        out, todo = {}, []
        for t in targets:
            ti = self.idx(t)
            if ti is None:
                out[t] = 0.0
                continue
            k = (key_deck, t)
            if k in self._cache:
                out[t] = self._cache[k]
            else:
                todo.append((t, ti, k))
        if todo:
            lp = self.logp_ids([(self._context(deck, t), ti) for t, ti, _ in todo])
            for (t, ti, k), v in zip(todo, lp):
                zz = float((v - self.mu[ti]) / self.sd[ti])
                self._cache[k] = out[t] = zz
            if len(self._cache) > 200_000:
                self._cache.clear()
        return out


FEATURE_NAMES = ["fit_mean", "fit_min", "fit_share_below", "fit_share_above"]


def features_from_ids(F: Fit, decks: list[list[int]], nonland: list[list[bool]] | None = None) -> np.ndarray:
    """Deck-level fit features for stage 2 (one row per deck): mean and min fit z over the deck's cards, and the
    shares below -THRESHOLD / above +THRESHOLD. ``decks`` are vocab ids (copies repeated); ``nonland`` optionally
    restricts the cards scored."""
    rows, owner = [], []
    for k, d in enumerate(decks):
        for j, t in enumerate(d):
            if nonland is not None and not nonland[k][j]:
                continue
            rows.append((d[:j] + d[j + 1:], t))
            owner.append(k)
    lp = F.logp_ids(rows, bs=4096) if rows else np.zeros(0)
    t = np.array([r[1] for r in rows], int)
    z = (lp - F.mu[t]) / F.sd[t] if len(rows) else lp
    out = np.zeros((len(decks), 4), np.float32)
    owner = np.array(owner, int)
    for k in range(len(decks)):
        zk = z[owner == k] if len(rows) else np.zeros(0)
        if len(zk):
            out[k] = [zk.mean(), zk.min(), np.mean(zk < -THRESHOLD), np.mean(zk > THRESHOLD)]
    return out


@lru_cache(maxsize=1)
def get(name: str = ENCODER) -> Fit:
    return Fit(name)


def stats(name: str = ENCODER, n_decks: int = 60_000, log=print) -> None:
    """Per-card mean / sd of log P(card | rest of its deck) over held-out Cube Cobra decks (validation split)."""
    cards, offsets, _ = D.load_decks()
    val = np.arange(0, len(offsets) - 1, 50)
    rng = np.random.default_rng(0)
    pick = rng.choice(val, min(n_decks, len(val)), replace=False)
    f = Fit(name)
    nv = len(f.voc)
    s1, s2, cnt = np.zeros(nv), np.zeros(nv), np.zeros(nv)
    rows = []

    def flush():
        lp = f.logp_ids(rows)
        t = np.array([r[1] for r in rows])
        np.add.at(s1, t, lp)
        np.add.at(s2, t, lp * lp)
        np.add.at(cnt, t, 1)
        rows.clear()

    for k, i in enumerate(pick):
        d = cards[offsets[i]:offsets[i + 1]].tolist()
        for j, c in enumerate(d):
            rows.append((d[:j] + d[j + 1:], c))
        if len(rows) >= 8192:
            flush()
        if k % 10000 == 0:
            log(f"  {k} decks")
    if rows:
        flush()
    seen = cnt > 0
    gm = s1[seen].sum() / cnt[seen].sum()
    gv = s2[seen].sum() / cnt[seen].sum() - gm * gm
    mu = (s1 + PRIOR_N * gm) / (cnt + PRIOR_N)
    var = (s2 + PRIOR_N * (gv + gm * gm)) / (cnt + PRIOR_N) - mu * mu
    sd = np.sqrt(np.maximum(var, 0.05 * gv))
    np.savez(D.OUT / f"fit_stats_{name}.npz", mu=mu.astype(np.float32), sd=sd.astype(np.float32), n=cnt.astype(np.int32))
    log(f"fit stats: {int(seen.sum())} cards seen, global mean {gm:.2f} sd {np.sqrt(gv):.2f}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats(sys.argv[2] if len(sys.argv) > 2 else ENCODER, log=lambda s: print(s, flush=True))
