"""Stage 1: masked-card pretraining on Cube Cobra decklists.

Each step masks 1-3 cards per deck and predicts them from the rest by dot product with every vocab card's
feature-based encoding (so cards outside the training decks can still be predicted). Held-out decks (2%, by deck
index) give top-1 / top-10 accuracy; ``probes`` checks that the model learned card dependencies.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from cubebot.setmodel import data as D
from cubebot.setmodel.model import Config, DeckEncoder, save

VAL_EVERY = 50   # deck i is held out when i % VAL_EVERY == 0


def tensors(device):
    c = D.load_cards()
    return (torch.tensor(c["text"].astype(np.float32), device=device), torch.tensor(c["feats"], device=device), c)


def padded(cards, offsets, idx, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Decks ``idx`` as a (N, MAX_CARDS) int32 table on the GPU (PAD = 0) and their lengths."""
    lens = (offsets[idx + 1] - offsets[idx]).astype(np.int64)
    tab = np.zeros((len(idx), D.MAX_CARDS), np.int32)
    col = np.arange(D.MAX_CARDS)
    for s0 in range(0, len(idx), 500_000):  # chunked so the index arrays stay small
        ii, ll = idx[s0:s0 + 500_000], lens[s0:s0 + 500_000]
        rows = np.repeat(np.arange(len(ii)), ll)
        within = np.arange(ll.sum()) - np.repeat(np.cumsum(ll) - ll, ll)
        src = np.repeat(offsets[ii], ll) + within
        tab[s0 + rows, within] = cards[src]
    del col
    return torch.tensor(tab, device=device), torch.tensor(lens, device=device)


def gpu_batches(tab: torch.Tensor, lens: torch.Tensor, batch: int, gen: torch.Generator, max_mask: int = 3):
    """Random decks with 1..max_mask cards masked, built on the GPU. Yields (x, tgt, pos), tgt = -1 where unused."""
    dev = tab.device
    L = tab.shape[1]
    ar = torch.arange(L, device=dev)
    while True:
        pick = torch.randint(0, len(tab), (batch,), device=dev, generator=gen)
        x = tab[pick].long()
        n = lens[pick]
        score = torch.rand((batch, L), device=dev, generator=gen).masked_fill(ar[None, :] >= n[:, None], -1.0)
        pos = score.topk(max_mask, -1).indices
        k = torch.randint(1, max_mask + 1, (batch,), device=dev, generator=gen)
        use = torch.arange(max_mask, device=dev)[None, :] < k[:, None]
        tgt = torch.where(use, x.gather(1, pos), torch.full_like(pos, -1))
        rows = torch.arange(batch, device=dev)[:, None].expand_as(pos)
        x[rows[use], pos[use]] = D.MASK
        yield x, tgt, pos


def evaluate(model, tab, lens, device, n: int = 4000, seed: int = 0) -> dict:
    gen = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    hit1 = hit10 = tot = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        vocab = model.vocab()
        it = gpu_batches(tab, lens, 500, gen, max_mask=1)
        for _ in range(max(1, n // 500)):
            x, tgt, pos = next(it)
            h = model(x)
            hm = h[torch.arange(len(x), device=device), pos[:, 0]]
            top = model.masked_logits(hm, vocab).float().topk(10, -1).indices
            t = tgt[:, 0]
            hit1 += int((top[:, 0] == t).sum())
            hit10 += int((top == t[:, None]).any(1).sum())
            tot += len(t)
    model.train()
    return {"top1": hit1 / tot, "top10": hit10 / tot, "n": tot}


def train(name: str = "pilot", minutes: float = 15, d: int = 128, layers: int = 2, heads: int = 4,
          batch: int = 256, lr: float = 3e-4, max_decks: int | None = None, seed: int = 0, log=print) -> dict:
    device = "cuda"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    text, feats, c = tensors(device)
    cards, offsets, _ = D.load_decks()
    n_decks = len(offsets) - 1
    all_idx = np.arange(n_decks)
    val = all_idx[all_idx % VAL_EVERY == 0]
    tr = all_idx[all_idx % VAL_EVERY != 0]
    if max_decks:
        tr = rng.choice(tr, min(max_decks, len(tr)), replace=False)
    cfg = Config(n_cards=len(c["names"]), n_feats=feats.shape[1], text_dim=text.shape[1], d=d, heads=heads, layers=layers)
    model = DeckEncoder(cfg, text, feats).to(device)
    tab, lens = padded(cards, offsets, tr, device)
    vtab, vlens = padded(cards, offsets, val, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    log(f"{name}: {len(tr)} train decks, {len(val)} val, vocab {cfg.n_cards}, "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    it = gpu_batches(tab, lens, batch, gen)
    t0, step, hist = time.time(), 0, []
    total = minutes * 60
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        for g in opt.param_groups:  # warmup then cosine
            g["lr"] = lr * min(1.0, step / 500) * (0.5 * (1 + np.cos(np.pi * frac)))
        x, tgt, pos = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(x)
            bi, ki = torch.nonzero(tgt >= 0, as_tuple=True)
            hm = h[bi, pos[bi, ki]]
            logits = model.masked_logits(hm, model.vocab())
            loss = nn.functional.cross_entropy(logits.float(), tgt[bi, ki])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 1000 == 0:
            ev = evaluate(model, vtab, vlens, device, n=2000)
            hist.append({"step": step, "min": round((time.time() - t0) / 60, 1), "loss": round(float(loss.detach()), 3), **ev})
            log(json.dumps(hist[-1]))
    ev = evaluate(model, vtab, vlens, device, n=20000)
    D.OUT.mkdir(parents=True, exist_ok=True)
    save(model, D.OUT / f"encoder_{name}.pt")
    res = {"name": name, "steps": step, "train_decks": int(len(tr)), "val": ev, "history": hist, "cfg": cfg.__dict__}
    (D.OUT / f"encoder_{name}.json").write_text(json.dumps(res, indent=1))
    log(f"final val top1 {ev['top1']:.3f} top10 {ev['top10']:.3f}")
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-decks", type=int, default=None)
    a = ap.parse_args()
    train(a.name, a.minutes, a.d, a.layers, a.heads, a.batch, max_decks=a.max_decks, log=lambda s: print(s, flush=True))
