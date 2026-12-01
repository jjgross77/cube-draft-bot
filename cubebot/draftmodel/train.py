"""Training and evaluation of our draft model (``python -m cubebot train-model``)."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cubebot.draftmodel.data import ARENA, LSV, SKILL_BINS, SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, FrozenPicks

# ---------------------------------------------------------------- batching


@dataclass
class Index:
    """Per-pick slice bounds into the flat arrays, precomputed once."""

    pack_lo: np.ndarray
    pack_n: np.ndarray
    pool_lo: np.ndarray
    pool_n: np.ndarray
    hist_lo: np.ndarray
    hist_n: np.ndarray


def build_index(fp: FrozenPicks) -> Index:
    pack_lo = fp.pack_off[:-1]
    pack_n = np.diff(fp.pack_off)
    d = fp.draft
    pool_lo = fp.pool_off[d]
    pool_n = fp.t.copy()  # one pick per t: the pool before pick t is the first t picks
    hist_lo = fp.hist_off[d]
    hist_n = np.zeros(len(fp), dtype=np.int64)
    order = np.argsort(d, kind="stable")
    starts = np.searchsorted(d[order], np.arange(len(fp.draft_keys) + 1))
    for k in range(len(fp.draft_keys)):
        picks = order[starts[k]:starts[k + 1]]
        if len(picks) == 0:
            continue
        ht = fp.hist_t[fp.hist_off[k]:fp.hist_off[k + 1]]
        hist_n[picks] = np.searchsorted(ht, fp.t[picks])
    return Index(pack_lo, pack_n, pool_lo, pool_n, hist_lo, hist_n)


def _gather(flat: np.ndarray, lo: np.ndarray, n: np.ndarray, cap: int | None = None, tail: bool = False):
    m = int(n.max()) if len(n) else 1
    m = max(1, min(m, cap) if cap else m)
    ar = np.arange(m)
    if tail and cap:  # keep the most recent ``cap`` items
        start = lo + np.maximum(n - m, 0)
        nn = np.minimum(n, m)
    else:
        start, nn = lo, np.minimum(n, m)
    idx = start[:, None] + ar[None, :]
    mask = ar[None, :] < nn[:, None]
    vals = flat[np.where(mask, idx, 0)]
    return np.where(mask, vals, 0), mask


def collate(fp: FrozenPicks, ix: Index, sel: np.ndarray, device, lanes: np.ndarray | None = None,
            lane_mask: np.ndarray | None = None, skill_override: int | None = None, hist_cap: int = 400,
            exclude: np.ndarray | None = None) -> dict:
    pack, pack_mask = _gather(fp.pack_cards, ix.pack_lo[sel], ix.pack_n[sel])
    pool, pool_mask = _gather(fp.pool_cards, ix.pool_lo[sel], ix.pool_n[sel])
    hist, hist_mask = _gather(fp.hist_cards, ix.hist_lo[sel], ix.hist_n[sel], cap=hist_cap, tail=True)
    hw, _ = _gather(fp.hist_w.astype(np.float32), ix.hist_lo[sel], ix.hist_n[sel], cap=hist_cap, tail=True)
    if exclude is not None:  # vocab-level holdout: these cards don't exist in training
        pack_mask &= ~exclude[pack]
        pool_mask &= ~exclude[pool]
        hist_mask &= ~exclude[hist]
    picked = fp.picked[sel]
    target = np.argmax(pack == picked[:, None], axis=1)
    skill = fp.skill[sel] if skill_override is None else np.where(fp.cube[sel] == ARENA, skill_override, fp.skill[sel])
    t = lambda a, dt=torch.long: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    b = {
        "pack": t(pack), "pack_mask": t(pack_mask, torch.bool), "target": t(target),
        "pool": t(pool), "pool_mask": t(pool_mask, torch.bool),
        "hist": t(hist), "hist_mask": t(hist_mask, torch.bool), "hist_w": t(hw, torch.float32),
        "skill": t(skill), "cube": t(fp.cube[sel]), "draft": t(fp.draft[sel]),
        "pick_frac": t((fp.pick_no[sel] - 1) / np.maximum(fp.pack_size[sel] - 1, 1), torch.float32),
        "pack_frac": t(fp.pack_no[sel] / 2.0, torch.float32), "pack_no": t(fp.pack_no[sel]),
    }
    if lanes is not None:
        d = fp.draft[sel]
        b["lanes"] = t(lanes[d], torch.float32)
        b["lane_mask"] = t(lane_mask[d], torch.bool)
    return b


# ---------------------------------------------------------------- lane targets


def lane_targets(fp: FrozenPicks, membership_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Final-deck lane mixture per draft (from ``python -m cubebot lanes``), where known."""
    z = np.load(membership_path)
    arena = {k.split(":")[0]: v for k, v in zip(z["arena_keys"], z["arena"])}
    lsv = dict(zip(z["lsv_keys"], z["lsv"]))
    K = z["arena"].shape[1]
    T = np.zeros((len(fp.draft_keys), K), dtype=np.float32)
    M = np.zeros(len(fp.draft_keys), dtype=bool)
    for i, key in enumerate(fp.draft_keys):
        src, did = key.split(":", 1)
        v = arena.get(did) if src == "17l" else lsv.get(did)
        if v is not None and v.sum() > 0:
            T[i] = v / v.sum()
            M[i] = True
    return T, M


# ---------------------------------------------------------------- training


def train(model, fp: FrozenPicks, ix: Index, *, lanes=None, lane_mask=None, epochs: int = 4, batch: int = 4096,
          lr: float = 2e-3, lane_weight: float = 0.2, offset_l2: float = 1e-3, device="cuda", seed: int = 0,
          ckpt_path: Path | None = None, resume: bool = False, stop_after: int | None = None,
          exclude: np.ndarray | None = None, aux_weight: float = 0.0, log=print) -> list[dict]:
    """Train in place. With ``ckpt_path``, a full checkpoint (model, optimizer, schedule,
    shuffle rng, history) is written atomically after every epoch; ``resume=True``
    continues from it, so a crash or power cut loses at most one epoch."""
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero((fp.split == SPLIT_TRAIN) & (np.diff(fp.pack_off) >= 2))
    if exclude is not None:  # drop picks of held-out cards and packs left with < 2 known cards
        keep = ~exclude[fp.picked[tr]]
        known = np.array([(~exclude[fp.pack(i)]).sum() >= 2 for i in tr])
        tr = tr[keep & known]
    va = np.flatnonzero((fp.split == SPLIT_VAL) & (np.diff(fp.pack_off) >= 2))
    va = rng.choice(va, min(len(va), 60000), replace=False)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.05)
    history = []
    start = step = 0
    if resume and ckpt_path is not None and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        history, start = ck["history"], ck["epoch"]
        log(f"  resumed from {ckpt_path} after epoch {start}")
    for ep in range(start, epochs):
        t0 = time.time()
        rng.shuffle(tr)
        model.train()
        tot = n = 0.0
        for s in range(0, len(tr) - batch + 1, batch):
            b = collate(fp, ix, tr[s:s + batch], device, lanes, lane_mask, exclude=exclude)
            logits, lane_logits = model(b)
            loss = F.cross_entropy(logits, b["target"])
            if lanes is not None and b["lane_mask"].any():
                lm = b["lane_mask"]
                loss = loss + lane_weight * -(b["lanes"][lm] * F.log_softmax(lane_logits[lm], 1)).sum(1).mean()
            if model.use_offsets:
                loss = loss + offset_l2 * model.offset_l2()
            if aux_weight and hasattr(model, "aux_loss"):
                loss = loss + aux_weight * model.aux_loss(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += loss.item() * len(b["target"])
            n += len(b["target"])
        acc = evaluate_top1(model, fp, ix, va, device)
        rec = {"epoch": ep + 1, "train_loss": round(tot / n, 4), "val_top1": round(acc, 4), "seconds": round(time.time() - t0)}
        history.append(rec)
        log(f"  {rec}")
        if ckpt_path is not None:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "rng": rng.bit_generator.state, "history": history, "epoch": ep + 1}, ckpt_path)
        if stop_after is not None and ep + 1 >= stop_after:
            break  # time-boxed run; continue later with resume=True
    return history


def save_atomic(obj, path: Path) -> None:
    """torch.save to a temp file, fsync, then rename: a power cut never leaves a torn file."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@torch.no_grad()
def predict(model, fp: FrozenPicks, ix: Index, sel: np.ndarray, device="cuda", batch: int = 8192,
            skill_override: int | None = None) -> list[np.ndarray]:
    model.eval()
    out = []
    for s in range(0, len(sel), batch):
        part = sel[s:s + batch]
        b = collate(fp, ix, part, device, skill_override=skill_override)
        logits, _ = model(b)
        lg = logits.float().cpu().numpy()
        n = ix.pack_n[part]
        out += [lg[i, :n[i]] for i in range(len(part))]
    return out


def evaluate_top1(model, fp, ix, sel, device) -> float:
    scores = predict(model, fp, ix, sel, device)
    picked = [int(np.argmax(fp.pack(i) == fp.picked[i])) for i in sel]
    return float(np.mean([int(np.argmax(s)) == p for s, p in zip(scores, picked)]))


# ---------------------------------------------------------------- metrics


def pick_bucket(n: int) -> str:
    return "1-5" if n <= 5 else "6-10" if n <= 10 else "11+"


def skill_name(b: int) -> str:
    if b == 0:
        return "unknown"
    lo = SKILL_BINS[b - 1]
    hi = SKILL_BINS[b] if b < len(SKILL_BINS) else 1.0
    return f"{lo:.2f}-{hi:.2f}"


def metrics(rows: list[tuple]) -> dict:
    """rows: (top1, top3, popularity_top1, contested). Same definitions as cubebot.baseline."""
    if not rows:
        return {"picks": 0}
    a = np.array(rows, dtype=bool)
    top1, top3, pop1, con = a.T
    c = int(con.sum())
    return {"picks": len(rows), "top1": round(float(top1.mean()), 4), "top3": round(float(top3.mean()), 4),
            "popularity_top1": round(float(pop1.mean()), 4), "contested_picks": c,
            "contested_share": round(c / len(rows), 4),
            "contested_top1": round(float(top1[con].mean()), 4) if c else None,
            "contested_top3": round(float(top3[con].mean()), 4) if c else None}


def score_rows(fp: FrozenPicks, sel: np.ndarray, scores: list[np.ndarray], popularity: np.ndarray) -> list[tuple]:
    rows = []
    for i, s in zip(sel, scores):
        pack = fp.pack(i)
        y = int(np.argmax(pack == fp.picked[i]))
        order = np.argsort(-s, kind="stable")
        pop_best = int(np.argmax(popularity[pack]))
        top1 = int(order[0]) == y and np.isfinite(s[order[0]])
        top3 = y in order[:3].tolist() and np.isfinite(s[y])
        rows.append((top1, top3, pack[pop_best] == fp.picked[i], pack[pop_best] != fp.picked[i]))
    return rows


def breakdown(fp: FrozenPicks, sel: np.ndarray, rows: list[tuple], with_skill: bool) -> dict:
    by_pick, by_skill = defaultdict(list), defaultdict(list)
    for i, r in zip(sel, rows):
        by_pick[pick_bucket(int(fp.pick_no[i]))].append(r)
        by_skill[skill_name(int(fp.skill[i]))].append(r)
    out = {"overall": metrics(rows),
           "by_pick_in_pack": {k: metrics(by_pick[k]) for k in ("1-5", "6-10", "11+") if k in by_pick}}
    if with_skill:
        out["by_skill_bucket"] = {k: metrics(v) for k, v in sorted(by_skill.items())}
    return out


def save_json(obj, path: Path) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)
