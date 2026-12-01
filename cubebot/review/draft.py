"""Draft review: rate each pick of one draft and summarize the draft.

A draft is ``{"picks": [{"pack_no": 0-2, "pick_no": 1-15, "pack": [names], "picked": name, "pool": [names]}]}``
(the shape ``cubebot.expert.load`` and the log parsers produce). Pick values come from a scorer:

- ``HeuristicScorer`` (numpy only, also runs in the browser): card power on the 17Lands games-in-hand scale
  (the review bundle's), minus a penalty for cards off the colors the pool is settling into. Its "points"
  are win-rate points, so a 2-point gap means the picked card is about 2 points worse than the best.
- a model scorer (``model_scorer``, local server only, needs torch): our draft model's pick probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cubebot.review.core import BASICS, Reviewer

COLORS = "WUBRG"
OFF_COLOR = 0.045        # max penalty (win-rate points / 100) for a card fully outside a committed pool
VERDICTS = [(0.005, "good"), (0.015, "fine"), (0.03, "questionable"), (9, "mistake")]


def color_weights(pool: list[str], rv: Reviewer) -> dict[str, float]:
    """Share of the pool's colored pips (weighted by card power above average) per color."""
    w = {c: 0.0 for c in COLORS}
    base = rv.ctx.default_power
    for n in pool:
        f = rv.ctx.facts.get(n)
        if not f or f.is_land or not f.pips:
            continue
        q = max(0.2, 1.0 + 20 * (rv.ctx.power(n) - base))    # better cards pull harder
        tot = sum(f.pips.values())
        for c, p in f.pips.items():
            w[c] += q * p / tot
    s = sum(w.values())
    return {c: v / s for c, v in w.items()} if s else w


@dataclass
class HeuristicScorer:
    rv: Reviewer
    name: str = "card power + color fit"

    def fit(self, card: str, weights: dict[str, float], commitment: float) -> float:
        f = self.rv.ctx.facts.get(card)
        if not f or not f.pips or commitment <= 0 or not any(weights.values()):
            return 0.0
        top = sorted(weights.values(), reverse=True)
        main = top[0] + top[1]                  # how much of the pool the top two colors hold
        match = min(min(1.0, weights[c] / max(top[1], 1e-6)) for c in f.pips)
        return -OFF_COLOR * commitment * main * (1.0 - match)

    def values(self, pack: list[str], pool: list[str], pick_index: int) -> np.ndarray:
        weights = color_weights(pool, self.rv)
        commitment = min(1.0, max(0.0, (pick_index - 3) / 12))   # colors matter from about pick 4, fully by P2
        return np.array([self.rv.ctx.power(c) + self.fit(c, weights, commitment) for c in pack])


def verdict(loss: float) -> str:
    return next(v for cut, v in VERDICTS if loss < cut)


def review_draft(draft: dict, rv: Reviewer, scorer=None, model=None) -> dict:
    """Per-pick values and verdicts, the biggest misses, color flow (signals) and a summary."""
    scorer = scorer or HeuristicScorer(rv)
    picks_out = []
    flow = {c: [] for c in COLORS}            # best card of each color seen at picks 5-9 of each pack
    for k, pk in enumerate(draft["picks"]):
        pack, picked, pool = pk["pack"], pk["picked"], pk.get("pool", [])
        if not pack:
            continue
        vals = scorer.values(pack, pool, k)
        order = np.argsort(-vals)
        best = pack[int(order[0])]
        try:
            pv = float(vals[pack.index(picked)])
        except ValueError:          # the pick isn't in the listed pack (log glitch)
            pv = float(np.min(vals))
        loss = float(vals[order[0]]) - pv
        rank = 1 + int(np.sum(vals > pv + 1e-12))
        alts = [{"name": pack[int(j)], "value": round(float(vals[j]), 4)} for j in order[:3]]
        row = {"pack_no": pk["pack_no"], "pick_no": pk["pick_no"], "picked": picked, "best": best,
               "rank": rank, "of": len(pack), "loss": round(loss, 4), "verdict": verdict(loss),
               "picked_value": round(pv, 4), "top": alts}
        if model is not None:
            probs = model(pk)
            if probs is not None:
                row["bot_pick"] = pack[int(np.argmax(probs))]
                row["bot_prob_picked"] = round(float(probs[pack.index(picked)]) if picked in pack else 0.0, 3)
        picks_out.append(row)
        if 5 <= pk["pick_no"] <= 9:
            for c in COLORS:
                pw = [rv.ctx.power(n) for n in pack if (f := rv.ctx.facts.get(n)) and set(f.pips) == {c}]
                if pw:
                    flow[c].append(max(pw))
    pool = [p["picked"] for p in draft["picks"]]
    final = color_weights(pool, rv)
    losses = np.array([p["loss"] for p in picks_out]) if picks_out else np.zeros(0)
    counts = {v: sum(p["verdict"] == v for p in picks_out) for _, v in VERDICTS}
    base = rv.ctx.default_power
    signals = {c: {"seen": len(v), "best_late_power": round(float(np.mean(v)), 4) if v else None,
                   "open": round(float(np.mean(v)) - base, 4) if v else None} for c, v in flow.items()}
    open_colors = [c for c, s in sorted(signals.items(), key=lambda kv: -(kv[1]["open"] or -1)) if (s["open"] or -1) > 0.01]
    misses = sorted(picks_out, key=lambda p: -p["loss"])[:5]
    return {
        "scorer": scorer.name,
        "picks": picks_out,
        "summary": {
            "picks": len(picks_out),
            "agreement": round(float(np.mean([p["rank"] == 1 for p in picks_out])), 3) if picks_out else None,
            "mean_loss": round(float(losses.mean()), 4) if len(losses) else None,
            "total_loss": round(float(losses.sum()), 4),
            "verdicts": counts,
            "final_colors": {c: round(v, 3) for c, v in final.items()},
            "main_colors": "".join(c for c, v in sorted(final.items(), key=lambda kv: -kv[1])[:2] if v > 0.15),
            "open_colors": "".join(open_colors),
            "grade": draft_grade(losses),
        },
        "signals": signals,
        "biggest_misses": [m for m in misses if m["loss"] >= 0.015],
        "pool": pool,
        "cards": rv.card_info([n for p in draft["picks"] for n in p["pack"]] + list(BASICS)),
    }


def draft_grade(losses: np.ndarray) -> str:
    """Letter grade from the average points given up per pick (first 30 picks matter most)."""
    if not len(losses):
        return "?"
    w = np.array([1.5 if i < 30 else 1.0 for i in range(len(losses))])
    m = float(np.sum(losses * w) / np.sum(w))
    for cut, g in ((0.002, "A"), (0.004, "A-"), (0.006, "B+"), (0.009, "B"), (0.012, "B-"), (0.016, "C+"), (0.021, "C")):
        if m < cut:
            return g
    return "D"


def model_scorer():
    """Pick probabilities from our draft model (local server with torch); None where it isn't available."""
    try:
        import torch

        from cubebot import cards as cn
        from cubebot.draftmodel.bot import load_model
        from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT
    except ImportError:
        return None
    try:
        model, ids, _, device = load_model(OUT)
    except (FileNotFoundError, OSError):
        return None

    def probs(pk: dict):
        pack = [ids.get(cn.normalize(n), 0) for n in pk["pack"]]
        pool = [ids.get(cn.normalize(n), 0) for n in pk.get("pool", [])] or [0]
        t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt, device=device)  # noqa: E731
        b = {"pack": t(pack), "pack_mask": t([True] * len(pack), torch.bool),
             "pool": t(pool), "pool_mask": t([bool(pk.get("pool"))] * len(pool), torch.bool),
             "hist": t([0]), "hist_mask": t([False], torch.bool), "hist_w": t([0.0], torch.float32),
             "skill": t(HIGH_SKILL_BIN).reshape(1), "cube": t(0).reshape(1),
             "pick_frac": t((pk["pick_no"] - 1) / 14, torch.float32).reshape(1),
             "pack_frac": t(pk["pack_no"] / 2.0, torch.float32).reshape(1), "pack_no": t(pk["pack_no"]).reshape(1)}
        with torch.no_grad():
            lg, _ = model(b)
        return torch.softmax(lg[0].float(), 0).cpu().numpy()

    return probs
