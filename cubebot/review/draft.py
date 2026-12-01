"""Draft review: rate each pick of one draft and summarize the draft.

A draft is ``{"picks": [{"pack_no": 0-2, "pick_no": 1-15, "pack": [names], "picked": name, "pool": [names]}]}``
(the shape ``cubebot.expert.load`` and the log parsers produce). Pick values come from a scorer:

- ``pickmodel.ModelScorer`` (default when the bundle has the model; numpy only, runs in the browser too):
  our draft model's log pick probabilities at the high-skill bucket. A pick's loss is log(p_best / p_picked).
- ``HeuristicScorer`` (fallback): card power on the 17Lands games-in-hand scale minus a color-fit penalty from
  pack 2 on. Calibration on 137 real drafts showed it mostly rewards staying in the colors 17Lands rates highest
  (and undervalues lands and fixing), so it is only used when no model is available.

The grade measures how closely the picks match what strong drafters (as the model learned them) would take.
On one player's 137 drafts neither scorer predicted match results, so it is not a performance rating.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cubebot.review.core import BASICS, Reviewer

COLORS = "WUBRG"
OFF_COLOR = 0.045        # max penalty (win-rate points / 100) for a card fully outside a committed pool
# loss cut points per scorer scale: heuristic = win-rate points, model = log(p_best / p_picked)
VERDICTS = [(0.005, "good"), (0.015, "fine"), (0.03, "questionable"), (9, "mistake")]
# model cuts calibrated on 155 Powered Cube drafts by one strong player (Dec 2026): the model's top pick is taken
# 64% of the time, so "good" (~65%) is the model's pick or a near-tie; fine ~15%, questionable ~13%, mistake ~7%
VERDICTS_MODEL = [(0.05, "good"), (0.86, "fine"), (2.07, "questionable"), (99, "mistake")]
VERDICT_NAMES = ["good", "fine", "questionable", "mistake"]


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
    scale: str = "winrate"

    def fit(self, card: str, weights: dict[str, float], commitment: float) -> float:
        f = self.rv.ctx.facts.get(card)
        if not f or not f.pips or commitment <= 0 or not any(weights.values()):
            return 0.0
        top = sorted(weights.values(), reverse=True)
        main = top[0] + top[1]                  # how much of the pool the top two colors hold
        match = min(min(1.0, weights[c] / max(top[1], 1e-6)) for c in f.pips)
        return -OFF_COLOR * commitment * main * (1.0 - match)

    def reset(self):
        pass

    def values(self, pack: list[str], pool: list[str], pick_index: int, pk: dict | None = None) -> np.ndarray:
        weights = color_weights(pool, self.rv)
        commitment = min(1.0, max(0.0, (pick_index - 14) / 15))   # colors matter from pack 2, fully by pack 3
        return np.array([self.rv.ctx.power(c) + self.fit(c, weights, commitment) for c in pack])


def verdict(loss: float, scale: str = "winrate") -> str:
    return next(v for cut, v in (VERDICTS_MODEL if scale == "model" else VERDICTS) if loss < cut)


def default_scorer(rv: Reviewer):
    if rv.pickmodel is not None:
        from cubebot.review.pickmodel import ModelScorer

        return ModelScorer(rv.pickmodel)
    return HeuristicScorer(rv)


def review_draft(draft: dict, rv: Reviewer, scorer=None) -> dict:
    """Per-pick values and verdicts, the biggest misses, color flow (signals) and a summary."""
    scorer = scorer or default_scorer(rv)
    scorer.reset()
    scale = getattr(scorer, "scale", "winrate")
    picks_out = []
    flow = {c: [] for c in COLORS}            # best card of each color seen at picks 5-9 of each pack
    for k, pk in enumerate(draft["picks"]):
        pack, picked, pool = pk["pack"], pk["picked"], pk.get("pool", [])
        if not pack:
            continue
        vals = scorer.values(pack, pool, k, pk)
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
               "rank": rank, "of": len(pack), "loss": round(loss, 4), "verdict": verdict(loss, scale),
               "picked_value": round(pv, 4), "top": alts}
        picks_out.append(row)
        if 5 <= pk["pick_no"] <= 9:
            for c in COLORS:
                pw = [rv.ctx.power(n) for n in pack if (f := rv.ctx.facts.get(n)) and set(f.pips) == {c}]
                if pw:
                    flow[c].append(max(pw))
    pool = [p["picked"] for p in draft["picks"]]
    final = color_weights(pool, rv)
    losses = np.array([p["loss"] for p in picks_out]) if picks_out else np.zeros(0)
    counts = {v: sum(p["verdict"] == v for p in picks_out) for v in VERDICT_NAMES}
    base = rv.ctx.default_power
    signals = {c: {"seen": len(v), "best_late_power": round(float(np.mean(v)), 4) if v else None,
                   "open": round(float(np.mean(v)) - base, 4) if v else None} for c, v in flow.items()}
    open_colors = [c for c, s in sorted(signals.items(), key=lambda kv: -(kv[1]["open"] or -1)) if (s["open"] or -1) > 0.01]
    misses = sorted(picks_out, key=lambda p: -p["loss"])[:5]
    miss_cut = VERDICTS_MODEL[1][0] if scale == "model" else VERDICTS[1][0]
    return {
        "scorer": scorer.name,
        "scale": scale,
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
            "grade": draft_grade(losses, scale),
        },
        "signals": signals,
        "biggest_misses": [m for m in misses if m["loss"] >= miss_cut],
        "pool": pool,
        "cards": rv.card_info([n for p in draft["picks"] for n in p["pack"]] + list(BASICS)),
    }


GRADE_CUTS = {
    "winrate": ((0.002, "A"), (0.004, "A-"), (0.006, "B+"), (0.009, "B"), (0.012, "B-"), (0.016, "C+"), (0.021, "C")),
    # model scale: weighted mean log(p_best / p_picked). Calibrated on the same 155 drafts to spread about
    # A 10%, A- 10%, B+ 15%, B 20%, B- 15%, C+ 12%, C 10%, D 8% (median draft 0.45)
    "model": ((0.28, "A"), (0.345, "A-"), (0.405, "B+"), (0.46, "B"), (0.525, "B-"), (0.61, "C+"), (0.71, "C")),
}


def mean_loss(losses: np.ndarray) -> float:
    """Average loss per pick; the first 30 picks count 1.5x (they shape the deck)."""
    w = np.array([1.5 if i < 30 else 1.0 for i in range(len(losses))])
    return float(np.sum(losses * w) / np.sum(w))


def draft_grade(losses: np.ndarray, scale: str = "winrate") -> str:
    """Letter grade from the average loss per pick."""
    if not len(losses):
        return "?"
    m = mean_loss(losses)
    for cut, g in GRADE_CUTS[scale]:
        if m < cut:
            return g
    return "D"
