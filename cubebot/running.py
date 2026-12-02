"""Running-deck pick value (phase 2 of docs/running_deck_phase1.md; bot ``ours_running``).

value(c) = sum over likely lanes L of P(L) * delta_L(c)  +  splash option(c)       (win-rate points)

- P(L): the draft model's lane belief, calibrated with a per-pick temperature (fit on 17Lands drafts:
  raw lane probabilities are underconfident), restricted to the lanes covering ``COVER`` of the mass.
- delta_L(c): how much c improves the projected lane-L maindeck. A card's lane value is its power above
  replacement (GIH win rate - ``REPLACEMENT``) times its fit to the lane (lane lift, capped at 1). The
  projected maindeck is the pool's best ``slots`` cards by lane value, where ``slots`` = maindeck size
  minus the playables still expected from the remaining picks. delta = lane value - the cut (the weakest
  card that makes that projected deck; 0 while the deck has open slots), floored at 0.
- Splash option: an off-colour card (colours outside the pool's two main colours) with top-tier power
  gets P(splash) * (its power above replacement - splash cost). P(splash) starts at the measured 0.22 and
  grows with on-colour fixing already in the pool; the cost is per card type (docs/splash_value.md).

All in win-rate points, so the bot adds it to the model logit with the same lambda as the needs bonus.
Cheap: arrays over the pool and pack only, no deck build per pick.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from cubebot import deckfeatures as dfx

# fitted on 17Lands test drafts (scripts/running_deck_calibration.py): temperature by pick number (1-based)
TEMPERATURE = {1: 0.5, 2: 0.8, 3: 0.6, 4: 0.5, 5: 0.5}
TEMP_MID, TEMP_LATE, LATE_FROM = 0.4, 0.3, 20
COVER = 0.9
REPLACEMENT = 0.53          # GIH of a replacement-level playable (about the 40th percentile of cube cards)
MAINDECK = 23
PLAYABLE_RATE = 0.40        # share of remaining picks that become maindeck cards (typical 17Lands deck)
SPLASH_BASE = 0.22          # off-colour early top-tier picks that end up splashed (17Lands)
SPLASH_PER_FIXER = 0.08     # extra P(splash) per on-colour fixing land already drafted, capped at SPLASH_MAX
SPLASH_MAX = 0.6
SPLASH_COST = {"cheap_creature": 1.6, "other": 0.9}   # pts per splashed copy (docs/splash_value.md)
NO_SPLASH_COST = {"Ancestral Recall", "Time Walk"}
TOP_TIER = 0.592            # GIH 90th percentile of cube cards


def temperature(pick_number: int) -> float:
    if pick_number in TEMPERATURE:
        return TEMPERATURE[pick_number]
    return TEMP_LATE if pick_number >= LATE_FROM else TEMP_MID


class Running:
    def __init__(self, ctx):
        self.ctx = ctx
        prof = np.array(list(ctx.lane_profile.values()))
        self.base = prof.mean(0) if len(prof) else None
        self._fit: dict[str, np.ndarray] = {}

    def lane_fit(self, name: str) -> np.ndarray:
        """Per-lane fit in [0, 1]: lane lift capped at 1 (cards average for a lane fit it fully)."""
        if name not in self._fit:
            p = self.ctx.lane_profile.get(name)
            f = self.ctx.facts.get(name)
            if p is None or self.base is None or (f is not None and f.is_land):
                self._fit[name] = np.zeros(len(self.ctx.lane_names)) if p is None or self.base is None else np.full(len(p), 0.5)
            else:
                self._fit[name] = np.minimum(1.0, p / np.maximum(self.base, 1e-9))
        return self._fit[name]

    def power(self, name: str) -> float:
        return self.ctx.power(name) - REPLACEMENT

    def lanes(self, lane_logits: np.ndarray, pick_number: int) -> tuple[np.ndarray, np.ndarray]:
        z = lane_logits / temperature(pick_number)
        p = np.exp(z - z.max()); p /= p.sum()
        order = np.argsort(-p)
        keep = order[: int(np.searchsorted(np.cumsum(p[order]), COVER) + 1)]
        return keep, p[keep] / p[keep].sum()

    def delta(self, pack: list[str], pool: list[str], lane_logits: np.ndarray) -> np.ndarray:
        """sum_L P(L) * improvement of the projected lane-L maindeck, per pack card (pts)."""
        k = len(pool)
        lanes, pl = self.lanes(lane_logits, k + 1)
        remaining = max(0, 45 - k - 1)
        slots = max(1, MAINDECK - int(round(remaining * PLAYABLE_RATE)))
        pool_cards = [n for n in pool if not (n in self.ctx.facts and self.ctx.facts[n].is_land)]
        pv = np.array([[self.power(n) * self.lane_fit(n)[j] for j in lanes] for n in pool_cards]) if pool_cards \
            else np.zeros((0, len(lanes)))
        cut = np.zeros(len(lanes))
        if len(pv) >= slots:
            cut = -np.sort(-pv, axis=0)[slots - 1]
        main = self.main_colors(pool)
        out = np.zeros(len(pack))
        for i, n in enumerate(pack):
            f = self.ctx.facts.get(n)
            if f is not None and f.is_land:
                continue
            if main and f is not None and set(f.pips) - main:
                continue  # off-colour: valued by the splash option instead
            v = self.power(n) * self.lane_fit(n)[lanes]
            out[i] = float(pl @ np.maximum(0.0, v - np.maximum(cut, 0.0)))
        return out * 100.0  # GIH points -> win-rate points

    def main_colors(self, pool: list[str]) -> set[str]:
        pips: Counter = Counter()
        for n in pool:
            f = self.ctx.facts.get(n)
            if f is not None and not f.is_land:
                for c, v in f.pips.items():
                    pips[c] += v
        return {c for c, _ in pips.most_common(2)} if len(pool) >= 4 else set()

    def splash(self, pack: list[str], pool: list[str]) -> np.ndarray:
        """Option value of an off-colour top-tier card (pts)."""
        main = self.main_colors(pool)
        out = np.zeros(len(pack))
        if not main:
            return out
        facts = self.ctx.facts
        for i, n in enumerate(pack):
            f = facts.get(n)
            if f is None or f.is_land or not f.pips or self.ctx.power(n) < TOP_TIER:
                continue
            off = set(f.pips) - main
            if not off or len(off) > 1 or sum(f.pips[c] for c in off) > 1:
                continue  # on-colour, or more than one off-colour pip: not a realistic splash
            colour = next(iter(off))
            fixers = sum(1 for m in pool if (g := facts.get(m)) is not None and g.is_land and colour in (g.produces + g.fetches)
                         and len(set(g.produces + g.fetches) & main) >= 1)
            p = min(SPLASH_MAX, SPLASH_BASE + SPLASH_PER_FIXER * fixers)
            cost = 0.0 if n in NO_SPLASH_COST else SPLASH_COST["cheap_creature" if "Creature" in f.types and f.cmc <= 2 else "other"]
            out[i] = max(0.0, p * (self.power(n) * 100.0 - cost))
        return out
