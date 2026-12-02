"""Need-aware pick priority (``python -m cubebot fit-needs``; bot ``ours_needs``).

"If a deck is looking short on 2-drops, bump the priority." During a draft, from the drafter's
own information only (the pool so far, the model's lane belief, the pick number), project the
deck's final counts in a few need categories, compare them with targets for the deck's
archetype class, and add to the model's pick score:

    score(c) = logit(c) + lambda(pack) * sum_need w_need * shortfall_need * is_need(c)

Targets and weights are learned from finished 17Lands runs, not hand-set:
- target[class][need] = median count in 6+ win decks of that class (class from the deck's main
  lane: aggro / tempo / value / control / combo, ``autosheet.LANE_CLASS``);
- w_need = win-rate points lost per missing card below target: the coefficient on
  max(0, target - count) in a games-weighted regression of game win rate on skill, mean card
  power and every need's deficit at once (clipped at 0);
- a 4th/5th color carries the fitted penalty for 4+ color decks (a negative need).

Needs: 1-, 2-, 3-drops (on-color spells; spell // land cards excluded), interaction, finishers,
fixing (on-color dual/fetch lands and any-color rocks), and the main synergy lane's enablers and
payoffs (``card_roles.json``). Only the schedule ``lambda(pack)`` is set by hand (a sweep).
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from cubebot import config
from cubebot import deckfeatures as dfx
from cubebot.evaluators import cohesion as _cohesion

NEEDS = ("drop1", "drop2", "drop3", "interaction", "finisher", "fixing", "enabler", "payoff")
CLASSES = ("aggro", "tempo", "value", "control", "combo")
PATH = config.DERIVED_DIR / "needs.json"
SCHEDULE = (0.25, 0.75, 1.0)  # lambda multiplier by pack (pack 1 small, packs 2-3 larger)
# Bonus (win-rate points) for a pick that completes a half-built synergy package: the measured cost of
# such a package, cohesion.HALF_BUILT_PENALTY (-4.9 pts per package, cross-fitted 17Lands test).
PACKAGE_PTS = round(_cohesion.HALF_BUILT_PENALTY * 100, 3)


def lane_class(lane: int) -> str:
    from cubebot.autosheet import LANE_CLASS

    return LANE_CLASS.get(lane, "value")


def on_color(f: dfx.CardFacts, colors: str | None) -> bool:
    return colors is None or all(c in colors for c in f.pips)


def card_needs(name: str, f: dfx.CardFacts | None, colors: str | None, roles: dict[str, str]) -> set[str]:
    """The needs this card fills in a deck of ``colors`` (None = colors not settled yet)."""
    if f is None:
        return set()
    out = set()
    if f.is_land:
        src = dfx.mana_sources(f, colors or "WUBRG")
        if colors is not None and len([c for c in src if c in colors]) >= 2:
            out.add("fixing")
        return out
    if not on_color(f, colors):
        return out
    if not f.mdfc_land and f.cmc <= 3:
        out.add(f"drop{int(max(f.cmc, 1))}")
    if dfx.is_interaction(f):
        out.add("interaction")
    if dfx.is_finisher(f):
        out.add("finisher")
    if f.produces and f.cmc <= 2 and len(set(f.produces)) >= 3:
        out.add("fixing")
    r = roles.get(name)
    if r in ("enabler", "payoff"):
        out.add(r)
    return out


def deck_counts(deck: dict[str, int], facts, colors: str | None, roles: dict[str, str]) -> Counter:
    c: Counter = Counter()
    for n, k in deck.items():
        if n in dfx.BASIC_COLOR:
            continue
        for need in card_needs(n, facts.get(n), colors, roles):
            c[need] += k
    return c


def _main_lane(deck: dict[str, int], ctx) -> int:
    v = sum((ctx.lane_profile[n] * k for n, k in deck.items() if n in ctx.lane_profile), np.zeros(len(ctx.lane_names)))
    return int(np.argmax(v)) + 1 if np.any(v) else 0


def fit(ctx, log=print) -> dict:
    from cubebot.decks import read_jsonl

    runs = [r for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl") if r.get("games")]
    rows = []
    for r in runs:
        deck = r["maindeck"]
        mana = dfx.mana_report(deck, ctx.facts)
        lane = _main_lane(deck, ctx)
        roles = ctx.roles.get(lane, {})
        cnt = deck_counts(deck, ctx.facts, mana.colors or None, roles)
        spells = [n for n, k in deck.items() if n in ctx.facts and not ctx.facts[n].is_land for _ in range(k)]
        power = float(np.mean([ctx.power(n) for n in spells])) if spells else ctx.default_power
        rows.append({"cls": lane_class(lane), "synergy": ctx.lane_class.get(lane) == "synergy", "cnt": cnt,
                     "colors": len(mana.colors), "power": power, "skill": r.get("skill") or "?",
                     "wr": r["wins"] / r["games"], "games": r["games"], "run_wins": r["run_wins"]})
    targets: dict[str, dict[str, float]] = {}
    rates: dict[str, dict[str, float]] = {}
    for cls in CLASSES:
        win = [x for x in rows if x["cls"] == cls and x["run_wins"] >= 6]
        allc = [x for x in rows if x["cls"] == cls]
        if len(win) < 30:
            win, allc = [x for x in rows if x["run_wins"] >= 6], rows
        targets[cls] = {n: float(np.median([x["cnt"][n] for x in win if n not in ("enabler", "payoff") or x["synergy"]] or [0]))
                        for n in NEEDS}
        # share of the 45 picks that end up as deck cards of each need (for projecting the final count)
        rates[cls] = {n: float(np.mean([x["cnt"][n] for x in allc])) / 45.0 for n in NEEDS}
    # weights: win-rate points per missing card below target, all needs at once
    levels = sorted({x["skill"] for x in rows})
    X, y, w = [], [], []
    for x in rows:
        t = targets[x["cls"]]
        defs = [max(0.0, t[n] - x["cnt"][n]) if (n not in ("enabler", "payoff") or x["synergy"]) else 0.0 for n in NEEDS]
        X.append([1.0] + [x["skill"] == lv for lv in levels[1:]] + [x["power"], float(x["colors"] >= 4)] + defs)
        y.append(x["wr"])
        w.append(x["games"])
    X, y, w = np.array(X, float), np.array(y), np.sqrt(np.array(w, float))
    beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    coefs = beta[-len(NEEDS):]
    weights = {n: round(max(0.0, -float(b)) * 100, 3) for n, b in zip(NEEDS, coefs)}
    four_color = round(float(beta[len(levels) + 1]) * 100, 3)
    out = {"targets": targets, "pick_rates": rates, "weights_pts_per_missing_card": weights,
           "raw_coefficients_pts": {n: round(float(b) * 100, 3) for n, b in zip(NEEDS, coefs)},
           "four_plus_colors_pts": four_color, "decks": len(rows), "schedule": SCHEDULE}
    PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(json.dumps({k: out[k] for k in ("weights_pts_per_missing_card", "raw_coefficients_pts", "four_plus_colors_pts")}))
    return out


class Needs:
    """Pick-time need bonus in win-rate points, from the drafter's pool and lane belief."""

    def __init__(self, ctx, params: dict | None = None, sheet=None):
        """``sheet``: a cube sheet (``cubebot.cubesheet``); when given, enabler/payoff needs come from the
        sheet's archetype anchors (the archetype with the most anchors in the pool) instead of our lanes'
        role lists, and the payoff/enabler shortfall is the pool's imbalance between the two."""
        self.ctx = ctx
        self.sheet = sheet
        import os

        self.packages = os.environ.get("CUBEBOT_NEEDS_PACKAGES", "1") != "0"  # off only for A/B evaluation
        self.sheet_anchors = [(a, a.anchors()) for a in sheet.archetypes] if sheet is not None else []
        p = params or json.loads(PATH.read_text(encoding="utf-8"))
        self.targets, self.rates = p["targets"], p["pick_rates"]
        self.w = p["weights_pts_per_missing_card"]
        self.four = p["four_plus_colors_pts"]

    def pool_colors(self, pool: list[str]) -> str | None:
        pips: Counter = Counter()
        for n in pool:
            f = self.ctx.facts.get(n)
            if f is not None and not f.is_land:
                for c, v in f.pips.items():
                    pips[c] += v
        if len(pool) < 6 or not pips:
            return None
        return "".join(c for c, _ in pips.most_common(2))

    def bonus(self, pack: list[str], pool: list[str], lane_probs: np.ndarray, pick_index: int) -> np.ndarray:
        """Need bonus (win-rate points) for each pack card. ``pick_index``: picks made so far (0-44)."""
        ctx = self.ctx
        cls_p: Counter = Counter()
        for j, p in enumerate(lane_probs, start=1):
            cls_p[lane_class(j)] += float(p)
        main = int(np.argmax(lane_probs)) + 1
        roles = ctx.roles.get(main, {})
        synergy = ctx.lane_class.get(main) == "synergy"
        sheet_short = None
        if self.sheet_anchors:
            from cubebot.cards import normalize

            pool_n = Counter(normalize(n) for n in pool)
            best = max(self.sheet_anchors, key=lambda aa: sum(k for n, k in pool_n.items() if n in aa[1]))
            arch, anchors = best
            if sum(k for n, k in pool_n.items() if n in anchors) >= 2:
                roles = {n: {"enablers": "enabler", "payoffs": "payoff"}.get(anchors.get(normalize(n)), "")
                         for n in set(pack) | set(pool)}
                e = sum(1 for n in pool if roles.get(n) == "enabler")
                pf = sum(1 for n in pool if roles.get(n) == "payoff")
                sheet_short = {"payoff": min(1.0, max(0.0, (e - pf - 1) / 2)), "enabler": min(1.0, max(0.0, (pf - e) / 2))}
                synergy = False  # handled by sheet_short below
        colors = self.pool_colors(pool)
        cnt = deck_counts(Counter(pool), ctx.facts, colors, roles)
        remaining = max(0, 45 - pick_index)
        short = {}
        for n in NEEDS:
            if n in ("enabler", "payoff") and not synergy:
                short[n] = 0.0
                continue
            tgt = sum(cls_p[c] * self.targets[c][n] for c in CLASSES)
            proj = cnt[n] + remaining * sum(cls_p[c] * self.rates[c][n] for c in CLASSES)
            short[n] = min(1.0, max(0.0, tgt - proj))
        if sheet_short is not None:
            short.update(sheet_short)
        pips: Counter = Counter()
        for n in pool:
            if (f := ctx.facts.get(n)) is not None and not f.is_land:
                for c, v in f.pips.items():
                    pips[c] += v
        top3 = {c for c, _ in pips.most_common(3)}
        out = np.zeros(len(pack))
        for i, name in enumerate(pack):
            f = ctx.facts.get(name)
            for n in card_needs(name, f, colors, roles):
                out[i] += self.w.get(n, 0.0) * short[n]
            if f is not None and pick_index >= 15 and len(top3) == 3 and set(f.pips) - top3:
                out[i] += self.four  # fitted (negative) value of a 4th/5th color
        if self.packages:
            out += self.package_bonus(pack, pool, main)
        return out

    def package_bonus(self, pack: list[str], pool: list[str], main: int) -> np.ndarray:
        """Completing a half-built package in a synergy main lane (``evaluators.cohesion`` rule: ramp lanes
        aren't packages; one reanimation spell isn't a plan): 2+ enablers and no payoff -> payoffs get the
        bonus; 2+ payoffs and no enabler -> enablers; 2+ reanimation spells and no big target -> big
        targets. The bonus is the measured cost of the half-built package (PACKAGE_PTS)."""
        from cubebot import deckfeatures as dfx
        from cubebot.evaluators import cohesion

        ctx = self.ctx
        out = np.zeros(len(pack))
        if ctx.lane_class.get(main) != "synergy" or not (1 <= main <= len(ctx.lane_names)):
            return out
        if ctx.lane_names[main - 1].lower().startswith(cohesion.NOT_A_PACKAGE):
            return out
        roles = ctx.roles.get(main, {})
        poolc = Counter(pool)
        rc = dfx.role_counts(poolc, roles)
        want = "payoff" if rc["enabler"] >= 2 and rc["payoff"] == 0 else                "enabler" if rc["payoff"] >= 2 and rc["enabler"] == 0 else None
        re_ = cohesion.reanimation(poolc, ctx.facts)
        need_target = cohesion.reanimation_unsupported(re_)
        for i, name in enumerate(pack):
            if want and roles.get(name) == want:
                out[i] += PACKAGE_PTS
            elif need_target and cohesion.reanimation({name: 1}, ctx.facts)["targets"]:
                out[i] += PACKAGE_PTS
        return out


def schedule(pack_no: int) -> float:
    return SCHEDULE[min(max(pack_no, 0), 2)]
