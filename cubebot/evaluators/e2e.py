"""End-to-end pod simulations (``python -m cubebot evaluate-pods``).

For each cube and bot lineup (all-ours vs all-Cube-Cobra), run N 8-seat pods with
fixed seeds, build every deck with the new deckbuilder, and score:
- predicted game win rate (outcome model, as a high-skill pilot)
- goldfish gate pass rate
- wasted picks (picked cards not in the main deck; overall and in picks 1-15)
- hindsight regret: outcome score of the best deck buildable from every card that
  passed through the seat, minus the built deck's score
- lane spread: main-lane distribution vs human decks of the same cube.
Results append to a JSONL file per run so an interrupted run resumes.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np

from cubebot import config
from cubebot.evaluators import builder as B
from cubebot.evaluators import goldfish as GF
from cubebot.evaluators.context import CACHE, CardContext
from cubebot.evaluators.outcome import OutcomeModel

OUT = Path(os.environ["CUBEBOT_PODS_DIR"]) if os.environ.get("CUBEBOT_PODS_DIR") else CACHE / "pods"


def gate_from_winners(ctx: CardContext, n_decks: int = 600, games: int = 2000, log=print) -> GF.Gate:
    from cubebot.decks import read_jsonl

    path = CACHE / "goldfish_gate.json"
    if path.exists():
        g = json.loads(path.read_text())
        return GF.Gate(g["max_color_screw"], g["min_on_curve"], g["min_mana_by_t4"])
    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    rng = random.Random(0)
    win = rng.sample([r for r in runs if r["run_wins"] >= 6], n_decks)
    lose = rng.sample([r for r in runs if r["run_wins"] <= 1], n_decks)
    W = [GF.goldfish(r["maindeck"], ctx.facts, games, seed=i) for i, r in enumerate(win)]
    L = [GF.goldfish(r["maindeck"], ctx.facts, games, seed=i) for i, r in enumerate(lose)]
    gate = GF.calibrate(W)
    summary = {**gate.to_json(), "reference": "10th percentile of 6-7 win 17Lands decks on each metric",
               "pass_rate_6_7_win": round(float(np.mean([gate.passes(r) for r in W])), 4),
               "pass_rate_0_1_win": round(float(np.mean([gate.passes(r) for r in L])), 4),
               "means_6_7_win": {k: round(float(np.mean([getattr(r, k) for r in W])), 4) for k in ("color_screw", "on_curve", "mana_by_t4")},
               "means_0_1_win": {k: round(float(np.mean([getattr(r, k) for r in L])), 4) for k in ("color_screw", "on_curve", "mana_by_t4")}}
    path.write_text(json.dumps(summary, indent=1))
    log(f"goldfish gate: {summary}")
    return gate


def deck_dict(deck: dict) -> dict[str, int]:
    d: dict[str, int] = {}
    for n in deck["main"]:
        d[n] = d.get(n, 0) + 1
    for n, k in deck["basics"].items():
        d[n] = d.get(n, 0) + k
    return d


def run_pods(cube_key: str, bots: str, seeds: range, ctx: CardContext, om: OutcomeModel, gate: GF.Gate,
             log=print) -> Path:
    from cubebot.sim.cube import Cube
    from cubebot.sim.engine import run_draft
    from cubebot.sim.server import CUBES_DIR, lineup

    cube = Cube.load(CUBES_DIR / f"{cube_key}.json")
    from cubebot.cubesheet import guide_payoffs

    extra_fin = guide_payoffs(cube_key)  # a written guide's payoffs are win conditions too
    cube_id = 1 if cube_key.startswith("lsv") else 0
    # cards our model has never seen get content-only vectors before any bot or the builder scores them
    from cubebot.draftmodel.bot import add_cube_cards, load_model
    from cubebot.draftmodel.run import OUT as MODEL_DIR

    model, ids, _, _ = load_model(MODEL_DIR)
    add_cube_cards(model, ids, cube, log)
    value_fn = lambda names, _cube: B.card_values(names, ctx, cube_id)  # noqa: E731
    build = B.sim_builder(ctx, value_fn)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{cube_key}_{bots}.jsonl"
    done = {json.loads(l)["seed"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()} if path.exists() else set()
    with open(path, "a", encoding="utf-8") as f:
        for seed in seeds:
            if seed in done:
                continue
            seat_bots = lineup(bots)
            log_ = run_draft(cube, seat_bots, seed=seed, builder=build)
            seats = []
            for s, deck in enumerate(log_["decks"]):
                dd = deck_dict(deck)
                score = om.score_deck(dd, ctx)
                gres = GF.goldfish(dd, ctx.facts, 2000, seed=seed * 10 + s)
                picks = [p["picked"] for p in log_["picks"] if p["seat"] == s]
                main = Counter(deck["main"])
                wasted, wasted_early = 0, 0
                for i, c in enumerate(picks):
                    if main[c] > 0:
                        main[c] -= 1
                    else:
                        wasted += 1
                        wasted_early += i < 15
                seen = log_["seen"][s]
                best = B.build(seen, B.card_values(seen, ctx, cube_id), ctx)
                best_score = om.score_deck(best.maindeck(), ctx)
                lane = B._main_lane(deck["main"], ctx)
                syn = synergy_profile(dd, ctx)
                seats.append({"seat": s, "colors": deck["colors"], "score": round(score, 4),
                              "goldfish": gres.to_json(), "gate_pass": gate.passes(gres),
                              "wasted_picks": wasted, "wasted_picks_1_15": wasted_early,
                              "hindsight_best": round(best_score, 4), "regret": round(best_score - score, 4),
                              "main_lane": lane, "health": deck_health(dd, ctx, extra_fin), "main": deck["main"],
                              "bot": seat_bots[s], "deck": dd, "pool": picks, **syn})
            f.write(json.dumps({"seed": seed, "cube": cube_key, "bots": bots, "seats": seats}) + "\n")
            f.flush()
            if seed % 10 == 0:
                log(f"  {cube_key} {bots} seed {seed}")
    return path


def deck_health(deck: dict[str, int], ctx: CardContext, extra_finishers: frozenset = frozenset()) -> dict:
    """Castability shortfall, 1-3 drop counts, interaction and finishers of a built deck."""
    from cubebot import deckfeatures as dfx
    from cubebot.needs import deck_counts

    from cubebot.evaluators import cohesion

    mana = dfx.mana_report(deck, ctx.facts)
    c = deck_counts(deck, ctx.facts, mana.colors or None, {}, extra_finishers)
    syn_lane = ctx.lane_class.get(cohesion.main_lane(deck, ctx)) == "synergy"
    return {"shortfall": round(mana.shortfall, 4), "colors": len(mana.colors), "drop1": c["drop1"], "drop2": c["drop2"],
            "drop3": c["drop3"], "interaction": c["interaction"], "finisher": c["finisher"],
            "synergy_lane": syn_lane, "half_built": cohesion.half_built(deck, ctx) if syn_lane else 0}


def synergy_profile(deck: dict[str, int], ctx: CardContext) -> dict:
    """The deck's strongest synergy lane by role cards, with its enabler/payoff counts and balance."""
    from cubebot import deckfeatures as dfx

    best = None
    for lane, roles in ctx.roles.items():
        rc = dfx.role_counts(deck, roles)
        n = rc["enabler"] + rc["payoff"]
        if best is None or n > best[0]:
            best = (n, lane, rc)
    if best is None or best[0] < 4:
        return {"synergy_lane": None}
    n, lane, rc = best
    e, p = rc["enabler"], rc["payoff"]
    return {"synergy_lane": lane, "enablers": e, "payoffs": p,
            "balance": round(dfx.balance(e, p, ctx.enabler_target.get(lane)), 3),
            "balanced": e >= 2 and p >= 2}


def human_lane_shares(ctx: CardContext) -> dict[str, dict[int, float]]:
    from cubebot.decks import read_jsonl

    out = {}
    sources = [("arena", "runs_17lands.jsonl"), ("lsv", "decks_lsvcube.jsonl")]
    sources += [(p.stem[len("decks_"):], p.name) for p in config.DERIVED_DIR.glob("decks_*.jsonl")
                if p.stem not in ("decks_lsvcube", "decks_17lands")]
    for key, f in sources:
        decks = read_jsonl(config.DERIVED_DIR / f)
        if len(decks) > 40000:  # very large cubes: newest decks
            decks = sorted(decks, key=lambda d: d.get("date") or 0)[-40000:]
        c = Counter(B._main_lane([n for n in d["maindeck"] if n not in B.BASIC_FOR.values()], ctx) for d in decks)
        tot = sum(c.values())
        out[key] = {j: c[j] / tot for j in sorted(c)}
    return out


def _health_summary(seats: list[dict]) -> dict | None:
    hs = [s["health"] for s in seats if "health" in s]
    if not hs:
        return None
    m = lambda f: round(float(np.mean([f(h) for h in hs])), 4)  # noqa: E731
    return {"mean_shortfall": m(lambda h: h["shortfall"]), "shortfall_over_0.15": m(lambda h: h["shortfall"] > 0.15),
            "fewer_than_4_two_drops": m(lambda h: h["drop2"] < 4), "fewer_than_3_three_drops": m(lambda h: h["drop3"] < 3),
            "no_interaction_under_5": m(lambda h: h["interaction"] < 5), "no_finisher": m(lambda h: h["finisher"] == 0),
            "four_plus_colors": m(lambda h: h["colors"] >= 4)}


def summarize(ctx: CardContext) -> dict:
    human = human_lane_shares(ctx)
    res = {}
    for path in sorted(OUT.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        seats = [s for r in rows for s in r["seats"]]
        cube = rows[0]["cube"]
        lanes = Counter(s["main_lane"] for s in seats)
        tot = sum(lanes.values())
        share = {j: lanes[j] / tot for j in sorted(lanes)}
        hs = human.get(cube, human["lsv"])  # no human decks for other cubes: compare with LSVCube
        tv = 0.5 * sum(abs(share.get(j, 0) - hs.get(j, 0)) for j in set(share) | set(hs))
        per_pod_distinct = [len({s["main_lane"] for s in r["seats"]}) for r in rows]
        res[path.stem] = {
            "pods": len(rows), "decks": len(seats),
            "mean_predicted_win_rate": round(float(np.mean([s["score"] for s in seats])), 4),
            "goldfish_pass_rate": round(float(np.mean([s["gate_pass"] for s in seats])), 4),
            "goldfish_means": {k: round(float(np.mean([s["goldfish"][k] for s in seats])), 4)
                               for k in ("color_screw", "on_curve", "mana_by_t4")},
            "wasted_picks": round(float(np.mean([s["wasted_picks"] for s in seats])), 2),
            "wasted_picks_1_15": round(float(np.mean([s["wasted_picks_1_15"] for s in seats])), 2),
            "hindsight_regret": round(float(np.mean([s["regret"] for s in seats])), 4),
            "health": _health_summary(seats),
            "two_color_share": round(float(np.mean([len(s["colors"]) == 2 for s in seats])), 4),
            "synergy_deck_share": round(float(np.mean([s.get("synergy_lane") is not None for s in seats])), 4),
            "synergy_balanced_share": round(float(np.mean([s.get("balanced", False) for s in seats
                                                           if s.get("synergy_lane") is not None] or [0])), 4),
            "synergy_mean_balance": round(float(np.mean([s["balance"] for s in seats if s.get("synergy_lane")] or [0])), 4),
            "distinct_main_lanes_per_pod": round(float(np.mean(per_pod_distinct)), 2),
            "lane_share_vs_human_total_variation": round(float(tv), 4),
            "lane_shares": {ctx.lane_names[j - 1] if j else "-": round(v, 3) for j, v in share.items()},
            "human_lane_shares": {ctx.lane_names[j - 1] if j else "-": round(v, 3) for j, v in hs.items()},
        }
    return res
