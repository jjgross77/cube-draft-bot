"""Forge trial (``python -m cubebot forge-trial``): speed and agreement with the outcome model.

Pairs of real 17Lands Arena decks play N Forge AI-vs-AI games each. For each pair we
compare Forge's win share for deck A with the outcome model's predicted difference
(A minus B, both as a 0.66 pilot) and with the decks' actual 17Lands game win rates.
Aggro/midrange pairs (main lane in a good-stuff, non-control lane) are the test;
pairs with a control or synergy/combo deck are run separately and flagged.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from cubebot import config
from cubebot.evaluators import forge as F

AGGRO_MID = {2, 3, 5, 15}       # black creatures, white weenie, burn/red aggro, evasive midrange
FLAGGED = {4, 7, 11, 1, 6, 8, 9, 10, 12, 13, 14}


def run(n_pairs: int = 40, n_flagged: int = 10, games: int = 10, workers: int = 6, seed: int = 0, log=print) -> dict:
    import pickle

    from cubebot.decks import read_jsonl
    from cubebot.evaluators.context import CACHE
    from cubebot.evaluators.outcome import OutcomeModel

    ctx = pickle.load(open(CACHE / "card_context.pkl", "rb"))
    om = OutcomeModel.load()
    z = np.load(config.DERIVED_DIR / "lane_membership.npz")
    main = {k: int(np.argmax(m)) + 1 for k, m in zip(z["arena_keys"], z["arena"])}
    conc = {k: float(m.max()) for k, m in zip(z["arena_keys"], z["arena"])}
    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    rng = random.Random(seed)
    am = [r for r in runs if main.get(r["key"]) in AGGRO_MID and r["games"] >= 6]
    fl = [r for r in runs if main.get(r["key"]) in FLAGGED and conc.get(r["key"], 0) >= 0.3 and r["games"] >= 6]
    pairs = [("aggro_midrange", *rng.sample(am, 2)) for _ in range(n_pairs)]
    pairs += [("control_or_combo", rng.choice(fl), rng.choice(am)) for _ in range(n_flagged)]
    deck_dir = config.DERIVED_DIR / "forge" / "decks"

    def job(i_pair):
        i, (kind, a, b) = i_pair
        na, nb = f"p{i:03d}a.dck", f"p{i:03d}b.dck"
        F.write_dck(a["maindeck"], deck_dir / na)
        F.write_dck(b["maindeck"], deck_dir / nb)
        res = F.play(deck_dir, na, nb, games=games)
        pa, pb = om.score_deck(a["maindeck"], ctx), om.score_deck(b["maindeck"], ctx)
        return {"pair": i, "kind": kind, "lane_a": main[a["key"]], "lane_b": main[b["key"]],
                "forge_wins_a": res.wins_a, "forge_games": res.games, "seconds": res.seconds,
                "mean_turns": round(float(np.mean(res.turns)), 1) if res.turns else None,
                "pred_a": round(pa, 4), "pred_b": round(pb, 4),
                "actual_wr_a": round(a["wins"] / a["games"], 4), "actual_wr_b": round(b["wins"] / b["games"], 4),
                "errors": res.errors}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(job, enumerate(pairs)))
    res = {"games_per_pair": games, "pairs": rows}
    for kind in ("aggro_midrange", "control_or_combo"):
        rs = [r for r in rows if r["kind"] == kind and r["forge_games"]]
        if len(rs) < 3:
            continue
        share = np.array([r["forge_wins_a"] / r["forge_games"] for r in rs])
        dpred = np.array([r["pred_a"] - r["pred_b"] for r in rs])
        dact = np.array([r["actual_wr_a"] - r["actual_wr_b"] for r in rs])
        agree = np.mean([(s - 0.5) * d > 0 for s, d in zip(share, dpred) if s != 0.5 and d != 0])
        res[kind] = {"pairs": len(rs), "games": int(sum(r["forge_games"] for r in rs)),
                     "r_forge_vs_outcome_model": round(float(np.corrcoef(share, dpred)[0, 1]), 3),
                     "r_forge_vs_actual_17lands": round(float(np.corrcoef(share, dact)[0, 1]), 3),
                     "r_outcome_model_vs_actual": round(float(np.corrcoef(dpred, dact)[0, 1]), 3),
                     "same_winner_as_outcome_model": round(float(agree), 3),
                     "seconds_per_game": round(float(sum(r["seconds"] for r in rs) / sum(r["forge_games"] for r in rs)), 2),
                     "pairs_with_errors": sum(1 for r in rs if r["errors"])}
        log(f"{kind}: {res[kind]}")
    out = config.DERIVED_DIR / "forge" / "trial.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
