"""Outcome model: predict a deck's game win rate from its card list.

Features are all functions of the decklist (plus drafter skill as an input so
the model can be queried "as if piloted by a strong drafter"):
card power (17Lands GIH, our model's quality for cards without GIH), lane mix
and focus, enabler/payoff balance in the main lane, finishers, interaction,
castability, colors, fixers and curve.

Trained on 17Lands finished runs (game win rate, weighted by games played).
Held-out drafts: crc32(draft_id) % 100 < 15. Card power for held-out decks only
uses GIH from training drafts; training decks use 2-fold cross-fitting.
"""

from __future__ import annotations

import json
import pickle
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cubebot import deckfeatures as dfx
from cubebot.evaluators.context import CACHE, CardContext

HIGH_SKILL = 0.66
TEST_PCT = 15
CMC_BINS = [1, 2, 3, 4, 5, 6]


def feature_names(n_lanes: int) -> list[str]:
    return (["power_mean", "power_top10", "power_bottom10", "power_std", "unknown_power"]
            + [f"lane_{j + 1}" for j in range(n_lanes)]
            + ["lane_focus", "main_lane_synergy", "main_enablers", "main_payoffs", "main_balance", "main_balance_target",
               "finishers", "interaction", "castability_shortfall", "spell_colors", "fixers", "splash",
               "lands", "nonland_sources", "creatures"]
            + [f"cmc_le{c}" if c < 6 else "cmc_6plus" for c in CMC_BINS]
            + ["skill", "skill_missing"])


def deck_features(deck: dict[str, int], ctx: CardContext, skill: float | None,
                  rates: dict[str, float] | None = None) -> np.ndarray:
    """``deck``: card name -> count for the 40-card maindeck (basics included)."""
    from cubebot import lanes

    facts = ctx.facts
    K = len(ctx.lane_names)
    nonland = [(n, c) for n, c in deck.items() if n not in dfx.BASIC_COLOR and not (n in facts and facts[n].is_land)]
    pw = sorted((ctx.power(n, rates) for n, c in nonland for _ in range(c)), reverse=True) or [ctx.default_power]
    unknown = sum(c for n, c in nonland if n not in (rates if rates is not None else ctx.gih) and n not in ctx.model_power)
    lane = np.zeros(K)
    for n, c in nonland:
        p = ctx.lane_profile.get(n)
        if p is not None:
            lane += c * p
    lane = lane / lane.sum() if lane.sum() > 0 else np.full(K, 1.0 / K)
    focus = float(lanes.concentration(lane[None, :])[0])
    main = int(np.argmax(lane)) + 1
    roles = ctx.roles.get(main, {})
    rc = dfx.role_counts(deck, roles)
    e, p = rc["enabler"], rc["payoff"]
    fin = sum(c for n, c in deck.items() if n in facts and dfx.is_finisher(facts[n]))
    inter = sum(c for n, c in deck.items() if n in facts and dfx.is_interaction(facts[n]))
    mana = dfx.mana_report(deck, facts)
    # spell // land cards count as part of a land (dfx.MDFC_LAND_SHARE) and not in the curve
    lands_n = sum(c * (1.0 if n in dfx.BASIC_COLOR else facts[n].land_share if n in facts else 0.0) for n, c in deck.items())
    rocks = sum(c for n, c in nonland if n in facts and dfx.mana_sources(facts[n], mana.colors))
    creatures = sum(c for n, c in nonland if n in facts and "Creature" in facts[n].types)
    curve = np.zeros(len(CMC_BINS))
    for n, c in nonland:
        if n in facts and facts[n].mdfc_land:
            continue
        # a multi-slot card (Bonecrusher Giant, split cards, warp) fills each slot in part (dfx.slot_weights)
        for cmc, share in (dfx.slot_weights(facts[n]) if n in facts else {3: 1.0}).items():
            curve[min(int(max(cmc, 1)), 6) - 1] += c * share
    sk_missing = skill is None
    return np.array(
        [np.mean(pw), np.mean(pw[:10]), np.mean(pw[-10:]), np.std(pw), unknown]
        + list(lane)
        + [focus, float(ctx.lane_class.get(main) == "synergy"), e, p, dfx.balance(e, p),
           dfx.balance(e, p, ctx.enabler_target.get(main)) if main in ctx.enabler_target else 0.0,
           fin, inter, mana.shortfall, len(mana.colors), mana.fixers, float(bool(mana.splash_colors)),
           lands_n, rocks, creatures]
        + list(curve)
        + [0.55 if sk_missing else float(skill), float(sk_missing)], dtype=np.float32)


@dataclass
class OutcomeModel:
    model: object
    names: list[str]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def score_deck(self, deck: dict[str, int], ctx: CardContext, skill: float = HIGH_SKILL) -> float:
        """Predicted game win rate, plus the cohesion adjustment for half-built synergy packages
        (``evaluators.cohesion.win_rate_adjustment``)."""
        from cubebot.evaluators import cohesion

        return float(self.predict(deck_features(deck, ctx, skill)[None, :])[0]) + cohesion.win_rate_adjustment(deck, ctx)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self, f)
        tmp.replace(path)

    @staticmethod
    def load(path: Path = CACHE / "outcome_model.pkl") -> "OutcomeModel":
        with open(path, "rb") as f:
            return pickle.load(f)


SCORER_ENV = "CUBEBOT_SCORER"   # outcome (default) | set | ensemble
SET_MODEL_NAME = "stage1"


def load_scorer(backend: str | None = None):
    """The deck scorer behind ``score_deck``: the current outcome model (default), or, behind the flag
    (``CUBEBOT_SCORER=set`` / ``ensemble`` or ``backend=``), the set model (cubebot.setmodel) or a 50/50 ensemble.
    Falls back to the outcome model if the set model's files aren't there."""
    import os

    om = OutcomeModel.load()
    backend = backend or os.environ.get(SCORER_ENV, "outcome")
    if backend == "outcome":
        return om
    if backend not in ("set", "ensemble"):
        raise ValueError(f"unknown scorer backend {backend!r}")
    from cubebot.setmodel.scorer import ScorerBackend, SetScorer

    try:
        return ScorerBackend(om, SetScorer.load(SET_MODEL_NAME), backend)
    except FileNotFoundError:
        return om


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random positive > a random negative); ties count half."""
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def train(ctx: CardContext, game_path: Path, log=print) -> tuple[OutcomeModel, dict]:
    from sklearn.ensemble import HistGradientBoostingRegressor

    from cubebot import config, lanes
    from cubebot.decks import read_jsonl

    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    test = np.array([zlib.crc32(r["draft_id"].encode()) % 100 < TEST_PCT for r in runs])
    # card power without leakage: test decks see GIH from training drafts only;
    # training decks are cross-fitted between two halves of the training drafts.
    test_ids = {r["draft_id"] for r, t in zip(runs, test) if t}

    def fold_train(d):  # 0/1 = training halves, 2 = test drafts
        return 2 if d in test_ids else zlib.crc32(d.encode()) & 1

    g = lanes.gih_win_rates(game_path, fold_train)
    g_all_train = lanes.gih_win_rates(game_path, lambda d: 1 if d in test_ids else 0)[0]
    rates_fold = {f: {n: wr for n, (_, wr) in g.get(f, {}).items()} for f in (0, 1)}
    rates_test = {n: wr for n, (_, wr) in g_all_train.items()}
    X, y, w = [], [], []
    for r, t in zip(runs, test):
        sk = None if r["skill"] in ("unknown", "") else float(r["skill"])
        rates = rates_test if t else rates_fold[1 - (zlib.crc32(r["draft_id"].encode()) & 1)]
        X.append(deck_features(r["maindeck"], ctx, sk, rates))
        y.append(r["wins"] / r["games"])
        w.append(r["games"])
    X, y, w = np.array(X), np.array(y), np.array(w, float)
    names = feature_names(len(ctx.lane_names))
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=80, l2_regularization=1.0, random_state=0)
    model.fit(X[~test], y[~test], sample_weight=w[~test])
    om = OutcomeModel(model, names)

    # --- evaluation on held-out drafts
    rw = np.array([r["run_wins"] for r in runs], float)
    pred = om.predict(X[test])
    Xh = X[test].copy()
    Xh[:, names.index("skill")] = HIGH_SKILL
    Xh[:, names.index("skill_missing")] = 0
    pred_hi = om.predict(Xh)
    batch1 = _batch001_keys()
    keys = np.array([r["key"] for r in runs])[test]
    excl = np.isin(keys, list(batch1))
    hi = (rw[test] >= 6) & ~excl
    lo = (rw[test] <= 1) & ~excl

    # skill-free baseline for comparison: power only
    Xp = X.copy()
    base = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
    pidx = [names.index(n) for n in ("power_mean", "power_top10", "power_bottom10", "power_std")]
    base.fit(Xp[~test][:, pidx], y[~test], sample_weight=w[~test])
    pb = base.predict(Xp[test][:, pidx])

    def corr(a, b):
        return round(float(np.corrcoef(a, b)[0, 1]), 4)

    ev = {
        "train_decks": int((~test).sum()), "test_decks": int(test.sum()),
        "test_r_game_win_rate": corr(pred, y[test]),
        "test_r_final_wins": corr(pred, rw[test]),
        "test_r_final_wins_at_high_skill": corr(pred_hi, rw[test]),
        "clear_pairs_auc_at_high_skill": round(auc(pred_hi[hi], pred_hi[lo]), 4),
        "clear_pairs_auc_with_actual_skill": round(auc(pred[hi], pred[lo]), 4),
        "clear_pairs": {"winning_6_7": int(hi.sum()), "losing_0_1": int(lo.sum()),
                        "excluded_batch_001_decks": int(excl.sum())},
        "power_only_baseline": {"test_r_final_wins": corr(pb, rw[test]),
                                "clear_pairs_auc": round(auc(pb[hi], pb[lo]), 4)},
        "feature_importance_note": "see permutation importance below (drop in R on held-out decks)",
    }
    # permutation importance on held-out decks (grouped features)
    rng = np.random.default_rng(0)
    groups = {"card power": [n for n in names if n.startswith("power") or n == "unknown_power"],
              "lane mix + focus": [n for n in names if n.startswith("lane_")] + ["lane_focus", "main_lane_synergy"],
              "enabler/payoff balance": ["main_enablers", "main_payoffs", "main_balance", "main_balance_target"],
              "finishers": ["finishers"], "interaction": ["interaction"],
              "mana (castability, colors, fixers, splash, lands)": ["castability_shortfall", "spell_colors", "fixers",
                                                                     "splash", "lands", "nonland_sources"],
              "curve + creatures": [n for n in names if n.startswith("cmc")] + ["creatures"],
              "drafter skill": ["skill", "skill_missing"]}
    base_r = np.corrcoef(pred, y[test])[0, 1]
    imp = {}
    for gname, cols in groups.items():
        Xs = X[test].copy()
        idx = [names.index(c) for c in cols]
        perm = rng.permutation(len(Xs))
        Xs[:, idx] = Xs[perm][:, idx]
        imp[gname] = round(float(base_r - np.corrcoef(om.predict(Xs), y[test])[0, 1]), 4)
    ev["permutation_importance_drop_in_r"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    log(f"outcome model: held-out r(win rate)={ev['test_r_game_win_rate']}, r(final wins)={ev['test_r_final_wins']}, "
        f"clear-pair AUC at high skill={ev['clear_pairs_auc_at_high_skill']} "
        f"(power-only {ev['power_only_baseline']['clear_pairs_auc']})")
    return om, ev


def _batch001_keys() -> set[str]:
    from cubebot import config

    p = config.ROOT / "labeling" / "batches" / "batch_001.truth.json"
    if not p.exists():
        return set()
    t = json.loads(p.read_text(encoding="utf-8"))
    return {s["key"] for item in t["items"].values() for s in (item["a"], item["b"])}
