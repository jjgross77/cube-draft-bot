"""Shared per-card knowledge used by every evaluator: rules facts, card power,
lane profiles and lane roles. Built once and cached to data/derived/evaluators/."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cubebot import config
from cubebot import deckfeatures as dfx

CACHE = config.DERIVED_DIR / "evaluators"


@dataclass
class CardContext:
    facts: dict[str, dfx.CardFacts]
    lane_profile: dict[str, np.ndarray]          # card -> mean lane mixture of decks that play it
    lane_names: list[str]
    lane_class: dict[int, str]                   # 1-based lane -> synergy / good-stuff
    roles: dict[int, dict[str, str]]             # lane -> card -> enabler/payoff/glue
    enabler_target: dict[int, float]             # lane -> winning decks' enabler share
    gih: dict[str, float] = field(default_factory=dict)       # card -> 17Lands GIH win rate (all data)
    model_power: dict[str, float] = field(default_factory=dict)  # card -> model quality mapped to GIH scale
    default_power: float = 0.55

    def power(self, name: str, rates: dict[str, float] | None = None) -> float:
        """Card power on the GIH win-rate scale: 17Lands GIH where known, else our model's quality."""
        r = self.gih if rates is None else rates
        if name in r:
            return r[name]
        return self.model_power.get(name, self.default_power)


def lane_profiles(n_lanes: int) -> dict[str, np.ndarray]:
    from cubebot.decks import read_jsonl

    z = np.load(config.DERIVED_DIR / "lane_membership.npz")
    runs = {r["key"]: r for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")}
    lsv = {d["key"]: d for d in read_jsonl(config.DERIVED_DIR / "decks_lsvcube.jsonl")}
    acc: dict[str, np.ndarray] = {}
    cnt: dict[str, float] = {}
    for keys, M, src in ((z["arena_keys"], z["arena"], runs), (z["lsv_keys"], z["lsv"], lsv)):
        w = 0.5 / len(keys)  # both cubes count equally
        for k, m in zip(keys, M):
            for n in src[k]["maindeck"]:
                if n in dfx.BASIC_COLOR:
                    continue
                acc[n] = acc.get(n, np.zeros(n_lanes)) + w * m
                cnt[n] = cnt.get(n, 0.0) + w
    return {n: (v / cnt[n]).astype(np.float32) for n, v in acc.items()}


def model_quality(names: list[str]) -> dict[str, float]:
    """Context-free quality from our draft model's quality head (+ per-card offset)."""
    import torch

    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.run import OUT

    model, ids, _, device = load_model(OUT)
    from cubebot import cards as cn

    out = {}
    with torch.no_grad():
        cv = model.all_card_vecs()
        q = model.quality(cv).squeeze(-1) + model.qoffset.weight.squeeze(-1)
        q = q.cpu().numpy()
    for n in names:
        i = ids.get(cn.normalize(n))
        if i is not None:
            out[n] = float(q[i])
    return out


def fallback_power(names: list[str], gih: dict[str, float]) -> tuple[dict[str, float], float]:
    """Predict GIH win rate for every card from content features, Cube Cobra ELO and our
    model's quality, fit on the cards that have GIH (used where GIH is missing)."""
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict

    from cubebot.draftmodel.model import content_matrix

    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    vocab = json.loads((config.DERIVED_DIR / "draftmodel" / "vocab.json").read_text(encoding="utf-8"))
    elo_arr = np.load(config.DERIVED_DIR / "draftmodel" / "popularity.npz")["cubecobra_elo"]
    elo = {n: float(elo_arr[i]) for i, n in enumerate(vocab)}
    mq = model_quality(names)
    X, _ = content_matrix(names, feats)
    X = np.hstack([X, np.array([[mq.get(n, 0.0), elo.get(n, 1200.0) / 100.0] for n in names], dtype=np.float32)])
    have = np.array([n in gih for n in names])
    y = np.array([gih[n] for n in np.array(names)[have]])
    reg = RidgeCV(alphas=np.logspace(-1, 3, 9))
    fit_r = float(np.corrcoef(cross_val_predict(reg, X[have], y, cv=5), y)[0, 1])
    reg.fit(X[have], y)
    return {n: float(v) for n, v in zip(names, reg.predict(X))}, fit_r


def build(game_path: Path, log=print) -> CardContext:
    from cubebot import lanes
    from cubebot.decks import read_jsonl
    from cubebot.lane_roles_run import load_facts
    from cubebot.resources import roles_source as RS

    lj = json.loads((config.DERIVED_DIR / "lanes.json").read_text(encoding="utf-8"))
    lane_names = [l["name"].replace(" (provisional)", "") for l in lj["lanes"]]
    roles_json = json.loads((Path(__file__).resolve().parent.parent / "resources" / "card_roles.json").read_text(encoding="utf-8"))
    roles = {int(j): {n: v["role"] for n, v in l["roles"].items()} for j, l in roles_json["lanes"].items()}
    lr = json.loads((config.DERIVED_DIR / "lane_roles.json").read_text(encoding="utf-8"))
    target = {lane_names.index(n) + 1: t for n, t in lr["winning_enabler_share"].items()}
    profiles = lane_profiles(len(lane_names))
    names = set(profiles)
    for f in ("runs_17lands.jsonl", "decks_lsvcube.jsonl"):
        names |= {n for d in read_jsonl(config.DERIVED_DIR / f) for n in d["maindeck"]}
    import pandas as pd

    names |= set(pd.read_parquet(config.DERIVED_DIR / "card_features.parquet").name)
    facts = load_facts(names, log)
    gih_all = {n: wr for n, (g, wr) in lanes.gih_win_rates(game_path)[None].items()}
    model_power, fit_r = fallback_power(sorted(names), gih_all)
    log(f"context: {len(facts)} cards with facts, {len(gih_all)} with GIH; fallback power for the rest "
        f"(ridge on content + Cube Cobra ELO + model quality, 5-fold r={fit_r:.2f})")
    return CardContext(facts=facts, lane_profile=profiles, lane_names=lane_names, lane_class=dict(RS.LANE_CLASS),
                       roles=roles, enabler_target=target, gih=gih_all, model_power=model_power,
                       default_power=float(np.mean(list(gih_all.values()))))


def mark_mdfc(facts: dict, log=print) -> int:
    """Set ``mdfc_land`` on cached card facts from the local Scryfall oracle file (no API calls)."""
    from cubebot import cardfeatures as cf
    from cubebot import deckfeatures as dfx

    oracle = cf.load_oracle(cf.download_oracle_cards(config.RAW_DIR / "scryfall"), set(facts))
    n = 0
    for name, f in facts.items():
        f.mdfc_land = bool(name in oracle and dfx.is_mdfc_land(oracle[name]))
        n += f.mdfc_land
    log(f"card context: {n} spell // land cards flagged")
    return n


def mark_costs(facts: dict, log=print) -> int:
    """Set ``cost`` (front-face mana cost) on cached card facts from the local oracle file."""
    from cubebot import cardfeatures as cf

    oracle = cf.load_oracle(cf.download_oracle_cards(config.RAW_DIR / "scryfall"), set(facts))
    n = 0
    for name, f in facts.items():
        c = oracle.get(name) or {}
        f.cost = ((c.get("card_faces") or [{}])[0].get("mana_cost") or c.get("mana_cost") or "")
        n += bool(f.cost)
    log(f"card context: mana costs set for {n} cards")
    return n


ALTS_VERSION = 4  # bump when dfx.alt_costs learns a new kind


def mark_alt_costs(facts: dict, log=print) -> int:
    """Set ``alt_costs`` (adventure, split halves, warp, kicker...) on cached card facts from the oracle file."""
    from cubebot import cardfeatures as cf
    from cubebot import deckfeatures as dfx

    oracle = cf.load_oracle(cf.download_oracle_cards(config.RAW_DIR / "scryfall"), set(facts))
    n = 0
    for name, f in facts.items():
        if name in oracle:
            f.alt_costs = dfx.alt_costs(oracle[name])
            n += bool(f.alt_costs)
    log(f"card context: {n} cards with another cast mode at a different curve slot")
    return n


def load_or_build(game_path: Path, log=print) -> CardContext:
    path = CACHE / "card_context.pkl"
    if path.exists():
        with open(path, "rb") as f:
            ctx = pickle.load(f)
        stale = (not getattr(ctx, "mdfc_marked", False) or not getattr(ctx, "costs_marked", False)
                 or getattr(ctx, "alts_version", 0) < ALTS_VERSION or not getattr(ctx, "aliases_marked", False))
        if not getattr(ctx, "mdfc_marked", False):  # caches from before spell // land cards were flagged
            mark_mdfc(ctx.facts, log)
            ctx.mdfc_marked = True
        if not getattr(ctx, "costs_marked", False):  # caches from before hybrid costs were resolved per deck
            mark_costs(ctx.facts, log)
            ctx.costs_marked = True
        if getattr(ctx, "alts_version", 0) < ALTS_VERSION:  # multi-slot cards (adventure, warp, split; v2: free casts)
            mark_alt_costs(ctx.facts, log)
            ctx.alts_version = ALTS_VERSION
        if not getattr(ctx, "aliases_marked", False):  # Arena-only renames had no facts (exact-name lookup)
            from cubebot import cardfeatures as cf
            from cubebot.lane_roles_run import alias_facts, raw_aliases

            add = alias_facts(set(raw_aliases()) - set(ctx.facts), cf.download_oracle_cards(config.RAW_DIR / "scryfall"))
            ctx.facts.update(add)
            log(f"card context: facts for {len(add)} Arena-only renames from their paper cards")
            ctx.aliases_marked = True
        if stale:
            with open(path.with_suffix(".tmp"), "wb") as f:
                pickle.dump(ctx, f)
            path.with_suffix(".tmp").replace(path)
        return ctx
    ctx = build(game_path, log)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(ctx, f)
    tmp.replace(path)
    return ctx
