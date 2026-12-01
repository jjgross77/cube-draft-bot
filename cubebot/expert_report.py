"""Report on an expert's own 17Lands cube drafts (``python -m cubebot expert-report``).

Uses the drafts saved by ``expert-fetch`` (data/<name>_17lands/). Reports counts by format and
month, records and win rate, lane mix of his decks, cube versions (card pool per month vs our
vocabulary), and the deployed model's agreement with his picks (top-1 / contested, as deployed:
fixed high-skill bin), split into packs where every card is known to the model and packs with
unseen cards, next to the same metrics for 60%+ drafters in the test set. Planar Cube drafts
are reported but not scored (a different cube).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from cubebot import cards as cn
from cubebot import config


def _kind(expansion: str) -> str:
    e = expansion.lower()
    return "planar" if "planar" in e else "powered" if "powered" in e else "arena_cube"


def extend_with_new_cards(model, ids: dict, names: set[str], log=print) -> list[str]:
    """Content-only vectors for cards the model never saw, built from the local Scryfall oracle file
    exactly like training card features (rules text -> MiniLM, types, cost, colors; no tags)."""
    import pandas as pd

    from cubebot import cardfeatures as cf
    from cubebot.draftmodel.bot import _cache as bot_cache
    from cubebot.draftmodel.bot import extend_vocab
    from cubebot.draftmodel.model import content_matrix

    new = sorted(n for n in names if cn.normalize(n) not in ids and n not in cf.BASICS)
    oracle = cf.load_oracle(cf.download_oracle_cards(config.RAW_DIR / "scryfall"), set(new))
    rows = [cf.basic_features(oracle[n]) | {"name": n, "tags": []} for n in new if n in oracle]
    if not rows:
        return []
    emb = cf.embed_texts([r["text"] for r in rows])
    for r, e in zip(rows, emb):
        r["embedding"] = np.asarray(e, dtype=np.float32)
    feats = pd.concat([bot_cache["feats"], pd.DataFrame(rows)], ignore_index=True)
    X, _ = content_matrix([r["name"] for r in rows], feats)
    for r, i in zip(rows, extend_vocab(model, X)):
        ids[cn.normalize(r["name"])] = i
    log(f"content-only vectors for {len(rows)} new cards ({len(new) - len(rows)} not in the oracle file)")
    return [r["name"] for r in rows]


def score_picks(drafts: list[dict], log=print, extend_new: bool = False) -> dict:
    import copy

    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT

    model, ids, _, device = load_model(OUT)
    new_ids: set[int] = set()
    if extend_new:
        model, ids = copy.deepcopy(model), dict(ids)
        before = set(ids.values())
        extend_with_new_cards(model, ids, {n for d in drafts for pk in d["picks"] for n in pk["pack"]}, log)
        new_ids = set(ids.values()) - before
    pop = np.load(OUT / "popularity.npz")["arena_pick_rate"]
    pop = np.concatenate([pop, np.zeros(max(0, max(ids.values(), default=0) + 1 - len(pop)))])  # new cards: no 17Lands rate
    rows = []  # (draft, pick dict, scores, known_mask)
    for d in drafts:
        hist, hw = [], []
        for pk in d["picks"]:
            pack = [ids.get(cn.normalize(n), 0) for n in pk["pack"]]
            if len(pack) < 2:
                continue
            pool = [ids.get(cn.normalize(n), 0) for n in pk["pool"]] or [0]
            t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt, device=device)  # noqa: E731
            size = 15
            b = {"pack": t(pack), "pack_mask": t([True] * len(pack), torch.bool),
                 "pool": t(pool), "pool_mask": t([bool(pk["pool"])] * len(pool), torch.bool),
                 "hist": t(hist or [0]), "hist_mask": t([bool(hist)] * max(1, len(hist)), torch.bool),
                 "hist_w": t(hw or [0.0], torch.float32), "skill": t(HIGH_SKILL_BIN).reshape(1), "cube": t(0).reshape(1),
                 "pick_frac": t((pk["pick_no"] - 1) / (size - 1), torch.float32).reshape(1),
                 "pack_frac": t(pk["pack_no"] / 2.0, torch.float32).reshape(1), "pack_no": t(pk["pack_no"]).reshape(1)}
            with torch.no_grad():
                lg, ll = model(b)
            s = lg[0].float().cpu().numpy()
            known = np.array([i != 0 and i not in new_ids for i in pack])
            rows.append((d, pk, s, known, pack, torch.softmax(ll[0], 0).cpu().numpy()))
            late = (pk["pick_no"] - 1) / (size - 1)
            for n, i in zip(pk["pack"], pack):
                if n != pk["picked"]:
                    hist.append(i)
                    hw.append(late)
    return {"rows": rows, "pop": pop}


def _metrics(rows, pop) -> dict:
    if not rows:
        return {"picks": 0}
    top1, con, con_hit = [], 0, 0
    for _, pk, s, known, pack, *_ in rows:
        y = pk["pack"].index(pk["picked"])
        hit = int(np.argmax(s)) == y
        top1.append(hit)
        pb = int(np.argmax(pop[np.array(pack)]))
        if pk["pack"][pb] != pk["picked"]:
            con += 1
            con_hit += hit
    return {"picks": len(rows), "top1": round(float(np.mean(top1)), 4),
            "contested_picks": con, "contested_top1": round(con_hit / con, 4) if con else None}


def baseline_skilled() -> dict:
    """The deployed model on 60%+ drafters' Arena test picks (skill bins 5-6), as deployed."""
    from cubebot.draftmodel import train as T
    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.data import ARENA, SPLIT_TEST, FrozenPicks
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT

    model, _, _, device = load_model(OUT)
    fp = FrozenPicks.load(OUT / "picks.npz")
    pop = np.load(OUT / "popularity.npz")["arena_pick_rate"]
    ix = T.build_index(fp)
    sel = np.flatnonzero((fp.split == SPLIT_TEST) & (fp.cube == ARENA) & (np.diff(fp.pack_off) >= 2) & (fp.skill >= 5))
    s = T.predict(model, fp, ix, sel, device, skill_override=HIGH_SKILL_BIN)
    return T.metrics(T.score_rows(fp, sel, s, pop))


def run(name: str = "jonathan", log=print) -> dict:
    from cubebot import expert
    from cubebot.data import seventeenlands
    from cubebot.evaluators.context import load_or_build
    from cubebot.needs import _main_lane
    from cubebot.__main__ import _raw_17l

    drafts = expert.load(name)
    res: dict = {"drafts": len(drafts)}
    by_kind = defaultdict(list)
    for d in drafts:
        by_kind[_kind(d["expansion"])].append(d)
    res["by_format"] = {k: len(v) for k, v in by_kind.items()}
    res["by_month"] = dict(sorted(Counter(f"{d['time'][:7]} {_kind(d['expansion'])}" for d in drafts).items()))
    for k, ds in by_kind.items():
        w, l = sum(d["wins"] for d in ds), sum(d["losses"] for d in ds)
        res[f"record_{k}"] = {"events": len(ds), "match_wins": w, "match_losses": l,
                              "match_win_rate": round(w / max(1, w + l), 4),
                              "game_win_rate": round(sum(d["game_wins"] for d in ds) / max(1, sum(d["games"] for d in ds)), 4),
                              "trophies_7_wins": sum(d["wins"] >= 7 for d in ds),
                              "final_records": dict(Counter(f"{d['wins']}-{d['losses']}" for d in ds).most_common())}
    # cube versions: card pool seen in his packs per month vs our Arena vocabulary
    arena = {cn.normalize(n) for n in seventeenlands.card_names(_raw_17l("draft"))}
    scored = [d for d in drafts if _kind(d["expansion"]) != "planar"]
    months = defaultdict(set)
    for d in scored:
        for pk in d["picks"]:
            months[d["time"][:7]] |= {cn.normalize(n) for n in pk["pack"]}
    res["versions_by_month"] = {}
    prev = None
    for m, s_ in sorted(months.items()):
        res["versions_by_month"][m] = {
            "cards_seen": len(s_), "not_in_17lands_snapshot": len(s_ - arena), "snapshot_cards_not_seen": len(arena - s_),
            "new_vs_snapshot": sorted(s_ - arena), "added_vs_prev_month": sorted(s_ - prev) if prev else None,
            "gone_vs_prev_month": sorted(prev - s_) if prev else None}
        prev = s_
    # lanes
    ctx = load_or_build(_raw_17l("game"))
    lanes = Counter()
    for d in scored:
        if d["decks"]:
            lane = _main_lane(d["decks"][0]["maindeck"], ctx)
            lanes[ctx.lane_names[lane - 1] if lane else "-"] += 1
    res["lane_mix"] = dict(lanes.most_common())
    # model agreement
    sc = score_picks(scored, log)
    rows, pop = sc["rows"], sc["pop"]
    res["model_on_his_picks"] = {"all": _metrics(rows, pop),
                                 "all_cards_known": _metrics([r for r in rows if r[3].all()], pop),
                                 "pack_has_unseen_card": _metrics([r for r in rows if not r[3].all()], pop)}
    by_m = defaultdict(list)
    for r in rows:
        by_m[r[0]["time"][:7]].append(r)
    res["model_by_month"] = {m: _metrics(rs, pop) for m, rs in sorted(by_m.items())}
    res["model_on_60plus_test_drafters"] = baseline_skilled()
    # deviations: cards he takes over the model's choice, and model choices he passes
    took, passed = Counter(), Counter()
    for _, pk, s, _, _, *_ in rows:
        m = pk["pack"][int(np.argmax(s))]
        if m != pk["picked"]:
            took[pk["picked"]] += 1
            passed[m] += 1
    seen = Counter(n for _, pk, _, _, _, *_ in rows for n in set(pk["pack"]))
    res["he_takes_over_model"] = [(c, n, seen[c]) for c, n in took.most_common(20)]
    res["model_pick_he_passes"] = [(c, n, seen[c]) for c, n in passed.most_common(20)]
    out = config.DATA_DIR / f"{name}_17lands" / "report.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
