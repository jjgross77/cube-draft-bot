"""Profile a target cube against Arena and LSVCube (``python -m cubebot cube-report --cube friend``).

Reports card count, overlap with the other cubes, cards our draft model has never
seen (scored from rules text only), logged export activity, and a lane map: each
lane's share of the cube (average lane profile of its cards, from decks in the
other cubes) and the enabler/payoff counts per synergy lane, so you can see which
lanes are actually draftable.
"""

from __future__ import annotations

import json

import numpy as np

from cubebot import cards as cn
from cubebot import config

DRAFTABLE_MIN = {"enabler": 4, "payoff": 3}


def lane_map(names: list[str], ctx, min_affinity: float = 1.3) -> np.ndarray:
    """Share of the cube's cards whose primary lane is each lane.

    A card's affinity for a lane is its lane profile divided by the average
    profile of all cards; its primary lane is the highest-affinity lane if that
    is at least ``min_affinity`` (otherwise it's generic and counts nowhere)."""
    profs = np.array(list(ctx.lane_profile.values()))
    base = profs.mean(axis=0)
    v = np.zeros(len(ctx.lane_names))
    for n in names:
        p = ctx.lane_profile.get(n)
        if p is None:
            continue
        aff = p / base
        j = int(np.argmax(aff))
        if aff[j] >= min_affinity:
            v[j] += 1
    return v / max(len(names), 1)


def run(key: str, log=print) -> dict:
    from cubebot.data import cubecobra, cubecobra_export, seventeenlands
    from cubebot.evaluators.context import load_or_build
    from cubebot.resources import roles_source as RS

    cube_id = config.CUBE_COBRA_TARGETS[key]
    cube = cubecobra.fetch_cube(cube_id)
    names = cubecobra.card_names(cube)
    game = config.RAW_DIR / "17lands" / config.SEVENTEEN_LANDS_CUBE.filename("game")
    ctx = load_or_build(game, log)
    arena = seventeenlands.card_names(config.RAW_DIR / "17lands" / config.SEVENTEEN_LANDS_CUBE.filename("draft"))
    lsv = cubecobra.card_names(cubecobra.fetch_cube(config.CUBE_COBRA_TARGETS["lsv"]))
    ov_a = cards_overlap(names, arena)
    ov_l = cards_overlap(names, lsv)
    vocab = json.loads((config.DERIVED_DIR / "draftmodel" / "vocab.json").read_text(encoding="utf-8"))
    vnorm = {cn.normalize(n) for n in vocab}
    unseen = sorted(n for n in names if cn.normalize(n) not in vnorm)
    no_facts = sorted(n for n in names if n not in ctx.facts and cn.normalize(n).split(" // ")[0] not in
                      {cn.normalize(f) for f in ctx.facts})
    tot = cubecobra_export.aggregate(cubecobra_export.iter_jsonl(config.CUBE_COBRA_SCAN_DIR / "pick_batches.jsonl"))
    cid = config.CUBE_COBRA_TARGET_IDS.get(key, cube.get("id"))
    activity = {"picks": tot.picks_by_cube.get(cid, 0), "drafts": tot.drafts_by_cube.get(cid, 0),
                "in_export_cubes_json": False}
    # lane map vs the other cubes
    lm = {key: lane_map(names, ctx), "arena": lane_map(arena, ctx), "lsv": lane_map(lsv, ctx)}
    lanes = []
    present = set(names)
    for j, lname in enumerate(ctx.lane_names, 1):
        row = {"lane": lname, "class": ctx.lane_class.get(j), **{f"share_{k}": round(float(v[j - 1]), 4) for k, v in lm.items()}}
        if j in RS.ROLES:
            for role in ("enabler", "payoff", "glue"):
                row[f"{role}s_{key}"] = sorted(n for n, r, _ in RS.ROLES[j] if r == role and n in present)
                row[f"{role}s_lsv"] = sum(1 for n, r, _ in RS.ROLES[j] if r == role and n in set(lsv))
                row[f"{role}s_arena"] = sum(1 for n, r, _ in RS.ROLES[j] if r == role and n in set(arena))
            e, p = len(row[f"enablers_{key}"]), len(row[f"payoffs_{key}"])
            row["draftable"] = e >= DRAFTABLE_MIN["enabler"] and p >= DRAFTABLE_MIN["payoff"]
        lanes.append(row)
    res = {"cube": {"key": key, "id": cid, "name": cube.get("name"), "cards": len(names),
                    "owner": (cube.get("owner") or {}).get("username") if isinstance(cube.get("owner"), dict) else cube.get("owner")},
           "overlap_arena": {k: ov_a[k] for k in ("shared", "share_of_a")},
           "overlap_lsv": {k: ov_l[k] for k in ("shared", "share_of_a")},
           "unseen_by_our_model": unseen, "no_rules_data": no_facts,
           "export_activity": activity, "lanes": lanes,
           "draftable_rule": f"synergy lane with >= {DRAFTABLE_MIN['enabler']} enablers and >= {DRAFTABLE_MIN['payoff']} payoffs in the cube"}
    out = config.DERIVED_DIR / f"cube_{key}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {out}")
    return res


def cards_overlap(a: list[str], b: list[str]) -> dict:
    from cubebot import cards

    return cards.overlap(a, b)
