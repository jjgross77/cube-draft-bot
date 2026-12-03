"""Lane roles analysis (``python -m cubebot lane-roles``).

Questions (17Lands Arena Powered Cube finished runs, same controls as phase 3:
cross-fitted card power, drafter skill, number of colors):

1. Does staying in lane help synergy lanes more than good-stuff lanes?
2. Does enabler/payoff balance within a synergy lane predict win rate?
3. Interaction: is there a minimum count below which decks underperform?
4. Finishers: do control decks with 0-1 finishers underperform?
5. Mana: does a castability shortfall cost wins; splash rules; fixer counts.
6. Which lane blends show up in winning decks more than in losing ones?
7. Fixing in the draft: when do strong vs weak drafters take fixing lands, does
   early fixing help 3+ color decks, and does our model value fixing like experts?
"""

from __future__ import annotations

import json
import time
import zlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from cubebot import config, lanes
from cubebot import deckfeatures as dfx
from cubebot.decks import read_jsonl
from cubebot.resources import roles_source as RS

RES_DIR = Path(__file__).parent / "resources"
CONTROL_LANES = {4, 7, 11}  # wraths/planeswalker control, counterspells, card draw/planeswalkers


# ---------------------------------------------------------------- roles file


def build_roles(lane_names: list[str], facts: dict[str, dfx.CardFacts]) -> dict:
    """card_roles.json content + disagreements with Scryfall Tagger tags."""
    expect = {  # Tagger tags that should accompany a role in a lane (loose cross-check)
        (8, "enabler"): {"reanimate", "self-mill", "discard-outlet", "tutor"},
        (10, "enabler"): {"reanimate", "self-mill", "discard-outlet", "tutor", "ramp", "mana-dork"},
        (12, "enabler"): {"ramp", "mana-dork", "extra-land", "landfall"},
        (1, "enabler"): {"ramp", "mana-rock"},
        (6, "enabler"): {"ritual", "cantrip", "draw", "card-advantage", "ramp", "tutor"},
        (9, "enabler"): {"ritual", "cantrip", "draw", "card-advantage", "tutor", "ramp"},
    }
    out, disagree = {}, []
    for j, items in RS.ROLES.items():
        roles = {}
        for name, role, why in items:
            roles[name] = {"role": role, "why": why}
            f = facts.get(name)
            if f is None:
                disagree.append({"lane": j, "card": name, "role": role, "issue": "no card data"})
                continue
            want = expect.get((j, role))
            if want and not (want & set(f.tags)):
                disagree.append({"lane": j, "card": name, "role": role, "tags": f.tags,
                                 "issue": f"tagged {role} but has none of the Tagger tags {sorted(want)}"})
        # cards with the lane's signature tag that I did not tag as enablers
        sig = {8: "reanimate", 12: "mana-dork", 1: "mana-rock", 6: "ritual"}.get(j)
        if sig:
            for name, f in facts.items():
                if sig in f.tags and roles.get(name, {}).get("role") != "enabler":
                    disagree.append({"lane": j, "card": name, "role": roles.get(name, {}).get("role", "none"),
                                     "issue": f"Tagger says {sig}; not tagged enabler here"})
        out[str(j)] = {"lane_name": lane_names[j - 1], "class": RS.LANE_CLASS[j], "roles": roles}
    return {"note": "Hand-tagged from rules text; source of truth is cubebot/resources/roles_source.py.",
            "lane_class": {str(k): v for k, v in RS.LANE_CLASS.items()}, "lanes": out}, disagree


# ---------------------------------------------------------------- card facts


def raw_aliases() -> dict[str, str]:
    """Arena-only rename -> paper name, as written in resources/card_aliases.json."""
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parent / "resources" / "card_aliases.json"
    return json.loads(p.read_text(encoding="utf-8"))["aliases"] if p.exists() else {}


def alias_facts(missing: set[str], src, tags: dict | None = None) -> dict[str, dfx.CardFacts]:
    """Facts for Arena-only renames (Goben, Gene-Splice Savant...) from their paper card, under the Arena name."""
    from cubebot import cardfeatures as cf

    al = {a: p for a, p in raw_aliases().items() if a in missing}
    if not al:
        return {}
    oracle = cf.load_oracle(src, set(al.values()))
    return {a: dfx.from_scryfall(a, oracle[p], (tags or {}).get(a) or (tags or {}).get(p))
            for a, p in al.items() if p in oracle}


def load_facts(names: set[str], log=print) -> dict[str, dfx.CardFacts]:
    import pandas as pd

    from cubebot import cardfeatures as cf

    feats = pd.read_parquet(config.DERIVED_DIR / "card_features.parquet")
    tags = {r["name"]: list(r["tags"]) for r in feats.to_dict("records")}
    src = cf.download_oracle_cards(config.RAW_DIR / "scryfall")
    oracle = cf.load_oracle(src, names | set(dfx.BASIC_COLOR))
    facts = {n: dfx.from_scryfall(n, c, tags.get(n)) for n, c in oracle.items()}
    facts.update(alias_facts(names - set(facts), src, tags))
    log(f"card facts for {len(facts)} of {len(names)} cards")
    return facts


# ---------------------------------------------------------------- helpers


def z(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() or 1.0)


def resid_table(values: np.ndarray, resid: np.ndarray, gwr: np.ndarray, bins: list, labels: list[str],
                mask: np.ndarray | None = None) -> list[dict]:
    """Mean game win rate and win rate vs expected (residual, points) per bin."""
    m0 = np.ones(len(values), bool) if mask is None else mask
    idx = np.digitize(values, bins[1:-1], right=False)
    out = []
    for i, lab in enumerate(labels):
        m = m0 & (idx == i)
        n = int(m.sum())
        out.append({"bin": lab, "decks": n,
                    "game_win_rate": round(float(gwr[m].mean()), 4) if n else None,
                    "vs_expected_pts": round(float(resid[m].mean()) * 100, 2) if n >= 30 else None,
                    "se_pts": round(float(resid[m].std() / np.sqrt(n)) * 100, 2) if n >= 30 else None})
    return out


# ---------------------------------------------------------------- main


def run(game_path: Path, log=print) -> dict:
    t0 = time.time()
    lj = json.loads((config.DERIVED_DIR / "lanes.json").read_text(encoding="utf-8"))
    lane_names = [l["name"].replace(" (provisional)", "") for l in lj["lanes"]]
    z_m = np.load(config.DERIVED_DIR / "lane_membership.npz")
    runs_by_key = {r["key"]: r for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")}
    keys = list(z_m["arena_keys"])
    runs = [runs_by_key[k] for k in keys]
    M = z_m["arena"]
    names = {n for r in runs for n in r["maindeck"]}
    names |= {n for d in read_jsonl(config.DERIVED_DIR / "decks_lsvcube.jsonl") for n in d["maindeck"]}
    facts = load_facts(names, log)

    roles_json, disagree = build_roles(lane_names, facts)
    RES_DIR.mkdir(exist_ok=True)
    (RES_DIR / "card_roles.json").write_text(json.dumps(roles_json, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"roles: {sum(len(l['roles']) for l in roles_json['lanes'].values())} card-lane tags, "
        f"{len(disagree)} Tagger disagreements")

    # --- deck table
    log("cross-fitted card power ...")
    fold_of = lambda d: zlib.crc32(d.encode()) & 1  # noqa: E731
    gih = lanes.gih_win_rates(game_path, fold_of)
    fold_default = {f: float(np.mean([wr for _, wr in r.values()])) for f, r in gih.items()}
    cards_simple = {n: {"types": f.types, "cmc": f.cmc} for n, f in facts.items()}
    power = np.array([lanes.deck_power(r["maindeck"], gih[1 - fold_of(r["draft_id"])], cards_simple,
                                       fold_default[1 - fold_of(r["draft_id"])]) for r in runs])
    gwr = np.array([r["wins"] / r["games"] for r in runs])
    rwins = np.array([r["run_wins"] for r in runs], float)
    sk = np.array([float(r["skill"]) if r["skill"] not in ("unknown", "") else np.nan for r in runs])
    sk_missing = np.isnan(sk).astype(float)
    sk = np.where(np.isnan(sk), np.nanmean(sk), sk)
    ncol = np.array([len(r["main_colors"]) for r in runs], float)
    main = M.argmax(axis=1) + 1                    # 1-based lane ids, report order
    conc = lanes.concentration(M)
    is_syn = np.array([RS.LANE_CLASS[j] == "synergy" for j in main], float)
    inter = np.array([sum(n for c, n in r["maindeck"].items() if c in facts and dfx.is_interaction(facts[c]))
                      for r in runs], float)
    fin = np.array([sum(n for c, n in r["maindeck"].items() if c in facts and dfx.is_finisher(facts[c]))
                    for r in runs], float)
    mana = [dfx.mana_report(r["maindeck"], facts) for r in runs]
    short = np.array([m.shortfall for m in mana])
    fixers = np.array([m.fixers for m in mana])
    n_spell_colors = np.array([len(m.colors) for m in mana], float)
    lane_roles = {int(j): {n: v["role"] for n, v in l["roles"].items()} for j, l in roles_json["lanes"].items()}
    e_main = np.zeros(len(runs))
    p_main = np.zeros(len(runs))
    for i, (r, j) in enumerate(zip(runs, main)):
        if j in lane_roles:
            rc = dfx.role_counts(r["maindeck"], lane_roles[j])
            e_main[i], p_main[i] = rc["enabler"], rc["payoff"]
    log(f"deck table built ({time.time() - t0:.0f}s)")

    controls = [z(power), z(sk), sk_missing, z(ncol)]
    cnames = ["card_power_z", "drafter_skill_z", "skill_missing", "n_colors_z"]
    A = np.column_stack([np.ones(len(gwr))] + controls)
    resid = gwr - A @ np.linalg.lstsq(A, gwr, rcond=None)[0]
    res: dict = {"decks": len(runs), "baseline_game_win_rate": round(float(gwr.mean()), 4)}

    # --- 1+2: focus and balance by lane class
    syn_lanes = [j for j, c in RS.LANE_CLASS.items() if c == "synergy"]
    target = {}
    for j in syn_lanes:  # winning decks' enabler share in their main lane
        m = (main == j) & (rwins >= 6) & (e_main + p_main >= 2)
        if m.sum() >= 15:
            target[j] = float(np.median(e_main[m] / (e_main[m] + p_main[m])))
    bal = np.array([dfx.balance(int(e), int(p), target.get(j)) if j in target else 0.0
                    for e, p, j in zip(e_main, p_main, main)])
    bal_raw = np.array([dfx.balance(int(e), int(p)) for e, p in zip(e_main, p_main)])
    cz = z(conc)
    design = np.column_stack(controls + [is_syn, cz * is_syn, cz * (1 - is_syn), z(bal) * is_syn])
    res["focus_and_balance_model"] = lanes.ols(gwr, design, cnames + [
        "synergy_lane", "focus_z_in_synergy_lanes", "focus_z_in_good_stuff_lanes", "balance_z_in_synergy_lanes"])
    res["winning_enabler_share"] = {lane_names[j - 1]: round(t, 3) for j, t in target.items()}

    per_lane = {}
    for j in range(1, len(lane_names) + 1):
        m = main == j
        if m.sum() < 200:
            continue
        cols = [c[m] for c in controls] + [z(conc[m])]
        names_ = cnames + ["focus_z"]
        entry = {"class": RS.LANE_CLASS[j], "decks": int(m.sum()),
                 "game_win_rate": round(float(gwr[m].mean()), 4)}
        if j in lane_roles:
            cols.append(z(bal_raw[m]))
            names_ = names_ + ["balance_z"]
            e, p = e_main[m], p_main[m]
            groups = {
                "enablers_heavy (e>=3, p<=1)": (e >= 3) & (p <= 1),
                "payoffs_heavy (p>=3, e<=1)": (p >= 3) & (e <= 1),
                "balanced (e>=2, p>=2)": (e >= 2) & (p >= 2),
                "light (e+p<=2)": (e + p) <= 2,
            }
            entry["by_mix"] = {g: {"decks": int(k.sum()),
                                   "game_win_rate": round(float(gwr[m][k].mean()), 4) if k.any() else None,
                                   "vs_expected_pts": round(float(resid[m][k].mean()) * 100, 2) if k.sum() >= 30 else None,
                                   "se_pts": round(float(resid[m][k].std() / np.sqrt(k.sum())) * 100, 2) if k.sum() >= 30 else None}
                               for g, k in groups.items()}
            entry["median_enablers"] = float(np.median(e))
            entry["median_payoffs"] = float(np.median(p))
            if j in target:
                entry["winning_enabler_share"] = round(target[j], 3)
        entry["model"] = lanes.ols(gwr[m], np.column_stack(cols), names_)
        per_lane[lane_names[j - 1]] = entry
    res["per_lane"] = per_lane

    # --- 3: interaction
    res["interaction"] = {
        "by_count": resid_table(inter, resid, gwr, [0, 3, 5, 7, 9, 11, 99],
                                ["0-2", "3-4", "5-6", "7-8", "9-10", "11+"]),
        "model": lanes.ols(gwr, np.column_stack(controls + [z(inter)]), cnames + ["interaction_z"]),
        "median": float(np.median(inter)),
        "median_winning_decks": float(np.median(inter[rwins >= 6])),
    }
    # --- 4: finishers in control decks
    ctrl = np.isin(main, list(CONTROL_LANES))
    res["finishers_control"] = {
        "control_lanes": [lane_names[j - 1] for j in sorted(CONTROL_LANES)],
        "decks": int(ctrl.sum()),
        "by_count": resid_table(fin, resid, gwr, [0, 1, 2, 3, 4, 6, 99], ["0", "1", "2", "3", "4-5", "6+"], ctrl),
        "median_winning_decks": float(np.median(fin[ctrl & (rwins >= 6)])) if (ctrl & (rwins >= 6)).any() else None,
    }
    res["finishers_all"] = {"by_count": resid_table(fin, resid, gwr, [0, 2, 4, 6, 8, 99], ["0-1", "2-3", "4-5", "6-7", "8+"])}
    # --- 5: mana
    res["mana"] = {
        "shortfall_by_bin": resid_table(short, resid, gwr, [0, 0.001, 0.05, 0.1, 0.2, 1.01],
                                        ["0 (all on target)", "<5%", "5-10%", "10-20%", "20%+"]),
        "model": lanes.ols(gwr, np.column_stack(controls + [z(short), z(fixers)]),
                           cnames + ["castability_shortfall_z", "fixers_z"]),
        "fixers_in_3plus_color_decks": resid_table(fixers, resid, gwr, [0, 1, 2, 3, 4, 6, 99],
                                                   ["0", "1", "2", "3", "4-5", "6+"], n_spell_colors >= 3),
        "spell_colors": resid_table(n_spell_colors, resid, gwr, [0, 2, 3, 4, 99], ["1", "2", "3", "4+"]),
    }
    res["mana"]["splash"] = splash_table(runs, mana, resid, gwr)
    res["mana"]["source_targets_karsten_40"] = {f"{k}_pip": v for k, v in dfx.KARSTEN_40.items()}

    # --- 6: lane blends
    res["blends"] = blends(M, rwins, lane_names)

    # --- 7: fixing in the draft + model vs experts
    res["fixing_draft"] = fixing_draft(facts, runs_by_key, resid, keys, n_spell_colors, log)
    res["tagger_disagreements"] = disagree
    res["lane_names"] = lane_names
    out = config.DERIVED_DIR / "lane_roles.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {out} ({time.time() - t0:.0f}s)")
    return res


def splash_table(runs, mana, resid, gwr) -> list[dict]:
    """Decks with exactly one splash color: win rate by sources of that color."""
    rows = defaultdict(list)
    for i, m in enumerate(mana):
        if len(m.splash_colors) == 1 and len(m.colors) >= 3:
            s = m.sources.get(m.splash_colors, 0.0)
            b = "0-1" if s < 2 else "2-3" if s < 4 else "4-5" if s < 6 else "6+"
            rows[b].append(i)
    out = []
    for b in ["0-1", "2-3", "4-5", "6+"]:
        idx = rows.get(b, [])
        out.append({"splash_sources": b, "decks": len(idx),
                    "game_win_rate": round(float(gwr[idx].mean()), 4) if idx else None,
                    "vs_expected_pts": round(float(resid[idx].mean()) * 100, 2) if len(idx) >= 30 else None,
                    "se_pts": round(float(resid[idx].std() / np.sqrt(len(idx))) * 100, 2) if len(idx) >= 30 else None})
    return out


def blends(M: np.ndarray, rwins: np.ndarray, lane_names: list[str], thr: float = 0.15) -> list[dict]:
    """Lane pairs both >= thr of a deck: share among 6-7 win decks vs 0-1 win decks."""
    win, lose = rwins >= 6, rwins <= 1
    present = M >= thr
    out = []
    for a, b in combinations(range(M.shape[1]), 2):
        both = present[:, a] & present[:, b]
        pw, pl = both[win].mean(), both[lose].mean()
        n = int(both.sum())
        if n < 150:
            continue
        out.append({"pair": f"{lane_names[a]}  +  {lane_names[b]}", "decks": n,
                    "share_of_winning_decks": round(float(pw), 4), "share_of_losing_decks": round(float(pl), 4),
                    "win_lose_ratio": round(float(pw / pl), 2) if pl else None})
    out.sort(key=lambda r: -(r["win_lose_ratio"] or 0))
    return out


def fixing_draft(facts, runs_by_key, resid_all, keys, n_spell_colors_all, log) -> dict:
    """Fixing-land pick timing by skill, early fixing vs results, and our model vs strong drafters."""
    from cubebot.draftmodel.data import ARENA, SPLIT_TEST, FrozenPicks

    out_dir = config.DERIVED_DIR / "draftmodel"
    fp = FrozenPicks.load(out_dir / "picks.npz")
    names = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
    fixer_id = np.array([n in facts and dfx.is_fixing_land(facts[n]) for n in names])
    arena = np.flatnonzero((fp.cube == ARENA) & (np.diff(fp.pack_off) >= 2))
    hi_skill = fp.skill >= 5          # 0.60+
    lo_skill = (fp.skill >= 1) & (fp.skill <= 2)  # below 0.52
    rows = {"high": defaultdict(lambda: [0, 0]), "low": defaultdict(lambda: [0, 0])}
    for i in arena:
        pack = fp.pack(i)
        if not fixer_id[pack].any():
            continue
        grp = "high" if hi_skill[i] else "low" if lo_skill[i] else None
        if grp is None:
            continue
        b = "1-5" if fp.pick_no[i] <= 5 else "6-10" if fp.pick_no[i] <= 10 else "11+"
        rows[grp][b][0] += 1
        rows[grp][b][1] += int(fixer_id[fp.picked[i]])
    timing = {g: {b: {"picks_with_fixer_in_pack": v[0], "took_a_fixer": round(v[1] / v[0], 4) if v[0] else None}
                  for b, v in sorted(d.items())} for g, d in rows.items()}

    # early fixing (pack 1, picks 1-8) vs results for 3+ color decks
    did_of = {k.split(":", 1)[1]: d for d, k in enumerate(fp.draft_keys) if k.startswith("17l:")}
    first8 = (fp.pack_no == 0) & (fp.pick_no <= 8)
    per_draft = np.bincount(fp.draft[first8], weights=fixer_id[fp.picked[first8]].astype(float),
                            minlength=len(fp.draft_keys))
    early = []
    for k in keys:
        d = did_of.get(k.split(":")[0])
        early.append(np.nan if d is None else per_draft[d])
    early = np.array(early, float)
    m3 = (n_spell_colors_all >= 3) & ~np.isnan(early)
    early_tbl = []
    for lab, lo, hi in [("0", 0, 0), ("1", 1, 1), ("2+", 2, 99)]:
        m = m3 & (early >= lo) & (early <= hi)
        n = int(m.sum())
        early_tbl.append({"fixers_taken_pack1_picks1-8": lab, "decks": n,
                          "vs_expected_pts": round(float(resid_all[m].mean()) * 100, 2) if n >= 30 else None,
                          "se_pts": round(float(resid_all[m].std() / np.sqrt(n)) * 100, 2) if n >= 30 else None})

    # model vs strong drafters on held-out picks
    model_cmp, disagreements = model_vs_experts(fp, names, fixer_id, log)
    return {"fixing_lands_in_cube": int(fixer_id.sum()), "take_rate_when_offered": timing,
            "early_fixing_3plus_colors": early_tbl, "model_vs_high_skill": model_cmp,
            "card_disagreements": disagreements}


def model_vs_experts(fp, names, fixer_id, log) -> tuple[dict, dict]:
    import torch

    from cubebot.draftmodel import train as T
    from cubebot.draftmodel.bot import load_model
    from cubebot.draftmodel.data import ARENA, SPLIT_TEST
    from cubebot.draftmodel.run import HIGH_SKILL_BIN, OUT

    model, _, _, device = load_model(OUT)
    ix = T.build_index(fp)
    sel = np.flatnonzero((fp.split == SPLIT_TEST) & (fp.cube == ARENA) & (np.diff(fp.pack_off) >= 2) & (fp.skill >= 5))
    scores = T.predict(model, fp, ix, sel, device, skill_override=HIGH_SKILL_BIN)
    hum = defaultdict(lambda: [0, 0, 0])   # card -> offered, human took, model took
    fix = defaultdict(lambda: [0, 0, 0])   # pick bucket -> packs with fixer, human took fixer, model took fixer
    for i, s in zip(sel, scores):
        pack = fp.pack(i)
        top = pack[int(np.argmax(s))]
        for c in set(pack.tolist()):
            hum[c][0] += 1
            hum[c][1] += int(fp.picked[i] == c)
            hum[c][2] += int(top == c)
        if fixer_id[pack].any():
            b = "1-5" if fp.pick_no[i] <= 5 else "6-10" if fp.pick_no[i] <= 10 else "11+"
            fix[b][0] += 1
            fix[b][1] += int(fixer_id[fp.picked[i]])
            fix[b][2] += int(fixer_id[top])
    cmp_ = {b: {"packs_with_fixer": v[0], "strong_humans_took_fixer": round(v[1] / v[0], 4),
                "model_took_fixer": round(v[2] / v[0], 4)} for b, v in sorted(fix.items())}
    rows = []
    for c, (n, h, m) in hum.items():
        if n >= 150:
            rows.append({"card": names[c], "offered": n, "strong_humans_take": round(h / n, 3),
                         "model_takes": round(m / n, 3), "diff": round((m - h) / n, 3), "fixing_land": bool(fixer_id[c])})
    rows.sort(key=lambda r: r["diff"])
    log(f"model vs strong drafters: {len(sel)} held-out picks by 0.60+ drafters")
    return cmp_, {"model_takes_less": rows[:20], "model_takes_more": rows[::-1][:20], "n_picks": int(len(sel))}
