"""Card value vs pick priority, Power, and traps (``python -m cubebot card-value``).

Card contribution = coefficient of "card is in the maindeck" in one ridge regression
of a deck's game win rate on all cards at once, plus drafter skill and number of
colors (Arena finished runs, weighted by games). Fitting every card jointly means
each coefficient is "what this card adds over the rest of the deck"; the ridge
penalty shrinks cards with few decks toward zero. 90% intervals come from a
bootstrap over decks.

Pick priority (0.60+ drafters, all 17Lands picks): take rate when offered and
average pick number when taken (ATA, 1-15 within the pack).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from cubebot import config

ICONIC = ["Black Lotus", "Ancestral Recall", "Time Walk", "Timetwister", "Mox Pearl", "Mox Sapphire", "Mox Jet",
          "Mox Ruby", "Mox Emerald", "Sol Ring", "Mana Crypt", "Mana Vault", "Umezawa's Jitte", "Skullclamp",
          "Jace, the Mind Sculptor", "Demonic Tutor", "Library of Alexandria", "Strip Mine", "Mishra's Workshop",
          "Tolarian Academy", "Force of Will", "Oko, Thief of Crowns", "Ragavan, Nimble Pilferer", "Wrenn and Six",
          "Sneak Attack", "Show and Tell", "Griselbrand", "Emrakul, the Aeons Torn", "Recurring Nightmare",
          "Gaea's Cradle", "Yawgmoth's Will", "Tinker", "Channel", "Natural Order", "Craterhoof Behemoth"]
POWER = ["Black Lotus", "Ancestral Recall", "Time Walk", "Timetwister", "Mox Pearl", "Mox Sapphire", "Mox Jet",
         "Mox Ruby", "Mox Emerald", "Sol Ring", "Mana Crypt", "Mana Vault", "Chrome Mox", "Mox Diamond", "Lotus Petal"]
MOX_COLOR = {"Mox Pearl": "W", "Mox Sapphire": "U", "Mox Jet": "B", "Mox Ruby": "R", "Mox Emerald": "G"}


def design(runs: list[dict], cards: list[str]) -> tuple:
    import scipy.sparse as sp

    idx = {c: i for i, c in enumerate(cards)}
    rows, cols = [], []
    for r_i, r in enumerate(runs):
        for n in r["maindeck"]:
            j = idx.get(n)
            if j is not None:
                rows.append(r_i)
                cols.append(j)
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(runs), len(cards)))
    sk = np.array([float(r["skill"]) if r["skill"] not in ("unknown", "") else np.nan for r in runs])
    miss = np.isnan(sk)
    sk = np.where(miss, np.nanmean(sk), sk)
    ncol = np.array([len(r["main_colors"]) for r in runs], float)
    C = np.column_stack([(sk - sk.mean()) / (sk.std() or 1.0), miss.astype(float), (ncol - ncol.mean()) / (ncol.std() or 1.0)])
    y = np.array([r["wins"] / r["games"] for r in runs])
    w = np.array([r["games"] for r in runs], float)
    return X, C, y, w


def fit_contrib(X, C, y, w, alpha: float, unpenalized_scale: float = 1e3) -> np.ndarray:
    """Ridge on [cards | controls]; controls effectively unpenalized by scaling them up."""
    import scipy.sparse as sp
    from sklearn.linear_model import Ridge

    Z = sp.hstack([X, sp.csr_matrix(C * unpenalized_scale)]).tocsr()
    m = Ridge(alpha=alpha, solver="sparse_cg", max_iter=3000, tol=1e-6)
    m.fit(Z, y, sample_weight=w / w.mean())
    return m.coef_[:X.shape[1]]


def choose_alpha(X, C, y, w, alphas=(100, 300, 1000, 3000, 10000, 30000, 100000)) -> tuple[float, dict]:
    """Pick the ridge strength by held-out R^2 on a 20% split of decks."""
    rng = np.random.default_rng(0)
    test = rng.random(X.shape[0]) < 0.2
    scores = {}
    for a in alphas:
        import scipy.sparse as sp
        from sklearn.linear_model import Ridge

        Z = sp.hstack([X, sp.csr_matrix(C * 1e3)]).tocsr()
        m = Ridge(alpha=a, solver="sparse_cg", max_iter=3000, tol=1e-6).fit(Z[~test], y[~test], sample_weight=w[~test])
        p = m.predict(Z[test])
        ww = w[test]
        r2 = 1 - np.sum(ww * (y[test] - p) ** 2) / np.sum(ww * (y[test] - np.average(y[test], weights=ww)) ** 2)
        scores[a] = round(float(r2), 5)
    best = max(scores, key=scores.get)
    return float(best), scores


def pick_priority(cards: list[str], min_skill_bin: int = 5) -> dict[str, dict]:
    from cubebot.draftmodel.data import ARENA, FrozenPicks

    out_dir = config.DERIVED_DIR / "draftmodel"
    fp = FrozenPicks.load(out_dir / "picks.npz")
    names = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
    sel = np.flatnonzero((fp.cube == ARENA) & (fp.skill >= min_skill_bin))
    offered = np.zeros(len(names))
    taken = np.zeros(len(names))
    pos_sum = np.zeros(len(names))
    for i in sel:
        pack = np.unique(fp.pack(i))
        offered[pack] += 1
        c = fp.picked[i]
        taken[c] += 1
        pos_sum[c] += fp.pick_no[i]  # 1..15 within the pack
    p1 = np.flatnonzero((fp.cube == ARENA) & (fp.skill >= min_skill_bin) & (fp.t == 0))
    first_pick = np.bincount(fp.picked[p1], minlength=len(names))
    p1_offered = np.zeros(len(names))
    for i in p1:
        p1_offered[np.unique(fp.pack(i))] += 1
    vid = {n: i for i, n in enumerate(names)}
    out = {}
    for c in cards:
        i = vid.get(c)
        if i is None or offered[i] == 0:
            continue
        out[c] = {"offered": int(offered[i]), "take_rate": round(float(taken[i] / offered[i]), 4),
                  "ata": round(float(pos_sum[i] / taken[i]), 2) if taken[i] else None,
                  "p1p1_take_rate": round(float(first_pick[i] / p1_offered[i]), 4) if p1_offered[i] else None}
    return out


def run(log=print, n_boot: int = 40) -> dict:
    from cubebot.decks import read_jsonl
    from cubebot.lane_roles_run import load_facts
    from cubebot import deckfeatures as dfx
    from cubebot.resources import roles_source as RS

    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    counts = defaultdict(int)
    for r in runs:
        for n in r["maindeck"]:
            counts[n] += 1
    basics = set(dfx.BASIC_COLOR)
    cards = sorted(n for n, k in counts.items() if n not in basics and k >= 30)
    X, C, y, w = design(runs, cards)
    alpha, alpha_scores = choose_alpha(X, C, y, w)
    log(f"{len(cards)} cards in 30+ decks; ridge alpha {alpha} (held-out R^2 by alpha: {alpha_scores})")
    beta = fit_contrib(X, C, y, w, alpha)
    rng = np.random.default_rng(1)
    boots = []
    for b in range(n_boot):
        ix = rng.integers(0, X.shape[0], X.shape[0])
        boots.append(fit_contrib(X[ix], C[ix], y[ix], w[ix], alpha))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, 5, axis=0), np.percentile(boots, 95, axis=0)
    prio = pick_priority(cards)
    facts = load_facts(set(cards), log)
    rows = []
    for j, c in enumerate(cards):
        p = prio.get(c, {})
        f = facts.get(c)
        rows.append({"card": c, "decks": counts[c], "contribution_pts": round(float(beta[j]) * 100, 2),
                     "ci90_pts": [round(float(lo[j]) * 100, 2), round(float(hi[j]) * 100, 2)],
                     "take_rate": p.get("take_rate"), "ata": p.get("ata"), "p1p1_take_rate": p.get("p1p1_take_rate"),
                     "offered": p.get("offered"), "land": bool(f and f.is_land), "iconic": c in ICONIC})
    # overrated / underrated: priority rank vs contribution rank (cards strong drafters actually see)
    have = [r for r in rows if r["take_rate"] is not None and r["offered"] >= 300]
    tr = np.array([r["take_rate"] for r in have])
    co = np.array([r["contribution_pts"] for r in have])
    pr_rank = tr.argsort().argsort() / (len(tr) - 1)
    co_rank = co.argsort().argsort() / (len(co) - 1)
    for r, a, b in zip(have, pr_rank, co_rank):
        r["priority_pct"] = round(float(a), 3)
        r["contribution_pct"] = round(float(b), 3)
        r["gap"] = round(float(a - b), 3)
    overrated = sorted(have, key=lambda r: -r["gap"])[:25]
    underrated = sorted(have, key=lambda r: r["gap"])[:25]
    tier = sorted(rows, key=lambda r: -r["contribution_pts"])[:40]
    iconic = sorted([r for r in rows if r["iconic"]], key=lambda r: -r["contribution_pts"])

    # power vs typical first picks
    by = {r["card"]: r for r in rows}
    top_fp = sorted([r for r in have if r["p1p1_take_rate"]], key=lambda r: -r["p1p1_take_rate"])[:25]
    power = [by[c] for c in POWER if c in by]
    power_summary = {
        "power_cards": power,
        "mean_contribution_power": round(float(np.mean([r["contribution_pts"] for r in power])), 2) if power else None,
        "top25_first_picks": [{"card": r["card"], "p1p1_take_rate": r["p1p1_take_rate"],
                               "contribution_pts": r["contribution_pts"]} for r in top_fp],
        "mean_contribution_top25_first_picks": round(float(np.mean([r["contribution_pts"] for r in top_fp])), 2),
        "mean_contribution_all_cards": round(float(np.mean([r["contribution_pts"] for r in rows])), 2),
    }
    power_summary["by_lane_class"] = power_by_lane(runs, set(POWER), y, C, X, cards, beta)
    power_summary["moxen_on_vs_off_color"] = mox_on_off(runs, y, C, X, cards, beta)

    # traps: enablers' contribution, and conditional on payoffs in the deck
    lj = json.loads((config.DERIVED_DIR / "lanes.json").read_text(encoding="utf-8"))
    lane_names = [l["name"].replace(" (provisional)", "") for l in lj["lanes"]]
    enablers = []
    resid = residuals(X, C, y, w, beta)
    for lane, items in RS.ROLES.items():
        payoffs = {n for n, r, _ in items if r == "payoff"}
        for n, role, why in items:
            if role != "enabler" or n not in by:
                continue
            with_p = [i for i, r in enumerate(runs) if n in r["maindeck"] and sum(1 for c in r["maindeck"] if c in payoffs) >= 2]
            without = [i for i, r in enumerate(runs) if n in r["maindeck"] and sum(1 for c in r["maindeck"] if c in payoffs) <= 1]
            enablers.append({"lane": lane_names[lane - 1], "card": n, **{k: by[n][k] for k in ("contribution_pts", "ci90_pts", "take_rate", "decks")},
                             "decks_with_2plus_payoffs": len(with_p), "decks_with_0_1_payoffs": len(without),
                             "resid_pts_with_2plus_payoffs": wmean(resid, w, with_p)[0],
                             "resid_pts_with_0_1_payoffs": wmean(resid, w, without)[0]})
    enablers.sort(key=lambda r: r["contribution_pts"])
    lr = json.loads((config.DERIVED_DIR / "lane_roles.json").read_text(encoding="utf-8"))
    looks_strong = sorted([r for r in have if r["contribution_pts"] < 0 and r["priority_pct"] >= 0.75],
                          key=lambda r: r["contribution_pts"])[:25]
    res = {
        "method": {"cards": len(cards), "decks": len(runs), "ridge_alpha": alpha, "alpha_scan_heldout_r2": alpha_scores,
                   "bootstrap": n_boot, "priority_from": "17Lands picks by 0.60+ drafters (all picks, Arena)"},
        "tier_list": tier, "iconic": iconic, "overrated": overrated, "underrated": underrated,
        "power": power_summary, "trap_enablers": enablers, "looks_strong_drags_down": looks_strong,
        "deck_pitfalls": deck_pitfalls(lr), "all_cards": rows,
    }
    (config.DERIVED_DIR / "card_value.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def wmean(v: np.ndarray, w: np.ndarray, m) -> tuple[float | None, float | None]:
    """Games-weighted mean of residuals in a group, in points, with its standard error."""
    m = np.asarray(m)
    idx = np.flatnonzero(m) if m.dtype == bool else np.asarray(m, int)
    if len(idx) < 30:
        return None, None
    ww = w[idx]
    mu = np.average(v[idx], weights=ww)
    var = np.average((v[idx] - mu) ** 2, weights=ww)
    n_eff = ww.sum() ** 2 / (ww ** 2).sum()
    return round(float(mu) * 100, 2), round(float(np.sqrt(var / n_eff)) * 100, 2)


def residuals(X, C, y, w, beta) -> np.ndarray:
    """Deck win rate minus what skill, colors and the deck's card contributions predict
    (intercept and controls refit with the card part held fixed)."""
    base = X @ beta
    A = np.column_stack([np.ones(len(y)), C])
    coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], (y - base) * np.sqrt(w), rcond=None)[0]
    return y - base - A @ coef


def power_by_lane(runs, power, y, C, X, cards, beta) -> list[dict]:
    """Mean residual (excluding the Power cards' own coefficients) for decks with vs without Power, by main lane class."""
    from cubebot.resources import roles_source as RS

    z = np.load(config.DERIVED_DIR / "lane_membership.npz")
    main = {k: int(np.argmax(m)) + 1 for k, m in zip(z["arena_keys"], z["arena"])}
    beta_np = beta.copy()
    pidx = [i for i, c in enumerate(cards) if c in power]
    beta_np[pidx] = 0.0
    w = np.array([r["games"] for r in runs], float)
    resid = residuals(X, C, y, w, beta_np)
    has = np.array([any(c in power for c in r["maindeck"]) for r in runs])
    n_power = np.array([sum(1 for c in r["maindeck"] if c in power) for r in runs])
    cls = np.array([RS.LANE_CLASS.get(main.get(r["key"], 0), "?") for r in runs])
    out = []
    for k in ("synergy", "good-stuff"):
        for lab, m in (("0 Power", (cls == k) & ~has), ("1 Power", (cls == k) & (n_power == 1)),
                       ("2+ Power", (cls == k) & (n_power >= 2))):
            mu, se = wmean(resid, w, m)
            out.append({"lane_class": k, "power_cards": lab, "decks": int(m.sum()), "resid_pts": mu, "se_pts": se})
    return out


def mox_on_off(runs, y, C, X, cards, beta) -> list[dict]:
    """Moxen in decks of their color vs off-color (residual with the Mox's own coefficient removed)."""
    out = []
    w = np.array([r["games"] for r in runs], float)
    for mox, col in MOX_COLOR.items():
        if mox not in cards:
            continue
        b = beta.copy()
        b[cards.index(mox)] = 0.0
        resid = residuals(X, C, y, w, b)
        on = np.array([mox in r["maindeck"] and col in r["main_colors"] for r in runs])
        off = np.array([mox in r["maindeck"] and col not in r["main_colors"] for r in runs])
        none = np.array([mox not in r["maindeck"] for r in runs])
        out.append({"mox": mox, "on_color_decks": int(on.sum()), "off_color_decks": int(off.sum()),
                    "on_color_pts": wmean(resid, w, on)[0], "off_color_pts": wmean(resid, w, off)[0],
                    "without_pts": wmean(resid, w, none)[0], "coefficient_pts": round(float(beta[cards.index(mox)]) * 100, 2)})
    return out


def deck_pitfalls(lr: dict) -> list[dict]:
    out = []
    pl = lr["per_lane"]
    for lane, v in pl.items():
        for g, x in (v.get("by_mix") or {}).items():
            if x.get("vs_expected_pts") is not None and x["vs_expected_pts"] < -1:
                out.append({"pitfall": f"{lane}: {g}", "decks": x["decks"], "vs_expected_pts": x["vs_expected_pts"],
                            "se_pts": x["se_pts"]})
    for key, label, bins in (("splash", "single splash color with sources", "splash_sources"),):
        for x in lr["mana"][key]:
            if x["vs_expected_pts"] is not None and x["vs_expected_pts"] < -0.5:
                out.append({"pitfall": f"{label} {x[bins]}", "decks": x["decks"], "vs_expected_pts": x["vs_expected_pts"],
                            "se_pts": x["se_pts"]})
    for x in lr["mana"]["spell_colors"]:
        if x["bin"] == "4+":
            out.append({"pitfall": "4+ colors with spells", "decks": x["decks"], "vs_expected_pts": x["vs_expected_pts"], "se_pts": x["se_pts"]})
    for x in lr["mana"]["shortfall_by_bin"]:
        if x["bin"] == "20%+":
            out.append({"pitfall": "castability shortfall 20%+", "decks": x["decks"], "vs_expected_pts": x["vs_expected_pts"], "se_pts": x["se_pts"]})
    for x in lr["finishers_control"]["by_count"]:
        if x["bin"] in ("0", "1", "2"):
            out.append({"pitfall": f"control deck with {x['bin']} finisher(s)", "decks": x["decks"],
                        "vs_expected_pts": x["vs_expected_pts"], "se_pts": x["se_pts"]})
    return out


def skilled_fit(min_skill: float = 0.60, path=None, log=print) -> dict:
    """The same card-contribution ridge refit on decks of ``min_skill``+ drafters only (same penalty,
    so values are shrunk more than the pooled fit's). Writes ``card_value_60plus.json``:
    {"min_skill", "decks", "alpha", "cards": {name: pts}}. Used by the deck judge to keep only negative
    key cards that are negative for strong drafters too."""
    from cubebot import deckfeatures as dfx
    from cubebot.decks import read_jsonl

    runs = [r for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl") if r.get("games")]
    counts = defaultdict(int)
    for r in runs:
        for n in r["maindeck"]:
            counts[n] += 1
    cards = sorted(n for n, k in counts.items() if n not in dfx.BASIC_COLOR and k >= 30)

    def sk(r):
        try:
            return float(r["skill"])
        except (TypeError, ValueError):
            return -1.0

    sub = [r for r in runs if sk(r) >= min_skill]
    alpha = json.loads((config.DERIVED_DIR / "card_value.json").read_text(encoding="utf-8"))["method"]["ridge_alpha"]
    X, C, y, w = design(sub, cards)
    beta = fit_contrib(X, C, y, w, alpha)
    out = {"min_skill": min_skill, "decks": len(sub), "alpha": alpha,
           "cards": {c: round(float(b) * 100, 3) for c, b in zip(cards, beta)}}
    path = path or config.DERIVED_DIR / "card_value_60plus.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"skilled fit: {len(sub)} decks, {len(cards)} cards -> {path}")
    return out
