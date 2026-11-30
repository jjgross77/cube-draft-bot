"""Orchestration for ``python -m cubebot lanes``: fit lanes, compute stats, answer the
lane-focus question, and write data/derived/lanes.json + labeling/lanes_report.html."""

from __future__ import annotations

import json
import time
import warnings
import zlib
from pathlib import Path

import numpy as np

from cubebot import lanes
from cubebot.decks import read_jsonl

SKILL_GROUPS = [("below .50", 0.0, 0.5), (".50-.58", 0.5, 0.6), (".60+", 0.6, 1.01)]


def _skill_group(skill: str) -> str:
    try:
        v = float(skill)
    except (TypeError, ValueError):
        return "unknown"
    return next(name for name, lo, hi in SKILL_GROUPS if lo <= v < hi)


def load_cards(path: Path) -> dict[str, dict]:
    import pandas as pd

    df = pd.read_parquet(path)
    cards = {}
    for r in df.to_dict("records"):
        cards[r["name"]] = {"types": list(r["types"]), "cmc": float(r["cmc"]), "tags": list(r["tags"]),
                            "colors": r["colors"], "embedding": np.asarray(r["embedding"], dtype=np.float32)}
    return cards


def run(derived: Path, game_path: Path, report_path: Path, *, k: int = 15, n_functions: int = 60,
        fit_17l: int = 8000, n_boot: int = 5, seed: int = 0, log=print) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import NMF
    from sklearn.metrics import adjusted_rand_score

    warnings.filterwarnings("ignore", category=Warning, module="sklearn")
    t0 = time.time()
    cards = load_cards(derived / "card_features.parquet")
    runs = read_jsonl(derived / "runs_17lands.jsonl")
    lsv = read_jsonl(derived / "decks_lsvcube.jsonl")
    log(f"{len(cards)} cards, {len(runs)} 17Lands finished runs, {len(lsv)} LSVCube built decks")

    # 1. card functions from color-neutral text embeddings (nonland cards)
    names = sorted(n for n, c in cards.items() if not lanes.is_land(c))
    E = np.stack([cards[n]["embedding"] for n in names])
    fkm = KMeans(n_functions, n_init=5, random_state=seed).fit(E)
    card_function = dict(zip(names, map(int, fkm.labels_)))
    fn_members: dict[int, list[str]] = {}
    for n, f in card_function.items():
        fn_members.setdefault(f, []).append(n)
    # name each function by the cards nearest its centroid
    fn_label = {}
    for f, members in fn_members.items():
        idx = [names.index(m) for m in members]
        d = np.linalg.norm(E[idx] - fkm.cluster_centers_[f], axis=1)
        fn_label[f] = [members[i] for i in np.argsort(d)[:3]]

    # 2. deck matrix; fit on a balanced sample (all LSV decks + fit_17l 17Lands runs)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(len(runs), min(fit_17l, len(runs)), replace=False)
    fit_decks = [runs[i] for i in fit_idx] + lsv
    Xf, vocab = lanes.deck_matrix(fit_decks, cards, card_function)
    Xf_t = lanes.tfidf_rows(Xf)
    X17, _ = lanes.deck_matrix(runs, cards, card_function, vocab)
    XL, _ = lanes.deck_matrix(lsv, cards, card_function, vocab)
    # IDF must come from the fit set so all decks share one scale
    n = Xf.shape[0]
    idf = np.log((1 + n) / (1 + (Xf > 0).sum(axis=0))) + 1

    def transform_input(X):
        W = X * idf
        nrm = np.linalg.norm(W, axis=1, keepdims=True)
        return W / np.where(nrm == 0, 1, nrm)

    # 3. lanes: NMF (soft) + k-means for comparison; stability by bootstrap ARI
    nmf = NMF(k, init="nndsvda", random_state=seed, max_iter=1000).fit(Xf_t)
    M17 = lanes.soft_membership(nmf.transform(transform_input(X17)))
    ML = lanes.soft_membership(nmf.transform(transform_input(XL)))
    ari_nmf = lanes.bootstrap_ari(
        lambda a, b, s: NMF(k, init="nndsvda", random_state=s, max_iter=1000).fit(a).transform(b).argmax(1),
        Xf_t, n_boot=n_boot, seed=seed)
    km = KMeans(k, n_init=5, random_state=seed).fit(Xf_t)
    ari_km = lanes.bootstrap_ari(lambda a, b, s: KMeans(k, n_init=3, random_state=s).fit(a).predict(b),
                                 Xf_t, n_boot=n_boot, seed=seed)
    agree = adjusted_rand_score(km.labels_, lanes.soft_membership(nmf.transform(Xf_t)).argmax(1))
    log(f"lanes fit in {time.time() - t0:.0f}s: NMF ARI {ari_nmf:.3f}, k-means ARI {ari_km:.3f}, NMF vs k-means {agree:.3f}")

    # 4. per-lane stats
    colors17 = [r["main_colors"] or "?" for r in runs]
    colorsL = [lanes.deck_colors(d["maindeck"], cards) or "?" for d in lsv]
    gwr = np.array([r["wins"] / r["games"] for r in runs])
    rwins = np.array([r["run_wins"] for r in runs], dtype=float)
    skill = [_skill_group(r["skill"]) for r in runs]
    base = {"game_win_rate": round(float(gwr.mean()), 4), "mean_run_wins": round(float(rwins.mean()), 3)}
    HIGH = 0.4
    top17 = M17.argmax(axis=1)
    out_lanes = []
    for j in range(k):
        comp = nmf.components_[j]
        top_tok = [vocab[i] for i in np.argsort(-comp)[:8]]
        described = [t if not t.startswith("fn:") else "function: " + ", ".join(fn_label[int(t[3:])]) for t in top_tok]
        w17, wL = M17[:, j], ML[:, j]
        lift17 = lanes.card_lift(runs, w17, min_decks=30, top=15)
        liftL = lanes.card_lift(lsv, wL, min_decks=10, top=15)
        hi = top17 == j  # decks whose strongest lane is this one
        res = {"decks": int(hi.sum())}
        if hi.any():
            res.update(game_win_rate=round(float(gwr[hi].mean()), 4), mean_run_wins=round(float(rwins[hi].mean()), 3),
                       trophy_rate=round(float((rwins[hi] >= 7).mean()), 4))
            res["by_skill"] = {}
            for g in [s[0] for s in SKILL_GROUPS]:
                m = hi & (np.array(skill) == g)
                if m.sum() >= 20:
                    res["by_skill"][g] = {"decks": int(m.sum()), "game_win_rate": round(float(gwr[m].mean()), 4),
                                          "mean_run_wins": round(float(rwins[m].mean()), 3)}
        lane = {
            "lane": j,
            "name": lanes.provisional_name(top_tok, [c["card"] for c in (lift17 + liftL)][:2]) + " (provisional)",
            "descriptors": described,
            "share": {"arena_17lands": round(float(w17.mean()), 4), "lsvcube": round(float(wL.mean()), 4)},
            "high_membership_decks": {"arena_17lands": int((w17 >= HIGH).sum()), "lsvcube": int((wL >= HIGH).sum())},
            "top_lane_decks": {"arena_17lands": int(hi.sum()), "lsvcube": int((ML.argmax(axis=1) == j).sum())},
            "top_cards": {"arena_17lands": lift17, "lsvcube": liftL},
            "colors": {"arena_17lands": lanes.weighted_hist(colors17, w17, top=8),
                       "lsvcube": lanes.weighted_hist(colorsL, wL, top=8)},
            "curve": {"arena_17lands": lanes.curve(runs, w17, cards), "lsvcube": lanes.curve(lsv, wL, cards)},
            "results_17lands_top_lane": res,
        }
        out_lanes.append(lane)
    # name from the cards common to both cubes when possible
    for lane in out_lanes:
        a = [c["card"] for c in lane["top_cards"]["arena_17lands"]]
        b = [c["card"] for c in lane["top_cards"]["lsvcube"]]
        shared = [c for c in a if c in b]
        toks = [t for t in lane["descriptors"] if t.startswith("tag:")]
        lane["shared_top_cards"] = shared
        lane["name"] = lanes.provisional_name(toks, (shared + a + b)[:2]) + " (provisional)"
        s17, sL = lane["share"]["arena_17lands"], lane["share"]["lsvcube"]
        lane["cube_presence"] = ("both" if min(s17, sL) >= 0.02 else
                                 "mostly Arena" if s17 >= 0.02 else "mostly LSV" if sL >= 0.02 else "rare in both")
        lane["share_ratio_lsv_over_arena"] = round(sL / s17, 2) if s17 else None
    order = sorted(range(k), key=lambda j: -(out_lanes[j]["share"]["arena_17lands"] + out_lanes[j]["share"]["lsvcube"]))
    out_lanes = [out_lanes[j] for j in order]

    # 5. does lane focus win more than a pile of good cards? (17Lands, cross-fitted card power)
    log("computing cross-fitted GIH win rates for card power ...")
    fold_of = lambda d: zlib.crc32(d.encode()) & 1  # noqa: E731
    gih = lanes.gih_win_rates(game_path, fold_of)
    fold_default = {f: float(np.mean([wr for _, wr in r.values()])) for f, r in gih.items()}
    power = np.array([lanes.deck_power(r["maindeck"], gih[1 - fold_of(r["draft_id"])], cards,
                                       fold_default[1 - fold_of(r["draft_id"])]) for r in runs])
    conc = lanes.concentration(M17)
    top_share = M17.max(axis=1)
    n_colors = np.array([len(c.strip("?")) for c in colors17], dtype=float)
    sk = np.array([float(r["skill"]) if r["skill"] not in ("unknown", "") else np.nan for r in runs])
    sk_missing = np.isnan(sk).astype(float)
    sk = np.where(np.isnan(sk), np.nanmean(sk), sk)

    def z(v):
        return (v - v.mean()) / (v.std() or 1)

    design = np.column_stack([z(power), z(conc), z(sk), sk_missing, z(n_colors)])
    names_ = ["card_power_z", "lane_concentration_z", "drafter_skill_z", "skill_missing", "n_colors_z"]
    focus = {
        "question": "Do lane-concentrated decks win more than piles of good cards, controlling for card power?",
        "data": f"{len(runs)} finished 17Lands Powered Cube PremierDraft runs (single build)",
        "card_power": "mean 17Lands GIH win rate of the deck's nonland cards, cross-fitted: "
                      "rates from the other half of drafts (crc32(draft_id) parity), so a deck's own games never count",
        "concentration": "1 - normalized entropy of the deck's lane mixture (1 = all one lane)",
        "game_win_rate_model": lanes.ols(gwr, design, names_),
        "run_wins_model": lanes.ols(rwins, design, names_),
        "top_lane_share_model": lanes.ols(gwr, np.column_stack([z(power), z(top_share), z(sk), sk_missing, z(n_colors)]),
                                          ["card_power_z", "top_lane_share_z", "drafter_skill_z", "skill_missing", "n_colors_z"]),
        "terciles_game_win_rate": lanes.tercile_table(power, conc, gwr),
        "correlation_power_concentration": round(float(np.corrcoef(power, conc)[0, 1]), 3),
    }
    base_design = np.column_stack([z(power), z(sk), sk_missing, z(n_colors)])
    A = np.column_stack([np.ones(len(gwr)), base_design])
    resid = gwr - A @ np.linalg.lstsq(A, gwr, rcond=None)[0]
    for lane in out_lanes:
        m = top17 == lane["lane"]
        r = lane["results_17lands_top_lane"]
        if m.sum() >= 30:
            r["vs_expected_pts"] = round(float(resid[m].mean()) * 100, 2)
            r["vs_expected_se_pts"] = round(float(resid[m].std() / np.sqrt(m.sum())) * 100, 2)
        r["mean_card_power"] = round(float(power[m].mean()), 4) if m.any() else None
    c = focus["game_win_rate_model"]["coef"]
    focus["summary"] = (
        f"+1 SD card power: {c['card_power_z']['beta'] * 100:+.2f} pts game win rate (t={c['card_power_z']['t']}); "
        f"+1 SD lane concentration: {c['lane_concentration_z']['beta'] * 100:+.2f} pts (t={c['lane_concentration_z']['t']}), "
        f"holding card power, drafter skill and number of colors fixed.")
    log(focus["summary"])

    result = {
        "method": {
            "cards": len(cards), "card_functions": n_functions, "vocabulary": vocab,
            "functions": {str(f): fn_label[f] for f in sorted(fn_label)},
            "fit_decks": {"arena_17lands_sample": int(len(fit_idx)), "lsvcube": len(lsv)},
            "k": k, "model": "NMF on TF-IDF of color-free deck descriptors; soft membership = normalized NMF weights",
            "high_membership_threshold": HIGH,
            "stability_bootstrap_ari": {"nmf": round(ari_nmf, 3), "kmeans": round(ari_km, 3),
                                        "nmf_vs_kmeans_agreement": round(float(agree), 3)},
            "k_scan_bootstrap_ari_nmf": K_SCAN_NOTE,
        },
        "baseline_17lands": base,
        "lanes": out_lanes,
        "only_in_one_cube": [{"name": l["name"], "presence": l["cube_presence"], "share": l["share"]}
                             for l in out_lanes if l["cube_presence"] != "both"],
        "lane_focus_vs_card_power": focus,
        "deck_membership_examples": {
            "arena_17lands": [{"draft_id": r["draft_id"], "final_record": r["final_record"],
                               "lanes": {str(order.index(j)): round(float(M17[i, j]), 3) for j in np.argsort(-M17[i])[:3]}}
                              for i, r in enumerate(runs[:5])],
        },
    }
    (derived / "lanes.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    # per-deck memberships for later phases (lane ids follow the report's order)
    np.savez_compressed(derived / "lane_membership.npz",
                        arena_keys=np.array([r["key"] for r in runs]), arena=M17[:, order].astype(np.float32),
                        lsv_keys=np.array([d["key"] for d in lsv]), lsv=ML[:, order].astype(np.float32))
    from cubebot.lanes_report import write_report

    write_report(result, report_path)
    log(f"done in {time.time() - t0:.0f}s")
    return result


# Measured during development (5 bootstraps, 60 card functions, NMF on 14k decks).
K_SCAN_NOTE = {"12": 0.718, "14": 0.642, "16": 0.585, "18": 0.337, "20": 0.228, "24": 0.324, "30": 0.155,
               "kmeans": {"12": 0.801, "14": 0.747, "16": 0.721, "18": 0.628, "20": 0.635, "24": 0.549, "30": 0.508},
               "gmm_pca20": {"12": 0.691, "14": 0.658, "16": 0.585, "18": 0.58, "20": 0.519, "24": 0.567, "30": 0.516}}
