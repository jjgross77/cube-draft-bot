"""Stage 2: a contextual deck scorer on 17Lands Powered Cube decks, same decks, test split and cross-fitted card
power as the current outcome model (evaluators.outcome.train).

score(deck) = bias + 0.1 * mean_i v_i + 0.1 * g(deck features), with v_i = f(card i's contextual embedding from the
pretrained encoder, card i's base power). The deck features are the current outcome model's (power, lanes, roles,
curve, mana, skill), so the set model adds context on top of what the current model sees. Target: game win rate,
weighted by games. The encoder is frozen (or lightly fine-tuned); ~5k training decks call for heavy regularization.

Evaluation (as in #94): on the held-out test drafts, AUC of 6-7 win vs 0-1 win decks and r with game win rate,
against the current outcome model plus cohesion, with paired bootstrap CIs; plus a 50/50 ensemble.
"""

from __future__ import annotations

import json
import pickle
import zlib

import numpy as np
import torch
from torch import nn

from cubebot.setmodel import data as D
from cubebot.setmodel.model import ValueHead, load

S2 = D.OUT / "s2_data.pkl"


def prepare(log=print) -> dict:
    """Features, card lists and cross-fitted card power for every 17Lands run, cached."""
    if S2.exists():
        return pickle.load(open(S2, "rb"))
    from cubebot import config, deckfeatures as dfx, lanes
    from cubebot.__main__ import _raw_17l
    from cubebot.decks import read_jsonl
    from cubebot.evaluators import cohesion
    from cubebot.evaluators.context import load_or_build
    from cubebot.evaluators.outcome import HIGH_SKILL, TEST_PCT, OutcomeModel, _batch001_keys, deck_features

    ctx = load_or_build(_raw_17l("game"))
    om = OutcomeModel.load()
    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    test = np.array([zlib.crc32(r["draft_id"].encode()) % 100 < TEST_PCT for r in runs])
    test_ids = {r["draft_id"] for r, t in zip(runs, test) if t}
    game = _raw_17l("game")
    g = lanes.gih_win_rates(game, lambda d: 2 if d in test_ids else zlib.crc32(d.encode()) & 1)
    g_all = lanes.gih_win_rates(game, lambda d: 1 if d in test_ids else 0)[0]
    rates_fold = {f: {n: wr for n, (_, wr) in g.get(f, {}).items()} for f in (0, 1)}
    rates_test = {n: wr for n, (_, wr) in g_all.items()}
    vidx = D.name_index()
    names = om.names
    excl = _batch001_keys()
    out = {k: [] for k in ("X", "Xhi", "idx", "power", "y", "w", "rw", "test", "key", "base", "base_hi", "draft", "missing")}
    for r, t in zip(runs, test):
        sk = None if r["skill"] in ("unknown", "") else float(r["skill"])
        rates = rates_test if t else rates_fold[1 - (zlib.crc32(r["draft_id"].encode()) & 1)]
        x = deck_features(r["maindeck"], ctx, sk, rates)
        xh = x.copy()
        xh[names.index("skill")], xh[names.index("skill_missing")] = HIGH_SKILL, 0
        adj = cohesion.win_rate_adjustment(r["maindeck"], ctx)
        ids, pw, miss = [], [], 0
        for n, k in r["maindeck"].items():
            if n in dfx.BASIC_COLOR:
                continue
            i = vidx.get(n) or vidx.get(n.split(" // ")[0])
            if i is None:
                miss += k
                continue
            ids += [i] * k
            pw += [ctx.power(n, rates)] * k
        out["X"].append(x); out["Xhi"].append(xh); out["idx"].append(ids[:D.MAX_CARDS]); out["power"].append(pw[:D.MAX_CARDS])
        out["y"].append(r["wins"] / r["games"]); out["w"].append(r["games"]); out["rw"].append(r["run_wins"])
        out["test"].append(bool(t)); out["key"].append(r["key"]); out["draft"].append(r["draft_id"])
        out["base"].append(float(om.predict(x[None])[0]) + adj); out["base_hi"].append(float(om.predict(xh[None])[0]) + adj)
        out["missing"].append(miss)
    out = {k: (np.array(v) if k not in ("idx", "power") else v) for k, v in out.items()}
    out["excl"] = np.isin(out["key"], list(excl))
    out["feature_names"] = names
    pickle.dump(out, open(S2, "wb"))
    log(f"{len(runs)} runs, {int(out['test'].sum())} test, cards missing from vocab: {int(out['missing'].sum())}")
    return out


def pad(lists, fill=0.0, dtype=np.float32):
    a = np.full((len(lists), D.MAX_CARDS), fill, dtype)
    for i, l in enumerate(lists):
        a[i, :len(l)] = l
    return a


@torch.no_grad()
def embed(encoder, idx: np.ndarray, device="cuda", bs: int = 1024, context: bool = True) -> np.ndarray:
    """Contextual card embeddings (or, with ``context=False``, each card's own encoding, no attention)."""
    encoder.eval()
    out = []
    for s in range(0, len(idx), bs):
        x = torch.tensor(idx[s:s + bs], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append((encoder(x) if context else encoder.cards(x)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def auc(pos, neg) -> float:
    from cubebot.evaluators.outcome import auc as _auc

    return float(_auc(pos, neg))


def fit_head(H, P, M, X, y, w, tr, va, d, seed=0, epochs=200, lr=1e-3, wd=1e-2, log=None):
    torch.manual_seed(seed)
    dev = "cuda"
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)  # noqa: E731
    head = ValueHead(d, X.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    Ht, Pt, Mt, Xt, yt, wt = T(H.astype(np.float32)), T(P), T(M), T(X), T(y), T(w)
    best, best_state, bad = 1e9, None, 0
    tri = torch.tensor(np.nonzero(tr)[0], device=dev)
    vai = torch.tensor(np.nonzero(va)[0], device=dev)
    for ep in range(epochs):
        head.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            pred, _ = head(Ht[b], Pt[b], Mt[b], Xt[b])
            loss = (wt[b] * (pred - yt[b]) ** 2).sum() / wt[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            pv, _ = head(Ht[vai], Pt[vai], Mt[vai], Xt[vai])
            vl = float((wt[vai] * (pv - yt[vai]) ** 2).sum() / wt[vai].sum())
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    head.load_state_dict(best_state)
    head.eval()
    return head


def run(encoder_name: str = "stage1", seeds: int = 5, log=print, mode: str = "full") -> dict:
    """mode: full (contextual embeddings), no_context (each card's own encoding: same inputs, no attention over the
    deck), no_cards (deck features and the head only), fit (full plus the encoder fit features in the deck term)."""
    dat = prepare(log)
    c = D.load_cards()
    text = torch.tensor(c["text"].astype(np.float32), device="cuda")
    feats = torch.tensor(c["feats"], device="cuda")
    enc = load(D.OUT / f"encoder_{encoder_name}.pt", text, feats, "cuda")
    idx = pad(dat["idx"], 0, np.int64)
    P = pad(dat["power"], 0.0)
    M = (idx != 0).astype(np.float32)
    H = embed(enc, idx, context=(mode != "no_context"))
    if mode == "no_cards":
        H = np.zeros_like(H)
    log(f"embedded {len(idx)} decks")
    test = dat["test"]
    X = dat["X"].astype(np.float32)
    Xhi = dat["Xhi"].astype(np.float32)
    if mode == "fit":  # encoder fit features (cubebot.setmodel.fit) appended to the deck term's inputs
        from cubebot.setmodel import fit as FT

        ff_path = D.OUT / f"s2_fit_feats_{encoder_name}.npy"
        if ff_path.exists():
            FF = np.load(ff_path)
        else:
            FF = np.concatenate([FT.features_from_ids(FT.get(encoder_name), [list(map(int, d)) for d in dat["idx"][s0:s0 + 500]])
                                 for s0 in range(0, len(dat["idx"]), 500)])
            np.save(ff_path, FF)
        log(f"fit features: mean {FF.mean(0).round(3).tolist()}")
        X, Xhi = np.concatenate([X, FF], 1), np.concatenate([Xhi, FF], 1)
    mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-6
    Xs, Xhs = (X - mu) / sd, (Xhi - mu) / sd
    pmu = P[M > 0].mean()
    Pc = (P - pmu) * 10 * M
    rng = np.random.default_rng(0)
    drafts = dat["draft"]
    inner_va = np.array([zlib.crc32((d + "va").encode()) % 10 == 0 for d in drafts]) & ~test
    inner_tr = ~test & ~inner_va
    preds, preds_hi, heads = [], [], []
    for s in range(seeds):
        head = fit_head(H, Pc, M, Xs, dat["y"], dat["w"], inner_tr, inner_va, enc.cfg.d, seed=s)
        heads.append(head)
        log(f"head {s} fitted")
        with torch.no_grad():
            T = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")  # noqa: E731
            p, _ = head(T(H.astype(np.float32)), T(Pc), T(M), T(Xs))
            ph, _ = head(T(H.astype(np.float32)), T(Pc), T(M), T(Xhs))
        preds.append(p.cpu().numpy()); preds_hi.append(ph.cpu().numpy())
    sm, sm_hi = np.mean(preds, 0), np.mean(preds_hi, 0)
    res = evaluate(dat, sm, sm_hi, rng)
    res["mode"] = mode
    tag = encoder_name + ("" if mode == "full" else "_" + mode)
    if mode not in ("full", "fit"):
        (D.OUT / f"stage2_{tag}.json").write_text(json.dumps(res, indent=1))
        np.savez(D.OUT / f"s2_preds_{tag}.npz", sm=sm, sm_hi=sm_hi)
        log(json.dumps(res, indent=1))
        return res
    torch.save({"heads": [h.state_dict() for h in heads], "mu": mu, "sd": sd, "pmu": pmu, "encoder": encoder_name,
                "d": enc.cfg.d, "n_deck": X.shape[1], "fit_feats": mode == "fit",
                # for the ensemble backend: z-score both models on the test decks (high skill), average, map back
                "ens": {"cur_mu": float(dat["base_hi"][test].mean()), "cur_sd": float(dat["base_hi"][test].std()),
                        "set_mu": float(sm_hi[test].mean()), "set_sd": float(sm_hi[test].std())}},
               D.OUT / f"scorer_{tag}.pt")
    np.savez(D.OUT / f"s2_preds_{tag}.npz", sm=sm, sm_hi=sm_hi)
    (D.OUT / f"stage2_{tag}.json").write_text(json.dumps(res, indent=1))
    log(json.dumps(res, indent=1))
    return res


def evaluate(dat, sm, sm_hi, rng, n_boot: int = 1000) -> dict:
    test, excl = dat["test"], dat["excl"]
    rw, y = dat["rw"].astype(float), dat["y"]
    base, base_hi = dat["base"], dat["base_hi"]
    t = test & ~excl
    hi, lo = t & (rw >= 6), t & (rw <= 1)
    zs = lambda a: (a - a[test].mean()) / a[test].std()  # noqa: E731
    ens, ens_hi = (zs(base) + zs(sm)) / 2, (zs(base_hi) + zs(sm_hi)) / 2
    models = {"current": (base, base_hi), "set_model": (sm, sm_hi), "ensemble": (ens, ens_hi)}

    def stats(a, ah, ix):
        h, l = hi & ix, lo & ix
        return {"auc_actual_skill": auc(a[h], a[l]), "auc_high_skill": auc(ah[h], ah[l]),
                "r_game_wr": float(np.corrcoef(a[test & ix], y[test & ix])[0, 1]),
                "r_game_wr_high_skill": float(np.corrcoef(ah[test & ix], y[test & ix])[0, 1])}

    allix = np.ones(len(test), bool)
    out = {"n_test": int(test.sum()), "hi": int(hi.sum()), "lo": int(lo.sum()),
           "models": {k: stats(a, ah, allix) for k, (a, ah) in models.items()}}
    # paired bootstrap over test decks
    ti = np.nonzero(test)[0]
    diffs = {k: [] for k in ("set_model", "ensemble")}
    for _ in range(n_boot):
        bs = rng.choice(ti, len(ti))
        ix = np.zeros(len(test), bool)
        cnt = np.bincount(bs, minlength=len(test))
        ix[cnt > 0] = True
        # weight by multiplicity: expand
        sel = np.repeat(np.arange(len(test)), cnt)
        h, l = sel[hi[sel]], sel[lo[sel]]
        b0, b0h = auc(base[h], base[l]), auc(base_hi[h], base_hi[l])
        r0h = np.corrcoef(base_hi[sel], y[sel])[0, 1]
        for k in diffs:
            a, ah = models[k]
            diffs[k].append((auc(a[h], a[l]) - b0, np.corrcoef(a[sel], y[sel])[0, 1] - np.corrcoef(base[sel], y[sel])[0, 1],
                             auc(ah[h], ah[l]) - b0h, np.corrcoef(ah[sel], y[sel])[0, 1] - r0h))
    for k, v in diffs.items():
        v = np.array(v)
        out[f"{k}_minus_current"] = {"auc": [round(float(np.mean(v[:, 0])), 4), round(float(np.percentile(v[:, 0], 2.5)), 4),
                                             round(float(np.percentile(v[:, 0], 97.5)), 4)],
                                     "r": [round(float(np.mean(v[:, 1])), 4), round(float(np.percentile(v[:, 1], 2.5)), 4),
                                           round(float(np.percentile(v[:, 1], 97.5)), 4)],
                                     "auc_high_skill": [round(float(np.mean(v[:, 2])), 4), round(float(np.percentile(v[:, 2], 2.5)), 4),
                                                        round(float(np.percentile(v[:, 2], 97.5)), 4)],
                                     "r_high_skill": [round(float(np.mean(v[:, 3])), 4), round(float(np.percentile(v[:, 3], 2.5)), 4),
                                                      round(float(np.percentile(v[:, 3], 97.5)), 4)]}
    return out


if __name__ == "__main__":
    import sys

    run(sys.argv[1] if len(sys.argv) > 1 else "stage1", log=lambda s: print(s, flush=True),
        mode=sys.argv[2] if len(sys.argv) > 2 else "full")
