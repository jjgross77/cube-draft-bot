"""Archetype lanes shared across cubes.

Pipeline (see ``python -m cubebot lanes``):

1. Card "functions": cluster the color-neutral oracle-text embeddings of every
   card in either cube into ``n_functions`` groups (k-means). Together with
   Tagger tags, card types and mana value, these are the vocabulary decks are
   described in. Nothing in it is a color or a card name, so it transfers
   between cubes.
2. Deck matrix: each deck (17Lands finished runs + LSVCube built decks) becomes
   a non-negative vector of counts over that vocabulary (nonland cards only).
3. Lanes: NMF on the TF-IDF-weighted, row-normalized deck matrix. A deck's
   lane membership is its NMF weights normalized to sum to 1 (soft). k-means
   and a GMM on the same matrix are fit for comparison, and k is chosen by
   bootstrap stability (adjusted Rand index of hard assignments).
4. Per-lane stats: card lift per cube, colors, curve, share of each cube,
   17Lands results by skill.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np

BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"}
TYPES = ["Creature", "Planeswalker", "Instant", "Sorcery", "Artifact", "Enchantment", "Battle"]
CMC_BINS = ["cmc0", "cmc1", "cmc2", "cmc3", "cmc4", "cmc5", "cmc6+"]
COLORS = "WUBRG"


# ---------------------------------------------------------------- decks

def is_built_deck(maindeck: dict[str, int], lo: int = 36, hi: int = 42, min_basics: int = 3) -> bool:
    """Cube Cobra 'decks' are often whole unbuilt pools (45 cards, no basics).
    A built 40-card deck has roughly 36-42 cards including a few basics."""
    n = sum(maindeck.values())
    basics = sum(v for k, v in maindeck.items() if k in BASICS)
    return lo <= n <= hi and basics >= min_basics


def card_names(decks: Iterable[dict]) -> set[str]:
    return {n for d in decks for n in d["maindeck"]}


# ---------------------------------------------------------------- vocabulary

def cmc_bin(cmc: float) -> str:
    return CMC_BINS[min(int(cmc), 6)]


def card_tokens(card: dict, function_id: int | None) -> list[str]:
    """Color-free descriptors of one card: function cluster, tags, types, mana value."""
    toks = [f"fn:{function_id}"] if function_id is not None else []
    toks += [f"tag:{t}" for t in card.get("tags") or []]
    toks += [f"type:{t}" for t in card.get("types") or [] if t in TYPES]
    if "Land" not in (card.get("types") or []):
        toks.append(cmc_bin(card.get("cmc", 0)))
    return toks


def is_land(card: dict | None) -> bool:
    return bool(card) and "Land" in (card.get("types") or []) and "Creature" not in card.get("types", [])


def deck_matrix(decks: Sequence[dict], cards: dict[str, dict], card_function: dict[str, int],
                vocab: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Count matrix decks x vocabulary over nonland cards (lands are mostly color, not function)."""
    rows = []
    for d in decks:
        c: Counter = Counter()
        for name, n in d["maindeck"].items():
            card = cards.get(name)
            if card is None or name in BASICS or is_land(card):
                continue
            for t in card_tokens(card, card_function.get(name)):
                c[t] += n
        rows.append(c)
    if vocab is None:
        vocab = sorted({t for c in rows for t in c})
    idx = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    for r, c in enumerate(rows):
        for t, v in c.items():
            if t in idx:
                X[r, idx[t]] = v
    return X, vocab


def tfidf_rows(X: np.ndarray) -> np.ndarray:
    """TF-IDF with smooth IDF, then L2-normalize rows (keeps values non-negative for NMF)."""
    n = X.shape[0]
    df = (X > 0).sum(axis=0)
    idf = np.log((1 + n) / (1 + df)) + 1
    W = X * idf
    norm = np.linalg.norm(W, axis=1, keepdims=True)
    return W / np.where(norm == 0, 1, norm)


def soft_membership(W: np.ndarray) -> np.ndarray:
    s = W.sum(axis=1, keepdims=True)
    return W / np.where(s == 0, 1, s)


def concentration(M: np.ndarray) -> np.ndarray:
    """1 - normalized entropy of each deck's lane mixture: 1 = one lane, 0 = spread evenly."""
    k = M.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(M > 0, M * np.log(M), 0.0), axis=1)
    return 1 - ent / math.log(k)


# ---------------------------------------------------------------- stability

def bootstrap_ari(fit_predict, X: np.ndarray, n_boot: int = 5, frac: float = 0.8, seed: int = 0) -> float:
    """Mean adjusted Rand index between hard labels of models fit on random subsamples,
    compared on the full data. ``fit_predict(X_fit, X_all, seed)`` returns labels for X_all."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(seed)
    labels = []
    for b in range(n_boot):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        labels.append(fit_predict(X[idx], X, int(rng.integers(1 << 31))))
    scores = [adjusted_rand_score(labels[i], labels[j]) for i in range(n_boot) for j in range(i + 1, n_boot)]
    return float(np.mean(scores))


# ---------------------------------------------------------------- lane stats

def card_lift(decks: Sequence[dict], weights: np.ndarray, min_decks: float = 15, top: int = 15,
              exclude: set[str] = BASICS) -> list[dict]:
    """Cards over-represented in a lane: P(card | lane) / P(card), lane weighted by membership."""
    total = float(len(decks))
    wsum = float(weights.sum())
    if wsum <= 0:
        return []
    base: Counter = Counter()
    inlane: dict[str, float] = defaultdict(float)
    for d, w in zip(decks, weights):
        for name in d["maindeck"]:
            if name in exclude:
                continue
            base[name] += 1
            inlane[name] += float(w)
    out = []
    for name, wn in inlane.items():
        if wn < min_decks:
            continue
        p_lane = wn / wsum
        p_all = base[name] / total
        out.append({"card": name, "lift": round(p_lane / p_all, 2), "in_lane_rate": round(p_lane, 3),
                    "base_rate": round(p_all, 3)})
    out.sort(key=lambda r: (-r["lift"], -r["in_lane_rate"]))
    return out[:top]


def weighted_hist(values: Sequence[str], weights: np.ndarray, top: int | None = None) -> dict[str, float]:
    acc: dict[str, float] = defaultdict(float)
    for v, w in zip(values, weights):
        acc[v] += float(w)
    tot = sum(acc.values()) or 1.0
    items = sorted(acc.items(), key=lambda kv: -kv[1])[:top]
    return {k: round(v / tot, 3) for k, v in items}


def deck_colors(maindeck: dict[str, int], cards: dict[str, dict], min_cards: int = 3) -> str:
    """Main colors from the nonland cards' colors (>= ``min_cards`` cards of that color)."""
    c: Counter = Counter()
    for name, n in maindeck.items():
        card = cards.get(name)
        if card is None or is_land(card):
            continue
        for col in card.get("colors", ""):
            c[col] += n
    return "".join(col for col in COLORS if c[col] >= min_cards)


def curve(decks: Sequence[dict], weights: np.ndarray, cards: dict[str, dict]) -> dict[str, float]:
    """Average nonland cards per deck at each mana value, weighted by membership."""
    acc = np.zeros(len(CMC_BINS))
    for d, w in zip(decks, weights):
        for name, n in d["maindeck"].items():
            card = cards.get(name)
            if card is None or is_land(card) or name in BASICS:
                continue
            acc[CMC_BINS.index(cmc_bin(card.get("cmc", 0)))] += w * n
    tot = float(weights.sum()) or 1.0
    return {b: round(v / tot, 2) for b, v in zip(CMC_BINS, acc)}


def provisional_name(top_tokens: list[str], top_cards: list[str]) -> str:
    """'tag-a / tag-b: Card1, Card2' from the lane's strongest descriptors and cards."""
    tags = [t.split(":", 1)[1] for t in top_tokens if t.startswith("tag:")][:2]
    head = " / ".join(tags) if tags else "lane"
    return f"{head}: {', '.join(top_cards[:2])}" if top_cards else head


def ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    """Ordinary least squares with an intercept and HC1 robust standard errors."""
    n = len(y)
    A = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    k = A.shape[1]
    AtA_inv = np.linalg.pinv(A.T @ A)
    meat = (A * resid[:, None] ** 2).T @ A
    cov = AtA_inv @ meat @ AtA_inv * n / max(n - k, 1)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (resid ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return {"n": n, "r2": round(float(r2), 4),
            "coef": {nm: {"beta": round(float(b), 5), "se": round(float(s), 5), "t": round(float(b / s), 2) if s else None}
                     for nm, b, s in zip(["intercept"] + names, beta, se)}}


# ---------------------------------------------------------------- card power (17Lands GIH win rate)

def gih_win_rates(game_path, fold_of=None, min_games: int = 100) -> dict:
    """Games-in-hand win rate per card (card in opening hand or drawn), optionally per fold.

    ``fold_of(draft_id) -> int`` splits drafts so each deck can be scored with
    rates computed on other drafts (cross-fitting: no leakage of its own games).
    Returns {fold: {card: (games, win_rate)}}; fold is None when ``fold_of`` is None.
    """
    import csv

    from cubebot.data import seventeenlands as sl

    counts: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with sl.open_text(game_path) as f:
        rd = csv.reader(f)
        header = next(rd)
        col = {c: i for i, c in enumerate(header)}
        names = [c[len("opening_hand_"):] for c in header if c.startswith("opening_hand_")]
        pairs = [(col[f"opening_hand_{n}"], col.get(f"drawn_{n}"), n) for n in names]
        for row in rd:
            fold = fold_of(row[col["draft_id"]]) if fold_of else None
            won = row[col["won"]].strip().lower() in ("true", "1")
            c = counts[fold]
            for oi, di, n in pairs:
                if row[oi] not in ("", "0") or (di is not None and row[di] not in ("", "0")):
                    rec = c[n]
                    rec[0] += 1
                    rec[1] += won
    return {fold: {n: (g, w / g) for n, (g, w) in c.items() if g >= min_games} for fold, c in counts.items()}


def deck_power(maindeck: dict[str, int], rates: dict[str, tuple[int, float]], cards: dict[str, dict],
               default: float) -> float:
    """Mean GIH win rate of the deck's nonland, nonbasic cards (unknown cards count as ``default``)."""
    vals = []
    for name, n in maindeck.items():
        card = cards.get(name)
        if name in BASICS or (card is not None and is_land(card)):
            continue
        vals += [rates.get(name, (0, default))[1]] * n
    return float(np.mean(vals)) if vals else default


def tercile_table(power: np.ndarray, conc: np.ndarray, y: np.ndarray) -> list[dict]:
    """Mean outcome by deck-power tercile x concentration tercile."""
    pq = np.quantile(power, [1 / 3, 2 / 3])
    cq = np.quantile(conc, [1 / 3, 2 / 3])
    pt, ct = np.digitize(power, pq), np.digitize(conc, cq)
    out = []
    for i, pname in enumerate(["low power", "mid power", "high power"]):
        row = {"power": pname}
        for j, cname in enumerate(["spread", "mixed", "focused"]):
            m = (pt == i) & (ct == j)
            row[cname] = {"n": int(m.sum()), "mean": round(float(y[m].mean()), 4) if m.any() else None}
        out.append(row)
    return out
