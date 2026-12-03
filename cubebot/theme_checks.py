"""Candidate deck-scorer checks from an expert's labeling notes, tested on 17Lands win rates
(``python -m cubebot theme-checks``).

Each check is a deck-level measurement. For finished Arena runs we regress game win rate on
the check (weighted by games), controlling for drafter skill (bucket dummies), and again also
controlling for the outcome model's prediction for the deck at a fixed pilot. A check earns a
place in the scorer only if it predicts wins beyond the outcome model (its coefficient there is
clearly non-zero, |t| >= 2.5, in the expected direction).

Checks:
- heavy_splash: splash-color spells (color needed by <= 3 spells) with 2+ pips of it or < 4 sources
- draw7_unsupported: draw-sevens (Wheel of Fortune, Timetwister, Echo of Eons, ...) in a deck with
  few hand-emptying cards (0-1 mana spells); measured as draw7 count x [cheap cards < 8]
- reanimation_without_targets: reanimation spells (incl. Recurring Nightmare) with < 2 targets
- curve_gap_2 / curve_gap_3: fewer than 4 two-drops / 3 three-drops (spells, spell//land excluded)
- colors_4plus: 4+ colors in the nonland spells
- aggro_1drops_weak_mana: 1-mana creatures whose color has < 9 sources
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from cubebot import config
from cubebot import deckfeatures as dfx

DRAW7 = {"Wheel of Fortune", "Timetwister", "Echo of Eons", "Windfall", "Time Spiral", "Day's Undoing",
         "Commit // Memory", "Molten Psyche", "Winds of Change", "Magus of the Wheel"}
ROLES = Path(__file__).resolve().parent / "resources" / "card_roles.json"


def _reanimation_sets() -> tuple[frozenset[str], frozenset[str]]:
    return _reanimation_sets_cached()


@lru_cache(maxsize=1)
def _reanimation_sets_cached() -> tuple[frozenset[str], frozenset[str]]:
    roles = json.loads(ROLES.read_text(encoding="utf-8"))["lanes"]["8"]["roles"]
    spells = {n for n, r in roles.items() if r["role"] == "enabler" and "reanimat" in r["why"].lower()
              or n in ("Recurring Nightmare", "Animate Dead", "Necromancy", "Reanimate", "Exhume")}
    targets = {n for n, r in roles.items() if r["role"] == "payoff"}
    return frozenset(spells), frozenset(targets)


def checks(deck: dict[str, int], facts: dict[str, dfx.CardFacts], rean=None) -> dict[str, float]:
    rean_spells, rean_targets = rean or _reanimation_sets()
    spells = [(facts[n], c) for n, c in deck.items() if n in facts and not facts[n].is_land and n not in dfx.BASIC_COLOR]
    mana = dfx.mana_report(deck, facts)
    heavy = 0
    for f, c in spells:
        for col, p in f.pips.items():
            if col in mana.splash_colors and (p >= 2 or mana.sources.get(col, 0.0) < 4):
                heavy += c
                break
    cheap = sum(c for f, c in spells if f.cmc <= 1 and not f.mdfc_land)
    d7 = sum(c for n, c in deck.items() if n in DRAW7)
    r_sp = sum(c for n, c in deck.items() if n in rean_spells)
    r_tg = sum(c for n, c in deck.items() if n in rean_targets)
    curve = {k: sum(c for f, c in spells if not f.mdfc_land and int(max(f.cmc, 1)) == k) for k in (1, 2, 3)}
    one_drops_weak = sum(c for f, c in spells if "Creature" in f.types and f.cmc == 1
                         and any(mana.sources.get(col, 0.0) < 9 for col in f.pips))
    return {
        "heavy_splash": float(heavy),
        "draw7_unsupported": float(d7 * (cheap < 8)),
        "draw7_any": float(d7),
        "reanimation_without_targets": float(r_sp * (r_tg < 2)),
        "reanimation_any": float(r_sp),
        "curve_gap_2": float(curve[2] < 4),
        "curve_gap_3": float(curve[3] < 3),
        "colors_4plus": float(len(mana.colors) >= 4),
        "aggro_1drops_weak_mana": float(one_drops_weak),
    }


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = np.sqrt(w)[:, None]
    Xw, yw = X * W, y * W[:, 0]
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    dof = max(1, len(y) - X.shape[1])
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(Xw.T @ Xw)
    return beta, np.sqrt(np.diag(cov))


def run(game_path: Path, log=print) -> dict:
    from cubebot.decks import read_jsonl
    from cubebot.evaluators.context import load_or_build
    from cubebot.evaluators.outcome import OutcomeModel

    ctx = load_or_build(game_path)
    om = OutcomeModel.load()
    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    rean = _reanimation_sets()
    import zlib

    from cubebot.evaluators.outcome import TEST_PCT

    rows, y, w, skill, pred, held = [], [], [], [], [], []
    for r in runs:
        if not r.get("games"):
            continue
        rows.append(checks(r["maindeck"], ctx.facts, rean))
        y.append(r["wins"] / r["games"])
        w.append(r["games"])
        skill.append(r.get("skill") or "?")
        pred.append(om.score_deck(r["maindeck"], ctx))
        held.append(zlib.crc32(r["draft_id"].encode()) % 100 < TEST_PCT)  # the outcome model's held-out decks
    names = list(rows[0])
    C = np.array([[row[k] for k in names] for row in rows])
    y, w, pred, held = np.array(y), np.array(w, float), np.array(pred), np.array(held)
    levels = sorted(set(skill))
    S = np.array([[s == lv for lv in levels[1:]] for s in skill], float)
    base = np.hstack([np.ones((len(y), 1)), S])
    out = {"decks": len(y), "heldout_decks": int(held.sum()), "checks": {}}
    for j, k in enumerate(names):
        x = C[:, [j]]
        b1, se1 = _wls(np.hstack([base, x]), y, w)
        b2, se2 = _wls(np.hstack([base, pred[:, None], x]), y, w)
        h = held
        b3, se3 = _wls(np.hstack([base[h], pred[h, None], x[h]]), y[h], w[h])
        out["checks"][k] = {
            "pts_beyond_outcome_model_heldout": round(float(b3[-1]) * 100, 2),
            "t_beyond_outcome_model_heldout": round(float(b3[-1] / se3[-1]), 2),
            "decks_flagged_or_mean": round(float((x > 0).mean()), 4), "mean": round(float(x.mean()), 3),
            "pts_skill_only": round(float(b1[-1]) * 100, 2), "t_skill_only": round(float(b1[-1] / se1[-1]), 2),
            "pts_beyond_outcome_model": round(float(b2[-1]) * 100, 2), "t_beyond_outcome_model": round(float(b2[-1] / se2[-1]), 2),
        }
        log(f"{k}: {out['checks'][k]}")
    (config.DERIVED_DIR / "theme_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
