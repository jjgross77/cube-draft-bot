import numpy as np

from cubebot import card_value as cv
from cubebot.card_value_report import MARK, append_to


def _runs(n=600, seed=0):
    rng = np.random.default_rng(seed)
    runs = []
    for i in range(n):
        deck = {f"c{j}": 1 for j in rng.choice(20, 8, replace=False)}
        good = "c0" in deck
        bad = "c1" in deck
        p = 0.5 + 0.15 * good - 0.15 * bad
        games = 8
        wins = int(rng.binomial(games, p))
        runs.append({"key": f"d{i}:0", "draft_id": f"d{i}", "maindeck": deck, "skill": "0.55",
                     "main_colors": "WR", "wins": wins, "games": games})
    return runs


def test_contributions_find_good_and_bad_cards():
    runs = _runs()
    cards = sorted({c for r in runs for c in r["maindeck"]})
    X, C, y, w = cv.design(runs, cards)
    beta = cv.fit_contrib(X, C, y, w, alpha=10)
    assert beta[cards.index("c0")] > 0.05 and beta[cards.index("c1")] < -0.05
    assert abs(beta[cards.index("c5")]) < 0.05
    res = cv.residuals(X, C, y, w, beta)
    assert abs(np.average(res, weights=w)) < 0.01


def test_wmean():
    v = np.array([0.1] * 40 + [-0.1] * 40)
    w = np.array([1.0] * 40 + [3.0] * 40)
    mu, se = cv.wmean(v, w, np.ones(80, bool))
    assert mu == -5.0 and se > 0
    assert cv.wmean(v, w, np.arange(10)) == (None, None)


def test_append_replaces_previous_section():
    r = {"method": {"decks": 1, "cards": 1, "ridge_alpha": 1, "bootstrap": 1}, "tier_list": [], "iconic": [],
         "overrated": [], "underrated": [], "trap_enablers": [], "looks_strong_drags_down": [], "deck_pitfalls": [],
         "power": {"mean_contribution_power": 0.1, "mean_contribution_top25_first_picks": 0.2,
                   "mean_contribution_all_cards": 0.0, "power_cards": [], "by_lane_class": [], "moxen_on_vs_off_color": []}}
    once = append_to("# Guide\n", r)
    twice = append_to(once, r)
    assert once == twice and once.count(MARK) == 1 and once.startswith("# Guide")
