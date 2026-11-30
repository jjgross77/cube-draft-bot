import csv
import gzip
import math

import numpy as np
import pytest

from cubebot import cardfeatures as cf
from cubebot import lanes
from cubebot.lanes_report import render

CARDS = {
    "Lightning Bolt": {"types": ["Instant"], "cmc": 1, "tags": ["burn", "removal"], "colors": "R"},
    "Goblin Guide": {"types": ["Creature"], "cmc": 1, "tags": ["haste"], "colors": "R"},
    "Counterspell": {"types": ["Instant"], "cmc": 2, "tags": ["counterspell"], "colors": "U"},
    "Volcanic Island": {"types": ["Land"], "cmc": 0, "tags": [], "colors": ""},
    "Dryad Arbor": {"types": ["Land", "Creature"], "cmc": 0, "tags": [], "colors": "G"},
}
FN = {"Lightning Bolt": 0, "Goblin Guide": 1, "Counterspell": 2, "Dryad Arbor": 1}


def test_is_built_deck():
    assert lanes.is_built_deck({"Island": 8, **{f"c{i}": 1 for i in range(32)}})
    assert not lanes.is_built_deck({f"c{i}": 1 for i in range(45)})            # unbuilt pool
    assert not lanes.is_built_deck({"Island": 2, **{f"c{i}": 1 for i in range(38)}})  # too few basics


def test_card_tokens_and_deck_matrix():
    assert lanes.card_tokens(CARDS["Lightning Bolt"], 0) == ["fn:0", "tag:burn", "tag:removal", "type:Instant", "cmc1"]
    assert lanes.cmc_bin(9) == "cmc6+"
    decks = [{"maindeck": {"Lightning Bolt": 2, "Mountain": 16, "Volcanic Island": 1, "Unknown": 1}},
             {"maindeck": {"Counterspell": 1, "Dryad Arbor": 1}}]
    X, vocab = lanes.deck_matrix(decks, CARDS, FN)
    row0 = dict(zip(vocab, X[0]))
    assert row0["tag:burn"] == 2 and row0["cmc1"] == 2 and row0["fn:0"] == 2
    assert "type:Land" not in vocab  # lands are skipped; Dryad Arbor is a creature, so it counts
    assert dict(zip(vocab, X[1]))["type:Creature"] == 1
    X2, _ = lanes.deck_matrix(decks, CARDS, FN, vocab=["tag:burn", "nope"])
    assert X2.tolist() == [[2.0, 0.0], [0.0, 0.0]]


def test_tfidf_membership_concentration():
    X = np.array([[1, 0, 1], [0, 2, 0], [0, 0, 0]], dtype=float)
    T = lanes.tfidf_rows(X)
    assert np.allclose(np.linalg.norm(T[:2], axis=1), 1) and (T >= 0).all() and not T[2].any()
    M = lanes.soft_membership(np.array([[2.0, 2.0], [3.0, 0.0], [0.0, 0.0]]))
    assert M.tolist() == [[0.5, 0.5], [1.0, 0.0], [0.0, 0.0]]
    c = lanes.concentration(np.array([[0.5, 0.5], [1.0, 0.0]]))
    assert math.isclose(c[0], 0.0, abs_tol=1e-9) and math.isclose(c[1], 1.0)


def test_card_lift_hist_colors_curve():
    decks = [{"maindeck": {"Lightning Bolt": 1, "Goblin Guide": 1}}] * 10 + [{"maindeck": {"Counterspell": 1}}] * 10
    w = np.array([1.0] * 10 + [0.0] * 10)
    lift = lanes.card_lift(decks, w, min_decks=5)
    assert lift[0]["lift"] == 2.0 and {r["card"] for r in lift} == {"Lightning Bolt", "Goblin Guide"}
    assert lanes.card_lift(decks, np.zeros(20)) == []
    assert lanes.weighted_hist(["R", "R", "U"], np.array([1.0, 1.0, 2.0])) == {"U": 0.5, "R": 0.5}
    assert lanes.deck_colors({"Lightning Bolt": 3, "Counterspell": 2, "Volcanic Island": 4}, CARDS) == "R"
    cv = lanes.curve(decks[:1], np.array([1.0]), CARDS)
    assert cv["cmc1"] == 2 and cv["cmc2"] == 0


def test_bootstrap_ari_perfect_and_names():
    X = np.vstack([np.zeros((20, 2)), np.ones((20, 2)) * 10])
    ari = lanes.bootstrap_ari(lambda a, b, s: (b[:, 0] > 5).astype(int), X, n_boot=3)
    assert ari == 1.0
    assert lanes.provisional_name(["cmc1", "tag:burn", "tag:haste"], ["Lightning Bolt", "Goblin Guide", "x"]) == \
        "burn / haste: Lightning Bolt, Goblin Guide"
    assert lanes.provisional_name(["cmc1"], []) == "lane"


def test_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    y = 0.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(scale=0.1, size=2000)
    r = lanes.ols(y, X, ["a", "b"])
    assert abs(r["coef"]["a"]["beta"] - 2.0) < 0.01 and abs(r["coef"]["b"]["beta"] + 1.0) < 0.01
    assert r["coef"]["a"]["se"] > 0 and r["r2"] > 0.99


def test_gih_power_terciles(tmp_path):
    p = tmp_path / "game.csv.gz"
    header = ["draft_id", "won", "opening_hand_Lightning Bolt", "drawn_Lightning Bolt",
              "opening_hand_Counterspell", "drawn_Counterspell"]
    rows = [["d1", "True", 1, 0, 0, 0], ["d1", "False", 0, 1, 0, 1], ["d2", "True", 0, 0, 1, 0], ["d2", "True", 0, 0, 0, 0]]
    with gzip.open(p, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    all_ = lanes.gih_win_rates(p, min_games=1)[None]
    assert all_["Lightning Bolt"] == (2, 0.5) and all_["Counterspell"] == (2, 0.5)
    folds = lanes.gih_win_rates(p, fold_of=lambda d: int(d[1]) - 1, min_games=1)
    assert folds[0]["Lightning Bolt"] == (2, 0.5) and folds[1]["Counterspell"] == (1, 1.0)
    rates = {"Lightning Bolt": (100, 0.6)}
    assert lanes.deck_power({"Lightning Bolt": 1, "Counterspell": 1, "Island": 9}, rates, CARDS, default=0.5) == \
        pytest.approx(0.55)
    t = lanes.tercile_table(np.arange(9.0), np.arange(9.0), np.arange(9.0))
    assert t[0]["spread"]["n"] == 3 and t[2]["focused"]["mean"] == 7.0


def test_neutral_text_hides_name_and_color():
    card = {"name": "Lightning Bolt", "type_line": "Instant",
            "oracle_text": "Lightning Bolt deals 3 damage to any target. {R}{U/P}{2/G}: copy it."}
    t = cf.neutral_text(card)
    assert "Lightning Bolt" not in t and "CARDNAME deals 3" in t
    assert "{R}" not in t and "{U/P}" not in t and "{2/G}" not in t and t.count("{M}") == 3
    dfc = {"name": "Fable of the Mirror-Breaker // Reflection of Kiki-Jiki", "colors": None,
           "card_faces": [{"name": "Fable of the Mirror-Breaker", "type_line": "Enchantment — Saga", "oracle_text": "a", "colors": ["R"]},
                          {"name": "Reflection of Kiki-Jiki", "type_line": "Enchantment Creature", "oracle_text": "b", "colors": ["R"]}],
           "cmc": 3, "color_identity": ["R"]}
    f = cf.basic_features(dfc)
    assert f["name"] == "Fable of the Mirror-Breaker" and f["colors"] == "R" and f["types"] == ["Enchantment"]


def test_report_renders_minimal_result():
    lane = {"lane": 0, "name": "burn: Lightning Bolt (provisional)", "descriptors": ["tag:burn"],
            "share": {"arena_17lands": 0.1, "lsvcube": 0.05}, "cube_presence": "both",
            "high_membership_decks": {"arena_17lands": 3, "lsvcube": 1}, "top_lane_decks": {"arena_17lands": 5, "lsvcube": 2},
            "shared_top_cards": ["Lightning Bolt"],
            "top_cards": {"arena_17lands": [{"card": "Lightning Bolt", "lift": 2.0, "in_lane_rate": 0.9, "base_rate": 0.4}],
                          "lsvcube": []},
            "colors": {"arena_17lands": {"WR": 1.0}, "lsvcube": {}},
            "curve": {"arena_17lands": {b: 1.0 for b in lanes.CMC_BINS}, "lsvcube": {b: 0.0 for b in lanes.CMC_BINS}},
            "results_17lands_top_lane": {"decks": 5, "game_win_rate": 0.5, "mean_run_wins": 3.0, "trophy_rate": 0.1,
                                         "vs_expected_pts": 1.0, "vs_expected_se_pts": 0.4}}
    model = {"n": 10, "r2": 0.1, "coef": {"intercept": {"beta": 0.5, "se": 0.01, "t": 50.0}}}
    result = {
        "method": {"cards": 3, "card_functions": 2, "fit_decks": {"arena_17lands_sample": 5, "lsvcube": 2},
                   "model": "NMF", "k": 1, "stability_bootstrap_ari": {"nmf": 0.9, "kmeans": 0.8, "nmf_vs_kmeans_agreement": 0.5}},
        "baseline_17lands": {"game_win_rate": 0.46, "mean_run_wins": 3.1},
        "lanes": [lane], "only_in_one_cube": [],
        "lane_focus_vs_card_power": {"summary": "s", "game_win_rate_model": model,
                                     "terciles_game_win_rate": lanes.tercile_table(np.arange(9.0), np.arange(9.0), np.arange(9.0)),
                                     "correlation_power_concentration": 0.4, "card_power": "c", "concentration": "k"},
    }
    html = render(result)
    assert "Lightning Bolt" in html and "+1.0 ± 0.4 pts" in html and "<script" not in html
