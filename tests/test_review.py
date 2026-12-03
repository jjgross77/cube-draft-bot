import json
import random

import numpy as np
import pytest

from cubebot import deckfeatures as dfx
from cubebot.evaluators import outcome as OC
from cubebot.review import trees
from cubebot.review.core import Reviewer, format_decklist, parse_decklist

ARENA_EXPORT = """Deck
1 Lightning Bolt (STA) 42
1 Goblin Guide (ZEN) 126
8 Mountain (ZNR) 381

Sideboard
1 Counterspell (STA) 15
2 Island (ZNR) 375
"""


def test_parse_arena_export():
    main, side, bad = parse_decklist(ARENA_EXPORT)
    assert main == {"Lightning Bolt": 1, "Goblin Guide": 1, "Mountain": 8}
    assert side == {"Counterspell": 1, "Island": 2}
    assert bad == []


def test_parse_plain_list_blank_line_starts_sideboard():
    main, side, _ = parse_decklist("2 Shock\n1x Opt\n\n1 Giant Growth\nFireblast")
    assert main == {"Shock": 2, "Opt": 1}
    assert side == {"Giant Growth": 1, "Fireblast": 1}


def test_format_roundtrip():
    main, side, _ = parse_decklist(ARENA_EXPORT)
    assert parse_decklist(format_decklist(main, side))[:2] == (main, side)


def test_tree_export_matches_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(0)
    X = rng.random((1500, 6))
    X[::9, 3] = np.nan
    y = X[:, 0] * 2 + np.nan_to_num(X[:, 3]) + rng.random(1500) * 0.1
    m = HistGradientBoostingRegressor(max_iter=60).fit(X, y)
    Xt = rng.random((300, 6))
    Xt[::4, 3] = np.nan
    f = trees.Forest(json.loads(json.dumps(trees.export(m))))
    assert np.abs(f.predict(Xt) - m.predict(Xt)).max() < 1e-9


# ---------------------------------------------------------------- a tiny synthetic bundle

K = 3
SPELLS = {
    # name: (mana cost, type, text, power, gih)
    "Bolt": ("{R}", "Instant", "Bolt deals 3 damage to any target.", None, 0.60),
    "Guide": ("{R}", "Creature", "Haste", 2, 0.57),
    "Ogre": ("{3}{R}", "Creature", "", 4, 0.53),
    "Dragon": ("{4}{R}{R}", "Creature", "Flying", 5, 0.62),
    "Bear": ("{1}{G}", "Creature", "", 2, 0.52),
    "Giant": ("{4}{G}", "Creature", "Trample", 6, 0.55),
    "Counter": ("{U}{U}", "Instant", "Counter target spell.", None, 0.56),
    "Filler": ("{2}{R}", "Sorcery", "Draw a card.", None, 0.48),
    "Shock": ("{R}", "Instant", "Shock deals 2 damage to any target.", None, 0.56),
}


def _cards():
    cards = {}
    for n, (cost, t, text, p, g) in SPELLS.items():
        cards[n] = {"types": [t], "cmc": float(sum(int(x) if x.isdigit() else 1 for x in cost.strip("{}").split("}{"))),
                    "pips": dfx.parse_pips(cost), "text": text, "gih": g, "lane": [0.6, 0.3, 0.1]}
        if p is not None:
            cards[n]["power"] = p
    for b, c in dfx.BASIC_COLOR.items():
        cards[b] = {"types": ["Land"], "cmc": 0, "produces": c}
    cards["Taiga"] = {"types": ["Land"], "cmc": 0, "produces": "RG"}
    return cards


def _deck(rng):
    spells = list(SPELLS)
    d = {}
    for _ in range(23):
        n = rng.choice(spells)
        d[n] = d.get(n, 0) + 1
    d["Mountain"] = 13
    d["Forest"] = 4
    return d


@pytest.fixture(scope="module")
def reviewer():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import HistGradientBoostingRegressor

    from cubebot.review import bundle

    cards = {"cards": _cards()}
    meta = {"lane_names": ["Aggro", "Ramp", "Control"], "lane_class": {"1": "good-stuff", "2": "synergy", "3": "good-stuff"},
            "roles": {"2": {"Bear": "enabler", "Giant": "payoff"}}, "enabler_target": {"2": 0.5},
            "default_power": 0.54, "cubes": {"test": {"name": "Test", "cards": list(SPELLS)}}, "reference": {}}
    names = OC.feature_names(K)
    # train on decks whose "win rate" is their mean GIH, so the model learns card power matters
    rng = random.Random(1)
    proto = Reviewer.from_json(json.dumps(cards), json.dumps({"baseline": 0.5, "trees": [], "feature_names": names}),
                               json.dumps(meta))
    decks = [_deck(rng) for _ in range(600)]
    X = np.stack([proto.features(d) for d in decks])
    y = X[:, names.index("power_mean")] - 0.02 * X[:, names.index("castability_shortfall")]
    m = HistGradientBoostingRegressor(max_iter=50, min_samples_leaf=10).fit(X, y)
    model = {**trees.export(m), "feature_names": names}
    rv = Reviewer.from_json(json.dumps(cards), json.dumps(model), json.dumps(meta))
    runs = [{"maindeck": d, "run_wins": int(7 * rng.random()), "wins": 5, "games": 9} for d in decks[:400]]
    meta["reference"] = bundle.reference(rv, runs, n=400, log=lambda *a: None)
    return Reviewer.from_json(json.dumps(cards), json.dumps(model), json.dumps(meta))


def test_review_shape(reviewer):
    main = {"Bolt": 2, "Guide": 4, "Ogre": 4, "Filler": 6, "Dragon": 2, "Shock": 5, "Mountain": 17}
    side = {"Counter": 2, "Giant": 1, "Bear": 3}
    r = reviewer.review(main, side, cube="test")
    assert 0 <= r["overall"]["percentile"] <= 100
    assert [d["key"] for d in r["dimensions"]] == ["quality", "curve", "mana", "interaction", "threats", "colors", "synergy"]
    assert all(0 <= d["score"] <= 10 and d["note"] for d in r["dimensions"])
    assert r["metrics"]["colors"] == "R"
    json.dumps(r)  # the page gets this as JSON


def test_swaps_replace_weak_cards(reviewer):
    main = {"Bolt": 2, "Guide": 4, "Ogre": 4, "Filler": 6, "Dragon": 2, "Shock": 5, "Mountain": 17}
    side = {"Dragon": 3, "Counter": 2}
    s = reviewer.suggest(main, side)
    assert s["singles"], "a better sideboard card should be suggested"
    best = s["singles"][0]
    assert best["in"] == "Dragon" and best["gain"] > 0
    assert s["build"]["gain"] >= best["gain"] - 1e-9
    assert sum(s["build"]["main"].values()) == 40


def test_resolve_fixes_ocr_typos(reviewer):
    res = reviewer.resolve_deck({"Draqon": 1, "Mountian": 16, "Zzzzzz": 1}, {}, cube="test")
    assert res["main"].get("Dragon") == 1
    assert res["main"].get("Mountain") == 16
    assert [u["name"] for u in res["unknown"]] == ["Zzzzzz"]


def test_incomplete_deck_gets_no_grade(reviewer):
    r = reviewer.review({"Bolt": 1, "Guide": 2, "Mountain": 16}, {})
    assert r["overall"]["grade"] == "?"
    assert any("19 cards" in w for w in r["warnings"])


def test_off_color_cards_are_not_suggested(reviewer):
    main = {"Bolt": 2, "Guide": 4, "Ogre": 4, "Filler": 6, "Dragon": 2, "Shock": 5, "Mountain": 17}
    cands = reviewer.swap_candidates(main, {"Counter": 3, "Taiga": 1})
    assert not any(i == "Counter" for _, _, i in cands)
    assert all(15 <= sum(c for n, c in reviewer._apply(main, o, i).items() if n in ("Mountain", "Forest", "Island", "Taiga")) <= 18
               for _, o, i in cands)


def test_split_card_name_keeps_win_data(reviewer):
    from cubebot.review.core import Reviewer

    rv = Reviewer(reviewer.ctx, reviewer.forest, reviewer.feature_names, reviewer.meta, {})
    rv.ctx = type(reviewer.ctx)(**{**reviewer.ctx.__dict__, "facts": dict(reviewer.ctx.facts), "gih": dict(reviewer.ctx.gih)})
    rv.ctx.facts["Life"] = rv.ctx.facts["Bolt"]
    rv.ctx.facts["Life // Death"] = rv.ctx.facts["Bolt"]
    rv.ctx.gih["Life // Death"] = 0.55
    assert rv.resolve("Life // Death")[0] == "Life // Death"


def test_off_plan_synergy_cards_are_not_suggested(reviewer):
    from cubebot.review.core import Reviewer

    rv = Reviewer(reviewer.ctx, reviewer.forest, reviewer.feature_names, reviewer.meta, {})
    import copy

    rv.ctx = type(reviewer.ctx)(**{**reviewer.ctx.__dict__, "lane_profile": dict(reviewer.ctx.lane_profile),
                                   "facts": dict(reviewer.ctx.facts)})
    rv.ctx.facts["Gizmo"] = copy.replace(reviewer.ctx.facts["Filler"], name="Gizmo", pips={}) if hasattr(copy, "replace") \
        else dfx.CardFacts(name="Gizmo", types=["Artifact"], cmc=2.0)
    main = {"Bolt": 2, "Guide": 4, "Ogre": 4, "Filler": 6, "Dragon": 2, "Shock": 5, "Mountain": 17}
    assert any(i == "Gizmo" for _, _, i in rv.swap_candidates(main, {"Gizmo": 1}))
    for n in SPELLS:  # the deck is all lane 1
        rv.ctx.lane_profile[n] = np.array([0.9, 0.05, 0.05], dtype=np.float32)
    rv.ctx.lane_profile["Gizmo"] = np.array([0.05, 0.9, 0.05], dtype=np.float32)  # lane 2 is a synergy lane
    assert not any(i == "Gizmo" for _, _, i in rv.swap_candidates(main, {"Gizmo": 1}))


def test_lessons_teach_from_builder_rules():
    from cubebot.review.lessons import lessons

    C = dfx.CardFacts
    facts = {"Show and Tell": C("Show and Tell", ["Sorcery"], 3, {"U": 1}),
             "Wasteland": C("Wasteland", ["Land"], 0, text="{T}: Add {C}.\n{T}, Sacrifice Wasteland: Destroy target nonbasic land."),
             "Island": C("Island", ["Land"], 0, produces="U"),
             "Stomping Ground": C("Stomping Ground", ["Land"], 0, produces="RG",
                                  text="({T}: Add {R} or {G}.)\nAs Stomping Ground enters, you may pay 2 life. If you don't, it enters tapped."),
             **{f"big{i}": C(f"big{i}", ["Creature"], 5, {"U": 1}, power=5) for i in range(10)},
             **{f"s{i}": C(f"s{i}", ["Creature"], 2, {"U": 1}, power=2) for i in range(12)}}
    main = {"Show and Tell": 1, "Stomping Ground": 1, "Island": 16, **{f"big{i}": 1 for i in range(10)},
            **{f"s{i}": 1 for i in range(12)}}
    got = {x["key"]: x for x in lessons(main, {"Wasteland": 1}, facts)}
    assert "Show and Tell" in got["cheat_no_targets"]["cards"]
    assert got["off_color_lands"]["cards"] == ["Stomping Ground"]
    assert got["disruption_land"]["cards"] == ["Wasteland"]
    assert "top_heavy" in got
    assert all(x["why"] and x["try"] and x["title"] for x in got.values())


def test_review_has_lessons(reviewer):
    main = {"Bolt": 2, "Guide": 4, "Ogre": 4, "Filler": 6, "Dragon": 2, "Shock": 5, "Mountain": 17}
    r = reviewer.review(main, {}, cube="test")
    assert isinstance(r["lessons"], list) and r["principle"]


def test_sources_lesson_ignores_reanimation_targets():
    """A black reanimator deck with Atraxa isn't short on white and blue: Atraxa is reanimated, not cast."""
    from cubebot.review.lessons import lessons

    C = dfx.CardFacts
    facts = {"Reanimate": C("Reanimate", ["Sorcery"], 1, {"B": 1}),
             "Atraxa": C("Atraxa", ["Creature"], 7, {"W": 1, "U": 1, "B": 1, "G": 1}, power=7, cost="{3}{G}{W}{U}{B}"),
             "Swamp": C("Swamp", ["Land"], 0, produces="B"),
             **{f"b{i}": C(f"b{i}", ["Creature"], 2, {"B": 1}, power=2, cost="{1}{B}") for i in range(22)}}
    main = {"Reanimate": 1, "Atraxa": 1, "Swamp": 16, **{f"b{i}": 1 for i in range(22)}}
    got = {x["key"]: x for x in lessons(main, {}, facts)}
    assert "sources" not in got
    # white cards that must be cast do raise the note, listed hardest first; Atraxa still isn't one of them
    facts.update({f"w{i}": C(f"w{i}", ["Creature"], 2, {"W": 2}, power=2, cost="{W}{W}") for i in range(6)})
    main2 = {**{k: v for k, v in main.items() if k not in [f"b{i}" for i in range(6)]}, **{f"w{i}": 1 for i in range(6)}}
    got2 = {x["key"]: x for x in lessons(main2, {}, facts)}
    assert "sources" in got2 and got2["sources"]["cards"][0].startswith("w") and "Atraxa" not in got2["sources"]["cards"]


def test_suggestions_offer_one_basic_per_card_cut(reviewer, monkeypatch):
    """'Forest for Ogre', not the same land swap once per basic type."""
    main = {"Bolt": 2, "Guide": 4, "Ogre": 4, "Filler": 6, "Dragon": 2, "Shock": 5, "Mountain": 17}
    cands = [("land", "Ogre", b) for b in ("Mountain", "Plains", "Swamp", "Forest")] + [("swap", "Filler", "Dragon")]
    monkeypatch.setattr(reviewer, "swap_candidates", lambda m, s: cands if m == main else [])
    gains = {"Mountain": 0.03, "Plains": 0.029, "Swamp": 0.028, "Forest": 0.027, "Dragon": 0.02}
    monkeypatch.setattr(reviewer, "score_many",
                        lambda decks: np.array([reviewer.score(main) + gains[c[2]] for c in cands[:len(decks)]]))
    singles = reviewer.suggest(main, {"Dragon": 1})["singles"]
    assert [(s["out"], s["in"]) for s in singles] == [("Ogre", "Mountain"), ("Filler", "Dragon")]
