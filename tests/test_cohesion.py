import numpy as np
from types import SimpleNamespace

from cubebot.deckfeatures import CardFacts
from cubebot.evaluators import cohesion


def _ctx():
    facts = {n: CardFacts(n, ["Creature"], 2, {"B": 1}, power=2) for n in ("e1", "e2", "x1", "x2", "x3", "x4")}
    facts.update({"Animate Dead": CardFacts("Animate Dead", ["Enchantment"], 2, {"B": 1}),
                  "Reanimate": CardFacts("Reanimate", ["Sorcery"], 1, {"B": 1})})
    prof = {n: np.array([1.0, 0.0]) for n in ("e1", "e2", "x1", "x2")}
    prof.update({"x3": np.array([0.0, 1.0]), "x4": np.array([0.0, 1.0])})
    return SimpleNamespace(facts=facts, lane_profile=prof, roles={1: {"e1": "enabler", "e2": "enabler"}},
                           lane_names=["lane one: x", "lane two: y"])


def test_half_built_counts_pursued_package_and_unsupported_reanimation():
    ctx = _ctx()
    deck = {"e1": 1, "e2": 1, "x1": 1, "x2": 1, "x3": 1, "x4": 1}
    pl = cohesion.plans(deck, ctx)
    assert pl["plans"] == 1 and pl["incoherent"] == ["lane one"]        # 2 enablers, no payoff, in a plan
    assert cohesion.half_built(deck, ctx) == 1
    assert cohesion.half_built({**deck, "Animate Dead": 1, "Reanimate": 1}, ctx) == 2   # + reanimation with no target
    assert cohesion.half_built({**deck, "Animate Dead": 1}, ctx) == 1   # one reanimation spell is fine
    assert abs(pl["top2_share"] - 1.0) < 1e-9


def test_win_rate_adjustment_only_for_synergy_decks():
    ctx = _ctx()
    deck = {"e1": 1, "e2": 1, "x1": 1, "x2": 1, "x3": 1, "x4": 1}      # main lane 1, one half-built package
    bonus = cohesion.COHESION_WEIGHT * (cohesion.plans(deck, ctx)["top2_share"] - cohesion.COHESION_CENTER)
    ctx.lane_class = {1: "synergy", 2: "good-stuff"}
    assert abs(cohesion.win_rate_adjustment(deck, ctx) - (bonus - cohesion.HALF_BUILT_PENALTY)) < 1e-12
    ctx.lane_class = {1: "good-stuff", 2: "good-stuff"}
    assert abs(cohesion.win_rate_adjustment(deck, ctx) - bonus) < 1e-12


def test_cohesion_bonus_rewards_focused_decks(monkeypatch):
    """A deck whose lane cards sit in two plans scores above one spread over four (same everything else)."""
    ctx = _ctx()
    ctx.lane_class = {1: "good-stuff", 2: "good-stuff"}
    monkeypatch.setattr(cohesion, "plans", lambda deck, ctx_: {"top2_share": deck["share"], "incoherent": [], "plans": 2})
    focused = cohesion.win_rate_adjustment({"share": 1.0, "x1": 1}, ctx)
    spread = cohesion.win_rate_adjustment({"share": 0.5, "x1": 1}, ctx)
    assert abs((focused - spread) - 0.5 * cohesion.COHESION_WEIGHT) < 1e-12
    assert cohesion.win_rate_adjustment({"share": cohesion.COHESION_CENTER, "x1": 1}, ctx) == 0.0


def test_outcome_features_unchanged_by_cohesion():
    from cubebot.evaluators.outcome import feature_names

    names = feature_names(15)
    assert "half_built_x_synergy" not in names and names[-2:] == ["skill", "skill_missing"]
