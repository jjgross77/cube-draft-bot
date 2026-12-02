from types import SimpleNamespace

import numpy as np

from cubebot.deckfeatures import CardFacts
from cubebot.running import Running, temperature


def _ctx():
    facts = {"r1": CardFacts("r1", ["Creature"], 1, {"R": 1}, power=2), "r2": CardFacts("r2", ["Instant"], 1, {"R": 1}),
             "g1": CardFacts("g1", ["Creature"], 2, {"G": 1}, power=2), "u1": CardFacts("u1", ["Sorcery"], 1, {"U": 1}),
             "Ancestral Recall": CardFacts("Ancestral Recall", ["Instant"], 1, {"U": 1}),
             "Volcanic Island": CardFacts("Volcanic Island", ["Land"], 0, {}, produces="UR")}
    prof = {"r1": np.array([1.0, 0.1]), "r2": np.array([1.0, 0.1]), "g1": np.array([0.1, 1.0]), "u1": np.array([0.5, 0.5]),
            "Ancestral Recall": np.array([0.5, 0.5])}
    power = {"r1": 0.60, "r2": 0.58, "g1": 0.60, "u1": 0.56, "Ancestral Recall": 0.66}
    return SimpleNamespace(facts=facts, lane_profile=prof, lane_names=["red aggro: x", "green ramp: y"],
                           power=lambda n: power.get(n, 0.5))


def test_delta_prefers_cards_of_the_likely_lane_and_ignores_off_colour():
    run = Running(_ctx())
    lane_logits = np.array([2.0, -2.0])                       # lane 0 (red) is likely
    d = run.delta(["r1", "g1"], [], lane_logits)
    assert d[0] > d[1] >= 0
    d2 = run.delta(["r1", "g1"], ["r2", "r2", "r2", "r2"], lane_logits)   # pool is red: green is off-colour
    assert d2[1] == 0.0 and d2[0] > 0


def test_splash_option_for_single_pip_top_tier_card():
    run = Running(_ctx())
    pool = ["r1", "r2", "r1", "r2", "g1", "r1"]
    s = run.splash(["Ancestral Recall", "u1"], pool)
    assert s[0] > 0 and s[1] == 0                             # u1 isn't top-tier
    s_fix = run.splash(["Ancestral Recall"], pool + ["Volcanic Island"])
    assert s_fix[0] > s[0]                                    # banked fixing raises P(splash)


def test_temperature_schedule():
    assert temperature(1) == 0.5 and temperature(10) == 0.4 and temperature(30) == 0.3
