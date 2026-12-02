from cubebot import labeling


def test_critique_stats_counts_marks_and_call_agreement():
    judged = {"b-001": {"call": "A"}, "b-002": {"call": "close"}, "b-003": {"call": "B"}}
    labels = [
        {"id": "b-001", "choice": "A", "timestamp": "1", "critique": {"call": "agree",
         "marks": {"a:flag:four_plus_colors": "agree", "b:score:mana": "disagree", "a:card:Mox Opal": "agree"}}},
        {"id": "b-002", "choice": "C", "timestamp": "2", "critique": {"call": None, "marks": {"a:flag:four_plus_colors": "disagree"}}},
        {"id": "b-003", "choice": "A", "timestamp": "3", "critique": {"call": "disagree", "marks": {}}},
        {"id": "x-001", "choice": "A", "timestamp": "4"},
    ]
    r = labeling.critique_stats(labels, judged)
    assert r["items_judged_and_labeled"] == 3
    assert r["choice_matches_call"] == {"n": 3, "rate": round(2 / 3, 3)}
    assert r["explicit_call_votes"]["agree_rate"] == 0.5
    assert r["marks"]["flag:four_plus_colors"] == {"agree": 1, "disagree": 1, "agree_rate": 0.5}
    assert r["marks"]["score:mana"]["disagree"] == 1 and r["marks"]["key_card"]["agree"] == 1


def test_pair_probability_and_close_call():
    import math

    from cubebot import judge as J

    p = 1 / (1 + math.exp(-0.0 / J.PAIR_SCALE))
    assert J.CLOSE[0] <= p <= J.CLOSE[1]
    assert 1 / (1 + math.exp(-0.05 / J.PAIR_SCALE)) > J.CLOSE[1]


def _bare_judge(facts=None):
    from types import SimpleNamespace

    from cubebot import judge as J

    j = J.Judge.__new__(J.Judge)
    j.ctx = SimpleNamespace(facts=facts or {}, lane_profile={}, roles={}, lane_names=[])
    j.ref = None
    return j


def test_cohesion_capped_by_competing_plans_and_half_built_packages():
    j = _bare_judge()
    base = {k: 0.0 for k in ("castability", "fixers", "no_color_screw", "on_curve", "mana_by_t4", "interaction",
                             "finishers", "threats", "top2_share", "easy_casts",
                             "early_threats")}
    r = {**base, "cls": "aggro", "plans": 3, "incoherent": ["reanimate"], "reanimation": {"spells": 0, "targets": 0}}
    assert j.scores(r)["cohesion"] == 2          # 3 plans at the median: 3, minus 1 half-built package
    r2 = {**r, "plans": 4, "incoherent": []}
    assert j.scores(r2)["cohesion"] <= 2
    r3 = {**r, "plans": 2, "incoherent": [], "reanimation": {"spells": 2, "targets": 0}}
    assert j.scores(r3)["cohesion"] == 3         # 2 plans at the median: 4, minus 1 for reanimation without targets
    r4 = {**r3, "reanimation": {"spells": 1, "targets": 0}}
    assert j.scores(r4)["cohesion"] == 4         # one Reanimate is a support card, not a broken plan


def test_reanimation_counts_only_pure_spells_and_big_targets():
    from cubebot.deckfeatures import CardFacts

    facts = {
        "Emperor of Bones": CardFacts("Emperor of Bones", ["Creature"], 2, {"B": 1}, power=2),
        "Animate Dead": CardFacts("Animate Dead", ["Enchantment"], 2, {"B": 1}),
        "Griselbrand": CardFacts("Griselbrand", ["Creature"], 8, {"B": 4}, power=7),
        "Archon of Cruelty": CardFacts("Archon of Cruelty", ["Creature"], 8, {"B": 2}, power=6),
    }
    j = _bare_judge(facts)
    assert j.reanimation({"Emperor of Bones": 1})["spells"] == 0          # good on its own: not counted
    assert j.reanimation({"Animate Dead": 1, "Griselbrand": 1}) == {"spells": 1, "targets": 1}
    assert j.reanimation({"Animate Dead": 1, "Griselbrand": 1, "Archon of Cruelty": 1})["targets"] == 2


def test_negative_key_cards_need_both_fits():
    j = _bare_judge()
    j.value = {"Duress": -0.44, "Galvanic Discharge": -0.34, "Bolt": 0.71, "Noise": -0.5}
    j.ci = {"Duress": [-0.62, -0.14], "Galvanic Discharge": [-0.5, -0.11], "Bolt": [0.49, 1.03], "Noise": [-0.9, 0.1]}
    j.value_60 = {"Duress": -0.19, "Galvanic Discharge": 0.07, "Bolt": 0.26, "Noise": -0.3}
    keys = {c["name"]: c for c in j._key_cards({"Duress": 1, "Galvanic Discharge": 1, "Bolt": 1, "Noise": 1})}
    assert "Bolt" in keys and "Duress" in keys
    assert "Galvanic Discharge" not in keys            # positive among 60%+ drafters
    assert "Noise" not in keys                         # pooled interval includes 0
    assert "-0.19 among 60%+ drafters" in keys["Duress"]["why"]


def test_lone_discard_in_combo_is_not_a_negative_key_card():
    j = _bare_judge()
    j.value = {"Duress": -0.44, "Bolt": 0.71}
    j.ci = {"Duress": [-0.62, -0.14], "Bolt": [0.49, 1.03]}
    j.value_60 = {"Duress": -0.19, "Bolt": 0.26}
    assert "Duress" in {c["name"] for c in j._key_cards({"Duress": 1, "Bolt": 1}, "aggro")}
    assert "Duress" not in {c["name"] for c in j._key_cards({"Duress": 1, "Bolt": 1}, "combo")}


def test_drops_count_proactive_plays_not_rocks_x_spells_or_held_removal():
    from cubebot.deckfeatures import CardFacts

    facts = {
        "Ragavan": CardFacts("Ragavan", ["Creature"], 1, {"R": 1}, cost="{R}"),
        "Memnite": CardFacts("Memnite", ["Artifact", "Creature"], 0, {}, cost="{0}"),
        "Swords to Plowshares": CardFacts("Swords to Plowshares", ["Instant"], 1, {"W": 1}, cost="{W}"),
        "Mox Pearl": CardFacts("Mox Pearl", ["Artifact"], 0, {}, produces="W", cost="{0}"),
        "Pest Infestation": CardFacts("Pest Infestation", ["Sorcery"], 1, {"G": 1}, cost="{X}{X}{G}"),
        "Hydroid Krasis": CardFacts("Hydroid Krasis", ["Creature"], 2, {"G": 1, "U": 1}, cost="{X}{G}{U}"),
        "Oko, Thief of Crowns": CardFacts("Oko, Thief of Crowns", ["Planeswalker"], 3, {"G": 1, "U": 1}, cost="{1}{G}{U}"),
    }
    j = _bare_judge(facts)
    d = j.drops({n: 1 for n in facts})
    assert (d["p1"], d["p2"], d["p3"]) == (2, 0, 1)   # Ragavan, Memnite; Oko; Krasis (X) isn't a 2-drop
    assert d["cheap_spells"] == 1                     # Swords; not the Mox, not Pest Infestation
    assert d["early_threats"] == 2.0


def test_scattered_aggro_deck_reads_as_midrange():
    from cubebot import judge as J

    assert J.deck_class("aggro", 2) == "aggro"
    assert J.deck_class("aggro", 3) == "value"
    assert J.deck_class("combo", 4) == "combo"


def test_good_stuff_cohesion_is_neutral_but_synergy_is_capped_by_plans():
    j = _bare_judge()
    base = {k: 0.0 for k in ("castability", "fixers", "no_color_screw", "on_curve", "mana_by_t4", "interaction",
                             "finishers", "threats", "top2_share", "easy_casts", "early_threats")}
    r = {**base, "cls": "value", "plans": 4, "incoherent": [], "reanimation": {"spells": 0, "targets": 0}}
    assert j.scores({**r, "synergy": False})["cohesion"] == 3
    assert j.scores({**r, "synergy": True})["cohesion"] <= 2
