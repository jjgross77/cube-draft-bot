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
