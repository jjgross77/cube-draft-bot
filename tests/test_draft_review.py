import json

from cubebot.review.draft import HeuristicScorer, color_weights, review_draft
from test_review import reviewer  # noqa: F401  (fixture)


def _draft(picks):
    out, pool = [], []
    for k, (pack, picked) in enumerate(picks):
        out.append({"pack_no": k // 15, "pick_no": k % 15 + 1, "pack": pack, "picked": picked, "pool": list(pool)})
        pool.append(picked)
    return {"picks": out}


def test_clear_mistake_is_flagged(reviewer):  # noqa: F811
    d = _draft([(["Bolt", "Filler", "Bear"], "Filler"), (["Dragon", "Bear"], "Dragon")])
    r = review_draft(d, reviewer)
    p1, p2 = r["picks"]
    assert p1["best"] == "Bolt" and p1["verdict"] == "mistake" and p1["rank"] == 3
    assert p2["verdict"] == "good" and p2["rank"] == 1
    assert r["biggest_misses"][0]["picked"] == "Filler"
    json.dumps(r)


def test_color_fit_matters_once_committed(reviewer):  # noqa: F811
    red = ["Bolt", "Guide", "Ogre", "Shock", "Dragon", "Bolt", "Guide", "Ogre", "Shock", "Dragon"]
    w = color_weights(red, reviewer)
    assert w["R"] == 1.0
    s = HeuristicScorer(reviewer)
    early = s.values(["Counter", "Shock"], [], 0)
    late = s.values(["Counter", "Shock"], red, 20)
    # Counter (UU, 0.56) ties Shock (R, 0.56) on raw power; late in a red draft it falls behind
    assert abs(early[0] - early[1]) < 1e-9
    assert late[0] < late[1] - 0.02


def test_summary_and_signals(reviewer):  # noqa: F811
    packs = [(["Bolt", "Bear", "Counter", "Giant"], "Bolt")] * 15
    r = review_draft(_draft(packs), reviewer)
    s = r["summary"]
    assert s["picks"] == 15 and s["agreement"] == 1.0 and s["grade"] == "A"
    assert s["main_colors"].startswith("R")
    assert r["signals"]["G"]["seen"] == 5


def test_parse_formats():
    from cubebot.review import draftlog

    l17 = {"picks": [{"pack_number": 0, "pick_number": 0, "available": [{"name": "A"}, {"name": "B"}], "pick": {"name": "B"}},
                     {"pack_number": 0, "pick_number": 1, "available": [{"name": "C"}], "pick": {"name": "C"}}]}
    d = draftlog.parse(json.dumps(l17))
    assert d["picks"][1] == {"pack_no": 0, "pick_no": 2, "pack": ["C"], "picked": "C", "pool": ["B"]}
    sim = {"picks": [{"pack": 1, "pick": 1, "seat": 0, "cards": ["A", "B"], "picked": "A"},
                     {"pack": 1, "pick": 1, "seat": 1, "cards": ["C", "D"], "picked": "D"}]}
    assert draftlog.parse(json.dumps(sim), seat=1)["picks"][0]["picked"] == "D"
    assert draftlog.parse(json.dumps({"picks": d["picks"]}))["picks"] == d["picks"]
