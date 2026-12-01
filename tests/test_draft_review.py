import json

from test_review import reviewer  # noqa: F401  (fixture)

from cubebot.review.draft import HeuristicScorer, color_weights, review_draft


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
    late = s.values(["Counter", "Shock"], red, 35)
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


ARENA_LOG = "\n".join([
    '[UnityCrossThreadLogger]==> EventJoin {"id":"x","request":"{\\"EventName\\":\\"CubeDraft_Test\\"}"}',
    '[UnityCrossThreadLogger]Draft.Notify {"draftId":"d1","SelfPack":1,"SelfPick":1,"PackCards":"11,12,13"}',
    '[UnityCrossThreadLogger]==> EventPlayerDraftMakePick {"id":"y","request":"{\\"DraftId\\":\\"d1\\",\\"GrpIds\\":[12],\\"Pack\\":1,\\"Pick\\":1}"}',
    '[UnityCrossThreadLogger]Draft.Notify {"draftId":"d1","SelfPack":1,"SelfPick":2,"PackCards":"14,15"}',
    '[UnityCrossThreadLogger]==> EventPlayerDraftMakePick {"id":"z","request":"{\\"DraftId\\":\\"d1\\",\\"GrpIds\\":[15],\\"Pack\\":1,\\"Pick\\":2}"}',
    '[UnityCrossThreadLogger]==> EventSetDeckV3 {"id":"w","request":"{\\"EventName\\":\\"CubeDraft_Test\\",\\"Deck\\":{\\"MainDeck\\":[{\\"cardId\\":12,\\"quantity\\":1}],\\"Sideboard\\":[{\\"cardId\\":15,\\"quantity\\":1}]}}"}',
])


def test_arena_log():
    from cubebot.review import arenalog

    (d,) = arenalog.read(ARENA_LOG)
    assert d["event"] == "CubeDraft_Test"
    assert d["picks"][1] == {"pack_no": 0, "pick_no": 2, "pack": [14, 15], "picked": 15}
    named = arenalog.name_draft(d, {"11": "Bolt", "12": "Guide", "13": "Ogre", "14": "Bear", "15": "Shock"})
    assert named["picks"][1]["pool"] == ["Guide"] and named["picks"][1]["picked"] == "Shock"
    assert named["deck"] == {"main": {"Guide": 1}, "side": {"Shock": 1}}
    assert named["unknown_ids"] == []


def test_pick_model_matches_torch():
    torch = __import__("pytest").importorskip("torch")
    import numpy as np

    from cubebot.draftmodel.model import DraftNet
    from cubebot.review import pickmodel

    torch.manual_seed(0)
    names = [f"Card {i}" for i in range(1, 40)]
    from cubebot import cards as cn

    ids = {cn.normalize(n): i for i, n in enumerate(names, 1)}
    model = DraftNet(np.random.default_rng(0).standard_normal((len(names) + 1, 24)).astype(np.float32), n_lanes=5, d=32).eval()
    data = json.loads(json.dumps(pickmodel.export(model, ids, names, 6)))
    pm = pickmodel.PickModel(data)
    pack, pool, hist = names[:10], names[10:16], [(n, 0.5) for n in names[20:30]]
    t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt)
    b = {"pack": t([ids[cn.normalize(n)] for n in pack]), "pack_mask": t([True] * 10, torch.bool),
         "pool": t([ids[cn.normalize(n)] for n in pool]), "pool_mask": t([True] * 6, torch.bool),
         "hist": t([ids[cn.normalize(n)] for n, _ in hist]), "hist_mask": t([True] * 10, torch.bool),
         "hist_w": t([0.5] * 10, torch.float32), "skill": t(6).reshape(1), "cube": t(0).reshape(1),
         "pick_frac": t(5 / 14, torch.float32).reshape(1), "pack_frac": t(0.5, torch.float32).reshape(1),
         "pack_no": t(1).reshape(1)}
    with torch.no_grad():
        ref = model(b)[0][0].numpy()
    got, _ = pm.logits(pack, pool, hist, 6, 1)
    assert np.abs((got - got.max()) - (ref - ref.max())).max() < 5e-3
