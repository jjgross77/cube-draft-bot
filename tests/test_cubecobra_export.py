import base64
import csv
import gzip
import json

import numpy as np
import pytest

from cubebot import baseline as bl
from cubebot.data import cubecobra_export as ce

LSV = "lsv-uuid"


def _pick(draft, cube, pack, picked, pool, date=1000):
    return {"draft": draft, "date": date, "cube": cube, "cubeCards": 0, "owner": "o",
            "pack": pack, "picked": picked, "pool": pool}


PICKS = [
    _pick("d1", LSV, [1, 2, 3], 2, [], date=5),
    _pick("d1", LSV, [1, 3], 3, [2], date=6),
    _pick("d2", "other", [4, 5], 4, [], date=9),
    _pick("d2", "other", [], 5, [4], date=7),  # no pack logged
]


def test_summarize_and_aggregate(tmp_path):
    s, keep = ce.summarize_picks(7, PICKS, {LSV})
    assert s.picks == 4 and s.full_pack_picks == 3 and s.drafts == 2
    assert s.picks_by_cube == {LSV: 2, "other": 2} and s.drafts_by_cube == {LSV: 1, "other": 1}
    assert (s.min_date, s.max_date) == (5, 9)
    assert [p["batch"] for p in keep] == [7, 7]

    path = tmp_path / "pick_batches.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [s.to_json(), s.to_json(),
                                                        {**s.to_json(), "batch": 8}]))
    tot = ce.aggregate(ce.iter_jsonl(path))  # duplicate batch 7 counted once
    assert tot.batches == 2 and tot.picks == 8 and tot.drafts_by_cube[LSV] == 2

    stats = ce.target_pick_stats(keep)
    assert stats == {"picks": 2, "full_pack_picks": 2, "drafts": 1, "picks_per_draft": {2: 1}}


def test_batch_numbers_and_iter(tmp_path):
    keys = [("export/picks/10.json", 1), ("export/picks/2.json", 1), ("export/decks/3.json", 1)]
    assert ce.batch_numbers(keys, "picks") == [2, 10]
    a, b = tmp_path / "0.json", tmp_path / "1.json"
    a.write_text(json.dumps(PICKS[:2]), encoding="utf-8")
    b.write_text(json.dumps(PICKS[2:]), encoding="utf-8")
    assert len(list(ce.iter_picks([a, b]))) == 4


# ---------------------------------------------------------------- model loader

def _write_head(d, layers):
    """Tiny TF.js graph-model with fused MatMul layers: [(kernel, bias, relu)]."""
    d.mkdir(parents=True)
    weights, blobs, nodes, prev = [], [], [{"name": "x", "op": "Placeholder"}], "x"
    for i, (k, b, relu) in enumerate(layers):
        kn, bn = f"k{i}", f"b{i}"
        weights += [{"name": kn, "shape": list(k.shape), "dtype": "float32"},
                    {"name": bn, "shape": list(b.shape), "dtype": "float32"}]
        blobs += [k.astype("<f4").tobytes(), b.astype("<f4").tobytes()]
        ops = [base64.b64encode(o.encode()).decode() for o in (["BiasAdd", "Relu"] if relu else ["BiasAdd"])]
        name = f"l{i}/Relu" if relu else f"l{i}/BiasAdd"
        nodes.append({"name": name, "op": "_FusedMatMul", "input": [prev, kn, bn],
                      "attr": {"fused_ops": {"list": {"s": ops}}}})
        prev = name
    (d / "group1-shard1of1.bin").write_bytes(b"".join(blobs))
    (d / "model.json").write_text(json.dumps({
        "format": "graph-model", "modelTopology": {"node": nodes},
        "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": weights}]}))


@pytest.fixture
def tiny_model(tmp_path):
    torch = pytest.importorskip("torch")  # noqa: F841
    from cubebot.cubecobra_model import DraftModel

    v = 4
    rng = np.random.default_rng(0)
    enc = [(rng.normal(size=(v, 3)), np.zeros(3), True), (np.eye(3), np.zeros(3), False)]
    # draft decoder: logits ignore the pool, card 2 > card 0 > card 3 > card 1
    dec = [(np.zeros((3, v)), np.array([2.0, 0.0, 3.0, 1.0]), False)]
    _write_head(tmp_path / "encoder", enc)
    _write_head(tmp_path / "draft_decoder", dec)
    (tmp_path / "indexToOracleMap.json").write_text(json.dumps({str(i): f"o{i}" for i in range(v)}))
    return DraftModel(tmp_path, device="cpu")


def test_load_head_and_scores(tiny_model):
    m = tiny_model
    assert m.vocab == 4 and m.index_of["o2"] == 2
    scores = m.score_packs([[], [0, 1]], [[0, 1, 2], [3, 1]])
    np.testing.assert_allclose(scores[0], [2.0, 0.0, 3.0])
    np.testing.assert_allclose(scores[1], [1.0, 0.0])


def test_baseline_end_to_end(tiny_model, tmp_path):
    card_dict = {f"o{i}": {"name": n, "elo": e} for i, (n, e) in
                 enumerate([("Sol Ring", 1500), ("Island", 1000), ("Black Lotus", 1800), ("Fable of the Mirror-Breaker // Reflection of Kiki-Jiki", 1200)])}
    card_dict["o9"] = {"name": "Sol Ring", "elo": 10}  # duplicate name, unknown to model
    names = bl.name_index(card_dict, tiny_model.index_of)
    assert names["sol ring"] == 0 and names["fable of the mirror-breaker"] == 3

    # 17Lands file: draft "h" is held out (crc32 bucket), "t" trains the pick rates
    ids = {d: bl.holdout(d, 50) for d in ("a", "b", "c", "d", "e", "f")}
    held = next(d for d, h in ids.items() if h)
    train = next(d for d, h in ids.items() if not h)
    header = ["draft_id", "pick_number", "pick", "user_game_win_rate_bucket",
              "pack_card_Sol Ring", "pack_card_Black Lotus", "pack_card_Mox Unknown",
              "pool_Sol Ring", "pool_Black Lotus"]
    rows = [
        [train, 0, "Sol Ring", "0.6", 1, 1, 0, 0, 0],             # rates: Sol Ring 1/1, Lotus 0/1
        [held, 0, "Black Lotus", "0.5800000000000001", 1, 1, 1, 0, 0],  # contested, model right
        [held, 1, "Mox Unknown", "0.58", 0, 1, 1, 0, 1],           # picked card unknown -> skipped
    ]
    p = tmp_path / "d.csv.gz"
    with gzip.open(p, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    recs, skips, extra = bl.seventeenlands_records(p, names, holdout_pct=50)
    assert len(recs) == 1 and skips.picked_unknown == 1 and skips.unknown_cards["Mox Unknown"] == 3
    r = recs[0]
    assert r.pack == [0, 2] and r.picked == 2 and r.popularity == [1.0, 0.0] and r.skill == "0.58"
    res = bl.evaluate(recs, tiny_model.score_packs([x.pool for x in recs], [x.pack for x in recs]))
    o = res["overall"]
    assert o["top1"] == 1.0 and o["popularity_top1"] == 0.0 and o["contested_picks"] == 1
    assert o["contested_top1"] == 1.0 and "0.58" in res["by_skill_bucket"]

    # Cube Cobra export picks: export index space differs from the model's
    export_oracles = ["o2", "o0", "o1", "zzz"]  # export idx -> oracle
    picks = [
        _pick("x", LSV, [0, 1, 3], 1, []),      # Lotus, Sol Ring, unknown; human takes Sol Ring
        _pick("x", LSV, [0, 2], 0, [1]),        # pick 2 of the pack
    ]
    recs, skips, extra = bl.cubecobra_records(picks, export_oracles, tiny_model.index_of, card_dict)
    assert extra == {"drafts": 1} and skips.unknown_pack_cards == 1
    assert [x.pick_in_pack for x in recs] == [1, 2]
    assert recs[0].pack == [2, 0] and recs[0].picked == 0 and recs[0].popularity == [1800.0, 1500.0]
    res = bl.evaluate(recs, tiny_model.score_packs([x.pool for x in recs], [x.pack for x in recs]))
    assert res["overall"]["top1"] == 0.5 and res["overall"]["contested_picks"] == 1
    assert res["overall"]["contested_top1"] == 0.0 and "by_skill_bucket" not in res


def test_canonical_card_dict_skips_flavor_names():
    simple = {"o1": {"name": "Balin's Tomb", "elo": 1700}, "o2": {"name": "Sol Ring"}}
    carddict = {
        "p1": {"oracle_id": "o1", "name": "Balin's Tomb", "hasFlavorName": True, "language": "en"},
        "p2": {"oracle_id": "o1", "name": "Tomb Back", "isExtra": True, "language": "en"},
        "p3": {"oracle_id": "o1", "name": "Ancient Tomb", "hasFlavorName": False, "language": "en"},
    }
    out = ce.canonical_card_dict(simple, carddict)
    assert out == {"o1": {"name": "Ancient Tomb", "elo": 1700}, "o2": {"name": "Sol Ring"}}
    assert ce.canonical_card_dict(simple, None) is simple


def test_pool_before_pick_drops_logged_pick():
    assert bl.pool_before_pick({"pool": [3, 7, 5], "picked": 7}) == [3, 5]
    assert bl.pool_before_pick({"pool": [3, -1], "picked": 9}) == [3]
    assert bl.pool_before_pick({"picked": 1}) == []
