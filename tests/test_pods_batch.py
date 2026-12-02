import json

from cubebot import labeling


def _write(path, bot, seeds, base_score):
    with open(path, "w", encoding="utf-8") as f:
        for sd in seeds:
            seats = [{"seat": s, "score": base_score + 0.001 * s, "colors": "WR",
                      "deck": {f"{bot}_card{s}": 1, "Plains": 8, "Mountain": 8},
                      "pool": [f"{bot}_card{s}", f"{bot}_side{s}"], "health": {}, "gate_pass": True} for s in range(8)]
            f.write(json.dumps({"seed": sd, "cube": "arena", "bots": bot, "seats": seats}) + "\n")


def test_pods_batch_pairs_same_seat_and_hides_bots(tmp_path):
    _write(tmp_path / "arena_ours_needs.jsonl", "ours", range(3), 0.60)
    _write(tmp_path / "arena_cubecobra.jsonl", "cc", range(3), 0.61)
    batch, truth = labeling.pods_batch(tmp_path, {"arena": 4}, {}, "batch_099", seed=1)
    assert batch["n"] == 4 and batch["kind"] == "blind-h2h"
    assert all("judge" not in it and "bot" not in json.dumps(it) for it in batch["items"])
    for it in batch["items"]:
        t = truth["items"][it["id"]]
        assert {t["a"]["bot"], t["b"]["bot"]} == {"ours_needs", "cubecobra"}
        names = {c["name"] for side in "ab" for c in it[side]["cards"]}
        assert any(n.endswith(f"card{t['seat']}") for n in names)                     # same seat on both sides
        assert any(c["name"].startswith(("ours_side", "cc_side")) for side in "ab" for c in it[side]["sideboard"])
