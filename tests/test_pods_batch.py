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


def test_h2h_stats_counts_bot_picks_and_model_agreement():
    truth = {"b-001": {"kind": "h2h", "cube": "arena", "a": {"bot": "ours_needs", "score": 0.62}, "b": {"bot": "cubecobra", "score": 0.60}},
             "b-002": {"kind": "h2h", "cube": "arena", "a": {"bot": "cubecobra", "score": 0.65}, "b": {"bot": "ours_needs", "score": 0.61}},
             "b-003": {"kind": "h2h", "cube": "lsv", "a": {"bot": "cubecobra", "score": 0.6}, "b": {"bot": "ours_needs", "score": 0.6}}}
    labels = [{"id": "b-001", "choice": "A", "timestamp": "1"}, {"id": "b-002", "choice": "B", "timestamp": "2"},
              {"id": "b-003", "choice": "close", "timestamp": "3"}]
    r = labeling.h2h_stats(labels, truth)
    assert r["picked"] == {"ours": 2, "other": 0, "close": 1, "unlabeled": 0}
    assert r["ours_share_of_calls"] == 1.0 and r["agrees_with_predicted_win_rate"] == 0.5



def test_batches_show_usual_slot_from_facts(tmp_path):
    """With card facts, a batch shows Force of Will at its usual slot (0), not its mana value (5)."""
    from cubebot.deckfeatures import AltCost, CardFacts

    facts, info = {}, {}
    for s in range(8):
        n = f"ours_card{s}"
        facts[n] = CardFacts(n, ["Instant"], 5, {"U": 2}, cost="{3}{U}{U}")
        facts[n].alt_costs = (AltCost("free", "", 0, False, False),)
        info[n] = {"type": "Instant", "cmc": 5, "color": "Blue"}
    _write(tmp_path / "arena_ours_needs.jsonl", "ours", range(3), 0.60)
    _write(tmp_path / "arena_cubecobra.jsonl", "cc", range(3), 0.61)
    with_facts, _ = labeling.pods_batch(tmp_path, {"arena": 4}, info, "batch_099", seed=1, facts=facts)
    plain, _ = labeling.pods_batch(tmp_path, {"arena": 4}, info, "batch_099", seed=1)

    def slots(b):
        return [c["cmc"] for it in b["items"] for side in "ab" for c in it[side]["cards"] if c["name"] in facts]

    assert slots(with_facts) and set(slots(with_facts)) == {0}
    assert set(slots(plain)) == {5}
