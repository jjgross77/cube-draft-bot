import csv
import gzip
import json
import random

import pytest

from cubebot import decks, labeling

HEADER = ["draft_id", "build_index", "match_number", "game_number", "main_colors", "splash_colors",
          "won", "user_game_win_rate_bucket", "deck_Sol Ring", "deck_Island", "deck_Delver of Secrets",
          "sideboard_Sol Ring"]


def _game_file(path, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def test_build_decks(tmp_path):
    p = tmp_path / "game.csv.gz"
    rows = []
    # d1 build 0: 6 games, 4 wins (Bo1: one game per match)
    for m, won in enumerate([True, True, False, True, False, True], 1):
        rows.append(["d1", "0", m, 1, "U", "", str(won), "0.6000000000000001", 1, 16, 1, 0])
    # d1 build 1 (rebuild): 2 games -> dropped by min_games
    rows += [["d1", "1", 7, 1, "UR", "", "False", "0.6", 1, 15, 0, 1]] * 2
    # d2: Bo3-style match 1 won 2-1, match 2 lost 0-2, then 1 more game -> 6 games
    for m, g, won in [(1, 1, True), (1, 2, False), (1, 3, True), (2, 1, False), (2, 2, False), (3, 1, True)]:
        rows.append(["d2", "0", m, g, "WU", "R", str(won), "", 0, 17, 1, 0])
    _game_file(p, rows)

    kept, summary = decks.build_decks(p, min_games=6)
    by = {d["key"]: d for d in kept}
    assert set(by) == {"d1:0", "d2:0"}
    d1 = by["d1:0"]
    assert d1["maindeck"] == {"Sol Ring": 1, "Island": 16, "Delver of Secrets": 1}
    assert (d1["games"], d1["wins"], d1["losses"], d1["win_rate"]) == (6, 4, 2, 0.6667)
    assert (d1["match_wins"], d1["match_losses"], d1["skill"], d1["n_cards"]) == (4, 2, "0.60", 18)
    d2 = by["d2:0"]
    assert (d2["match_wins"], d2["match_losses"], d2["skill"], d2["splash_colors"]) == (2, 1, "unknown", "R")
    assert summary["decks_total"] == 3 and summary["decks_kept"] == 2

    out = tmp_path / "decks.jsonl"
    decks.write_jsonl(kept, out)
    assert decks.read_jsonl(out) == kept


INFO = {
    "Sol Ring": {"type": "Artifact", "cmc": 1, "color": "Colorless"},
    "Delver of Secrets": {"type": "Creature — Human Wizard", "cmc": 1, "color": "Blue"},
    "Counterspell": {"type": "Instant", "cmc": 2, "color": "Blue"},
    "Volcanic Island": {"type": "Land — Island Mountain", "cmc": 0, "color": "Lands"},
}


def test_decklist_sorting():
    dl = labeling.decklist({"Sol Ring": 1, "Island": 8, "Counterspell": 1, "Delver of Secrets": 1,
                            "Volcanic Island": 1, "Mystery Card": 1}, INFO)
    assert [c["name"] for c in dl["cards"]] == ["Delver of Secrets", "Counterspell", "Sol Ring",
                                               "Volcanic Island", "Mystery Card"]
    assert dl["basics"] == {"Island": 8} and dl["n_cards"] == 13


def _fake_decks(n=400, seed=1):
    rng = random.Random(seed)
    colors = ["WR", "UB", "WU", "UR", "BG"]
    out = []
    for i in range(n):
        games = rng.randint(6, 9)
        wins = rng.randint(3, games)
        out.append({"key": f"d{i}:0", "draft_id": f"d{i}", "build_index": "0",
                    "main_colors": colors[i % len(colors)], "splash_colors": "", "skill": "0.55",
                    "games": games, "wins": wins, "losses": games - wins,
                    "win_rate": round(wins / games, 4), "match_wins": wins, "match_losses": games - wins,
                    "maindeck": {"Sol Ring": 1, "Island": 16, "Counterspell": 1}})
    return out


def test_make_batch_no_truth_leakage():
    ds = _fake_decks()
    batch, truth = labeling.make_batch(ds, INFO, "batch_001", 40, seed=3, truth="win-rate")
    assert batch["n"] == 40 and len(truth["items"]) == 40
    text = json.dumps(batch)
    for secret in ("win_rate", "wins", "games", "draft_id", "skill", "better", "clear", "near", "repeat", "d1:"):
        assert secret not in text
    assert set(batch["items"][0]) == {"id", "a", "b"}
    kinds = [t["kind"] for t in truth["items"].values()]
    assert kinds.count("near") == 10 and kinds.count("clear") == 30
    keys = []
    for t in truth["items"].values():
        gap = abs(t["a"]["win_rate"] - t["b"]["win_rate"])
        if t["kind"] == "clear":
            assert gap >= labeling.CLEAR_GAP - 1e-9
            assert t["better"] == ("A" if t["a"]["win_rate"] > t["b"]["win_rate"] else "B")
        else:
            assert gap <= labeling.NEAR_GAP + 1e-9 and t["better"] is None
        assert t["a"]["draft_id"] != t["b"]["draft_id"]
        keys += [t["a"]["key"], t["b"]["key"]]
    assert len(keys) == len(set(keys))  # no deck reused within a batch


def test_make_batch_repeats_and_scoring():
    ds = _fake_decks()
    b1, t1 = labeling.make_batch(ds, INFO, "batch_001", 30, seed=1, truth="win-rate")
    b2, t2 = labeling.make_batch(ds, INFO, "batch_002", 30, prior=[(b1, t1)], seed=2, truth="win-rate")
    reps = {i: t for i, t in t2["items"].items() if t["kind"] == "repeat"}
    assert len(reps) == 3
    shown = {it["id"]: it for it in b2["items"]}
    orig_items = {it["id"]: it for it in b1["items"]}
    for i, t in reps.items():
        o = orig_items[t["repeat_of"]]
        if t["swapped"]:
            assert shown[i]["a"] == o["b"] and shown[i]["b"] == o["a"]
        else:
            assert shown[i]["a"] == o["a"]

    # A perfect labeler on clear pairs, "close" on near pairs, consistent on repeats.
    truth = {**t1["items"], **t2["items"]}

    def perfect(i, t):
        return t["better"] or "close"

    labels = [{"id": i, "choice": perfect(i, t), "reason": "", "timestamp": f"2026-01-01T00:00:{n:02d}", "ms": 4000}
              for n, (i, t) in enumerate(truth.items())]
    res = labeling.score_labels(labels, truth)
    assert res["clear"]["accuracy_when_called"] == 1.0 and res["clear"]["too_close"] == 0
    assert res["near"]["too_close"] == res["near"]["items"]
    assert res["repeats"]["with_original_label"] == 3 and res["repeats"]["consistency"] == 1.0
    assert res["median_seconds_per_item"] == 4.0


def test_score_labels_fixture():
    truth = {
        "b-1": {"kind": "clear", "better": "A", "a": {"win_rate": 0.8}, "b": {"win_rate": 0.5}},
        "b-2": {"kind": "clear", "better": "B", "a": {"win_rate": 0.5}, "b": {"win_rate": 0.7}},
        "b-3": {"kind": "clear", "better": "A", "a": {"win_rate": 0.9}, "b": {"win_rate": 0.6}},
        "b-4": {"kind": "near", "better": None, "a": {"win_rate": 0.6}, "b": {"win_rate": 0.62}},
        "b-5": {"kind": "repeat", "repeat_of": "b-1", "swapped": True, "original_kind": "clear",
                "better": "B", "a": {"win_rate": 0.5}, "b": {"win_rate": 0.8}},
    }
    labels = [
        {"id": "b-1", "choice": "B", "timestamp": "t1"},      # changed below (undo + relabel)
        {"id": "b-1", "choice": "A", "timestamp": "t2"},
        {"id": "b-2", "choice": "A", "timestamp": "t3"},      # wrong
        {"id": "b-3", "choice": "close", "timestamp": "t4"},
        {"id": "b-4", "choice": "B", "timestamp": "t5"},      # picked the higher win rate
        {"id": "b-5", "choice": "A", "timestamp": "t6"},      # swapped repeat: A now = original B -> inconsistent
        {"id": "zzz", "choice": "A", "timestamp": "t7"},
    ]
    res = labeling.score_labels(labels, truth)
    assert res["labeled"] == 6 and res["unknown_ids"] == ["zzz"]
    assert res["clear"] == {"items": 3, "called": 2, "too_close": 1, "correct": 1,
                            "accuracy_when_called": 0.5, "accuracy_counting_close_as_wrong": 0.3333}
    assert res["near"] == {"items": 1, "too_close": 0, "picked_higher_win_rate": 1}
    assert res["repeats"] == {"with_original_label": 1, "consistent": 0, "consistency": 0.0}
    assert res["repeats_of_clear"]["correct"] == 0


def test_next_batch_name(tmp_path):
    assert labeling.next_batch_name(tmp_path) == "batch_001"
    (tmp_path / "batch_001.json").write_text("{}")
    (tmp_path / "batch_001.truth.json").write_text("{}")
    assert labeling.next_batch_name(tmp_path) == "batch_002"


@pytest.mark.parametrize("line,expected", [("Creature — Elf", "Creature"), ("Artifact Creature — Golem", "Creature"),
                                           ("Legendary Planeswalker — Jace", "Planeswalker"), ("Kindred Instant", "Instant"),
                                           ("Enchantment Land — Urza's Saga", "Land"), ("Artifact Land", "Land"),
                                           ("Sorcery // Land", "Sorcery")])
def test_main_type(line, expected):
    assert labeling.main_type(line) == expected


def test_build_runs(tmp_path):
    p = tmp_path / "game.csv.gz"
    rows = []

    def run(draft, results, build="0", colors="WR"):
        for m, won in enumerate(results, 1):
            rows.append([draft, build, m, 1, colors, "", str(won), "0.55", 1, 16, 0, 0])

    T, F = True, False
    run("seven", [T, T, F, T, T, T, T, T])          # 7-1
    run("trophyless", [F, T, F, F])                 # 1-3
    run("unfinished", [T, T, F])                    # 2-1: dropped
    run("weird", [T, F, F, F, F])                   # 1-4: impossible, dropped
    run("rebuilt", [T, F, F])                       # 1-2 on build 0 ...
    run("rebuilt", [F], build="1")                  # ... + 0-1 on build 1 = 1-3 over two builds: dropped
    _game_file(p, rows)
    runs, summary = decks.build_runs(p)
    by = {r["draft_id"]: r for r in runs}
    assert set(by) == {"seven", "trophyless"}
    assert (by["seven"]["run_wins"], by["seven"]["run_losses"], by["seven"]["final_record"]) == (7, 1, "7-1")
    assert by["trophyless"]["final_record"] == "1-3"
    assert summary["runs_total"] == 5 and summary["runs_finished"] == 3 and summary["runs_unfinished"] == 1
    assert summary["finished_with_rebuilds_dropped"] == 1
    assert summary["runs_impossible_record_dropped"] == {"1-4": 1}
    assert summary["finished_by_final_record"] == {"1-3": 2, "7-1": 1}


def _fake_runs(n=600, seed=2):
    rng = random.Random(seed)
    colors = ["WR", "UB", "WU", "UR", "BG"]
    recs = [(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3), (7, 0), (7, 1), (7, 2)]
    out = []
    for i in range(n):
        w, l = rng.choice(recs)
        out.append({"key": f"r{i}:0", "draft_id": f"r{i}", "build_index": "0",
                    "main_colors": colors[i % len(colors)], "splash_colors": "", "skill": "0.55",
                    "games": w + l, "wins": w, "losses": l, "win_rate": round(w / (w + l), 4),
                    "match_wins": w, "match_losses": l, "run_wins": w, "run_losses": l,
                    "final_record": f"{w}-{l}", "maindeck": {"Sol Ring": 1, "Island": 16}})
    return out


def test_make_batch_final_record():
    batch, truth = labeling.make_batch(_fake_runs(), INFO, "batch_001", 60, seed=5)
    assert truth["truth"] == "final-record" and batch["n"] == 60
    text = json.dumps(batch)
    for secret in ("run_wins", "final_record", "win_rate", "draft_id", "better", "clear", "near", "r1:"):
        assert secret not in text
    items = truth["items"].values()
    clear = [t for t in items if t["kind"] == "clear"]
    near = [t for t in items if t["kind"] == "near"]
    assert len(clear) == 45 and len(near) == 15
    for t in clear:
        hi, lo = sorted((t["a"], t["b"]), key=lambda s: -s["run_wins"])
        assert hi["run_wins"] >= 6 and lo["run_wins"] <= 1 and lo["run_losses"] == 3
        assert t["better"] == ("A" if t["a"] is hi else "B")
    assert all(t["a"]["final_record"] == t["b"]["final_record"] and t["better"] is None for t in near)
    assert len({t["a"]["final_record"] for t in near}) >= 8  # a mix of records
    keys = [s["key"] for t in items for s in (t["a"], t["b"])]
    assert len(keys) == len(set(keys))


def test_within_archetype_batch_and_ratings():
    runs = _fake_runs()
    lanes_of = {r["key"]: ((1, "Lane one", "aggro") if i % 2 else (2, "Lane two", "control")) for i, r in enumerate(runs)}
    batch, truth = labeling.make_batch(runs, INFO, "batch_002", 20, seed=4, near_share=0.2, repeat_share=0.0,
                                       group_of=lanes_of)
    assert batch["kind"] == "within-archetype" and [a["key"] for a in batch["ratings"]][0] == "mana"
    for it in batch["items"]:
        t = truth["items"][it["id"]]
        assert lanes_of[t["a"]["key"]][0] == lanes_of[t["b"]["key"]][0]   # same main lane
        assert it["archetype"]["same"] == "lane" and it["archetype"]["name"] in ("Lane one", "Lane two")
    text = json.dumps(batch)
    for secret in ("run_wins", "final_record", "draft_id", "better"):
        assert secret not in text

    # rating correlations: ratings that follow the feature give +1
    keys = [t[s]["key"] for t in truth["items"].values() for s in ("a", "b")]
    feat = {k: float(i) for i, k in enumerate(keys)}
    labels = []
    for i, (iid, t) in enumerate(truth["items"].items()):
        labels.append({"id": iid, "choice": None, "timestamp": f"t{i:03d}",
                       "ratings": {s: {"interaction": 1 + feat[t[s]["key"]] / len(keys) * 4} for s in ("a", "b")}})

    def features_of(k):
        return {f: feat[k] for fs in labeling.ATTRIBUTE_FEATURES.values() for f in fs}

    res = labeling.rating_correlations(labels, truth["items"], features_of)
    assert res["rated_decks"] == 40
    assert res["attributes"]["interaction"]["interaction count"] == 1.0
    assert res["attributes"]["mana"]["n"] == 0


def test_within_archetype_batch_balances_lanes():
    from collections import Counter

    runs = _fake_runs()
    # lane 1 holds ~80% of decks; pairs should still spread evenly across the three lanes
    lanes_of = {r["key"]: ((1, "Big", "aggro") if i % 5 else ((2, "Small", "control") if i % 10 else (3, "Tiny", "combo")))
                for i, r in enumerate(runs)}
    batch, truth = labeling.make_batch(runs, INFO, "batch_009", 12, seed=1, near_share=0.0, repeat_share=0.0,
                                       group_of=lanes_of)
    per_lane = Counter(it["archetype"]["name"] for it in batch["items"])
    assert len(batch["items"]) == 12 and max(per_lane.values()) - min(per_lane.values()) <= 2, per_lane


def test_oracle_info_shapes_like_carddict():
    from cubebot import labeling

    c = {"name": "Bonecrusher Giant // Stomp", "cmc": 3, "type_line": "Creature — Giant // Instant — Adventure",
         "card_faces": [{"colors": ["R"], "type_line": "Creature — Giant"}, {"colors": ["R"]}]}
    assert labeling.card_info_from_oracle(c) == {"type": "Creature — Giant // Instant — Adventure", "cmc": 3, "color": "Red", "cost": ""}
    labeling._ORACLE_INFO = {"New Card": {"type": "Creature — Elf", "cmc": 2, "color": "Green"}}
    try:
        out = labeling.decklist({"New Card": 1, "Forest": 16}, {})
        assert out["cards"][0]["cmc"] == 2 and out["cards"][0]["type"] == "Creature"
    finally:
        labeling._ORACLE_INFO = None


def test_x_spells_show_at_main_slot():
    from cubebot import deckfeatures as dfx
    from cubebot import labeling as L

    facts = {"Pest Infestation": dfx.CardFacts("Pest Infestation", ["Sorcery"], 1, {"G": 1}, cost="{X}{X}{G}"),
             "Walking Ballista": dfx.CardFacts("Walking Ballista", ["Artifact", "Creature"], 0, cost="{X}{X}"),
             "Mawloc": dfx.CardFacts("Mawloc", ["Creature"], 2, {"R": 1, "G": 1}, cost="{X}{R}{G}"),
             "Lightning Bolt": dfx.CardFacts("Lightning Bolt", ["Instant"], 1, {"R": 1}, cost="{R}")}
    info = {n: {"type": "/".join(f.types), "cmc": f.cmc, "color": "Green"} for n, f in facts.items()}
    cards = {c["name"]: c["cmc"] for c in L.decklist({n: 1 for n in facts}, info, facts=facts)["cards"]}
    assert cards["Pest Infestation"] == 5   # X=2 is its most common cast (X_OVERRIDES)
    assert cards["Walking Ballista"] == 4
    assert cards["Mawloc"] == 2             # X=0 is a real play
    assert cards["Lightning Bolt"] == 1
    # no facts: the oracle cost is used when the oracle file is there; otherwise the mana value stays
    assert L.x_slot("Lightning Bolt", "Instant", 1) == 1
