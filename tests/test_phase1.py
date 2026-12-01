import csv
import gzip
import json

from cubebot import cards
from cubebot.config import SEVENTEEN_LANDS_CUBE
from cubebot.data import cubecobra, seventeenlands


def _write_gz_csv(path, header, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_count_drafts(tmp_path):
    p = tmp_path / "draft.csv.gz"
    header = ["draft_id", "draft_time", "user_game_win_rate_bucket", "pick",
              "pack_card_Black Lotus", "pack_card_Sol Ring", "pack_card_Island", "pool_Black Lotus", "pool_Sol Ring"]
    _write_gz_csv(p, header, [
        ["d1", "2026-01-02", "0.6", "Black Lotus", 1, 1, 0, 0, 0],
        ["d1", "2026-01-02", "0.6", "Sol Ring", 0, 1, 0, 1, 0],
        ["d2", "2026-01-01", "0.5", "Sol Ring", 1, 1, 0, 0, 0],
    ])
    c = seventeenlands.count_drafts(p).as_dict()
    assert c["picks"] == 3 and c["drafts"] == 2 and c["distinct_cards"] == 3
    assert c["drafts_by_skill_bucket"] == {"0.50": 1, "0.60": 1}
    assert c["first_draft_time"] == "2026-01-01"
    assert seventeenlands.card_names(p) == ["Black Lotus", "Sol Ring"]


def test_count_games(tmp_path):
    p = tmp_path / "game.csv.gz"
    _write_gz_csv(p, ["draft_id", "build_index", "won", "user_game_win_rate_bucket"], [
        ["d1", "0", "True", "0.6"], ["d1", "0", "False", "0.6"], ["d2", "0", "True", "0.5"],
    ])
    c = seventeenlands.count_games(p).as_dict()
    assert c["games"] == 3 and c["distinct_decks"] == 2 and c["win_rate"] == 0.6667


def test_normalize_and_overlap():
    assert cards.normalize("Fable of the Mirror-Breaker // Reflection of Kiki-Jiki") == "fable of the mirror-breaker"
    assert cards.normalize("Jötun Grunt") == "jotun grunt"
    r = cards.overlap(["Black Lotus", "Delver of Secrets // Insectile Aberration", "Mana Drain"],
                      ["Black Lotus", "Delver of Secrets"])
    assert r["shared"] == 2 and r["only_a"] == ["Mana Drain"]


def test_cubecobra_shapes():
    new = {"cards": {"mainboard": [{"details": {"name": "Sol Ring"}}, {"name": "Mox Pearl"}]}}
    old = {"cards": [{"details": {"name": "Sol Ring"}}]}
    assert cubecobra.card_names(new) == ["Sol Ring", "Mox Pearl"]
    assert cubecobra.card_names(old) == ["Sol Ring"]


def test_17lands_url():
    assert SEVENTEEN_LANDS_CUBE.url("draft") == (
        "https://data.17landscapes.com/analysis_data/draft_data/"
        "draft_data_public.Cube_-_Powered.PremierDraft.csv.gz"
    )


def test_skill_bucket_rounding():
    assert seventeenlands.skill_bucket("0.7000000000000001") == "0.70"
    assert seventeenlands.skill_bucket("") == "unknown"


def test_field_size_limit_fits_c_long():
    import csv
    assert csv.field_size_limit() <= 2**31 - 1


def test_omenpaths_alias_shares_key_with_paper_card():
    from cubebot import cards
    from cubebot.draftmodel.data import Vocab

    assert cards.normalize("Goben, Gene-Splice Savant") == cards.normalize("Norman Osborn")
    assert cards.normalize("Ademi of the Silkchutes") == cards.normalize("Spectacular Spider-Man")
    assert cards.overlap(["Goben, Gene-Splice Savant"], ["Norman Osborn // Green Goblin"])["shared"] == 1
    v = Vocab(["Goben, Gene-Splice Savant", "Norman Osborn // Green Goblin", "Black Lotus"])
    assert v.names == ["<pad>", "Black Lotus", "Norman Osborn // Green Goblin"]
    a = v.get("Norman Osborn // Green Goblin")
    assert v.get("Goben, Gene-Splice Savant") == a and v.add("Goben, Gene-Splice Savant") == a
