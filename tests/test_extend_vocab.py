import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pandas")

from cubebot import config  # noqa: E402
from cubebot.draftmodel.bot import extend_vocab  # noqa: E402
from cubebot.draftmodel.model import DraftNet  # noqa: E402


def _batch(pack):
    t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt)  # noqa: E731
    return {"pack": t(pack), "pack_mask": t([True] * len(pack), torch.bool),
            "pool": t([1, 2]), "pool_mask": t([True, True], torch.bool),
            "hist": t([3]), "hist_mask": t([True], torch.bool), "hist_w": t([0.5], torch.float32),
            "skill": torch.tensor([0]), "cube": torch.tensor([0]), "pick_frac": torch.tensor([0.1]),
            "pack_frac": torch.tensor([0.0]), "pack_no": torch.tensor([0])}


def test_extend_vocab_keeps_old_scores_and_scores_new_cards_from_content():
    rng = np.random.default_rng(0)
    model = DraftNet(rng.normal(size=(10, 12)).astype(np.float32), n_lanes=4, d=16).eval()
    with torch.no_grad():
        model.offset.weight.normal_()
        model.qoffset.weight.normal_()
        before, _ = model(_batch([4, 5, 6]))
    new = rng.normal(size=(2, 12)).astype(np.float32)
    ids = extend_vocab(model, new)
    assert list(ids) == [10, 11] and model.content.shape[0] == 12
    assert torch.all(model.offset.weight[10:] == 0) and torch.all(model.qoffset.weight[10:] == 0)
    with torch.no_grad():
        after, _ = model(_batch([4, 5, 6]))
        both, _ = model(_batch([4, 10, 11]))
        assert torch.allclose(before, after, atol=1e-5)
        assert torch.isfinite(both).all()
        # a new card's vector is the content MLP alone
        assert torch.allclose(model.card_vecs(torch.tensor([10])), model.card_mlp(torch.as_tensor(new[:1])), atol=1e-6)
    assert extend_vocab(model, np.zeros((0, 12), np.float32)) == range(12, 12)


def test_custom_rebuild_matches_training_row():
    """A known card rebuilt through the custom-card path reproduces its stored content row
    (tags excluded: custom cards have none). Needs the desktop's card_features.parquet."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sentence_transformers")
    path = config.DERIVED_DIR / "card_features.parquet"
    if not path.exists():
        pytest.skip("no card_features.parquet")
    from cubebot.draftmodel import bot
    from cubebot.draftmodel.model import content_matrix
    from cubebot.sim.cube import Card

    feats = pd.read_parquet(path)
    bot._cache["feats"] = feats
    row = next(r for r in feats.to_dict("records")
               if "//" not in r["oracle_text"] and r["oracle_text"] and "Creature" in list(r["types"]) and len(r["tags"]) == 0)
    card = Card(name=row["name"], type=row["type_line"], cmc=row["cmc"], colors=list(row["colors"]),
                produces=[c for c in row["produced_mana"] if c != "C"], text=row["oracle_text"], custom=True)
    (rebuilt,) = bot.feature_rows([card])
    assert rebuilt["text"] == row["text"]
    X_old, _ = content_matrix([row["name"]], feats)
    X_new, _ = content_matrix([row["name"]], pd.concat([feats[feats.name != row["name"]], pd.DataFrame([rebuilt])],
                                                         ignore_index=True))
    assert np.allclose(X_old, X_new, atol=1e-3)
