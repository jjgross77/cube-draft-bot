"""Set model: shapes, masking, value head and save/load round trip (tiny random model on CPU, no data needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cubebot.setmodel import data as D  # noqa: E402
from cubebot.setmodel.exam import wilson  # noqa: E402
from cubebot.setmodel.model import Config, DeckEncoder, ValueHead, load, save  # noqa: E402


def _tiny(n=50, f=D.N_FEATS, t=16):
    torch.manual_seed(0)
    text, feats = torch.randn(n, t), torch.randn(n, f)
    cfg = Config(n_cards=n, n_feats=f, text_dim=t, d=32, heads=4, layers=2)
    return DeckEncoder(cfg, text, feats).eval(), text, feats


def test_encoder_shapes_and_padding():
    m, _, _ = _tiny()
    x = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 10, 11, 12]])
    h = m(x)
    assert h.shape == (2, 5, 32)
    # padding doesn't change the real cards' embeddings
    h2 = m(torch.tensor([[5, 6, 7]]))
    assert torch.allclose(h[0, :3], h2[0], atol=1e-5)
    # set model: order doesn't matter
    h3 = m(torch.tensor([[7, 5, 6]]))
    assert torch.allclose(h2[0, 0], h3[0, 1], atol=1e-5)


def test_masked_logits_exclude_special_tokens():
    m, _, _ = _tiny()
    h = m(torch.tensor([[5, 6, D.MASK]]))
    lg = m.masked_logits(h[:, -1], m.vocab())
    assert lg.shape == (1, 50)
    assert lg[0, D.PAD] < -1e3 and lg[0, D.MASK] < -1e3


def test_value_head_masks_padding():
    head = ValueHead(32, 7).eval()
    h, p = torch.randn(2, 5, 32), torch.randn(2, 5)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)
    s, v = head(h, p, mask, torch.randn(2, 7))
    assert s.shape == (2,) and v.shape == (2, 5)
    assert torch.all(v[0, 3:] == 0)


def test_save_load_roundtrip(tmp_path):
    m, text, feats = _tiny()
    save(m, tmp_path / "enc.pt")
    m2 = load(tmp_path / "enc.pt", text, feats).eval()
    x = torch.tensor([[5, 6, 7, 8]])
    assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_card_features_and_neutral_text():
    c = {"name": "Lightning Bolt", "type": "Instant", "cmc": 1, "colors": ["R"], "color_identity": ["R"],
         "parsed_cost": ["r"], "oracle_text": "Lightning Bolt deals 3 damage to any target.", "elo": 1400}
    f = D.card_features(c)
    assert f.shape == (D.N_FEATS,) and f.dtype == np.float32
    t = D.neutral_text(c)
    assert "Lightning Bolt" not in t and "CARDNAME" in t


def test_wilson():
    p, lo, hi = wilson(8, 10)
    assert p == 0.8 and lo < 0.8 < hi
    assert wilson(0, 0) == [None, None, None]


def test_scorer_backend_ensemble_and_delegation():
    from cubebot.setmodel.scorer import ScorerBackend

    class Om:
        names = ["x"]

        def score_deck(self, deck, ctx, skill=None):
            return 0.55

    class Sc:
        ens = {"cur_mu": 0.5, "cur_sd": 0.05, "set_mu": 0.6, "set_sd": 0.1}

        def score_deck(self, deck, ctx, skill=None):
            return 0.7

    b = ScorerBackend(Om(), Sc(), "ensemble")
    # z_cur = 1, z_set = 1 -> z = 1 -> 0.5 + 0.05
    assert abs(b.score_deck({}, None) - 0.55) < 1e-9
    assert b.names == ["x"]
    assert ScorerBackend(Om(), Sc(), "set").score_deck({}, None) == 0.7


def test_load_scorer_rejects_unknown_backend(monkeypatch):
    from cubebot.evaluators import outcome

    monkeypatch.setattr(outcome.OutcomeModel, "load", staticmethod(lambda *a, **k: "om"))
    assert outcome.load_scorer("outcome") == "om"
    with pytest.raises(ValueError):
        outcome.load_scorer("nope")


def test_fit_adjustment_shape():
    from cubebot.setmodel.fit import adjustment

    assert adjustment(0.0) == 0.0 and adjustment(-0.9) == 0.0 and adjustment(0.9) == 0.0
    assert adjustment(-2.0) == pytest.approx(-1.0)
    assert adjustment(3.0) == pytest.approx(0.5)  # quarter slope above +1


def test_builder_fit_flag_off_by_default(monkeypatch):
    from cubebot.evaluators import builder as B

    monkeypatch.delenv(B.FIT_ENV, raising=False)
    assert not B.fit_enabled()
    monkeypatch.setenv(B.FIT_ENV, "1")
    monkeypatch.setenv(B.FIT_ENV + "_WEIGHT", "1.5")
    assert B.fit_enabled() and B.fit_weight() == 1.5
    monkeypatch.setenv(B.FIT_ENV, "0")
    assert not B.fit_enabled()


def test_scorer_standardize_ignores_constant_features():
    from cubebot.setmodel.scorer import CLIP, SetScorer

    sc = SetScorer.__new__(SetScorer)
    sc.mu, sc.sd = np.array([0.0, 1.0, 0.0]), np.array([0.0, 2.0, 1e-3])
    x = sc.standardize(np.array([[5.0, 3.0, 1.0]]))
    assert x[0, 0] == 0.0 and x[0, 1] == pytest.approx(1.0) and x[0, 2] == CLIP
