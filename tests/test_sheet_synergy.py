import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cubebot.cubesheet import Archetype, CubeSheet
from cubebot.draftmodel.model import DraftNet
from cubebot.draftmodel.sheet_synergy import sheet_arrays


def _sheet():
    return CubeSheet(cube="t", source="test", notes="", archetypes=[
        Archetype(id="a", name="A", colors=["W"], cls="combo", description="x", enablers=["c1"], payoffs=["c2"]),
        Archetype(id="b", name="B", colors=["U"], cls="aggro", description="y", support=["c3"]),
    ])


def _batch(B=4, P=5, V=8):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randint(1, V, s, generator=g)  # noqa: E731
    return {"pack": r(B, P), "pack_mask": torch.ones(B, P, dtype=torch.bool), "pool": r(B, 3),
            "pool_mask": torch.ones(B, 3, dtype=torch.bool), "hist": r(B, 6), "hist_mask": torch.ones(B, 6, dtype=torch.bool),
            "hist_w": torch.rand(B, 6, generator=g), "skill": torch.zeros(B, dtype=torch.long),
            "cube": torch.zeros(B, dtype=torch.long), "pick_frac": torch.rand(B, generator=g),
            "pack_frac": torch.zeros(B), "pack_no": torch.zeros(B, dtype=torch.long),
            "draft": torch.tensor([0, 1, 0, 1])}


def test_sheet_arrays_and_forward():
    names = ["<pad>"] + [f"c{i}" for i in range(1, 8)]
    arr = sheet_arrays(_sheet(), names, kmax=4, desc_emb=np.random.rand(2, 384).astype(np.float32))
    assert arr["aw"][1, 0] == 1.0 and arr["role"][2, 0] == 2 and arr["aw"][3, 1] == 0.5 and arr["kmask"].sum() == 2
    content = np.random.rand(8, 40).astype(np.float32)
    m = DraftNet(content, n_lanes=3, d=16, sheet=True, kmax=4)
    m.syn.set_sheets([arr], np.array([0, -1]))
    torch.nn.init.normal_(m.syn.g[-1].weight)  # make the term non-zero
    m.eval()
    b = _batch()
    s, _ = m(b)
    assert s.shape == (4, 5) and torch.isfinite(s).all()
    m.syn.draft_sheet = torch.tensor([-1, -1])
    s0, _ = m(b)
    assert not torch.allclose(s[0], s0[0]) and torch.allclose(s[1], s0[1])  # draft 1 has no sheet either way
    m.train()
    s, _ = m(b)
    s.sum().backward()


def test_aux_loss_on_aligned_sheet():
    names = ["<pad>"] + [f"c{i}" for i in range(1, 8)]
    arr = sheet_arrays(_sheet(), names, kmax=4, desc_emb=np.random.rand(2, 384).astype(np.float32))
    arr["aligned"] = np.array(True)
    m = DraftNet(np.random.rand(8, 40).astype(np.float32), n_lanes=3, d=16, sheet=True, kmax=4)
    m.syn.sheet_drop = 0.0
    m.syn.set_sheets([arr], np.array([0, 0]))
    m.train()
    b = _batch()
    b["lanes"] = torch.tensor([[1.0, 0, 0]] * 4)
    b["lane_mask"] = torch.ones(4, dtype=torch.bool)
    m(b)
    loss = m.aux_loss(b)
    assert torch.is_tensor(loss) and loss.item() > 0
    loss.backward()
