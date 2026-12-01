import csv
import gzip
import random

import numpy as np
import pytest

from cubebot.draftmodel import data as D

torch = pytest.importorskip("torch")
from cubebot.draftmodel import train as T  # noqa: E402
from cubebot.draftmodel.model import DraftNet  # noqa: E402

CARDS = ["Sol Ring", "Black Lotus", "Mox Pearl", "Island", "Counterspell", "Brainstorm"]


def _draft_file(path, drafts):
    """drafts: {draft_id: [(pack_no, pick_no, [pack names], pick)]}"""
    header = ["draft_id", "pack_number", "pick_number", "pick", "user_game_win_rate_bucket"] + \
             [f"pack_card_{c}" for c in CARDS]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for did, rows in drafts.items():
            for pn, kn, pack, pick in reversed(rows):  # out of order on purpose
                w.writerow([did, pn, kn, pick, "0.62"] + [pack.count(c) for c in CARDS])


def test_seventeenlands_seats_history_and_pool(tmp_path):
    p = tmp_path / "draft.csv.gz"
    _draft_file(p, {"dA": [(0, 0, ["Sol Ring", "Black Lotus", "Mox Pearl"], "Black Lotus"),
                           (0, 1, ["Island", "Counterspell"], "Counterspell"),
                           (0, 2, ["Brainstorm"], "Brainstorm")]})
    vocab = D.Vocab(CARDS)
    ps, stats = D.seventeenlands_drafts(p, vocab, holdout_pct=0, val_pct=0)
    fp = ps.freeze()
    assert len(fp) == 3 and stats["picks_split0"] == 3
    v = vocab.get
    assert fp.pick_no.tolist() == [1, 2, 3] and fp.pack_size.tolist() == [3, 3, 3]
    assert fp.pool(0).tolist() == [] and fp.pool(2).tolist() == [v("Black Lotus"), v("Counterspell")]
    cards, w = fp.history(2)
    assert sorted(cards.tolist()) == sorted([v("Sol Ring"), v("Mox Pearl"), v("Island")])
    assert w.tolist() == [0.0, 0.0, 0.5]  # Island was seen one pick deeper into its pack
    assert fp.skill[0] == D.skill_bin("0.62") == 5

    ix = T.build_index(fp)
    assert ix.hist_n.tolist() == [0, 2, 3] and ix.pool_n.tolist() == [0, 1, 2]
    b = T.collate(fp, ix, np.array([0, 2]), "cpu")
    assert b["target"].tolist() == [1, 0]
    assert b["pack_mask"].tolist() == [[True, True, True], [True, False, False]]
    assert b["hist_mask"][0].sum() == 0 and b["hist_mask"][1].sum() == 3

    path = tmp_path / "picks.npz"
    fp.save(path)
    fp2 = D.FrozenPicks.load(path)
    assert fp2.draft_keys == fp.draft_keys and (fp2.hist_w == fp.hist_w).all()


def test_cubecobra_seats_and_splits():
    names = {i: n for i, n in enumerate(CARDS)}
    vocab = D.Vocab(CARDS)

    def pick(did, pool, pack, picked, date=1):
        return {"draft": did, "pool": pool, "pack": pack, "picked": picked, "date": date}

    picks = [
        pick("ok", [], [0, 1, 2], 1), pick("ok", [1], [3, 4], 4), pick("ok", [1, 4], [5], 5),
        pick("late", [0], [0, 1], 0, date=10), pick("late", [0, 1], [1], 1, date=11),  # post-pick pool convention
        pick("two_seats", [], [0, 1], 0), pick("two_seats", [], [2, 3], 2),
    ]
    ps, stats = D.cubecobra_drafts(picks, names.get, vocab, test_after_ms=5, val_pct=0)
    fp = ps.freeze()
    assert stats["drafts_dropped_not_one_seat"] == 1
    assert fp.draft_keys == ["cc:ok", "cc:late"]
    assert fp.split.tolist() == [0, 0, 0, 2, 2]
    assert fp.pick_no.tolist() == [1, 2, 3, 1, 2] and fp.cube.tolist() == [1] * 5


def test_model_forward_and_unknown_card_scores():
    V = len(CARDS) + 1
    content = np.random.default_rng(0).normal(size=(V, 10)).astype(np.float32)
    m = DraftNet(content, n_lanes=3, d=16)
    b = {
        "pack": torch.tensor([[1, 2, 0]]), "pack_mask": torch.tensor([[True, True, False]]),
        "pool": torch.tensor([[3]]), "pool_mask": torch.tensor([[True]]),
        "hist": torch.tensor([[4, 5]]), "hist_mask": torch.tensor([[True, True]]),
        "hist_w": torch.tensor([[0.2, 0.9]]), "skill": torch.tensor([3]), "cube": torch.tensor([1]),
        "pick_frac": torch.tensor([0.1]), "pack_frac": torch.tensor([0.0]), "pack_no": torch.tensor([0]),
    }
    logits, lanes = m(b)
    assert logits.shape == (1, 3) and torch.isinf(logits[0, 2]) and torch.isfinite(logits[0, :2]).all()
    assert lanes.shape == (1, 3)
    # offsets start at zero, so a card never trained still scores from content alone
    assert m.offset.weight.detach().abs().sum().item() == 0.0
    no_hist = DraftNet(content, n_lanes=3, d=16, use_history=False)
    assert no_hist(b)[0].shape == (1, 3)


def test_metrics_match_baseline_definitions():
    fp = D.PickSet()
    fp.add_draft("x", [([1, 2, 3], 2, 0, 1, 3), ([1, 3], 3, 0, 2, 3)], skill=0, cube=0, split=2)
    fp = fp.freeze()
    pop = np.array([0, 0.9, 0.1, 0.5])  # card 1 most popular
    rows = T.score_rows(fp, np.array([0, 1]), [np.array([0.0, 2.0, 1.0]), np.array([1.0, 0.0])], pop)
    # pick 0: model top = card 2 (human 2) -> right; contested (popular = 1). pick 1: model top = 1, human 3 -> wrong
    assert rows == [(True, True, False, True), (False, True, False, True)]
    m = T.metrics(rows)
    assert m["top1"] == 0.5 and m["contested_top1"] == 0.5 and m["popularity_top1"] == 0.0
    br = T.breakdown(fp, np.array([0, 1]), rows, with_skill=True)
    assert br["by_pick_in_pack"]["1-5"]["picks"] == 2 and "unknown" in br["by_skill_bucket"]


def test_train_smoke():
    rng = random.Random(0)
    ps = D.PickSet()
    for d in range(30):
        seq = []
        for k in range(4):
            pack = rng.sample(range(1, 7), 4 - k)
            seq.append((pack, max(pack), 0, k + 1, 4))  # humans always take the highest id
        ps.add_draft(f"d{d}", seq, skill=1, cube=0, split=0 if d < 25 else 1)
    fp = ps.freeze()
    ix = T.build_index(fp)
    content = np.eye(7, dtype=np.float32)
    m = DraftNet(content, n_lanes=2, d=8)
    log = T.train(m, fp, ix, epochs=30, batch=16, lr=1e-2, device="cpu", log=lambda *_: None)
    assert log[-1]["val_top1"] > 0.6


def test_train_checkpoint_resume(tmp_path):
    rng = random.Random(1)
    ps = D.PickSet()
    for d in range(20):
        seq = [(rng.sample(range(1, 7), 3), 0, 0, 1, 3)]
        seq = [(pk, max(pk), 0, 1, 3) for pk, *_ in seq]
        ps.add_draft(f"d{d}", seq, skill=1, cube=0, split=0 if d < 16 else 1)
    fp = ps.freeze()
    ix = T.build_index(fp)
    content = np.eye(7, dtype=np.float32)
    ck = tmp_path / "ck.pt"
    quiet = dict(batch=8, device="cpu", log=lambda *_: None)
    torch.manual_seed(0)
    straight = DraftNet(content, n_lanes=2, d=8)
    T.train(straight, fp, ix, epochs=4, **quiet)
    torch.manual_seed(0)
    a = DraftNet(content, n_lanes=2, d=8)
    T.train(a, fp, ix, epochs=4, ckpt_path=ck, stop_after=2, **quiet)  # "power cut" after epoch 2
    torch.manual_seed(1)  # a fresh process: different init, all state must come from the checkpoint
    b = DraftNet(content, n_lanes=2, d=8)
    log = T.train(b, fp, ix, epochs=4, ckpt_path=ck, resume=True, **quiet)
    assert [r["epoch"] for r in log] == [1, 2, 3, 4]
    assert not ck.with_suffix(".pt.tmp").exists()
    for (n, x), (_, y) in zip(straight.state_dict().items(), b.state_dict().items()):
        assert torch.allclose(x, y, atol=2e-3), n  # same run up to float noise


def test_offset_dropout_and_exclude():
    V = len(CARDS) + 1
    content = np.random.default_rng(0).normal(size=(V, 10)).astype(np.float32)
    m = DraftNet(content, n_lanes=3, d=16, offset_dropout=1.0)
    with torch.no_grad():
        m.offset.weight.normal_()
        m.qoffset.weight.normal_()
    b = {
        "pack": torch.tensor([[1, 2]]), "pack_mask": torch.tensor([[True, True]]),
        "pool": torch.tensor([[3]]), "pool_mask": torch.tensor([[True]]),
        "hist": torch.tensor([[4]]), "hist_mask": torch.tensor([[True]]),
        "hist_w": torch.tensor([[0.5]]), "skill": torch.tensor([3]), "cube": torch.tensor([0]),
        "pick_frac": torch.tensor([0.1]), "pack_frac": torch.tensor([0.0]), "pack_no": torch.tensor([0]),
    }
    no_off = DraftNet(content, n_lanes=3, d=16, use_offsets=False)
    no_off.load_state_dict(m.state_dict())
    m.train()
    no_off.eval()
    assert torch.allclose(m(b)[0], no_off(b)[0], atol=1e-5)  # all offsets dropped == content only
    m.eval()
    assert not torch.allclose(m(b)[0], no_off(b)[0])        # offsets are used at inference

    ps = D.PickSet()
    ps.add_draft("x", [([1, 2, 3], 2, 0, 1, 3), ([1, 3], 3, 0, 2, 3)], skill=1, cube=0, split=0)
    fp = ps.freeze()
    ix = T.build_index(fp)
    exclude = np.zeros(V, bool)
    exclude[1] = True
    bb = T.collate(fp, ix, np.array([0, 1]), "cpu", exclude=exclude)
    assert bb["pack_mask"][0].tolist() == [False, True, True]    # card 1 removed from the pack
    assert bb["hist"][1].tolist() == [1, 3] and bb["hist_mask"][1].tolist() == [False, True]  # ...and from history


def test_cubecobra_duplicate_seats_are_deduped():
    names = {i: n for i, n in enumerate(CARDS)}
    vocab = D.Vocab(CARDS)
    seat = [{"draft": "d", "pool": [], "pack": [0, 1, 2], "picked": 1, "date": 1},
            {"draft": "d", "pool": [1], "pack": [3, 4], "picked": 4, "date": 1}]
    ps, stats = D.cubecobra_drafts(seat * 8, names.get, vocab, test_after_ms=5, val_pct=0)
    assert stats["duplicate_picks_removed"] == 14 and len(ps.freeze()) == 2
