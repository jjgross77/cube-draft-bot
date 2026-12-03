"""usage: python -m cubebot.setmodel.run_probes NAME  -> probe results for encoder_NAME.pt (held-out decks)."""
import json
import sys

import numpy as np
import torch

from cubebot.setmodel import data as D, probes
from cubebot.setmodel.model import load
from cubebot.setmodel.pretrain import VAL_EVERY

name = sys.argv[1]
c = D.load_cards()
text = torch.tensor(c["text"].astype(np.float32), device="cuda")
feats = torch.tensor(c["feats"], device="cuda")
model = load(D.OUT / f"encoder_{name}.pt", text, feats, "cuda")
cards, offsets, _ = D.load_decks()
idx = np.arange(0, len(offsets) - 1, VAL_EVERY)
res = probes.run(model, c, cards, offsets, idx)
(D.OUT / f"probes_{name}.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    if v.get("n"):
        print(f"{k:28s} n={v['n']:4d} sign_acc={v['sign_acc']:.2f} log_lift={v['log_lift']:+.2f} "
              f"net={v['net_lift']:+.2f} p_with={v['p_with']:.4f} p_without={v['p_without']:.4f}{'  [held out]' if v['held_out'] else ''}")
    else:
        print(f"{k:28s} n=0")
