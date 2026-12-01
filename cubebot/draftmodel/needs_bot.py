"""``ours_needs``: our draft model plus the need-aware bonus (``cubebot.needs``).

score = model logit + lambda * schedule(pack) * need bonus (win-rate points). lambda (logits per
point) comes from ``$CUBEBOT_NEEDS_LAMBDA`` (default ``DEFAULT_LAMBDA``) so pods can sweep it.
"""

from __future__ import annotations

import os

import numpy as np

from cubebot.draftmodel.bot import OurBot
from cubebot.sim.bots import Pick, _scores, softmax

DEFAULT_LAMBDA = 0.5
_cache: dict = {}


def _needs(cube_key: str = ""):
    """Need scorer; with $CUBEBOT_NEEDS_SHEET=1, a cube with a written-guide sheet uses its anchors."""
    sheet = None
    if os.environ.get("CUBEBOT_NEEDS_SHEET") == "1":
        from cubebot import cubesheet

        name = next((k for k in ("synergy", "friend") if cube_key.lower().startswith(k)), None)
        if name and (cubesheet.SHEETS_DIR / f"{name}.yaml").exists():
            sheet = cubesheet.load(name)
    if sheet is not None:
        key = f"needs:{sheet.cube}"
        if key not in _cache:
            from cubebot.__main__ import _raw_17l
            from cubebot.evaluators.context import load_or_build
            from cubebot.needs import Needs

            _cache[key] = Needs(load_or_build(_raw_17l("game")), sheet=sheet)
        return _cache[key]
    if "needs" not in _cache:
        from cubebot.__main__ import _raw_17l
        from cubebot.evaluators.context import load_or_build
        from cubebot.needs import Needs

        _cache["needs"] = Needs(load_or_build(_raw_17l("game")))
    return _cache["needs"]


class NeedsBot(OurBot):
    name = "ours_needs"

    def __init__(self, *a, lam: float = DEFAULT_LAMBDA, cube_key: str = "", **kw):
        super().__init__(*a, **kw)
        self.lam = lam
        self.needs = _needs(cube_key)

    def pick(self, view) -> Pick:
        import torch

        from cubebot.needs import schedule

        with torch.no_grad():
            b = self.batch(view)
            for k in ("skill", "cube", "pick_frac", "pack_frac", "pack_no"):
                b[k] = b[k].reshape(1)
            logits, lane_logits = self.model(b)
        s = logits[0].float().cpu().numpy()
        lp = torch.softmax(lane_logits[0], 0).cpu().numpy()
        pick_index = len(view.pool)
        bonus = self.needs.bonus([c.name for c in view.pack], [c.name for c in view.pool], lp, pick_index)
        s = s + self.lam * schedule(view.pack_no - 1) * bonus
        probs = softmax([float(x) for x in s])
        best = int(np.argmax(s))
        top = [view.pack[i].name for i in np.argsort(-bonus)[:3] if bonus[i] > 0]
        note = f"{probs[best]:.0%} on this pick" + (f"; needs favor {', '.join(top)}" if top else "")
        return Pick(best, _scores(view.pack, probs), note=note, info={"need_bonus_pts": {view.pack[i].name: round(float(bonus[i]), 3)
                                                                                        for i in range(len(bonus)) if bonus[i]}})


def factory(cube, rng):
    from cubebot.draftmodel import bot as B

    base = B.factory(cube, rng)
    lam = float(os.environ.get("CUBEBOT_NEEDS_LAMBDA", DEFAULT_LAMBDA))
    return NeedsBot(base.model, base.ids, base.lane_names, base.device, base.cube_id, base.skill_bin, lam=lam,
                    cube_key=cube.key)
