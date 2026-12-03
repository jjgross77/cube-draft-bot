"""The trained set-model deck scorer: ``SetScorer.load(name).score_deck(deck, ctx)`` and per-card contextual values.

Same interface as OutcomeModel.score_deck (predicted game win rate at high drafter skill). Used behind a flag
(evaluators.outcome backend ``set``); not the default.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from cubebot.setmodel import data as D
from cubebot.setmodel.model import ValueHead, load


CLIP = 6.0


class SetScorer:
    def __init__(self, enc, heads, mu, sd, pmu, device, ens=None, fit_feats=False, encoder_name="stage1"):
        self.enc, self.heads, self.mu, self.sd, self.pmu, self.device = enc, heads, mu, sd, pmu, device
        self.ens, self.fit_feats, self.encoder_name = ens, fit_feats, encoder_name
        self.vidx = D.name_index()

    @classmethod
    def load(cls, name: str = "stage1", device: str | None = None) -> "SetScorer":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(D.OUT / f"scorer_{name}.pt", map_location=device, weights_only=False)
        c = D.load_cards()
        text = torch.tensor(c["text"].astype(np.float32), device=device)
        feats = torch.tensor(c["feats"], device=device)
        enc = load(D.OUT / f"encoder_{ck['encoder']}.pt", text, feats, device).eval()
        heads = []
        for st in ck["heads"]:
            h = ValueHead(ck["d"], ck["n_deck"]).to(device)
            h.load_state_dict(st)
            heads.append(h.eval())
        return cls(enc, heads, ck["mu"], ck["sd"], ck["pmu"], device, ck.get("ens"), ck.get("fit_feats", False), ck["encoder"])

    def standardize(self, x: np.ndarray) -> np.ndarray:
        """As in training, but a feature that was constant on the 17Lands decks (sd ~ 0: a lane no 17Lands deck
        plays) stays at 0, and the rest is clipped to +-CLIP sd, so decks from other cubes can't blow the score up."""
        sd = np.where(self.sd < 1e-4, np.inf, self.sd)
        return np.clip((x - self.mu) / sd, -CLIP, CLIP).astype(np.float32)

    def _cards(self, deck: dict[str, int], ctx):
        from cubebot import deckfeatures as dfx

        names, ids, pw = [], [], []
        for n, k in deck.items():
            if n in dfx.BASIC_COLOR:
                continue
            i = self.vidx.get(n) or self.vidx.get(n.split(" // ")[0])
            if i is None:
                continue
            for _ in range(k):
                names.append(n); ids.append(i); pw.append(ctx.power(n))
        return names[:D.MAX_CARDS], ids[:D.MAX_CARDS], pw[:D.MAX_CARDS]

    @torch.no_grad()
    def card_values_batch(self, decks: list[dict[str, int]], ctx, bs: int = 512) -> list[dict[str, float]]:
        """v_i only (no deck features needed): per deck, card name -> mean contextual value over its copies."""
        return self._batch(decks, ctx, None, bs, scores=False)[1]

    @torch.no_grad()
    def score_batch(self, decks: list[dict[str, int]], ctx, skill: float | None = None, bs: int = 512):
        """(predicted game win rates, per-deck {card: v_i}) for many decks at once."""
        return self._batch(decks, ctx, skill, bs, scores=True)

    def _batch(self, decks, ctx, skill, bs, scores):
        from cubebot.evaluators.outcome import HIGH_SKILL, deck_features

        skill = HIGH_SKILL if skill is None else skill
        out_s, out_v = [], []
        for s0 in range(0, len(decks), bs):
            chunk = decks[s0:s0 + bs]
            cards = [self._cards(d, ctx) for d in chunk]
            L = max(1, max(len(c[1]) for c in cards))
            idx = np.zeros((len(chunk), L), np.int64)
            pw = np.zeros((len(chunk), L), np.float32)
            for b, (_, ids, p) in enumerate(cards):
                idx[b, :len(ids)] = ids
                pw[b, :len(p)] = p
            m = (idx != 0).astype(np.float32)
            T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=self.device)  # noqa: E731
            it, pt, mt = T(idx, torch.long), T((pw - self.pmu) * 10 * m), T(m)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                h = self.enc(it).float()
            if scores:
                x = np.stack([deck_features(d, ctx, skill) for d in chunk]).astype(np.float32)
                if self.fit_feats:
                    from cubebot.setmodel import fit as FT

                    x = np.concatenate([x, FT.features_from_ids(FT.get(self.encoder_name), [c[1] for c in cards])], 1)
                x = self.standardize(x)
                xt = T(x)
                res = [head(h, pt, mt, xt) for head in self.heads]
                sc = torch.stack([r[0] for r in res]).mean(0).cpu().numpy()
                v = torch.stack([r[1] for r in res]).mean(0).cpu().numpy()
                out_s.append(sc)
            else:
                v = torch.stack([head.card_values(h, pt) * mt for head in self.heads]).mean(0).cpu().numpy()
            for b, (names, _, _) in enumerate(cards):
                acc: dict[str, list] = {}
                for j, n in enumerate(names):
                    acc.setdefault(n, []).append(float(v[b, j]))
                out_v.append({n: float(np.mean(a)) for n, a in acc.items()})
        return (np.concatenate(out_s) if scores else None), out_v

    def score_deck(self, deck: dict[str, int], ctx, skill: float | None = None) -> float:
        return float(self.score_batch([deck], ctx, skill)[0][0])

    def card_values(self, deck: dict[str, int], ctx, skill: float | None = None) -> list[tuple[str, float]]:
        """Each nonbasic card's contextual value v_i in this deck (higher = contributes more), best first."""
        v = self.card_values_batch([deck], ctx)[0]
        return sorted(v.items(), key=lambda t: -t[1])


class ScorerBackend:
    """An OutcomeModel whose ``score_deck`` comes from the set model (``set``) or a 50/50 z-score ensemble of both
    (``ensemble``, mapped back to the current model's win-rate scale). Everything else (``predict``, ``names``...)
    is the current outcome model's."""

    def __init__(self, om, sc: SetScorer, mode: str):
        if mode == "ensemble" and not sc.ens:
            raise ValueError("this scorer checkpoint has no ensemble statistics; rerun stage2")
        self.om, self.sc, self.mode = om, sc, mode

    def __getattr__(self, k):
        return getattr(self.om, k)

    def score_deck(self, deck, ctx, skill=None):
        from cubebot.evaluators.outcome import HIGH_SKILL

        s = self.sc.score_deck(deck, ctx, skill)
        if self.mode == "set":
            return s
        e = self.sc.ens
        c = self.om.score_deck(deck, ctx, HIGH_SKILL if skill is None else skill)
        z = ((c - e["cur_mu"]) / e["cur_sd"] + (s - e["set_mu"]) / e["set_sd"]) / 2
        return e["cur_mu"] + e["cur_sd"] * z


@lru_cache(maxsize=2)
def get(name: str = "stage1") -> SetScorer:
    return SetScorer.load(name)
