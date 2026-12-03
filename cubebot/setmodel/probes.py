"""Dependency probes for the set model (Jonathan's notes and the hand rules as a held-out exam, never as inputs).

Stage 1 probe: in real held-out Cube Cobra decks that play the anchor card (Stoneforge) and some of its support
(equipment), remove the support, mask one slot, and compare the model's probability that the slot is support with
the anchor present vs the anchor removed. A model that learned the dependency puts more mass on support when the
anchor is there: mean log-lift, net of a control that removes a random other card instead of the anchor, and
sign accuracy (share of decks where removing the anchor hurts support more than removing a random card).

``HELD_OUT`` families are never looked at while choosing models or settings, to check generalization to
dependencies nobody tuned for.
"""

from __future__ import annotations

import numpy as np
import torch

from cubebot.evaluators import support as S
from cubebot.setmodel import data as D

PROBES = {
    "stoneforge->equipment": (["Stoneforge Mystic"], S.GOOD_EQUIPMENT),
    "led->storm": (["Lion's Eye Diamond"], S.STORM_FINISHERS | {"Underworld Breach"}),
    "natural_order->big_green": (["Natural Order"], {"Atraxa, Grand Unifier", "Craterhoof Behemoth", "Woodfall Primus",
                                                      "Worldspine Wurm", "Primeval Titan", "Avenger of Zendikar",
                                                      "Terastodon", "Hornet Queen", "Toski, Bearer of Secrets"}),
    "show_and_tell->fatty": (["Show and Tell"], {"Griselbrand", "Emrakul, the Aeons Torn", "Atraxa, Grand Unifier",
                                                  "Omniscience", "Archon of Cruelty", "Ulamog, the Infinite Gyre"}),
    "sneak_attack->fatty": (["Sneak Attack"], {"Griselbrand", "Emrakul, the Aeons Torn", "Atraxa, Grand Unifier",
                                                "Archon of Cruelty", "Ulamog, the Infinite Gyre", "Inferno Titan"}),
    "tinker->artifact": (["Tinker"], {"Blightsteel Colossus", "Myr Battlesphere", "Sundering Titan", "Wurmcoil Engine",
                                      "Portal to Phyrexia", "Bolas's Citadel", "Phyrexian Revoker"}),
    "reanimate->fatty": (["Reanimate", "Animate Dead", "Necromancy"], {"Griselbrand", "Archon of Cruelty",
                                                                       "Atraxa, Grand Unifier", "Grief", "Sire of Insanity"}),
    "entomb->reanimation": (["Entomb"], {"Reanimate", "Animate Dead", "Necromancy", "Exhume"}),
    "karn->artifacts": (["Karn, the Great Creator"], {"Mycosynth Lattice", "Sol Ring", "Mana Crypt", "Grim Monolith"}),
    "spellseeker->targets": (["Spellseeker"], S.SPELLSEEKER_TARGETS),
    # held out: not looked at while choosing models or settings
    "hexmage->depths": (["Vampire Hexmage"], {"Dark Depths", "Thespian's Stage"}),
    "oracle->consultation": (["Thassa's Oracle"], S.ORACLE_ENABLERS),
    "crop_rotation->lands": (["Crop Rotation"], S.CROP_TARGETS),
    "narset->draw7": (["Narset, Parter of Veils"], {"Wheel of Fortune", "Timetwister", "Echo of Eons", "Windfall",
                                                    "Day's Undoing", "Memory Jar"}),
}
HELD_OUT = {"hexmage->depths", "oracle->consultation", "crop_rotation->lands", "narset->draw7"}


def name_index(cards: dict) -> dict[str, int]:
    return D.name_index()


@torch.no_grad()
def slot_logprobs(model, decks: list[list[int]], device) -> torch.Tensor:
    """Log-probabilities over the vocab for one masked slot appended to each deck."""
    L = max(len(d) for d in decks) + 1
    x = torch.zeros((len(decks), L), dtype=torch.long, device=device)
    for b, d in enumerate(decks):
        x[b, :len(d)] = torch.tensor(d, device=device)
        x[b, len(d)] = D.MASK
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(x)
        hm = h[torch.arange(len(decks), device=device), torch.tensor([len(d) for d in decks], device=device)]
        logits = model.masked_logits(hm, model.vocab()).float()
    return torch.log_softmax(logits, -1)


def run(model, cards: dict, deck_cards, offsets, idx, device="cuda", max_decks: int = 300) -> dict:
    model.eval()
    ni = name_index(cards)
    out = {}
    # inverted index over the held-out decks
    decks = [deck_cards[offsets[i]:offsets[i + 1]] for i in idx]
    for name, (anchors, targets) in PROBES.items():
        a_ids = {ni[a] for a in anchors if a in ni}
        t_ids = sorted({ni[t] for t in targets if t in ni})
        if not a_ids or not t_ids:
            out[name] = {"n": 0}
            continue
        tset = set(t_ids)
        sel = [d for d in decks if a_ids & set(d.tolist()) and tset & set(d.tolist())][:max_decks]
        if not sel:
            out[name] = {"n": 0}
            continue
        with_a = [[c for c in d.tolist() if c not in tset] for d in sel]
        without = [[c for c in d if c not in a_ids] for d in with_a]
        tt = torch.tensor(t_ids, device=device)
        lw = torch.logsumexp(slot_logprobs(model, with_a, device)[:, tt], -1)
        lo = torch.logsumexp(slot_logprobs(model, without, device)[:, tt], -1)
        diff = (lw - lo).cpu().numpy()
        # control: remove a random other card instead of the anchor (deck size and composition shift alone)
        rng = np.random.default_rng(0)
        ctrl = []
        for d in with_a:
            others = [c for c in d if c not in a_ids]
            drop = others[rng.integers(len(others))]
            ctrl.append([c for c in d if c != drop])
        lc = torch.logsumexp(slot_logprobs(model, ctrl, device)[:, tt], -1)
        cdiff = (lw - lc).cpu().numpy()
        out[name] = {"n": len(sel), "sign_acc": float(np.mean(diff > cdiff)), "log_lift": float(np.mean(diff)),
                     "control_lift": float(np.mean(cdiff)), "net_lift": float(np.mean(diff - cdiff)),
                     "p_with": float(np.exp(lw.cpu().numpy()).mean()), "p_without": float(np.exp(lo.cpu().numpy()).mean()),
                     "held_out": name in HELD_OUT}
    model.train()
    return out
