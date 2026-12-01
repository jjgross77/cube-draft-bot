# Guide-driven drafting

**Goal:** draft a new cube's synergy archetypes well without training on that cube's picks, by reading
its written guide the way a human does. The test is the Synergy cube held out entirely. Reference points
(post-release picks, top-1 / contested):

| | Synergy |
|---|---|
| Cube Cobra (trained on this cube) | 0.563 / 0.516 |
| Ours, never trained on it | 0.456 / 0.378 |
| Ours, fine-tuned on its picks (upper bound) | 0.560 / 0.504 |

## Cube sheets

`cubebot/resources/cube_sheets/<cube>.yaml`, loaded by `cubebot/cubesheet.py`. Each archetype has an id, a
name, colors, a class (aggro, tempo, value, control or combo), a prose description, and anchor cards by role
(enablers, payoffs, support). Cards not named get archetype affinity from text. Sheets also carry cube notes
and lane rules (used by people and the guide doc; the model ignores them for now).

- `synergy.yaml` was written by Claude from the designer's primer and five archetype posts. It has 18
  archetypes and anchors 360 of the 540 cards, and every anchor is checked against the current list
  (cards the 2022 posts name but the cube has since cut were dropped).
- Cubes without a guide (Arena, LSV, Vintage, the friend's cube) get sheets in the same format.
  - For training: auto-generated from our 15 NMF lanes. Anchors are each lane's top-loading cards, roles come
    from `card_roles.json` (glue → support) and the description is the lane name plus its top cards.
  - For a new guideless cube: Claude writes the sheet from the card list alone. That is the same as the
    Synergy sheet without the guide, and it's the second test condition.

## Model change

Replace the fixed 15-lane belief with lanes read from the sheet. The number of archetypes K varies by cube,
so everything over archetypes is permutation-invariant (shared weights, sum or attention over k).

1. **Archetype vectors.** `e_k` = MLP(MiniLM(description)) + role-weighted mean of the anchors' content
   vectors. Use the card content tower so anchors and unseen cards live in the same space.
2. **Card affinity.** `A_ck` = anchor weight (enabler/payoff 1.0, support 0.5) if c is an anchor of k, else
   a learned temperature × cosine(proj(content_c), e_k) through a sigmoid. Precompute per cube.
3. **Lane state from the drafter's own information only** (pack, own picks, seen and passed packs):
   - pool belief `b_k` = normalized Σ over pool of `A_ik`;
   - per-archetype enabler and payoff counts in the pool;
   - openness `o_k` = affinity mass of cards seen late, as the existing late-seen weighting does.
4. **Synergy score for a pack card c.** Σ_k softmax(b)_k · MLP([b_k, A_ck, role_ck one-hot, enablers_k,
   payoffs_k, class_k one-hot, o_k]). The MLP can learn "payoff needed when enablers > payoffs" and "stay in
   lane for combo/value classes, flex for aggro/tempo" (Jonathan's observations) without hard-coding them.
   Add it to the existing pair score; keep the offsets and the content prior.
5. **Training.** Arena + LSV + Vintage with their auto-sheets. No Synergy picks anywhere: card features for
   Synergy-only cards come from text, as for unseen cards. To make the model actually use text affinity rather
   than memorize anchors, drop a random 30–50% of anchors per draft, and with probability 0.2 drop the whole
   sheet (fall back to text-only clustering of the cube).

## Experiments

1. Synergy held out, three conditions: no sheet (the current model), guide sheet, card-list-only sheet. Report
   top-1, top-3 and contested on post-release picks, plus contested on picks where the human took an
   archetype anchor.
2. No regression on Arena and LSV: same test sets as production, as deployed (fixed skill).
3. Pods on Synergy (100 × 8, fixed seeds): predicted win rate, share of decks in a synergy archetype by the
   sheet, enabler/payoff balance, lane mix vs Synergy humans (by sheet archetype, which is now possible).
4. If the guide sheet helps: write a card-list-only sheet for the friend's cube and use it in its pods.

Success means guide-sheet contested on Synergy clearly above 0.378, ideally approaching the fine-tuned 0.504,
with Arena and LSV within noise.

## Results (2026-12-01)

Three attempts to put the cube sheet inside the pick model all came out null on held-out Synergy, where neither model saw Synergy picks in training:

| Run | Contested, no sheet | Contested, guide sheet |
|---|---|---|
| Sheet synergy term (PR #34) | .408 | .408 |
| Plus offset dropout 0.5 and an auxiliary archetype loss | .406 | .406 |
| Sheet anchors as enabler/payoff needs in pods (PR #42) | no pod effect (+0.05 ± 0.04) | |

The term's within-pack spread collapsed to about 0.01 logits against about 2.2 for the full score. Pool, history, content and the pair scorer already explain picks, so an archetype layer read from text added nothing the model could use.

What actually closed the Synergy gap:
- training on Synergy picks: .567 / .520 (v2);
- drafting Synergy with the Cube Cobra cube context (PR #45).

For a new cube with no picks, the baseline is the base model plus content-only card vectors.

Sheets remain useful for people: archetype definitions in the deck judge and the review tool, plus guide notes. A future model attempt should replace the learned lane head with the sheet's archetypes, rather than add a side term next to it, and only once picks from a second guided cube exist.
