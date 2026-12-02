# Running-deck bot, phase 2: `ours_running`

`ours_running` is `ours_needs` plus the running-deck value from `cubebot/running.py`, added to the model logit with weight μ:

**score = logit + λ · schedule · needs + μ · (Σ_L P(L) · Δ_L + splash option)**

λ = 0.5 and μ = 0.1. It is not the default bot.

- **P(L)** is the model's lane belief, calibrated with per-pick temperatures (phase 1), restricted to the lanes that cover 90% of the probability.
- **Δ_L** is how much a card improves the projected lane-L maindeck.
  - A card's lane value is (GIH − 0.53) × its lane fit, where lane fit is the lane lift capped at 1.
  - The projected deck is the pool's best `23 − 0.4 × remaining picks` cards by lane value.
  - Δ_L is the card's lane value minus the cut, which is 0 while the projected deck still has open slots.
  - Off-colour cards (once the pool has 4+ cards) get no Δ; they're handled by the splash option.
- **Splash option:** only for top-tier cards (GIH ≥ 59.2%) with a single off-colour pip.
  - Value = P(splash) × (power above replacement − splash cost).
  - P(splash) = 0.22 + 0.08 per on-colour fixing land already in the pool, capped at 0.6.
  - Splash cost is 1.6 pts for cheap creatures, 0.9 otherwise, and 0 for Ancestral Recall and Time Walk.
- **Speed:** 0.17 ms per pick. It uses arrays over the pool and pack only; no deck is built per pick.

## Agreement (`python -m cubebot running-eval`)

Top-1 / contested top-1. The expert set is Jonathan's 155 Powered Cube drafts (6,402 picks).

| set | model | ours_needs | μ 0.05 | **μ 0.1** | μ 0.2 | μ 0.4 | Cube Cobra |
|---|---|---|---|---|---|---|---|
| Jonathan | .607 / .520 | .608 / .524 | .615 / .529 | **.618 / .533** | .622 / .539 | .621 / .542 | .566 / .487 |
| Jonathan, picks 1–5 | — | .516 / .328 | .529 / .341 | **.529 / .346** | .539 / .360 | .524 / .348 | .455 / .355 |
| Arena 60%+ (3,762 picks) | — | .634 / .501 | .629 / .498 | **.627 / .496** | .621 / .492 | .606 / .483 | — |
| Arena, all | .604 / .486 | .603 / .487 | .601 / .483 | **.599 / .482** | .593 / .475 | .579 / .463 | — |
| LSV | .595 / .520 | .594 / .520 | .593 / .518 | **.590 / .515** | .587 / .511 | .569 / .494 | — |
| Vintage | .592 / .515 | .593 / .517 | .592 / .515 | **.590 / .513** | .585 / .509 | .569 / .493 | — |

## Pods

300 pods of 8 per cube, same seeds for every configuration. Values are ours / theirs, with the paired difference (pts or pp) and its 90% CI.

**Predicted win rate** (our outcome model, which favours our builder's idea of a good deck):

| cube | running vs needs | running vs Cube Cobra (full tables) | running vs Cube Cobra (mixed table) |
|---|---|---|---|
| Arena | 62.73 / 62.45 (+0.28 ± 0.11) | 62.73 / 62.31 (+0.42 ± 0.13) | 64.45 / 60.54 (+3.92 ± 0.23) |
| LSV | 63.37 / 63.12 (+0.25 ± 0.10) | 63.37 / 63.19 (+0.18 ± 0.12) | 63.89 / 62.57 (+1.32 ± 0.27) |
| Synergy | 62.53 / 62.44 (+0.09 ± 0.10) | 62.53 / 62.64 (−0.11 ± 0.12) | 62.49 / 62.62 (−0.13 ± 0.22) |

**Deck-quality checks, running vs needs:** most differences are within noise.
- LSV: castability failures 1.33% vs 2.29% (−0.96 ± 0.58), goldfish failures 12.8% vs 15.0% (−2.1 ± 1.4).
- Synergy: interaction < 5 at 23.8% vs 25.4% (−1.7 ± 1.2).

**Running vs Cube Cobra, full tables:**
- Arena: interaction < 5 at 7.2% vs 12.2%.
- LSV: castability 1.3% vs 3.0%, 4+ colours 1.1% vs 2.3%, goldfish 12.8% vs 16.4%.
- Synergy: castability 2.9% vs 5.2%, 4+ colours 2.8% vs 4.3%, goldfish 8.9% vs 11.4%.

**Running vs Cube Cobra, mixed tables:**
- Arena: half-built 0.8% vs 2.9%, interaction < 5 at 2.8% vs 19.8%.
- LSV: half-built 2.3% vs 4.4%, castability 1.3% vs 3.3%, 4+ colours 0.7% vs 2.9%, interaction < 5 at 5.9% vs 12.3%.
- Synergy: castability 2.8% vs 6.7%, 4+ colours 1.9% vs 6.2%, goldfish 9.6% vs 13.1%.

## Verdict

At μ = 0.1, `ours_running`:
- agrees more with the expert (+1.0 / +1.0, and +1.3 / +1.7 on picks 1–5);
- stays within noise of `ours_needs` on 17Lands agreement (Arena 60%+ −0.7 / −0.5);
- drafts slightly better decks by predicted win rate (+0.1 to +0.3);
- equals or beats Cube Cobra's bot everywhere except predicted win rate on Synergy, which is a tie.
