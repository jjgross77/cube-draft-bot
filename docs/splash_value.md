# Splash value of cards (17Lands Arena Powered Cube)

Same ridge as the card-value guide (game win rate ~ all cards + skill + number of colors), plus one extra
term per card for copies played off a splash (the card's color is a deck splash color, not a main color).
Main value = contribution in a main color; splash value = main + splash term; penalty = splash term.
Cards with 30+ splashed decks: 181. Points of game win rate; 90% bootstrap intervals (30 resamples).

Decks: all 29260; 60%+ drafters 5462.

## Top 20 by splash value (all decks, skill-controlled)

| card | splashed decks | main value | splash value [90% CI] | penalty [90% CI] | splash value, 60%+ |
|---|---|---|---|---|---|
| Time Walk | 425 | +1.44 | +1.42 [+0.99, +1.77] | -0.02 [-0.15, +0.17] | +0.72 |
| Ancestral Recall | 418 | +1.40 | +1.41 [+1.22, +1.75] | +0.01 [-0.14, +0.19] | +0.47 |
| Broadside Bombardiers | 194 | +1.03 | +1.17 [+0.89, +1.48] | +0.14 [-0.04, +0.27] | +0.61 |
| Ajani, Nacatl Pariah | 95 | +1.19 | +1.02 [+0.81, +1.25] | -0.17 [-0.22, -0.06] | +0.47 |
| Oko, Thief of Crowns | 677 | +0.77 | +0.91 [+0.68, +1.39] | +0.15 [-0.05, +0.38] | -0.01 |
| Phlage, Titan of Fire's Fury | 234 | +0.78 | +0.81 [+0.54, +1.05] | +0.03 [-0.12, +0.21] | +0.52 |
| Parallax Wave | 51 | +0.85 | +0.77 [+0.52, +0.96] | -0.07 [-0.15, -0.02] | +0.54 |
| Phelia, Exuberant Shepherd | 56 | +0.80 | +0.76 [+0.55, +1.10] | -0.03 [-0.08, +0.03] | +0.29 |
| Ragavan, Nimble Pilferer | 59 | +0.67 | +0.68 [+0.39, +0.96] | +0.01 [-0.05, +0.08] | +0.21 |
| Fable of the Mirror-Breaker | 195 | +0.63 | +0.66 [+0.40, +1.00] | +0.03 [-0.10, +0.16] | +0.28 |
| Lightning Bolt | 83 | +0.70 | +0.64 [+0.37, +0.93] | -0.06 [-0.14, +0.04] | +0.27 |
| Atraxa, Grand Unifier | 1652 | +0.30 | +0.51 [+0.12, +0.84] | +0.20 [-0.01, +0.36] | +0.04 |
| Laelia, the Blade Reforged | 41 | +0.55 | +0.50 [+0.08, +0.69] | -0.05 [-0.10, -0.01] | +0.56 |
| Remand | 40 | +0.48 | +0.48 [+0.18, +0.75] | +0.00 [-0.04, +0.09] | +0.28 |
| Goblin Bombardment | 37 | +0.44 | +0.48 [+0.29, +0.75] | +0.04 [-0.05, +0.07] | +0.38 |
| Gut, True Soul Zealot | 82 | +0.50 | +0.45 [+0.21, +0.70] | -0.05 [-0.13, +0.06] | +0.28 |
| Emperor of Bones | 35 | +0.46 | +0.44 [+0.16, +0.76] | -0.02 [-0.05, +0.04] | +0.17 |
| Fractured Identity | 798 | +0.47 | +0.44 [+0.07, +0.73] | -0.04 [-0.21, +0.18] | +0.09 |
| Dack Fayden | 541 | +0.40 | +0.42 [+0.05, +0.78] | +0.02 [-0.12, +0.11] | +0.12 |
| Elspeth, Storm Slayer | 39 | +0.41 | +0.41 [+0.05, +0.66] | -0.00 [-0.07, +0.06] | +0.22 |

## Named cards

| card | splashed decks | main value | splash value [90% CI] | penalty [90% CI] | splash value, 60%+ |
|---|---|---|---|---|---|
| Ancestral Recall | 418 | +1.40 | +1.41 [+1.22, +1.75] | +0.01 [-0.14, +0.19] | +0.47 |
| Time Walk | 425 | +1.44 | +1.42 [+0.99, +1.77] | -0.02 [-0.15, +0.17] | +0.72 |
| Minsc & Boo, Timeless Heroes | 1426 | +0.33 | +0.22 [-0.05, +0.73] | -0.12 [-0.33, +0.16] | +0.08 |
| Ragavan, Nimble Pilferer | 59 | +0.67 | +0.68 [+0.39, +0.96] | +0.01 [-0.05, +0.08] | +0.21 |
| Ajani, Nacatl Pariah | 95 | +1.19 | +1.02 [+0.81, +1.25] | -0.17 [-0.22, -0.06] | +0.47 |

## Do rules predict the splash penalty?

Linear model on 181 cards: penalty ~ (2+ colored pips) + mana value + cheap creature (mana value <= 2) + card power (GIH).
Leave-one-out r = 0.05. Coefficients (pts): 2+ pips -0.02, per mana value -0.00, cheap creature -0.01, per +0.01 GIH +0.003.
- mean penalty with 2+ pips: -0.07 (n 64) vs without -0.04 (n 117)
- mean penalty with cheap creature: -0.06 (n 23) vs without -0.05 (n 158)

## Group-level splash penalty (unpenalized group terms)

Per-card splash terms are small because the ridge shrinks each one toward 0, and most cards have few
splashed copies, so the per-card penalties above can't separate good splashes from bad ones. Pooling cards
by type with unpenalized group terms (penalty per splashed copy, on top of each card's main value):

| type of splashed card | all decks: pts per splashed copy [90% CI] | splashed copies | 60%+ drafters [90% CI] |
|---|---|---|---|
| cheap creature (mana value <= 2) | -1.56 [-2.10, -1.23] | 3,786 | -1.26 [-2.12, +0.02] |
| 2+ colored pips (mostly gold cards) | -0.74 [-0.97, -0.60] | 20,586 | -0.45 [-0.84, -0.13] |
| other (one pip, mana value 3+ or noncreature) | -0.92 [-1.17, -0.65] | 13,953 | -0.76 [-1.22, -0.46] |

Splashing always costs something, and a splashed cheap creature (Ragavan, Ajani style) costs about 1.6 pts
per copy, roughly twice the cost of other splashed cards. The "2+ pips" group is mostly gold cards, whose
splash color is one of two, so it isn't a clean test of pip intensity. Time Walk and Ancestral show no
measurable splash penalty in the per-card fit (about 420 splashed decks each).
