# Head-to-head: our bot (ours_needs, lambda 0.5) vs Cube Cobra's bot

Pods of 8, 300 seeds per cube. Both bots' pools are built by our deck builder, so this isolates drafting.
"Full tables": 8 x ours vs 8 x Cube Cobra on the same seeds (same opening packs per seat). "Mixed": the two bots
alternate seats at one table. Rates are per deck; differences are per-pod paired (ours - Cube Cobra) with 90% CIs.
Predicted win rate comes from our outcome model (17Lands-trained), which is also the deck builder's value source:
treat it as favouring our own notion of a good deck.

## arena - full tables (300 pods)

| metric | ours | Cube Cobra | ours - CC (90% CI) |
|---|---|---|---|
| predicted win rate | 0.6248 | 0.6228 | +0.20 pts [+0.07, +0.32] |
| castability > 0.15 | 2.0% | 2.0% | +0.0 pp [-0.6, +0.6] |
| 4+ colors | 1.2% | 1.7% | -0.5 pp [-1.0, +0.1] |
| half-built (synergy decks) | 2.8% | 2.2% | +0.6 pp [-0.1, +1.3] |
| no finisher | 1.5% | 1.2% | +0.3 pp [-0.2, +0.8] |
| interaction < 5 | 7.6% | 12.2% | -4.6 pp [-5.7, -3.5] |
| goldfish gate fail | 15.3% | 15.0% | +0.3 pp [-1.0, +1.7] |

## arena - mixed tables (300 pods)

| metric | ours | Cube Cobra | ours - CC (90% CI) |
|---|---|---|---|
| predicted win rate | 0.6405 | 0.6063 | +3.43 pts [+3.16, +3.69] |
| castability > 0.15 | 2.8% | 1.5% | +1.3 pp [+0.4, +2.3] |
| 4+ colors | 2.3% | 0.9% | +1.4 pp [+0.6, +2.3] |
| half-built (synergy decks) | 1.8% | 3.8% | -1.9 pp [-3.0, -0.8] |
| no finisher | 2.4% | 0.9% | +1.5 pp [+0.6, +2.4] |
| interaction < 5 | 4.2% | 17.8% | -13.5 pp [-15.4, -11.6] |
| goldfish gate fail | 15.0% | 14.4% | +0.6 pp [-1.9, +3.1] |

## lsv - full tables (300 pods)

| metric | ours | Cube Cobra | ours - CC (90% CI) |
|---|---|---|---|
| predicted win rate | 0.6307 | 0.6312 | -0.05 pts [-0.18, +0.07] |
| castability > 0.15 | 2.3% | 3.0% | -0.7 pp [-1.4, -0.0] |
| 4+ colors | 1.4% | 2.2% | -0.9 pp [-1.5, -0.3] |
| half-built (synergy decks) | 4.7% | 4.8% | -0.2 pp [-1.1, +0.7] |
| no finisher | 1.2% | 1.2% | +0.1 pp [-0.4, +0.6] |
| interaction < 5 | 8.4% | 8.2% | +0.2 pp [-0.9, +1.2] |
| goldfish gate fail | 14.0% | 16.0% | -2.0 pp [-3.5, -0.4] |

## lsv - mixed tables (300 pods)

| metric | ours | Cube Cobra | ours - CC (90% CI) |
|---|---|---|---|
| predicted win rate | 0.6318 | 0.6296 | +0.22 pts [-0.06, +0.50] |
| castability > 0.15 | 1.9% | 3.4% | -1.5 pp [-2.6, -0.4] |
| 4+ colors | 1.2% | 3.1% | -1.8 pp [-2.8, -0.9] |
| half-built (synergy decks) | 4.1% | 5.6% | -1.5 pp [-3.0, -0.0] |
| no finisher | 1.2% | 0.3% | +0.8 pp [+0.3, +1.4] |
| interaction < 5 | 7.3% | 10.2% | -2.9 pp [-4.9, -1.0] |
| goldfish gate fail | 14.0% | 16.2% | -2.2 pp [-4.6, +0.3] |

## synergy - full tables (300 pods)

| metric | ours | Cube Cobra | ours - CC (90% CI) |
|---|---|---|---|
| predicted win rate | 0.6243 | 0.6263 | -0.21 pts [-0.32, -0.09] |
| castability > 0.15 | 3.3% | 5.2% | -1.9 pp [-2.7, -1.1] |
| 4+ colors | 2.6% | 4.2% | -1.7 pp [-2.4, -0.9] |
| half-built (synergy decks) | 1.8% | 1.5% | +0.2 pp [-0.3, +0.8] |
| no finisher | 35.0% | 36.1% | -1.1 pp [-2.7, +0.5] |
| interaction < 5 | 25.0% | 24.0% | +0.9 pp [-0.5, +2.3] |
| goldfish gate fail | 9.9% | 11.5% | -1.5 pp [-2.8, -0.3] |

## synergy - mixed tables (300 pods)

| metric | ours | Cube Cobra | ours - CC (90% CI) |
|---|---|---|---|
| predicted win rate | 0.6239 | 0.6256 | -0.17 pts [-0.38, +0.04] |
| castability > 0.15 | 2.8% | 6.8% | -4.1 pp [-5.5, -2.7] |
| 4+ colors | 1.8% | 5.9% | -4.2 pp [-5.4, -2.9] |
| half-built (synergy decks) | 1.1% | 1.7% | -0.6 pp [-1.4, +0.2] |
| no finisher | 35.1% | 37.0% | -1.9 pp [-5.2, +1.4] |
| interaction < 5 | 25.8% | 21.7% | +4.1 pp [+1.2, +7.0] |
| goldfish gate fail | 9.9% | 13.4% | -3.5 pp [-5.7, -1.3] |

## Where half-built decks come from

For each half-built deck: is the drafted pool itself still half-built (a drafting gap), or does the pool hold the missing piece (the builder left it out)?

| cube | bot | pool has the missing piece | pool lacks it too |
|---|---|---|---|
| arena | ours_needs | 43 | 47 |
| arena | cubecobra | 45 | 54 |
| lsv | ours_needs | 67 | 94 |
| lsv | cubecobra | 60 | 123 |
| synergy | ours_needs | 17 | 38 |
| synergy | cubecobra | 27 | 29 |
