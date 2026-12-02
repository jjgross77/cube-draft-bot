# Running-deck bot, phase 1: measurements

Measurements only. No bot changes. Data:
- 17Lands Arena Powered Cube drafts: 2,832 test drafts and 124,608 picks for calibration, plus a larger sample for choices.
- Jonathan's 155 Powered Cube drafts (local, not committed).
- Lanes are our 15 NMF lanes. A draft's final lane is the main lane of its final deck: the NMF membership argmax for 17Lands decks, and the lane-profile argmax of the deck for Jonathan's.
- Raw outputs are in `data/derived/running_deck_lane_calibration.json` and `running_deck_phase1.json`.

## 1. Lane belief

### How early the final lane is visible

Top-1 / top-2 / top-3 hit rates of the final main lane, by pick number:

| Pick | Pool lanes (all) | Bot's lane belief (all) | Bot's lane belief (60%+) | Bot, Jonathan |
|---|---|---|---|---|
| 1 | — | .21 / .35 / .48 | .24 / .40 / .52 | .35 / .56 / .68 |
| 2 | .25 / .38 / .48 | .30 / .46 / .58 | .32 / .50 / .62 | .28 / .49 / .61 |
| 3 | .28 / .44 / .53 | .36 / .54 / .66 | .37 / .58 / .67 | .36 / .58 / .71 |
| 5 | .33 / .51 / .60 | .42 / .62 / .73 | .42 / .66 / .75 | .46 / .66 / .74 |
| 8 | .36 / .55 / .65 | .48 / .67 / .78 | .50 / .70 / .83 | .50 / .67 / .80 |
| 10 | .37 / .57 / .68 | .50 / .70 / .81 | .50 / .72 / .84 | .51 / .68 / .79 |
| 15 | .38 / .59 / .69 | .51 / .70 / .81 | .51 / .73 / .84 | — |
| 20 | .42 / .63 / .73 | .57 / .77 / .86 | .58 / .80 / .90 | .56 / .76 / .85 |
| 30 | .43 / .65 / .75 | .61 / .80 / .89 | .63 / .83 / .91 | — |
| 35 | .44 / .67 / .77 | .67 / .86 / .93 | .72 / .89 / .95 | — |

- **"Pool lanes"** ranks lanes by the summed lane lift of the cards picked so far.
- **The bot's lane belief beats the pool alone by 8–20 points at every pick.** It also reads what was passed.
- **By pick 5, the final lane is in the bot's top three about 73% of the time** (75% for 60%+ drafters). It reaches about 80% by picks 8–10 and about 90% by pick 30.
- Cube drafts settle early, as Jonathan said, though not completely. NMF lanes are finer-grained than color pairs, so a "switch" between neighboring lanes is often a small move.

### Calibration

The bot's raw lane probabilities are badly underconfident, because the lane head was trained on soft lane mixtures:

| Raw predicted | Observed |
|---|---|
| 0.24 | 0.50 |
| 0.34 | 0.81 |
| 0.44 | 0.96 |

A per-pick temperature fixes this almost perfectly. Calibrated reliability (predicted → observed):

| Predicted | Observed |
|---|---|
| 0.14 | 0.14 |
| 0.35 | 0.34 |
| 0.55 | 0.55 |
| 0.75 | 0.77 |
| 0.95 | 0.98 |

**Fitted temperature by pick:** 0.5 at pick 1, 0.6–0.8 at picks 2–3, 0.5 at picks 4–5, 0.4 at picks 6–19, 0.3 from pick 20 on.

### Surprise switches

Using calibrated probabilities, the final lane had probability below 0.1:

| Pick | P < 0.1 | P < 0.05 | Mean P(final lane) |
|---|---|---|---|
| 5 | 24.8% | 11.9% | 0.27 |
| 10 | 19.7% | 9.3% | 0.35 |
| 15 | 20.1% | 10.9% | 0.36 |

Raw (uncalibrated) at pick 5 it's 24% for all drafters and 22% for 60%+. Roughly one draft in five ends in a lane the bot thought unlikely at pick 5. In practice that's usually a neighboring lane in the same colors.

## 2. Flexibility in early picks

**Choice model.** In picks 1–5, when the pack has no top-tier card (no card at or above the 90th percentile of GIH win rate, 59.2%), a conditional logit over pack cards on power and lane breadth. Breadth is the effective number of lanes from the card's lane profile.

| Who | Packs | Logit per +3 GIH points | Logit per +1 lane of breadth | One lane of breadth is worth |
|---|---|---|---|---|
| 60%+ drafters | 8,430 | 0.888 (SE 0.015) | 0.351 (SE 0.013) | **1.2 GIH points** |
| Jonathan | 134 | 0.91 (SE 0.12) | 0.51 (SE 0.10) | **1.7 GIH points** |

Both trade raw power for flexibility when nothing is top-tier, and Jonathan weights flexibility more than the average strong drafter.

**Payoff.** Regression of final game win rate on the mean breadth of the first five picks, controlling for their mean power and skill. One SD of breadth is about 0.6 lanes.

| Group | Runs | Points per lane of breadth [90% CI] |
|---|---|---|
| All drafters | 29,052 | −0.40 [−0.78, −0.02] |
| 60%+ drafters | 5,399 | +0.74 [−0.10, +1.58] |

Flexibility pays for strong drafters, though only borderline, and not for weak ones, who presumably don't use the option it buys.

## 3. Splash

### Win rate by number of sources for the splash color

Splash colors are as 17Lands records them. Sources are counted as in the castability check.

| Sources | All drafters: decks | All drafters: game WR | 60%+: decks | 60%+: game WR |
|---|---|---|---|---|
| No splash | 9,654 | .541 | 1,753 | .639 |
| 0–2 | 8,859 | .533 | 1,791 | .624 |
| 3 | 2,563 | .514 | 493 | .619 |
| 4 | 2,619 | .503 | 463 | .625 |
| 5 | 2,409 | .509 | 433 | .613 |
| 6+ | 3,156 | .501 | 529 | .601 |

- **More sources does not mean a better splash here.** Splashes backed by many sources belong to greedier, more spread-out decks.
- Light splashes (0–2 sources: a card or two off fetches and duals) do almost as well as no splash. Heavy splashes cost 2–4 points.
- The sources count measures commitment, not safety. In phase 2 the cost should rise with splash depth rather than fall with sources.

### Fate of early off-color top-tier picks

Top-tier picks (GIH ≥ 59.2%) in picks 1–8, by fate in the final deck:

| Fate | Picks |
|---|---|
| In a main color | 27,092 |
| Off-color, played as a splash | 745 |
| Off-color, not played | 2,645 |
| Off-color, played (other) | 13 |

About 89% of early top-tier picks end up in the drafter's main colors. Of the off-color ones, **22% get splashed** and 78% go unplayed.

### How late on-color duals go

For drafters who end in a 2-color deck: the share of packs that contain a dual land in their final colors, and the share of picks spent on one, by pick in the pack:

| Pick in pack | Packs with an on-color dual | Picked one |
|---|---|---|
| 1 | 26% | 2.6% |
| 3 | 24% | 4.5% |
| 5 | 22% | 6.0% |
| 7 | 20% | 7.0% |
| 8 | 17% | 6.8% |
| 9 | 14% | 6.6% |
| 10 | 12% | 6.1% |
| 12 | 7% | 4.9% |
| 14 | 3% | 2.6% |

On-color duals are mostly gone by about pick 11. The window to bank fixing late is picks 6–10.

## Phase 2 design (proposal)

**Pick value** for card c = **Σ over lanes L of P(L) × Δ_L(c)**, plus a splash option term.

- **P(L):** the bot's lane belief, calibrated with the per-pick temperature above (0.5 / 0.7 / 0.5 for picks 1 / 2–3 / 4–5, 0.4 for picks 6–19, 0.3 from pick 20 on).
  - Evaluate only the top lanes that cover 90% of the probability (about 3–5 lanes early, 1–2 late). That keeps the per-pick deck build cheap.
- **Δ_L(c):** the improvement to the projected lane-L maindeck.
  1. Build the deck for lane L from the pool plus the expected future picks for that lane. Expected future picks are the typical per-pick rates of playables in that lane from needs.json (`pick_rates`), times the picks left.
  2. Δ_L(c) = value(c in L) − value(the weakest card in that deck), or 0 if c wouldn't make the cut.
  3. Value is card power (GIH, or the ridge contribution where known) plus needs-term credit when c fills a hole in the projected maindeck: curve slot, interaction, finisher, enabler or payoff, fixing.
  4. The maybe pile is the cards within the margin of the cut. A deep maybe pile raises the bar for generic playables, which is what opens the speculation window.
- **Early flexibility comes for free:** with P(L) spread over several lanes, a card good in many lanes scores higher. Check: the implied trade-off in picks 1–5 should land near the measured 1.2 GIH points per lane of breadth (60%+), or 1.7 for Jonathan's style.
- **Splash option term** for an off-color card s:
  - value = P(splash happens) × (splash value of s − splash cost) − its value as a regular pick (0 if off-color).
  - Base rate for P(splash happens) is about 0.22 for early off-color top-tier cards. Scale it with fixing already banked and with the dual-availability window (packs with an on-color dual fall from about 25% at pick 1 to about 10% by pick 10).
  - Splash value is per card type, from `docs/splash_value.md`: −1.6 points for cheap creatures, about −0.9 otherwise, and no penalty for Ancestral or Time Walk.
  - Splash cost: about 1–2 points for a light splash, rising to 3–4 points for a deep one, per the table above.
  - A half-on-color dual gets the same option term in reverse: value as a land in the main colors, plus P(a splash-worthy card arrives) × the value of enabling it.
- **Evaluation:**
  - Agreement with Jonathan's picks, overall, contested and in picks 1–5.
  - 17Lands 60%+ test agreement must stay within noise.
  - Pods: half-built rate, castability, 4+ colors, predicted WR.
  - Head-to-head vs Cube Cobra on the same seeds.
