### 17lands test set (192,659 picks; 190,357 in the baseline's subset; 16,905 with a card Cube Cobra doesn't know)

| Model | top1 | top3 | contested top1 | contested top3 | top1 1-5 | top1 6-10 | top1 11+ | contested top1, baseline subset | top1, pack has unknown card | top1, human took unknown card |
|---|---|---|---|---|---|---|---|---|---|---|
| Cube Cobra | 0.554 | 0.871 | 0.470 | 0.837 | 0.482 | 0.533 | 0.666 | 0.475 | 0.483 | 0.000 |
| Ours, final (192-dim, 12 epochs) | 0.607 | 0.910 | 0.499 | 0.872 | 0.554 | 0.582 | 0.699 | 0.499 | 0.581 | 0.572 |
| Ours, 128-dim, 8 epochs (ablation base) | 0.607 | 0.910 | 0.496 | 0.872 | 0.553 | 0.583 | 0.700 | 0.497 | 0.578 | 0.571 |
|   same, no history | 0.603 | 0.908 | 0.492 | 0.870 | 0.547 | 0.579 | 0.698 | 0.492 | 0.573 | 0.566 |
|   same, no card offsets | 0.603 | 0.907 | 0.490 | 0.868 | 0.550 | 0.578 | 0.697 | 0.490 | 0.575 | 0.568 |
|   same, served as a .64+ drafter | 0.604 | 0.908 | 0.487 | 0.867 | – | – | – | – | – | – |

By drafter skill bucket (contested top1, Cube Cobra → ours):

| Skill | picks | Cube Cobra top1 | Ours top1 | Cube Cobra contested | Ours contested |
|---|---|---|---|---|---|
| 0.00-0.46 | 31,283 | 0.518 | 0.563 | 0.438 | 0.470 |
| 0.46-0.52 | 44,198 | 0.543 | 0.591 | 0.461 | 0.486 |
| 0.52-0.56 | 43,378 | 0.559 | 0.612 | 0.476 | 0.501 |
| 0.56-0.60 | 36,941 | 0.574 | 0.631 | 0.489 | 0.515 |
| 0.60-0.64 | 22,919 | 0.569 | 0.628 | 0.487 | 0.509 |
| 0.64-1.00 | 13,735 | 0.582 | 0.643 | 0.483 | 0.510 |
| unknown | 205 | 0.600 | 0.624 | 0.518 | 0.547 |

### lsvcube test set (99,538 picks; 91,379 in the baseline's subset; 39,856 with a card Cube Cobra doesn't know)

| Model | top1 | top3 | contested top1 | contested top3 | top1 1-5 | top1 6-10 | top1 11+ | contested top1, baseline subset | top1, pack has unknown card | top1, human took unknown card |
|---|---|---|---|---|---|---|---|---|---|---|
| Cube Cobra | 0.558 | 0.834 | 0.482 | 0.803 | 0.545 | 0.546 | 0.589 | 0.512 | 0.513 | 0.000 |
| Ours, final (192-dim, 12 epochs) | 0.595 | 0.902 | 0.515 | 0.869 | 0.568 | 0.570 | 0.660 | 0.514 | 0.584 | 0.571 |
| Ours, 128-dim, 8 epochs (ablation base) | 0.594 | 0.903 | 0.513 | 0.869 | 0.566 | 0.569 | 0.662 | 0.512 | 0.585 | 0.572 |
|   same, no history | 0.590 | 0.900 | 0.506 | 0.865 | 0.558 | 0.564 | 0.661 | 0.504 | 0.579 | 0.575 |
|   same, no card offsets | 0.581 | 0.897 | 0.500 | 0.862 | 0.552 | 0.552 | 0.655 | 0.495 | 0.569 | 0.603 |
