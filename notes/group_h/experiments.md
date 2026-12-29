# Group H Experiments

All accuracies are on the official 10,000-image test sets. Learning rates and best
individuals are chosen on 5,000 held-back training images.

## H1: evolution on vs off (2026-12-28)

**Setup**: `lab ablation`. [32] hidden, 10% input density, about 2,900 connections,
MNIST. Arms share founders and see the same images in the same order; only the
step every 10,000 images differs. Population 40: 300K steps, 5 seeds. Population
200: 600K steps, 3 seeds, on Rasputin.

**Result**: test accuracy of the validation-best individual, and the paired
difference from no evolution (mean +/- standard error).

| population | starting weights | arm | test | vs no evolution |
|--:|---|---|--:|--:|
| 40 | he | evolution | 93.94% | +0.00 +/- 0.12 |
| 40 | he | evolution no crossover | 93.71% | -0.23 +/- 0.11 |
| 40 | he | no evolution | 93.94% |  |
| 40 | uniform | evolution | 92.84% | +0.18 +/- 0.11 |
| 40 | uniform | evolution no crossover | 92.56% | -0.10 +/- 0.14 |
| 40 | uniform | no evolution | 92.66% |  |
| 200 | he | evolution | 94.47% | -0.13 +/- 0.10 |
| 200 | he | evolution no crossover | 94.33% | -0.27 +/- 0.06 |
| 200 | he | no evolution | 94.60% |  |
| 200 | uniform | evolution | 93.53% | -0.25 +/- 0.21 |
| 200 | uniform | evolution no crossover | 93.79% | +0.01 +/- 0.05 |
| 200 | uniform | no evolution | 93.78% |  |

**Conclusion**: no measurable benefit from evolution in this setup. He-scaled
starting weights help every arm. Not tested here: patch genomes, larger networks,
longer runs, other fitness functions.

## H2: equal-parameter frontier (2026-12-28)

**Setup**: `lab frontier`. One network at a time, 600K SGD steps, learning rate
decaying linearly to 1%, chosen from {0.003, 0.01, 0.03, 0.1} (plus 0.001 for plain
dense, which kept picking the low end). 5 seeds. Rewiring moves a cosine-decaying
fraction (30% to 0) of edges every 5,000 steps for the first 75% of training.
Parameters count weights and biases. A sparse network must also store its edge
list, which this does not count.

**Result**: mean test accuracy, %.

### MNIST

| network | 1.5K | 3K | 6K | 12K | 24K |
|---|--:|--:|--:|--:|--:|
| Dense | 66.83 | 86.05 | 93.24 | 95.47 | 97.01 |
| Dense, 14x14 image | 92.02 | 95.15 | 96.95 | 97.67 | 98.15 |
| Sparse, fixed random wiring | 92.45 | 94.97 | 96.26 | 97.26 | 97.69 |
| Sparse, random rewiring | 95.80 | 96.90 | 97.41 | 97.80 | 98.15 |
| Sparse, random rewiring, 14x14 image | 96.45 | 97.49 | 97.94 | 98.19 | 98.30 |
| Sparse, gradient rewiring | 95.26 | 96.66 | 97.25 | 97.73 | 97.95 |
| No layers, random rewiring | 95.58 | 96.70 | 97.35 | 97.77 | 98.07 |
| No layers, gradient rewiring | 95.21 | 96.22 | 96.96 | 97.42 | 97.85 |

### Fashion-MNIST

| network | 1.5K | 3K | 6K | 12K | 24K |
|---|--:|--:|--:|--:|--:|
| Dense | 62.04 | 79.62 | 84.41 | 85.87 | 87.26 |
| Dense, 14x14 image | 82.31 | 84.87 | 86.49 | 87.36 | 87.88 |
| Sparse, fixed random wiring | 83.94 | 85.81 | 86.83 | 87.83 | 88.32 |
| Sparse, random rewiring | 84.82 | 86.05 | 87.13 | 87.92 | 88.39 |
| Sparse, random rewiring, 14x14 image | 85.33 | 86.49 | 87.43 | 87.98 | 88.24 |
| Sparse, gradient rewiring | 84.07 | 85.65 | 86.76 | 87.41 | 88.12 |
| No layers, random rewiring | 84.67 | 85.54 | 86.67 | 87.21 | 88.02 |
| No layers, gradient rewiring | 83.92 | 85.18 | 86.00 | 86.44 | 87.15 |

### KMNIST

| network | 1.5K | 3K | 6K | 12K | 24K |
|---|--:|--:|--:|--:|--:|
| Dense | 38.61 | 58.00 | 70.72 | 78.21 | 83.91 |
| Dense, 14x14 image | 68.90 | 78.13 | 84.04 | 87.79 | 90.12 |
| Sparse, fixed random wiring | 72.10 | 77.71 | 82.35 | 85.57 | 87.99 |
| Sparse, random rewiring | 77.50 | 81.87 | 85.09 | 87.26 | 88.73 |
| Sparse, random rewiring, 14x14 image | 80.05 | 84.22 | 87.17 | 89.04 | 90.68 |
| Sparse, gradient rewiring | 75.69 | 80.57 | 83.84 | 86.41 | 88.48 |
| No layers, random rewiring | 77.48 | 81.21 | 84.52 | 86.58 | 88.51 |
| No layers, gradient rewiring | 75.62 | 80.15 | 83.01 | 85.56 | 87.78 |

Standard deviations are in `docs/free-form/results.json`. Most are 0.05 to 0.6
points; plain dense at the smallest sizes is far noisier (up to 10).

**Conclusions**
1. On the same image, random rewiring beat the dense network at every size on all
   three datasets. The margin shrinks steadily with size.
2. Shrinking the image is a strong baseline. On KMNIST it beats full-image
   rewiring from 12K parameters up. Combining both is best nearly everywhere; the
   exception is Fashion at 24K, where full-image sparse networks are 0.1 to 0.15
   ahead, about the seed noise.
3. Random regrowth beat gradient-guided regrowth in all 30 comparisons.
4. Dropping the layer structure never helped on average.

The rewiring rules are not new: random regrowth is SET (Mocanu et al., 2018),
gradient regrowth is RigL (Evci et al., 2020). The layerless variant is an
adaptation of both.

## H3: G1 without evolution (2026-12-28)

**Setup**: `group_g_speciation_test` with and without `NO_EVOLUTION=1`. One seed
each. Output in `runs/g1_evolution.txt` and `runs/g1_no_evolution.txt`.

**Result**: the MNIST ratio is 67x with evolution and 224x without; Fashion 90x and
69x. See the journal for the full table.

**Conclusion**: the accuracy ratio measures what each niche was shown, not
evolution. The geometric divergence (edge_frac 1.7x, row_std 3.6x) does need
evolution, and needs more seeds.

## Raw rows

`runs/` has every row behind these tables. `python3 scripts/make_results.py` rebuilds
`docs/free-form/results.json` from them. Results were first published from the
per-seed scores before the Rasputin rows were in the repository; the rebuild gave
the same test scores.

Validation tied exactly once: gradient rewiring without layers, KMNIST at 24K, at
rates 0.01 (87.78% test) and 0.03 (87.00%). Ties go to the lower rate. No conclusion
depends on it.
