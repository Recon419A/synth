---
layout: default
title: Group G Experiments
nav_order: 21
---

# Group G — Experiments

Structured experiment records. See `journal.md` for narrative.

---

## G1: speciation null test

**Date**: 2026-05-18
**Binary**: `cargo run --release --bin group_g_speciation_test`
**Output**: `notes/group_g/g1_output.txt`

### Question

Does varying the data mix across niches cause speciation per se, or are observed inter-niche differences just amplified drift in isolated populations?

### Setup

Shared 30-individual seed population with 64 spatial/random patches each. 150K steps per niche, evolution every 10K, warm-patch insertion enabled (matched to Group E config).

- **Condition A (varied)**: 5 niches at MNIST/Fashion ratios [100/0, 75/25, 50/50, 25/75, 0/100].
- **Condition B (uniform)**: 5 niches all at 50/50, otherwise identical.

After training, evaluate each niche's best individual on held-out MNIST and Fashion test sets, plus aggregate patch geometry over the population.

### Result

**Varied condition (A):**

| niche | MNIST | Fashion | conn | patches | edge_frac |
|-------|------:|--------:|-----:|--------:|----------:|
| 100/0 | 93.07% | 0.00% | 1330 | 65.5 | 0.707 |
| 75/25 | 92.26% | 80.33% | 1303 | 64.1 | 0.704 |
| 50/50 | 91.37% | 82.09% | 1310 | 64.5 | 0.665 |
| 25/75 | 90.01% | 82.94% | 1325 | 65.3 | 0.701 |
| 0/100 | 0.00% | 83.85% | 1303 | 64.1 | 1.000 |

**Uniform control (B):**

| niche | MNIST | Fashion | conn | patches | edge_frac |
|-------|------:|--------:|-----:|--------:|----------:|
| u50/50-0 | 91.40% | 81.76% | 1306 | 64.3 | 0.791 |
| u50/50-1 | 91.91% | 81.05% | 1318 | 64.9 | 0.723 |
| u50/50-2 | 91.52% | 81.91% | 1315 | 65.4 | 0.690 |
| u50/50-3 | 91.43% | 82.03% | 1321 | 65.1 | 0.693 |
| u50/50-4 | 91.63% | 81.89% | 1304 | 64.2 | 0.653 |

**Variance ratios:**

| metric | σ_A | σ_B | σ_A/σ_B |
|--------|----:|----:|--------:|
| MNIST accuracy | 0.3669 | 0.0018 | **199** |
| Fashion accuracy | 0.3294 | 0.0035 | **94** |
| avg connections | 11.30 | 6.71 | 1.69 |
| avg patches | 0.58 | 0.46 | 1.27 |
| edge_frac | 0.123 | 0.046 | 2.66 |
| row_std | 0.46 | 0.30 | 1.52 |

### Analysis

1. **Functional speciation is ~100-200×** more pronounced under varied mixes than under isolated-population drift. The species are not measurement noise.
2. **Pure-task niches are genuinely specialized**: 100/0 physically cannot do Fashion (output classes 10-19 never received gradient signal). 0/100 same for MNIST. Mixed niches sit smoothly in between.
3. **Architectural divergence is real but modest** (1.3-2.7×) — selection-driven topology divergence, consistent with prior streams' findings that selection (not mutation) is the lever.
4. **Both varied-50/50 and uniform-50/50 niches reach the same point** (91.4% MNIST / 82.1% Fashion) — useful internal sanity check.

### Conclusion

Mix-pressure causes speciation per se. The varied-mix niches are *networkae mnistia* (100/0) and *networkae fashionmnistia* (0/100) at the extremes, with smoothly interpolated intermediate forms.

---

## G3: neural ecosystem — routing across specialists

**Date**: 2026-05-18
**Binary**: `cargo run --release --bin group_g_ecosystem`
**Output**: `notes/group_g/g3_output.txt`

### Question

Given a population of evolved specialists from G1, can routing across them outperform any single specialist? What strategies work?

### Setup

Re-trained the 5 G1A specialists (same seed population, same config). Evaluated 5 routing strategies on the joint 20K-example MNIST+Fashion test set:

1. **Single-specialist baselines** — each specialist evaluated alone on joint task.
2. **Oracle** — count correct if any specialist's argmax matches the truth. Upper bound.
3. **Confidence** — pick the specialist with the highest max-softmax probability.
4. **Entropy** — pick the specialist with the lowest output entropy.
5. **Naive ensemble** — argmax of softmax averaged across all specialists.
6. **Masked ensemble** — each specialist only votes on classes it trained on.

### Result

**Single-specialist baselines:**

| specialist | joint | MNIST | Fashion |
|------------|------:|------:|--------:|
| 100/0 | 46.74% | 93.49% | 0.00% |
| 75/25 | 85.76% | 92.94% | 78.59% |
| 50/50 | 85.76% | 89.98% | 81.55% |
| 25/75 | 85.73% | 88.68% | 82.79% |
| 0/100 | 41.74% | 0.00% | 83.48% |

**Routing strategies:**

| strategy | joint | MNIST | Fashion |
|----------|------:|------:|--------:|
| **oracle (upper bound)** | **93.55%** | 96.85% | 90.24% |
| confidence (max softmax) | 76.41% | 90.21% | 62.60% |
| entropy (min entropy) | 76.68% | 90.41% | 62.96% |
| **naive ensemble (avg softmax)** | **88.42%** | 93.48% | 83.36% |
| masked ensemble (class-aware) | 88.42% | 93.48% | 83.36% |

**Confidence routing diagnostic (per-task pick distribution):**

| specialist | total | from MNIST | from Fashion |
|------------|------:|-----------:|-------------:|
| 100/0 | 7285 | 4312 | 2973 |
| 75/25 | 5124 | 3819 | 1305 |
| 50/50 | 2271 | 1051 | 1220 |
| 25/75 | 2438 | 308 | 2130 |
| 0/100 | 2882 | 510 | 2372 |

### Analysis

1. **Naive ensemble +2.66pp over the best single specialist.** Collective beats individual. The neural-ecosystem framing is real and practical.

2. **Oracle ceiling +7.79pp.** Significant room above naive ensemble — better routing is the unsolved problem.

3. **Confidence/entropy routing fails badly** (9pp BELOW the best single specialist). The pure-task specialists are massively overconfident on out-of-distribution inputs: 100/0 confidently misclassifies 2973 of 10000 Fashion images as digits with high softmax probability. Confidence routing routes to whoever is most loudly wrong.

4. **Why naive ensemble works despite that**: averaging softmaxes is robust to a single overconfident vote when the correct specialist has concentrated probability mass. The wrong vote on "digit 1: 0.92" gets averaged to 0.18 across 5 specialists; the right vote on "Coat: 0.83" gets averaged to ~0.27 (Coat) and dominates.

5. **Masked ensemble doesn't help over naive** (identical numbers). Masking the 100/0 specialist's vote on Fashion classes is mathematically equivalent to giving it ~zero contribution there, which the naive average effectively already does via the 4-other-specialists smoothing.

### Conclusion

The ecosystem story works for averaging strategies. Confidence-based routing fails because of out-of-distribution miscalibration in pure-task specialists. The 5pp oracle gap is real and would require either calibration, a learned router, or specialist-disagreement-based routing to close.

### Next: G4 candidates (closing the oracle gap)

1. **Temperature-scaled confidence**: per-specialist temperature parameter tuned on validation, then redo confidence routing. Cheapest, tests whether overconfidence is the binding constraint.
2. **Learned router**: train a small classifier on a held-out validation set that predicts which specialist will win on a given input. Mixture-of-experts proper.
3. **Disagreement routing**: route based on which specialist agrees with the consensus of others — automatic "OOD detection" via inter-specialist disagreement.
