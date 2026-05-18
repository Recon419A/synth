---
layout: default
title: Group G
nav_order: 19
---

# Group G: Ecological Speciation and the Neural Ecosystem

The sixth research stream, opened 2026-05-18. Direct response to a question that hovered across all five prior streams: **does evolutionary pressure from differing data distributions actually create speciation per se, or are observed inter-niche differences just isolated-population drift?** And if speciation is real — can we route across the resulting "neural ecosystem" to outperform any single network?

## The pages

- **[Group G Journal](group_g_journal)** — chronological narrative.
- **[Group G Experiments](group_g_experiments)** — structured records (G1, G3).

## Headline results

**Yes, mix-pressure creates speciation per se.** The variance ratio between varied-mix and isolated-drift conditions on MNIST accuracy is **199×**; on Fashion accuracy, **94×**. The five varied-mix niches are genuine ecological species — *networkae mnistia* (100/0) and *networkae fashionmnistia* (0/100) at the extremes, with smoothly interpolated intermediate forms.

**The ecosystem works — collectively the specialists beat any individual.** Naive softmax averaging across 5 specialists gives **88.42% joint accuracy** vs the strongest single specialist's 85.76% (+2.66pp) and vs an oracle upper bound of 93.55% (+7.79pp headroom).

**But routing is the hard part.** Confidence-based routing fails because pure-task specialists are massively overconfident on out-of-distribution inputs — they don't know what they don't know.

## G1: speciation null test

The clean control experiment that prior streams had only approached indirectly. Two conditions, same 30-individual 64-patch seed population, same evolution config, same training budget:

- **A (varied)**: 5 niches at MNIST/Fashion ratios [100/0, 75/25, 50/50, 25/75, 0/100].
- **B (uniform)**: 5 niches all at 50/50, otherwise identical.

After 150K steps per niche, evaluate each best individual on held-out MNIST and Fashion test sets.

### Varied condition — extreme specialization

| niche | MNIST | Fashion | edge_frac |
|-------|------:|--------:|----------:|
| 100/0 | 93.07% | **0.00%** | 0.707 |
| 75/25 | 92.26% | 80.33% | 0.704 |
| 50/50 | 91.37% | 82.09% | 0.665 |
| 25/75 | 90.01% | 82.94% | 0.701 |
| 0/100 | **0.00%** | 83.85% | **1.000** |

The pure-task niches physically cannot classify the other task — they've never received gradient signal on the unseen output classes. Mixed niches sit on the trade-off curve.

### Uniform control — near-zero divergence

All 5 niches landed at 91.4-91.9% MNIST and 81.0-82.0% Fashion. Connection count varies in a ±20-range. They are functionally identical. Isolated training on identical data does not produce meaningful divergence.

### Variance ratios

| metric | σ_varied / σ_uniform |
|--------|----:|
| MNIST accuracy | **199×** |
| Fashion accuracy | **94×** |
| edge_frac | 2.66× |
| avg connections | 1.69× |
| avg patches | 1.27× |
| row_std | 1.52× |

Functional speciation is the dominant signal: orders of magnitude beyond what isolated-population drift produces. Architectural divergence (connections, patches, geometry) is real but modest — consistent with prior findings that selection drives divergence, not mutation.

## G3: the neural ecosystem

Take the 5 G1A specialists. Build a joint test set (10K MNIST + 10K Fashion = 20K examples with labels in [0..20)). Evaluate routing strategies.

### Single-specialist baselines

| specialist | joint | MNIST | Fashion |
|------------|------:|------:|--------:|
| 100/0 | 46.74% | 93.49% | 0.00% |
| 75/25 | 85.76% | 92.94% | 78.59% |
| 50/50 | 85.76% | 89.98% | 81.55% |
| 25/75 | 85.73% | 88.68% | 82.79% |
| 0/100 | 41.74% | 0.00% | 83.48% |

Best single specialist on the joint task: 85.76% (mixed niches).

### Routing strategies

| strategy | joint | MNIST | Fashion |
|----------|------:|------:|--------:|
| **oracle (upper bound)** | **93.55%** | 96.85% | 90.24% |
| confidence (max softmax) | 76.41% | 90.21% | 62.60% |
| entropy (min entropy) | 76.68% | 90.41% | 62.96% |
| **naive ensemble (avg softmax)** | **88.42%** | 93.48% | 83.36% |
| masked ensemble (class-aware) | 88.42% | 93.48% | 83.36% |

### Three findings

1. **Naive ensemble: +2.66pp over the best single specialist.** Collective beats individual. The neural-ecosystem framing pays off in practice.

2. **Oracle ceiling: +7.79pp above the best single specialist.** A 5pp gap remains between naive ensemble and oracle — better routing is the unsolved problem.

3. **Confidence routing fails by 9pp** below the best single specialist. The pure-task 100/0 specialist was picked for 2973 of the 10000 Fashion images — confidently misclassifying them as digits. Pure-task specialists are overconfident on out-of-distribution inputs because they've never been told to abstain.

### Why naive ensemble works despite confidence failing

Averaging softmaxes is robust against minority overconfidence. For a Fashion shoe shown to the ecosystem:
- 100/0 confidently says "digit 1: 0.92" — wrong, but loud
- 0/100 says "Coat: 0.83" — right, also loud
- Mixed specialists distribute across both halves

Averaged: the wrong-class "digit 1" gets (0.92+0+0+0+0)/5 = 0.184. The right-class "Coat" gets contributions from all five and ends around 0.27. Argmax picks Coat.

Pick-the-most-confident routing picks 100/0 and reports digit 1. Averaging implicitly weighs *consensus*, not the loudest single vote.

## What this means for the project

The neural-ecosystem framing is real and practical:

- **Speciation is task-driven, not drift**. The 199× variance ratio settles a question that the project had carried as informal background since Group A.
- **Ensemble averaging is the simple practical recipe**. Train specialists at different points along the data-mix spectrum, average their softmaxes at inference, beat any single network by ~3pp.
- **The oracle gap (+5pp) is the structurally interesting unsolved problem**. It exists because pure-task specialists are overconfident on inputs outside their training distribution. Closing it requires either (a) calibration, (b) a learned router, or (c) using inter-specialist disagreement as a routing signal. G4 candidates.

The project's narrative has now shifted twice in one session: Group F removed the "online learning" framing as load-bearing; Group G replaced it with a genuinely-supported "ecological speciation produces a functional ecosystem of specialists" framing. The system's central scientific claim — that mix-pressure produces meaningful speciation — is now empirically confirmed, not just inferred.

## Still open (G4 candidates)

1. **Calibration / temperature scaling**: per-specialist temperature parameter tuned on validation, then redo confidence routing. Tests whether overconfidence is the binding constraint on smart routing. Cheapest probe.
2. **Learned router**: a small classifier trained on a held-out validation set that predicts which specialist will win on a given input. Mixture-of-experts proper. Most likely to close the oracle gap.
3. **Disagreement-based routing**: deselect specialists whose vote disagrees with the consensus of others. Self-referential but no extra data needed.
4. **More specialists / finer mix gradations**: 11 niches at 10% increments instead of 5 at 25%. Tests whether the speciation curve has structure between the sampled points and whether more specialists improve the ensemble.
5. **3-task or 4-task ecosystem**: extend to MNIST+Fashion+KMNIST(+EMNIST) with varied mixes. Tests scaling of the ecosystem framing.

## Compute and methodology

G1 + G3 together: ~25 minutes wall time on a 16-thread i9-9900K (the larger cost was G3's 100K forward passes for the routing analysis, which could trivially be parallelized but wasn't worth optimizing for this run). Total experiment compute is small; the load-bearing work was the experimental design — particularly G1's same-data control condition, without which the speciation finding would have remained anecdotal.
