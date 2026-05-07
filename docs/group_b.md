---
layout: default
title: Group B
nav_order: 7
---

# Group B: Typed Neuronal Species

A separate research stream from the main NEAT/neuroevolution work. Started 2026-05-07 after the main stream plateaued at 99.73% MNIST on a [128, 64] architecture and we ran out of obvious architectural levers.

## The hypothesis

Real brains don't have identical neurons. ReLU/Sigmoid/Tanh nodes with scalar I/O are a computational caricature, not a biological reality. What if we let evolution discover *typed neuronal species* — nodes with non-scalar I/O signatures and specialized computational primitives, not just different scalar activations?

The first species under investigation is the **patch matcher**: a node that takes a vector of pixels and a vector of weights and emits a scalar. The minimal version is a learnable convolutional filter as a single node.

## The strategy

Prove the inductive bias pays *before* building evolutionary machinery for typed species. Run stripped-down hand-coded experiments in `src/bin/` that share nothing with the NEAT genome/phenotype code. If a result is strong enough to justify the integration cost, the relevant primitive can be lifted into the main genome representation later.

## The pages

- **[Group B Journal](group_b_journal)** — chronological observations and per-experiment narrative for the typed-species stream
- **[Group B Experiments](group_b_experiments)** — structured experiment records (B1, B2, …)

## Headline so far

| Experiment | Setup | Best test acc |
|------------|-------|--------------:|
| B1 | Raw dot-product prototype matcher       | 64.99% |
| B2 | Cosine prototype matcher (argmax)        | 83.53% |
| B3 | Cosine features → trained linear         | 84.85% |
| B4 | 32 random 5×5 patches, frozen            | 67.56% |
| B5 | Prototype-slice patches, frozen, sweep N | 93.67% |
| B6 | Random patches, frozen, sweep count      | 94.01% |
| B7 | Trained patches, sweep count             | 97.27% |
| B8 | Trained patches, sweep size × count      | 98.04% |
| B9 | Rectangular patches, single seed         | (suggestive, retracted) |
| B9-stats | Same with 5-seed paired stats     | 97.38% (5×7 mean) |
| **B10** | **Rectangular patches on Fashion-MNIST** | **86.53% (4×6 mean)** |

The original Group B hypothesis — patch matchers as a learnable typed species — is supported. SGD-trained patches feeding a linear classifier reach 98.04% MNIST with 640 7×7 patches, approaching the main stream's [128] dense-hidden result (98.7%) but with locality as the inductive bias rather than dense connectivity.

Two methodological inflections worth noting:

**B5's apparent "meaningful content matters" win was partially an illusion** — at sufficient feature count (640), random patches catch up to prototype-slice patches. Without B6 to control for capacity we'd have walked away with the wrong reading.

**B9's single-seed "5×7 N=320 = 97.66%" headline was a lucky-seed artifact.** The 5-seed mean is 97.38%, statistically tied with 6×6 (97.34%). B9-stats stood up reusable stats infrastructure (paired-t, Cohen's d_z) and corrected several B9 conclusions. Going forward, any quantitative claim about a sub-0.3pp difference in this codebase needs multi-seed paired stats.

**The one rectangular-patch finding that survived rigor**: at extreme aspect ratios (1:3), wide patches significantly outperform tall patches. 3×9 vs 9×3 on MNIST: Δ=+0.51pp, t=4.22, d_z=1.89 (\*\*\*). On Fashion-MNIST: Δ=+0.93pp, t=3.32, d_z=1.48 (\*\*\*). The effect *replicates and strengthens* on a different task, refuting the digit-stroke mechanistic explanation and pointing at a more general principle: kernels should be perpendicular to the dominant feature orientation in the input. Both MNIST and Fashion have predominantly vertical structural features (digit strokes / garment major axes), and tall narrow patches lie *along* these features and waste capacity while wide flat patches cut *across* them.

B8 adds a parameter-efficiency picture: smaller patches at high count win at low parameter budgets (coverage beats receptive field when params are scarce), 3×3 has a hard ceiling around 96.5%, and all sizes converge at 96.5%-98% by N=640. **Patch size is an axis to evolve, not a hyperparameter to fix.**
