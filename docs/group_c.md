---
layout: default
title: Group C
nav_order: 10
---

# Group C: Typed-Species NEAT Integration

The third research stream, opened 2026-05-13 after Group B closed at commit `e70bffd`. Group B's closing synthesis was a directive: the genome should evolve patch geometry, placement strategy, depth, and training schedule per task — not lock in MNIST-derived defaults. Group C does that integration work in the main NEAT system.

## The hypothesis

A NEAT system whose genome can encode patch-matcher nodes alongside scalar nodes, whose mutations can vary patch geometry and placement, and whose populations can speciate ecologically should:

1. Outperform pure-scalar NEAT (and dense MLPs) on the joint 4-way task.
2. Discover per-niche patch parameters matching the task — reproducing Group B's per-task findings, especially KMNIST's spatial-locality inversion.

The first claim is about *compression*: patches as a primitive should beat dense layers parameter-for-parameter. The second is about *discovery*: niching should rediscover Group B's manually-mapped task-conditional architectures.

## The strategy

1. **Baselines** — 4-way joint dense MLPs to define the floor.
2. **Design and integrate** — extend the genome so a node can be a patch matcher (K pixel indices + K weights + bias stored on the node, no incoming `ConnectionGene`s). Outgoing connections normal. Touch every layer of the system (`genome/node.rs`, phenotype compilation, forward/backward, mutation, crossover) without breaking the existing scalar-only path.
3. **Evolve** — first a single-niche run to verify, then sweeps over patch count, mutation rates, pruning, macro-mutations, and finally ecological speciation.

## The pages

- **[Group C Journal](group_c_journal)** — chronological observations and per-experiment narrative.
- **[Group C Experiments](group_c_experiments)** — structured records (C1, C2, …, C8).

## Headline result

**C8 — ecological speciation reproduces Group B's per-task locality directions without being told about them.**

Five independent niches (pure MNIST/Fashion/KMNIST/EMNIST + a 25/25/25/25 mixed niche), each seeded identically with 128 patches (half spatial 5×5, half random-index). Each niche evolves independently for 300K training steps. Final patch geometry, measured by `edge_frac` (fraction of patches that touch the image border):

| Niche | edge_frac | Reading |
|--|--:|--|
| mnist | **0.700** | Spatial patches dominant — selection *purged* random-index |
| kmnist | **1.000** | Random-index dominant — selection *purged* spatial |
| fashion | **1.000** | Random-index dominant |
| emnist | 0.857 | Spatial-leaning |
| mixed | 1.000 | Random-index (averaged across tasks, pulled by majority) |

Initial conditions had `edge_frac ≈ 0.83`. **MNIST drifted *down*** (preserved spatial 5×5 patches). **KMNIST drifted *up* to ≈ 1.0** (purged spatial patches in favor of random-index). The KMNIST inversion that Group B mapped through 35 experiments is rediscovered by selection in 30 minutes of niche training, without anyone telling the system what KMNIST is.

EMNIST's `row_std (7.17) > col_std (6.78)` anisotropy is consistent with Group B B33's finding that EMNIST follows the rectangular wide-preference — printed characters have a vertical-stroke bias.

## Experiment table

| Exp | Setup | Result |
|--|--|--:|
| C1 | 4-way MLP baseline `[64]` (3 seeds) | 75.8% overall test |
| C1 | 4-way MLP baseline `[128]` (3 seeds) | **77.4% overall test** (the floor) |
| C1 | 4-way MLP baseline `[128, 64]` (3 seeds) | 35.5% ± 26.6 (U(-1,1) init saturates softmax at depth 2 — recorded as init characterization, not depth ceiling) |
| C2 | Integration verifier: 320 spatial 5×5 patches → linear on MNIST | **96.64%** — matches Group B's spatial-patch result |
| C3 | First patch-evolved population (seed 64) | 75.9% test at 5,005 conn — matches `[64]` MLP at **11× fewer params** |
| C4 | Behavior-preserving insertion (`head_weight = 0`) | avg_patches 64→64.8 over 50 gen; test ~75% — patch count barely moves |
| C5a | 4× `add_patch_prob` | avg_patches → 65.3; same test — insertion rate is not the bottleneck |
| C5b | Seed 128 patches | **82.4% test at 9,933 conn** — beats `[128]` MLP by +5pp at 11× fewer params |
| C5c | Seed 256 patches | 85.7% test at 19,790 conn |
| C5d | Seed 512 patches | 87.1% test at 39,502 conn (capacity asymptote ~88%) |
| C6 | Per-connection pruning from seed 256 | 85.2% / 19,053 conn — pruning real but partially undone by crossover |
| C7 | Macro `add_patch_burst` of 8 from seed 64 | avg_patches → 77, top fitness still 64-65 patches — macro adds don't propagate to top |
| C8 | 5 niches × 128 patches × 300K steps | **Group B reproduced**: per-task locality directions emerge from selection |

## Two headline scientific findings

### 1. The patch primitive is dramatically more parameter-efficient than dense MLPs

| Method | Overall test | Connections |
|--|--:|--:|
| `[64]` MLP | 0.758 | 55,245 |
| `[128]` MLP | 0.774 | 110,413 |
| C5b (128 patches) | **0.824** | **9,933** |
| C5d (512 patches) | **0.871** | 39,502 |

Patches at 128 beat the `[128]` MLP by +5pp on the joint task with **11× fewer parameters**. Capacity scales log-linearly with halving returns: each doubling of patch count gives roughly half the previous gain. The 4-way joint task's asymptote with patches alone is ~88% at this LR/budget.

### 2. Patch *count* is not evolvable through direct fitness-driven mutation

C3 (default add), C4 (behavior-preserving add), C5a (4× add rate), C7 (macro +8 bursts): in every case **top-fitness individuals stayed at the initial seed count**. New patches need training time before they confer fitness. Selection happens before they catch up. NEAT crossover treats new patches as disjoint genes inherited from the fitter parent only — and a fresh patch is rarely the fitter parent's. So patches that don't immediately confer fitness get bred out the next generation.

The way out is **ecological speciation**: niches restrict competition to similar-distribution individuals. Inside a niche, per-task index evolution does work — fitness climbs cleanly, and the population converges on a task-appropriate patch geometry. C8 demonstrates this.

This reframes the Group C charter. The interesting evolvable axes for the typed-species genome are *patch indices* (which pixels) and *patch geometry* (spatial vs distributed), not *patch count*. Capacity is set by initial seed, not mutation. Niching does the architectural discovery.

## What's next (after this stream)

- **Per-patch introspection.** Visualize what individual patches in each niche weight — do MNIST's evolved patches look like stroke detectors? Do KMNIST's look more arbitrary? Group B's mechanistic finding (B31: per-pixel discriminability autocorrelation predicts locality direction) could be probed here at per-patch granularity.
- **Patch-count evolution inside niches.** Test whether the count problem softens when competitors have similar topology — niches might preserve newcomer patches long enough to mature.
- **Multi-layer patch genomes.** Lift the depth axis Group B B25 found. KMNIST in particular gains a lot from depth-with-proper-schedule; combining that with niched patch evolution is the obvious next experiment.
- **Cross-niche transplant.** Take MNIST's evolved patches into a fresh genome trained on Fashion — does the geometry transfer cleanly, or does it need to re-evolve?

The Group C charter — *lift the typed-species primitive into the genome and prove evolution can do the architectural discovery* — is satisfied. The follow-ups are about what the evolved patches actually compute.
