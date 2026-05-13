# Group C — Experiments

Structured records for each experiment.

## C2: Integrated patch-matcher verifier (MNIST)

**Date**: 2026-05-13
**Binary**: `src/bin/group_c_patch_verify.rs`
**Hypothesis**: with the integration's mechanical core landed (NodeGene patch slot, PatchTopo in phenotype, forward/backward branch, `Genome::new_with_patches`), a Group-B-shaped patch genome trained through the integrated `forward`/`backward` should hit Group B's spatial-patch numbers on MNIST (~95-96%).

**Setup**: 320 spatial 5×5 patches, linear classifier head, 50K MNIST train / 10K test, 3 epochs, lr=0.05 (constant), seed 0xC2.

**Result**:

| Epoch | Test acc |
|--:|--:|
| 1 | 0.9628 |
| 2 | 0.9649 |
| 3 | 0.9664 |

Hits Group B's spatial-patch ceiling on the first epoch. End-to-end integration verified — the patch forward/backward branch is correct.

---

## C1: 4-way joint MLP baselines

**Date**: 2026-05-13
**Binary**: `src/bin/group_c_baselines.rs`
**Hypothesis**: establish the floor that Group C must beat. Dense MLPs trained via the existing seeded-genome + `Network::forward`/`backward` on the joint 4-way task (77 classes: MNIST 10 + Fashion 10 + KMNIST 10 + EMNIST-balanced 47).

**Setup**: `DatasetSplit::load` with all 4 datasets, train_fraction=5/6 (~244K train / ~48.8K test), 3 epochs of online SGD per seed, lr 0.01→0.001 linear, 3 seeds per architecture. Architectures: `[64]`, `[128]`, `[128, 64]`. `hidden_input_fraction = 1.0` (dense MLP from inputs).

**Results** (mean ± std over 3 seeds, test accuracy):

| Arch | Overall | MNIST | Fashion | KMNIST | EMNIST | Conn |
|--|--:|--:|--:|--:|--:|--:|
| `[64]` | 0.758 ± 0.005 | 0.907 ± 0.007 | 0.775 ± 0.016 | 0.798 ± 0.010 | 0.648 ± 0.007 | 55,245 |
| `[128]` | **0.774 ± 0.006** | **0.918 ± 0.006** | **0.780 ± 0.018** | **0.825 ± 0.007** | **0.665 ± 0.003** | 110,413 |
| `[128, 64]` | 0.355 ± 0.266 | 0.581 ± 0.412 | 0.437 ± 0.294 | 0.345 ± 0.259 | 0.198 ± 0.202 | 113,741 |

### Per-dataset difficulty ordering (consistent across single-hidden arms)

MNIST (~91%) > KMNIST (~82%) > Fashion (~78%) > EMNIST (~65%). EMNIST is the hardest by ~17pp, which lines up with its 47-class space (2.5× MNIST's class count, each class has ~half the training data) and Group B's per-task findings.

### `[128, 64]` collapse: initialization is the bottleneck

The `[128, 64]` arm is anomalous. Per-seed: 59.6% (slow recovery from saturated softmax), 6.9% (never escapes), 40.2% (partial recovery). Stddev 26.6pp — by far the largest of any arm.

Cause: `Genome::new_seeded` initializes connection weights as U(-1, 1). Calibrated for the existing system's sparse start (`hidden_input_fraction = 0.10`), this puts σ ≈ 5.8 on the first hidden layer's pre-activation when used dense. With two hidden layers and U(-1, 1) inter-layer weights, output logits start at σ ≈ 74 — softmax saturates near a single class. Whether SGD ever escapes depends on which class got the lucky logit, and the gradient through 2 saturated layers is small.

This means C1's `[128, 64]` number is **not a meaningful "depth helps?" data point**; it's a "this init can't reach depth 2 at this LR" data point. Recording it for completeness and as motivation for either He init in `new_seeded` or sparse start in the baseline.

### Floor that Group C must beat

For Group C comparisons, the operative floor is **~77% overall test accuracy** (single-hidden-layer dense MLP at width 128, 3 epochs). The patch-matcher path got to 96.6% on MNIST alone with no hidden layer at all (C2), so the Group C hypothesis remains live — patches may dominate this dense baseline even before the evolutionary search starts.

---

## C2: Integrated patch-matcher verifier (MNIST)

**Date**: 2026-05-13
**Binary**: `src/bin/group_c_patch_verify.rs`
**Hypothesis**: with the integration's mechanical core landed (NodeGene patch slot, PatchTopo in phenotype, forward/backward branch, `Genome::new_with_patches`), a Group-B-shaped patch genome trained through the integrated `forward`/`backward` should hit Group B's spatial-patch numbers on MNIST (~95-96%).

**Setup**: 320 spatial 5×5 patches, linear classifier head, 50K MNIST train / 10K test, 3 epochs, lr=0.05 (constant), seed 0xC2.

**Result**:

| Epoch | Test acc |
|--:|--:|
| 1 | 0.9628 |
| 2 | 0.9649 |
| 3 | 0.9664 |

Hits Group B's spatial-patch ceiling on the first epoch. End-to-end integration verified — the patch forward/backward branch is correct.
