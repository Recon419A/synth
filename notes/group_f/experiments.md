# Group F — Experiments

Structured experiment records. See `journal.md` for narrative.

---

## F1: online vs batched SGD, equal per-step LR (naive baseline)

**Date**: 2026-05-18
**Commit**: (pending — F1 binary `group_f_online_offline.rs`)
**Binary**: `cargo run --release --bin group_f_online_offline`
**Output**: `notes/group_f/f1_output.txt`

### Setup

- Architecture: seeded 784→128→10 sparse MLP (input_fraction=0.10, interlayer_fraction=1.0). ~11.3K connections. No evolution, no patches.
- Dataset: MNIST, 50K train / 10K test, shuffled once.
- Budget: 500K examples per condition (~10 epochs).
- LR: `lr=0.01` applied via `apply_accumulated(0.01, B)` — per-update weight change is `0.01 * mean(grads)`.
- Conditions: batch_size ∈ {1, 16, 64, 256}, 3 seeds per condition.

### Result

| batch | final_test_mean | final_test_std | train_test_gap | ex_to_95% |
|------:|----------------:|---------------:|---------------:|-----------|
| 1     | 95.89%          | 0.17%          | +1.59pp        | 250K      |
| 16    | 92.06%          | 0.33%          | −0.03pp        | never     |
| 64    | 87.78%          | 0.15%          | −0.51pp        | never     |
| 256   | 80.04%          | 0.57%          | −1.92pp        | never     |

Test accuracy curves (mean across 3 seeds) at checkpoints:

| ex_seen | B=1    | B=16   | B=64   | B=256  |
|---------|-------:|-------:|-------:|-------:|
| 0       | 0.094  | 0.101  | 0.100  | 0.116  |
| 50K     | 0.926  | 0.826  | 0.682  | 0.411  |
| 100K    | 0.937  | 0.867  | 0.773  | 0.568  |
| 250K    | 0.954  | 0.902  | 0.843  | 0.723  |
| 500K    | 0.959  | 0.921  | 0.878  | 0.800  |

### Analysis

1. **This is the expected textbook outcome under equal per-step LR**. Online does B× more weight updates per epoch than batch size B. With per-update magnitude held constant, total weight-change pressure per epoch scales as 1/B. So online converges B× faster per example. Not informative about the research question.

2. **The fair comparison requires linear LR scaling**. F2 will run `lr_batch = lr_online × B` so per-step weight change equals the sum (not mean) of gradients × LR — matching the total weight-change magnitude of B sequential online updates.

3. **Side observation: train-test gap inversion across batch sizes is real**. B=1 shows +1.6pp overfitting; B≥16 show train ≤ test. Small-batch SGD's implicit regularization vs large-batch's lower gradient noise. Expected from the literature but a useful sanity check that the gradient accumulation is correctly implemented.

4. **Seed variance is small (0.15-0.57%)** and within-condition variance is dwarfed by between-condition variance by 10-100×. The experiment is well-behaved.

### Conclusion

F1 isn't a meaningful answer to the research question — it confounds update frequency with effective learning rate. It does confirm the gradient accumulation implementation works correctly (B=1 batched ≈ B=1 online via unit tests; B>1 shows the expected textbook scaling). F2 is the substantive experiment.

---

## F2: linear-LR-scaled batched SGD

**Date**: 2026-05-18
**Commit**: (pending — F2 binary `group_f_lr_scaled.rs`)
**Binary**: `cargo run --release --bin group_f_lr_scaled`
**Output**: `notes/group_f/f2_output.txt`

### Setup

Same architecture, dataset, budget, seed family as F1. Linear LR scaling: `lr_batch = lr_online * batch_size`. Conditions (batch, lr) × 3 seeds:

- (1, 0.01) — online baseline
- (16, 0.16) — linear-scaled
- (64, 0.64) — linear-scaled
- (256, 2.56) — linear-scaled (potentially destabilizing)

### Result

| batch | lr   | final_test_mean | final_test_std | train_test_gap | diverged |
|------:|-----:|----------------:|---------------:|---------------:|---------:|
| 1     | 0.01 | 95.84%          | 0.23%          | +1.63pp        | 0/3      |
| 16    | 0.16 | **95.96%**      | 0.29%          | +1.40pp        | 0/3      |
| 64    | 0.64 | 95.73%          | 0.19%          | +1.26pp        | 0/3      |
| 256   | 2.56 | 94.81%          | 0.38%          | +0.49pp        | 0/3      |

Test accuracy curves (mean across 3 seeds):

| ex_seen | B=1 lr=.01 | B=16 lr=.16 | B=64 lr=.64 | B=256 lr=2.56 |
|---------|-----------:|------------:|------------:|--------------:|
| 50K     | 0.926      | 0.925       | 0.923       | 0.896         |
| 100K    | 0.936      | 0.940       | 0.938       | 0.922         |
| 250K    | 0.953      | 0.952       | 0.951       | 0.936         |
| 500K    | 0.958      | 0.960       | 0.957       | 0.948         |

### Analysis

1. **Online and batched SGD are statistically equivalent with linear LR scaling, up to B=64**. B=16 lr=0.16 produces final accuracy 95.96% vs B=1's 95.84% — within noise (within-condition std ≈ 0.2-0.3%). B=64 lr=0.64 is at 95.73%, 0.11pp behind online — also within noise. Convergence dynamics across the 500K-example trajectory are also within 0.4pp of each other.

2. **B=256 lr=2.56 starts to lag but does not diverge**. 94.81% final accuracy, ~1pp behind. Convergence curve sits slightly below the other three across all checkpoints. Linear scaling starts to break in the B=128-512 range on dense MLPs (known from the literature); F2 surfaces this knee around B=256 on the sparse [128] architecture.

3. **The "online learning" claim is dead on fixed architectures**. F1 + F2 together establish: under fixed topology and proper LR scaling, per-example online SGD is indistinguishable from mini-batch SGD with B up to at least 64. F1's "online wins" was a same-per-step-LR confound; F2's correctly-scaled comparison shows no advantage.

4. **Train-test gap is positive across the entire F2 sweep**, opposite to F1. Sample sizes are matched between conditions; what differs is total weight-change pressure. F1 conditions B≥16 underfit (train < test); F2 conditions all overfit by 0.5-1.6pp. This means F1's gap inversion was an undertraining artifact, not small-batch SGD's implicit regularization.

5. **Mild implicit regularization at large batches**. B=256 has the smallest gap (+0.49pp) — possibly because lr=2.56 introduces enough per-step noise to function as a regularizer. The effect is small and could be noise from 3 seeds.

### Conclusion

The "online per-example SGD" framing provides no measurable accuracy advantage over standard mini-batch SGD with linear LR scaling on a fixed architecture. Synth's distinguishing mechanism is the NEAT-style topology evolution, not the per-example updates. F3 will test whether this conclusion survives the introduction of evolutionary topology change.

---

## F3: online vs batched SGD under evolution

**Date**: 2026-05-18
**Commit**: (pending — F3 binary `group_f_evo_online_vs_batch.rs`)
**Binary**: `cargo run --release --bin group_f_evo_online_vs_batch`
**Output**: `notes/group_f/f3_v2_output.txt` (with fair-evolution-schedule fix)

### Setup

Single MNIST niche, pop=50, 600K examples per condition. Seeded 128-patch initial topology with warm-patch insertion enabled (Group E E2 mutation config). Two conditions × 2 seeds:

- Online: existing `Niche.train_batch` path, lr=0.01
- Batched B=64 lr=0.64: new `Niche.train_batch_accumulated` path with linear-scaled LR

Fair evolution scheduling: both conditions run 60 generations (one evolve per 10K examples).

### Result

| mode         | mean_test_acc | mean_best_patches | mean_best_fitness |
|--------------|--------------:|------------------:|------------------:|
| Online       | 96.37%        | 130.0             | 0.9755            |
| Batched B=64 | 96.61%        | 135.0             | 0.9707            |

Best-fitness trajectory (mean across 2 seeds):

| step | online best | batched best | online patches | batched patches |
|-----:|------------:|-------------:|---------------:|----------------:|
| 100K | 0.941       | 0.955        | 128.7          | 129.0           |
| 200K | 0.959       | 0.958        | 128.8          | 130.8           |
| 300K | 0.967       | 0.965        | 130.2          | 132.0           |
| 400K | 0.969       | 0.970        | 131.9          | 134.2           |
| 500K | 0.966       | 0.969        | 131.1          | 135.3           |
| 600K | 0.976       | 0.971        | 130.7          | 135.8           |

### Analysis

1. **Online and batched SGD produce statistically equivalent final accuracy under evolution.** Test accuracy gap is 0.24pp (batched ahead) — within the ~0.1-0.2% noise floor of 2 seeds. The mechanistic prediction that "warm-mutant survival needs per-example updates" is not supported by the data.

2. **Batched actually grew more patches than online**: 135 vs 130. The opposite of the prediction. Possible mechanism: lr=0.64 single-update-per-64-examples gives the network more settling time between weight changes; freshly-inserted warm patches see a more representative gradient estimate before any weights move. But this could just be 2-seed variance (5-patch difference is within plausible noise).

3. **Convergence trajectories are nearly identical**. Best-fitness curves track each other within 0.01-0.015 throughout the 600K-example budget. Batched isn't slower to start, doesn't lag in the middle, doesn't overshoot at the end. The two conditions are operating in the same effective regime.

4. **The "online learning is foundational" claim is fully dead.** F1 + F2 showed equivalence on fixed architecture. F3 shows the same equivalence holds under evolution — including with structural mutations active. The project's distinctive mechanism is the NEAT-style topology evolution, not the per-example update style. Batched SGD with linear LR scaling is a drop-in replacement.

### First-run bug + fix

Initial F3 run had a confound: `step % EVOLVE_INTERVAL == 0` only fires on exact multiples; batched mode's step increment of 64 only aligns to 10K at intervals of LCM(64, 10K) = 80K, giving batched only 7 evolution events vs online's 60. This was discovered when log output showed "gen 14" for batched vs "gen 59" for online. Fixed by switching to threshold-based scheduling (`step >= next_evolve; next_evolve += INTERVAL`). Re-run confirmed the conclusion strengthens — batched at parity evolution count is slightly *ahead* of online, not behind.

### Practical implications

This is a positive practical finding. Batched SGD:
- Parallelizes far better than online (single update across many examples → SIMD-friendly, GPU-amenable)
- Is the universal modern ML paradigm
- Has well-developed mature tooling (Adam, momentum, learning-rate schedulers, etc.) that Synth has so far ignored

The "online" framing was both a description error and an unnecessary self-imposed constraint. Switching to batched SGD opens the door to using standard ML infrastructure where useful (Adam, learning-rate scheduling, mixed precision) without sacrificing any of the system's actual capabilities.

### What this means for the prior research (Groups A-E)

Every prior result was obtained under online SGD. If batched SGD is equivalent on fixed architecture (F1+F2) and under evolution (F3), then all prior Group A-E findings should replicate under batched SGD with linear LR scaling. F4 (optional, conditional on human direction) would verify this on a representative experiment.
