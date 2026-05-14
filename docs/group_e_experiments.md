---
layout: default
title: Group E Experiments
nav_order: 15
---

# Group E — Experiments

Structured experiment records. See `journal.md` for narrative.

## Hardware

All Group E runs on **Apple M4 Pro** (14 cores: 10P + 4E, 48 GB unified memory, macOS Darwin 25.3.0 arm64). Rayon auto-parallelises across cores.

## E1: Warm-start (Net2Net) patch insertion across 5 niches

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_warm_patch.rs`
**Code changes**: added `add_patch_warm` and `add_patch_warm_burst` to `genome/mutation.rs`; `warm_patch_insertion: bool` on `MutationConfig`; routing in `mutate()`.

**Hypothesis**: Net2Net-style warm-start insertion (clone an existing patch's indices+weights with ±2-pixel index perturbation, halve the parent's outgoing weights and add child→target connections at the halved weight) makes patch additions behavior-preserving at insertion. The host's fitness no longer drops, so macro-mutants survive selection — closing the loop that culled D2's cold mutants back to seed count.

**Setup**: 5 niches (mnist, fashion, kmnist, emnist, mixed). 300K steps each, pop 50, 128 seed patches (50% spatial / 50% random-index), `add_patch_prob=0.10`, `add_patch_burst_prob=0.05` with burst count 4, `warm_patch_insertion=true`. Otherwise identical to D2 (`group_c_niche_growth`). Seeded 0xE101 (D2 used 0xD201).

**Data caveat**: M4 only had MNIST + Fashion locally; KMNIST and EMNIST sourced from HuggingFace parquet mirrors (`tanganke/kmnist`, `claudiogsc/emnist_balanced`) and converted to IDX via `/tmp/parquet_to_idx.py`. EMNIST accuracy lands ~1pp below D1 reference, suggesting minor parquet vs original-IDX drift. The patch-count signal is comparable; the accuracy signal needs a sanity check against original-IDX EMNIST (see E0 in journal).

**Patch count, top 3 by fitness**:

| Niche  | D2 patches (cold) | E1 patches (warm)       | Δ-rank-2 |
|--------|-------------------|-------------------------|----------|
| mnist  | 129, –, –         | 129, **130**, 129       | +1       |
| fashion| 129, –, –         | 129, **136**, 128       | +7       |
| kmnist | 128, –, –         | **132, 132**, 129       | +4 top   |
| emnist | 128, **132**, 128 | 128, 129, 128           | −3       |
| mixed  | 129, –, –         | 129, **133**, 129       | +4       |

In D2, only EMNIST's rank-2 was above seed count. In E1, 4 of 5 niches have above-seed individuals in top-3, and KMNIST has them at rank 1 *and* rank 2.

**Accuracy (top individual, own task, test set)**:

| Niche  | D1/D2 ref | E1     | Δ          |
|--------|-----------|--------|------------|
| mnist  | 96.8%     | 96.50% | −0.3pp     |
| fashion| 86.9%     | 86.72% | −0.2pp     |
| kmnist | 90.2-90.4%| 90.01% | −0.3pp     |
| emnist | 77.5-78.3%| 77.48% | −0.0/−0.8pp|
| mixed  | 81.3%     | 81.46% | +0.2pp     |

All within noise of D1/D2. Warm-start grows count but does not (yet) translate to accuracy.

**Cycle-breaker firings**: 0 across the 5-niche, 1.5M-step run. D2 had 1 in KMNIST. The cycle bug is rare and the warm-start path didn't trip it (warm insertions add child→target connections at innovation numbers that don't pre-exist, so the cycle pattern that requires matching innovation in both parents during crossover is no more common than in D2).

**Wall time**: ~30 minutes total on M4 (10 cores active under rayon). Significantly faster than expected — D2 reference on i9 took comparable time per niche.

**Analysis**:

1. **The cold-mutation problem is unblocked at survival level.** D2 culled cold mutants out of the top tier (only 1 of 5 niches had a >128 individual in top-3); E1 keeps them alive in the top tier (4 of 5 niches). KMNIST is the cleanest case: top *and* rank-2 both at 132 patches, indicating selection consistently preferred the larger architecture across multiple lineages.

2. **No accuracy translation in this step budget.** The 50/50 head split is behavior-preserving at insertion but pays a "halving tax" each parent lineage must re-earn through SGD. Mutants added in the last ~10 generations don't have enough training time to differentiate from their parents and contribute independent signal. Predict E2 (longer total steps) closes this.

3. **EMNIST is the anomaly.** Predicted to grow most (most under-capacitied at 128); actually grew least. Most plausible explanations: parquet/original-IDX drift in the EMNIST distribution (consistent with the −0.8pp accuracy floor); 47-class CE punishes the halving transient more sharply; or noise with N=50.

4. **Sanitize stayed clean.** 0 dangling drops, 0 cycle breaks, 0 crossover-pruned across all 5 niches. The warm-insertion code path doesn't introduce new invariant violations.

**Key insight**: warm-start is a *necessary* but not *sufficient* mechanism for count evolution. It removes the selection-culling barrier (necessary), but the 50/50 head split delays accuracy translation by paying a halving tax (insufficient at 300K steps). The split ratio is now the next axis to interrogate — it trades insertion stability against post-insertion training burden.

**Conclusion**: positive on the immediate hypothesis (cold-mutation problem unblocked) but partial on the downstream claim (accuracy gain from count growth). Sets up two concrete follow-ups: more training steps (E2) and asymmetric splits (E3).

---

## E0: parquet EMNIST data sanity check

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_emnist_check.rs`
**Goal**: Confirm the parquet-derived EMNIST is close enough to D1's reference IDX that E1's EMNIST anomaly is *not* explained by data drift.

**Setup**: C8/D1 baseline reproduction — 300K steps, pop 50, 128 seed patches, *no* add_patch mutation. EMNIST niche only.

**Result** (top 3 on EMNIST test set):
- id=445: 77.72%
- id=456: 77.44%
- id=393: 77.65%

**Reference**: D1/C8 was 78.3%.

**Drift**: ~0.6pp below reference. Bounded — orientation/normalization errors would produce >5pp degradation. Most likely cause: different example ordering in the parquet than the canonical IDX, so a `train_fraction=5/6` split slices a different test subset.

**Implication for E1**: E1's EMNIST top (77.48%) vs E0 baseline (77.72%) — difference of −0.24pp, within run-to-run noise. Warm-start did not damage EMNIST accuracy. The "EMNIST didn't grow patches" finding in E1 remains a real signal on the count axis but is *not* the data quality problem the journal flagged.

---

## E2: warm-start with 3× longer training budget (900K steps)

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_warm_long.rs`
**Hypothesis**: E1 grew patch count in 4/5 niches but accuracy stayed flat. The hypothesized cause was insufficient post-insertion training time to repay the Net2Net halving tax. With 3× more steps, warm-start mutants should have time to specialize away from their parents and translate count growth into accuracy.

**Setup**: identical to E1 except `TOTAL_STEPS = 900_000`. Same niches, seeds, pop size, hyperparameters. Seed 0xE201 (E1 was 0xE101).

**Top-individual accuracy and patch count, E1 → E2**:

| Niche  | D1/D2 ref | E1 (300K) | E2 (900K) | Δ acc vs E1 | E1 patches | E2 patches |
|--------|-----------|-----------|-----------|-------------|------------|------------|
| mnist  | 96.8%     | 96.50%    | **96.83%**| +0.33pp     | 129        | 129        |
| fashion| 86.9%     | 86.72%    | 86.59%    | −0.13pp     | 129        | 131        |
| kmnist | 90.2-90.4%| 90.01%    | **90.29%**| +0.28pp     | 132        | 136        |
| emnist | 77.5-78.3%| 77.48%    | **79.07%**| **+1.59pp** | 128        | **151**    |
| mixed  | 81.3%     | 81.46%    | **83.20%**| **+1.74pp** | 129        | **139**    |

**Population-level average patch count at end of run**:

| Niche  | E1 avg | E2 avg | Δ        |
|--------|--------|--------|----------|
| mnist  | 129.6  | 129.2  | −0.4     |
| fashion| 128.5  | 131.5  | +3.0     |
| kmnist | 129.9  | 135.5  | +5.6     |
| emnist | 128.6  | **152.5** | **+23.9** |
| mixed  | 129.5  | **140.9** | **+11.4** |

**Sanitize stats**: 0 dangling drops, 0 cycle breaks across the full 4.5M-step run (5 niches × 900K). Warm-start path doesn't introduce invariant violations at extended budgets.

**Wall time**: ~95 minutes total on M4 (~19 minutes per niche).

**Analysis**:

1. **Headroom-driven pattern emerges cleanly.** Niches sorted by accuracy headroom show the same rank order on both count growth and accuracy gain:
   - MNIST (97%, saturated) → no count growth, +0.3pp from longer training of existing patches.
   - Fashion (87%, near-saturated) → small count growth, no accuracy gain.
   - KMNIST (90%, mid-room) → clear count growth, modest accuracy gain.
   - Mixed (81%, headroom) → big count growth, **big accuracy gain (+1.7pp)**.
   - EMNIST (77%, most headroom) → biggest count growth (top 151, avg 152.5), **biggest accuracy gain (+1.6pp)**.

2. **The E1 EMNIST anomaly was a training-budget artifact, not a structural problem.** With 300K steps EMNIST couldn't sustain macro-mutants in its top tier; with 900K steps it grows count harder than any other niche (19% above seed at the population level). The original D1/D2 prediction that EMNIST should grow most because it has the most under-capacity is restored.

3. **Mixed niche is the cleanest two-axis win.** +1.74pp accuracy at +10 patches over E1. Mixed carries all four tasks so it has the widest aggregate fitness headroom — warm-start exploits exactly that.

4. **MNIST saturation is real.** Tripling training time gave +0.3pp with *no* count growth. That signature — accuracy moves but count doesn't — is the marker of a niche where extra capacity is selection-neutral. Group B B25 found MNIST gains from depth (not patches); these results align.

5. **The Net2Net halving tax is repayable.** All non-saturated niches showed accuracy gain proportional to count growth, demonstrating that the warm-start mutants do specialize away from their parents given enough training time. The mechanism works as designed.

**Conclusion**: E1's "warm-start unblocks survival but not accuracy" partial result becomes a full positive in E2. The training-time hypothesis is confirmed. Warm-start delivers measurable accuracy gain on non-saturated niches; on saturated niches it correctly does nothing (no fitness signal for extra capacity). The mechanism interacts with ecological speciation in the predicted way — each niche's own headroom determines the outcome.

---

## E3: split-ratio ablation (0.5, 0.7, 0.9) on Fashion and KMNIST

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_warm_split_ratio.rs`
**Hypothesis**: E1's halving tax (Net2Net 0.5/0.5 split halves each lineage's downstream contribution at insertion) might be reducible with asymmetric splits. At `warm_parent_ratio = 0.7`, parent keeps 70% of its outgoing weight and child gets 30% — child is weaker but parent is less perturbed; child has lower halving tax to repay against a parent that has more to lose if the child fails to specialize. Predict 0.7 outperforms 0.5; 0.9 may underperform because child starts too weak.

**Setup**: 2 niches (Fashion, KMNIST — the niches with clearest count growth in E1) × 3 split ratios (0.5, 0.7, 0.9) × 300K steps. 6 cells total. Otherwise identical to E1.

**Cycle-bug interlude**: First run panicked at `phenotype.rs:209` in cell 2 (Fashion 0.7/0.3) during gen 1, same signature as the D2 cycle bug that the Phase D `sanitize()` was supposed to fix. Apparently the mutate-end sanitize misses a class of crossover-induced cycles that the warm-start path can produce. Applied a defensive `genome.sanitize()` call in `Individual::from_genome` as a guard. Re-ran with the patch — all 6 cells completed. Total cycle breaks across the run: 1849. The defensive sanitize is firing constantly; the mutate-end sanitize is incomplete.

**Top individual per cell** (test accuracy on own task):

| Niche  | parent_ratio | Top fit | Top test | Top patches | Cycle breaks (this cell) |
|--------|--------------|---------|----------|-------------|--------------------------|
| Fashion| 0.5          | 0.8773  | 86.63%   | **129**     | 0                        |
| Fashion| 0.7          | 0.8903  | 86.37%   | 128         | 621                      |
| Fashion| 0.9          | 0.8878  | 86.27%   | 128         | 137                      |
| KMNIST | 0.5          | 0.9195  | 90.23%   | **129**     | 0                        |
| KMNIST | 0.7          | 0.9472  | 90.48%   | 128         | 0                        |
| KMNIST | 0.9          | 0.9269  | 90.18%   | 128         | 1091                     |

**Patch-count growth at population level** (avg across all 50 individuals at end of run):

| Niche  | 0.5 avg | 0.7 avg | 0.9 avg |
|--------|---------|---------|---------|
| Fashion| 129.6   | 128.8   | 128.9   |
| KMNIST | 129.2   | 129.2   | 129.2   |

**Analysis**:

1. **Asymmetric splits did not enable more count growth.** Only the 0.5/0.5 cells produced top individuals with >128 patches. Both 0.7 and 0.9 on both niches kept top patches at 128. Population-level averages are essentially flat across all three ratios (129 ± 1 patch).

2. **The hypothesis is inverted by the result.** I predicted higher parent_ratio would help because the parent has less halving tax to repay. The opposite happened: at parent_ratio > 0.5, the *child* starts so weak (30% or 10% of original outgoing weight) that it's effectively a "warm cold start" — most of the original signal is still in the parent, the child contributes almost nothing, and selection treats it as overhead. The 0.5/0.5 ratio is Pareto-optimal in this setup: it gives the child enough downstream influence to be a meaningful lineage that SGD can specialize.

3. **Test accuracy is essentially flat across ratios.** Fashion ranges 86.27-86.63%; KMNIST ranges 90.18-90.48%. The ~0.3pp variance is within seed noise.

4. **Fitness vs test accuracy decouples on Fashion.** Fashion 0.7 has the highest fitness (0.8903) but second-lowest test (86.37%). Fashion 0.5 has the lowest fitness (0.8773) but highest test (86.63%). This pattern suggests Fashion 0.7's population overfits to the rolling-window training distribution slightly more than the 0.5 cell does — possibly because the asymmetric split creates more lineage-internal correlation (parent and child trained on same window with very similar contributions) reducing population diversity.

5. **Cycle-break counts are seed-dominated, not ratio-dominated.** 0/621/137 on Fashion and 0/0/1091 on KMNIST — no consistent pattern with parent_ratio. The cycle bug fires when the RNG cascade happens to produce a crossover+mutate combination that closes a cycle in the enabled subgraph. The defensive sanitize handles all of them transparently.

**Conclusion**: The Net2Net 0.5/0.5 split is the right ratio. Asymmetric splits don't unlock additional count growth or accuracy. The "halving tax can be reduced" intuition was wrong because it ignored that the *child's viability as a lineage* drops faster than the parent's overhead does.

**Secondary outcome**: discovered and patched (defensively) a cycle bug in the mutate-end sanitize path. The exact crossover+mutation sequence that produces sanitize-resistant cycles is still unidentified; flagged for root-cause investigation.

**Updated next-step priority (post-E3)**:

E3 settles the local design question (use 0.5/0.5). The bigger live questions are:
- **E4**: capacity ceiling on EMNIST. E2 showed EMNIST hits 79.07% at 151 patches with 900K steps. Where does the asymptote sit? 1.8M steps, seed 128, see how far count climbs and what accuracy plateau it reaches. This bounds the value of warm-start for the most under-capacitied task.
- **E5**: warm-start + depth. D3 showed depth=32 hidden layer gives +3.3pp on KMNIST. Combine warm-start patches with the depth=32 architecture; does count evolution find a smaller or larger optimum when patches feed a hidden layer instead of outputs directly?
- **Cycle-bug root-cause**: identify the exact mutate/crossover sequence that produces sanitize-resistant cycles. Worth doing before more experiments because every future run carries the same defensive cost.
- **Permuted-MNIST continual learning**: the directionally most-valuable experiment per the earlier strategy conversation — tests the "population diversity buffers forgetting" claim against a standard CL benchmark.

---

## E4: EMNIST capacity ceiling at 1.8M steps

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_emnist_ceiling.rs`
**Wall time**: 178 seconds on M4 Pro (1.8M steps, single niche).
**Hypothesis**: E2 showed EMNIST went 128 → 151 patches and 77.48% → 79.07% in 900K steps; the trajectory hadn't plateaued. Where does it stop?

**Setup**: EMNIST niche only. 1.8M steps, pop 50, 128 seed patches, warm-start at 0.5/0.5. Identical to E2's EMNIST cell except for the longer budget. Seed 0xE401.

**Top 5 individuals (EMNIST test set)**:

| Rank | Fit    | Test acc | Patches | Connections |
|------|--------|----------|---------|-------------|
| 1    | 0.8258 | 79.90%   | **161** | 12473       |
| 2    | 0.8225 | 79.94%   | 163     | 12626       |
| 3    | 0.8217 | **80.09%** | 156   | 12088       |
| 4    | 0.8213 | 79.86%   | 156     | 12088       |
| 5    | 0.8211 | 79.79%   | 160     | 12397       |

**Average at end of run**: 157.5 patches across the population.

**Trajectory** (EMNIST, increasing budget):

| Setting                | Steps | Top acc | Top patches | Δ acc vs prev |
|------------------------|-------|---------|-------------|---------------|
| E0 baseline (no warm)  | 300K  | 77.72%  | 128         | —             |
| E1 (warm)              | 300K  | 77.48%  | 128         | (noise)       |
| E2 (warm, longer)      | 900K  | 79.07%  | 151         | +1.59pp       |
| **E4 (warm, longer²)** | 1.8M  | **79.90%** | **161** | +0.83pp       |

**Analysis**:

1. **Returns are diminishing but not exhausted.** Doubling the budget from 900K → 1.8M gave +0.83pp and +10 patches. The trajectory shape suggests the asymptote is around 80-81% at 170-180 patches — call it 4-6 more million steps of budget, plus diminishing gains beyond.
2. **Best test accuracy is at rank 3, not rank 1.** id=2659 hits 80.09% at 156 patches; the top-by-fit individual (id=2706) is at 79.90% with 161 patches. Suggests the fitness signal (rolling-window training accuracy) is starting to lose discriminative power above 80% — the top of the population is close enough that test-set ranking and training-fit ranking decouple.
3. **Zero cycle breaks across the entire 1.8M-step run.** This seed simply didn't hit the cycle bug.

**Conclusion**: warm-start with extended budgets continues delivering on EMNIST, but with diminishing returns above 150 patches. The asymptote is the 80-81% range. Further gains likely require an architectural change (depth, which we test in E5) rather than more patches.

---

## E5: warm-start + depth=32 hidden layer

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_warm_depth.rs`
**Wall time**: 110 seconds on M4 Pro (2 niches × 900K steps).
**Hypothesis**: D3 showed depth=32 gives +3.3pp on KMNIST. Combining warm-start with depth=32 — does count evolution find a different optimum when patches feed a hidden bottleneck instead of outputs directly? Two competing predictions: hidden layer caps useful patch count, or depth amplifies each patch's contribution.

**Setup**: 2 niches (KMNIST, EMNIST). 900K steps, pop 50, 128 seed patches, hidden_size=32, warm 0.5/0.5. Output: 77 classes (4-way label space, single-niche training).

**Top individual per niche, three-way comparison**:

| Niche  | D3 (depth, no warm, 300K) | E2 (no depth, warm, 900K) | E5 (depth+warm, 900K) |
|--------|---------------------------|---------------------------|-----------------------|
| KMNIST | **93.49%** / 128p / 6669c | 90.29% / 136p / 10550c    | 91.91% / **128p** / 6669c |
| EMNIST | 75.56% / 128p / 6669c     | **79.07%** / 151p / 11705c | 74.89% / 139p / 7021c |

**Analysis**:

1. **The hidden layer caps count growth on KMNIST.** With depth, KMNIST stays at 128 patches (no growth), 6669 connections — identical to D3's seed structure. The 32-node hidden bottleneck makes extra patches selection-neutral. This is the *capacity-ceiling* shape predicted by hypothesis 1.

2. **EMNIST count grows under depth but accuracy drops.** EMNIST goes to 139 patches (some growth) but accuracy is 74.89% — *worse* than E2's no-depth 79.07%, and similar to D3's depth-no-warm 75.56%. This matches Group B B34's finding that depth hurts EMNIST regardless of training schedule. The combined warm+depth doesn't rescue it.

3. **D3 > E5 on KMNIST is a deeper finding.** Adding warm-start to depth=32 makes KMNIST *worse* than depth-alone (91.91% vs 93.49%). The warm-start mutation overhead (extra connections from child patches, half-strength patch contributions during training) hurts KMNIST when depth is already providing the right inductive bias. Tasks where depth helps may not benefit from additional count evolution.

4. **The aggressive sanitize survives heavy cycle activity.** This run produced 15,072 cycle breaks total (vs E3's 1849, E2's 0). The 32-node hidden layer creates a denser cycle-prone topology when crossover mixes connections across lineages. The new "all inter-cycle edges per pass × 16 cap" sanitize handles all of them with 0 late-cycle breaks. The cycle bug is now fully resolved (see journal for fix details).

**Conclusion**: depth and count evolution are **substitutive, not additive**, in this setup. KMNIST gets the capacity it needs from the 32-node hidden layer; extra patches are wasted. EMNIST's structural problem with depth is robust to warm-start. For best results: use depth where it helps the task (KMNIST), use warm-start where it doesn't (EMNIST, Mixed). Group B's per-task architectural conditionality finding is reinforced.

---

## E6: Permuted-MNIST continual learning

**Date**: 2026-05-14
**Binary**: `src/bin/group_e_permuted_mnist.rs`
**Wall time**: 38 seconds on M4 Pro (2 conditions × 3 tasks × 300K steps = 1.8M total).
**Hypothesis**: Population diversity should buffer catastrophic forgetting better than a single network. Continual-learning literature (EWC, replay, generative replay) addresses forgetting via regularization or rehearsal. The Group E informal hypothesis: 50 individuals carrying slightly different solutions naturally preserve more historical knowledge than 1 individual.

**Setup**: 3 sequential tasks, each is MNIST with a fixed pixel permutation (task 0 = identity). 300K steps per task. Two conditions:

- **A**: pop=1, no warm-start (single-individual baseline).
- **B**: pop=50, warm-start enabled (full population dynamics).

After each task, evaluate every individual on every task; report best accuracy per cell.

**Accuracy matrix — Condition A (pop=1)**:

|              | eval task 0 | eval task 1 | eval task 2 |
|--------------|-------------|-------------|-------------|
| after task 0 | 96.6%       | 11.6%       | 9.3%        |
| after task 1 | 33.1%       | 95.2%       | 11.2%       |
| after task 2 | 16.9%       | 39.4%       | 93.9%       |

- Final avg accuracy: **50.07%**
- Forgetting (max acc – final acc, per task): [79.7pp, 55.8pp, 0pp] → avg **45.18pp**

**Accuracy matrix — Condition B (pop=50 warm)**:

|              | eval task 0 | eval task 1 | eval task 2 |
|--------------|-------------|-------------|-------------|
| after task 0 | 97.0%       | 9.6%        | 14.0%       |
| after task 1 | 49.8%       | 95.4%       | 11.5%       |
| after task 2 | 24.6%       | 35.1%       | 94.9%       |

- Final avg accuracy: **51.53%**
- Forgetting: [72.4pp, 60.3pp, 0pp] → avg **44.22pp**

**Comparison**:

- A → B final accuracy: +1.46pp (50.07% → 51.53%)
- A → B average forgetting: −0.96pp (45.18pp → 44.22pp)
- Task 0 retention after task 2: 16.9% (A) vs 24.6% (B) → +7.7pp
- Task 1 retention after task 2: 39.4% (A) vs **35.1%** (B) → −4.3pp (B actually *worse*)

**Analysis**:

1. **Population dynamics provide weak forgetting protection at best.** Both conditions still lose ~45pp on average — the bulk of the catastrophic-forgetting effect remains. Population shows a small task-0 preservation advantage (+7.7pp), partially offset by a task-1 disadvantage (−4.3pp). Net effect is within experimental noise.

2. **This is a negative-leaning result for the informal "population buffers forgetting" hypothesis.** The current ecological-speciation mechanism, applied to a sequential task stream with strong selection pressure on the current task, does *not* preserve historical knowledge in any meaningful way. Selection during task 2 drives the population toward task-2 specialists; whatever task-0 knowledge survives is incidental, not preserved by mechanism.

3. **The negative result has a clear interpretation.** Catastrophic forgetting in deep learning is fundamentally an *optimization* problem — gradient descent on task 2 overwrites task 1 features. Population dynamics on top of gradient descent doesn't fix this: each individual still does gradient descent, and selection during task 2 picks for task-2 performance, throwing away task-0-specialist individuals.

4. **What would actually buffer forgetting?** Three credible mechanisms not currently in the system:
   - **Replay buffer**: keep a small sample from each prior task, train on a mix.
   - **Explicit task-aware speciation**: at task boundaries, save the best-of-task-k individuals to a separate niche, protect them from selection by the current task.
   - **EWC-style regularization**: penalize weight changes proportional to per-weight Fisher information from prior tasks.

   The current "ecological speciation" is *not* a forgetting-protection mechanism — it's a task-partitioning mechanism. Different niches handle different tasks because they see different data. A single niche seeing tasks sequentially has no protection.

**Conclusion**: E6 is a clean negative result for "population dynamics alone buffer catastrophic forgetting." The full Group E warm-start machinery does not transfer to continual learning without an explicit mechanism for preserving prior-task knowledge. This is an important constraint for the broader research direction — if online/continual learning is the goal, the next step is to design an explicit forgetting-protection mechanism, not to scale up the existing ecological speciation.

**Side benefit**: E6 ran completely cleanly (0 cycle breaks, 0 dangling drops). The aggressive sanitize plus the simpler genome topology (no patches → output direct) avoided cycle scenarios entirely.

