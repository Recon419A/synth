# Group E — Experiments

Structured experiment records. See `journal.md` for narrative.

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

