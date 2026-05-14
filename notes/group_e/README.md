# Group E: Cold-mutation rescue

Fourth research stream. Targets the structural blocker that gated Group C and Phase D.

## The blocker

C3 / C4 / C5a / C7 / D2 form a converging negative result: **patch-count evolution does not work** under the current training-vs-selection regime, regardless of insertion rate (`add_patch_prob` 0.05 → 0.10 → 0.40), insertion magnitude (single +1 → burst of 8), behavior-preservation (head weight = 0), or in-niche competition softening.

The mechanism, articulated in C7 and confirmed in D2: a freshly-inserted patch has random indices and random internal weights. Its host genome's fitness drops because the new patch contributes noise. Selection happens before the new patch can be trained to usefulness, so the macro-mutant gets culled. The host that *didn't* mutate stays in the top tier.

This is not a niche-specific problem. It is the generic obstacle of **neuroevolution-with-concurrent-SGD**: structural mutations need training time to demonstrate value, but selection judges them before that training has happened.

## The Group E hypothesis

**Pre-trained (warm-started) structural mutations escape the cold-start culling problem and unblock count evolution.**

The candidate mechanism, borrowed from Net2Net (Chen et al. 2015) and the broader "function-preserving transformations" literature:

When `add_patch` fires, instead of allocating fresh random indices and fresh random weights:

1. Pick a random existing patch node in the same genome.
2. Copy its pixel indices, perturbed by ±1-2 pixels (clamped to image bounds).
3. Copy its internal weights and bias verbatim.
4. Copy its outgoing connection structure; split the *outgoing weight* 50/50 between parent and child.

At insertion the new patch is mathematically a *duplicate of an already-useful patch with the head weight halved on both copies*. Total downstream signal is unchanged (behavior-preserving in the strict Net2Net sense). SGD then has gradient signal to differentiate parent from child along the perturbed indices.

If this works, the host's fitness should NOT drop at insertion (parity with parent), and the new patch should be carried by selection through its training-up period. Predict: `best_patches` actually climbs, and EMNIST (most under-capacitied at 128) grows the most.

If it does not work, the cold-mutation problem is deeper than initialization and we need to think harder — grace-period selection, lineage-level fitness, or training-window expansion.

## Strategy

1. **E1** — implement `add_patch_warm` and re-run the D2 niche setup. Direct comparison to D2.
2. **E2 (conditional on E1 positive)** — extend warm-start to `add_patch_burst`; test whether bursts now survive selection where they didn't in C7.
3. **E3 (conditional on E2 positive)** — sweep patch count *per niche* with warm-start enabled, see whether the per-task optimal patch count emerges.
4. **E4 (if E1-E3 negative)** — pivot to grace-period or lineage-level selection.

## Stream layout

- `README.md` — this file
- `journal.md` — chronological observations
- `experiments.md` — structured experiment records
- Binaries in `src/bin/group_e_*.rs`

## Relationship to other streams

Group E is a direct continuation of Group C / Phase D. It uses the same patch-matcher primitive, the same ecological niches, and the same datasets. The *only* change is the structural-mutation mechanism. If E1 succeeds, all of Group C's downstream questions (cross-niche transfer, multi-layer patches, per-niche capacity discovery) become newly answerable.
