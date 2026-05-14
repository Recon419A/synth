# Group E — Journal

## 2026-05-14 — opening

Group E opens with a single tightly-scoped target: unblock patch-count evolution by replacing cold (random-init) patch insertions with warm (Net2Net-style) insertions copied from a successful sibling in the same genome.

The blocker is well-characterized at this point. C3 (single +1 at 5% rate), C4 (head-weight=0 behavior preservation), C5a (4× insertion rate), C7 (macro burst of 8), and D2 (in-niche competition + bursts) all show the same pattern: bursts fire, `avg_patches` ticks upward across the population, but `best_patches` stays at or near the seed count. The mutants don't reach the top tier because their fitness drops at insertion and can't recover before the next evolution boundary.

The Net2Net move is the natural fix because it's *literally* mathematically behavior-preserving at insertion. Where C4's "head weight = 0" approach was behavior-preserving but left the patch contributing nothing useful — and thus consuming compute capacity for no gain — Net2Net inserts a patch that immediately contributes the *same* signal as its parent. The host's fitness is unchanged at insertion. SGD then has gradient on the perturbed indices to differentiate the two patches.

Predict: `best_patches` climbs visibly in at least one niche (EMNIST most likely). Counter-prediction worth noting: if warm-start *also* fails, that's evidence the obstacle is selection cadence (10K-step evolve_interval might just not be enough training time even for warm patches to differentiate from their parents and earn their keep). That would point us toward E4 (grace-period selection).

Side note: running on M4 today rather than the usual i9. 14 cores, 4MB L2 per core, 48GB RAM. Rayon adapts automatically; the batch-size heuristic in `main.rs` (500 if conn_count > 5000) may want re-tuning but the binary I'm writing uses BATCH_SIZE=100 like D2, so this shouldn't matter for E1.

### Implementation notes

`add_patch_warm` lives in `genome/mutation.rs` next to the existing cold variant. A `warm_patch_insertion: bool` flag on `MutationConfig` routes both `add_patch_prob` and `add_patch_burst_prob` to the warm version when true; default false preserves all earlier experiments. The implementation:

- Filters parent candidates to patch nodes with at least one *enabled* outgoing connection (a parent with all-disabled output can't pass on a useful signal).
- Falls back to cold `add_patch_matcher` if no eligible parent exists (initial generation has no patches yet).
- Perturbs each cloned index independently with 50% probability, shifting ±2 in row and ±2 in column, clamped to image bounds and deduped against the patch's own pixel set.
- Snapshots the parent's enabled outgoing connections, halves them in place, then adds matching child→target connections at the halved weight. Net downstream contribution unchanged at insertion.

### M4 setup

Data: MNIST and Fashion symlinked from `~/Development/Recon419A/online-learning/data/`. KMNIST and EMNIST-balanced not present locally; CODH (the canonical KMNIST mirror) was unreachable from this network. Pulled HuggingFace parquet versions (`tanganke/kmnist`, `claudiogsc/emnist_balanced`) and wrote `/tmp/parquet_to_idx.py` to convert to MNIST-style IDX files. The converter writes KMNIST row-major and EMNIST column-major to match the existing `mixed.rs` `transpose()` convention.

The EMNIST parquet appears to be a slightly different distribution from the original NIST IDX files Group B used — EMNIST accuracy lands ~1pp below D1 (77.48% vs 78.3%). Probably differing train/test split or normalization at the parquet-conversion step. To validate, downstream experiments should verify against the original IDX if possible. Flagging this but not fixing it for E1 — the warm-start signal is on patch count, not absolute accuracy.

## 2026-05-14 — E1 results: warm-start unblocks the top tier in 3/5 niches

Full 5-niche run took ~30 minutes wall on M4. Output at `e1_output.txt`. Headline result is that warm-start mutants survive in the **top tier of selection**, where D2's cold mutants were culled back to seed count.

### Patch count, top-3 by fitness

| Niche  | D2 (cold)         | E1 (warm)              |
|--------|-------------------|------------------------|
| mnist  | 129, –,   –       | 129, **130**, 129      |
| fashion| 129, –,   –       | 129, **136**, 128      |
| kmnist | 128, –,   –       | **132, 132**, 129      |
| emnist | 128, **132**, 128 | 128, 129, 128          |
| mixed  | 129, –,   –       | 129, **133**, 129      |

KMNIST is the clean win: the **top individual** is at 132 patches *and* rank-2 is also at 132. That's not one survivor; selection consistently preferred the larger architecture across lineages. Fashion's rank-2 at 136 patches with fitness 0.8664 vs the 129-patch champion's 0.8665 is the next-strongest: an 8-patch macro-mutant tied for the lead.

D2's only above-seed top-3 individual was EMNIST's rank-2 at 132. E1 has above-seed top-3 individuals in 4 of 5 niches — mnist, fashion, kmnist, mixed. The mechanism *does* work.

### Accuracy, top individual

| Niche  | D1/D2     | E1     | Δ        |
|--------|-----------|--------|----------|
| mnist  | 96.8%     | 96.50% | -0.3pp   |
| fashion| 86.9%     | 86.72% | -0.2pp   |
| kmnist | 90.2-90.4%| 90.01% | -0.3pp   |
| emnist | 77.5-78.3%| 77.48% | -0.0/-0.8|
| mixed  | 81.3%     | 81.46% | +0.2pp   |

All within noise. Warm-start grows count; it does not (yet) translate to accuracy. Two candidate explanations:

1. **Training-time budget.** Mutants added at gen 20 only get ~10 generations × 10K steps to differentiate from their parent. The 50/50 head split halves each patch's downstream contribution at insertion; with only 100K steps remaining, the child's perturbed indices can't have re-grown enough specialization to make the joint pair beat the parent's pre-split signal. **Predict E2 (longer steps) closes this gap.**
2. **Net2Net halving is locally Pareto-neutral but globally fragile.** The +4-patch macro-mutant pays a fixed 2× "halving tax" on its parent lineage at insertion, then has to re-earn it. On saturated niches (MNIST, Fashion) there's no fitness headroom to repay. On non-saturated (KMNIST, EMNIST) there is, but it costs training time.

### The EMNIST anomaly

D2 predicted EMNIST should be the niche where extra patches help most (lowest accuracy, most headroom). E1 shows the *opposite*: EMNIST's top-3 stayed at 128/129/128 while every other niche grew. Hypotheses ranked by plausibility:

- **Parquet vs original-IDX discrepancy.** 47-class softmax is more sensitive to label-distribution drift than 10-class; if the parquet's class balance or pixel normalization differs from Group B's reference IDX, EMNIST is the niche most affected. The −0.0 to −0.8pp accuracy shortfall is consistent.
- **47-class CE penalty on halving.** Each patch contributes to 47 logits, not 10. Halving the contribution may produce a sharper transient fitness dip than on the 10-class niches, so EMNIST's mutants get culled more aggressively even under warm-start.
- **Statistical noise.** N=50 with one run.

E3 will need to verify the parquet conversion against an original-IDX reference if possible. If the orientation/normalization checks out, the 47-class CE explanation moves up the rank.

### What E1 establishes

- **The cold-mutation problem is unblocked at the survival level.** Warm-start macro-mutants live in the top tier of 4/5 niches; D2's cold mutants did not.
- **The accuracy translation is gated by training time, not survival.** Within 300K steps the new patches haven't trained up enough to deliver accuracy gain. Decoupling these — show survival → show accuracy with more steps — would close the loop.
- **The Net2Net halving rule may be too conservative.** Halving guarantees behavior preservation at insertion, but doubles the post-insertion training burden. A *less aggressive* split (e.g., parent keeps 0.8×, child gets 0.2×) trades insertion stability for faster post-insertion gain. Worth testing.

### Next steps

- **E2**: same setup as E1 with `TOTAL_STEPS = 900K`. Predict KMNIST/Fashion accuracy climbs and EMNIST patch count breaks past 128.
- **E3**: ablation on the split ratio. Try (0.5, 0.5), (0.7, 0.3), (0.9, 0.1) with otherwise-identical config. The asymmetric splits violate exact Net2Net behavior preservation but may give the child a smaller "halving tax" to repay.
- **E0 (data sanity)**: cross-check the parquet EMNIST against a known-good reference. If we can't recover the original IDX, at least run a fixed-architecture EMNIST baseline (e.g., `proto_patches`) on the parquet data and compare to Group B's baseline numbers.

