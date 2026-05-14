---
layout: default
title: Group E Journal
nav_order: 14
---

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
- **E0 (data sanity)**: cross-check the parquet EMNIST against a known-good reference. If we can't recover the original IDX, at least run a fixed-architecture EMNIST baseline on the parquet data and compare to Group B's baseline numbers.

## 2026-05-14 — E0: parquet EMNIST is ~0.6pp below D1 reference

Ran the C8/D1 no-mutation baseline (`group_e_emnist_check`) on the parquet-derived EMNIST: 300K steps, 128 patches, pop 50, identical hyperparams to D1.

**Top-3 on EMNIST test set**: 77.72%, 77.44%, 77.65%.
**D1/C8 reference**: 78.3%.

Drift is ~0.6pp — below the >5pp degradation that an orientation/normalization error would produce, and well within the noise expected from a single-seed run with potentially different train/test ordering. Most likely cause: the `claudiogsc/emnist_balanced` parquet stores the original NIST examples in a different order than the canonical `emnist-balanced-train-images-idx3-ubyte` IDX, so my `train_fraction = 5/6` split slices a different test subsample.

**Implication for E1's EMNIST anomaly**: E1's EMNIST top was 77.48%. E0's no-mutation baseline at 77.72%. Difference: −0.24pp, within run-to-run noise. So warm-start did *not* damage EMNIST accuracy — it left it unchanged. The "EMNIST didn't grow" finding (top-3 patches stayed at 128/129/128) remains real on the patch-count axis, but the accuracy reading is essentially tied with the no-mutation control. The E1 EMNIST result is not "warm-start hurts EMNIST" — it is "warm-start helps every niche on patch count except EMNIST, and accuracy on all niches is unchanged at this step budget."

Why might EMNIST be the niche where warm-start fails to grow count, even when other niches succeed? Three remaining candidates:
1. **47-class CE sensitivity** — each patch contributes to 47 logits rather than 10, so the *transient* fitness disturbance during insertion is amplified.
2. **Higher effective entropy** — EMNIST is harder so the population's fitness sits lower; the gap between top and middle is wider; macro-mutants are easier to displace.
3. **N=50 single-seed noise** — possible but progressively less plausible as data accumulates.

Moving past E0 — the parquet drift is bounded and not the explanation. Predict E2 (900K steps) confirms the same pattern: KMNIST and Fashion accuracy climb, MNIST stays saturated, EMNIST may or may not show count growth at the extended budget.

## 2026-05-14 — E2: longer training translates count to accuracy, with a clean headroom pattern

Re-ran the E1 configuration with `TOTAL_STEPS = 900_000`. ~19 minutes per niche wall on M4, ~95 minutes total. Output at `e2_output.txt`.

### Top individual per niche

| Niche  | D1/D2 ref | E1 (300K) | E2 (900K) | Δ vs E1 | E1 patches | E2 patches |
|--------|-----------|-----------|-----------|---------|------------|------------|
| mnist  | 96.8%     | 96.50%    | **96.83%**| +0.3pp  | 129        | 129        |
| fashion| 86.9%     | 86.72%    | 86.59%    | −0.1pp  | 129        | 131        |
| kmnist | 90.2-90.4%| 90.01%    | **90.29%**| +0.3pp  | 132        | 136        |
| emnist | 77.5-78.3%| 77.48%    | **79.07%**| **+1.6pp** | 128     | **151**    |
| mixed  | 81.3%     | 81.46%    | **83.20%**| **+1.7pp** | 129     | **139**    |

### Population-level patch counts (avg over 50 individuals at end of run)

| Niche  | E1 avg | E2 avg |
|--------|--------|--------|
| mnist  | 129.6  | 129.2  |
| fashion| 128.5  | 131.5  |
| kmnist | 129.9  | 135.5  |
| emnist | 128.6  | 152.5  |
| mixed  | 129.5  | 140.9  |

### The headroom pattern

A clean rank order falls out when niches are sorted by their accuracy headroom (distance from saturation):

1. **MNIST (97%, saturated)**: count *didn't* grow (avg dropped from 129.6 to 129.2 — noise). Accuracy gain +0.3pp from existing patches training longer, not from new patches.
2. **Fashion (87%, near-saturated)**: small count growth (+3 avg), accuracy noise.
3. **KMNIST (90%, mid-room)**: clear count growth (+5.6 avg, top to 136), modest accuracy gain (+0.3pp).
4. **Mixed (81%, headroom)**: big count growth (+11.4 avg, top to 139), big accuracy gain (+1.7pp).
5. **EMNIST (77%, most headroom)**: biggest count growth (+23.9 avg, top to **151**), biggest accuracy gain (+1.6pp).

This is the predicted shape exactly. **Where there is fitness signal for extra capacity, warm-start delivers it.** Where there isn't (saturated niches), extra count is selection-neutral and doesn't appear.

### E1 → E2 takeaways

1. **The "training time gates accuracy translation" hypothesis is confirmed.** E1 grew count without accuracy; E2 with 3× more steps grows count *more* and translates it to accuracy on the niches with headroom. The Net2Net halving tax exists but is repayable given enough post-insertion training.

2. **The EMNIST anomaly from E1 was a budget artifact.** With 300K steps EMNIST's warm-start mutants couldn't keep up in selection. With 900K steps EMNIST grows count harder than any other niche (avg 152.5 vs starting 128 — 19% population-level growth). This validates the original "EMNIST is most under-capacitied" prediction that motivated D2.

3. **MNIST is genuinely saturated at 128 patches.** Tripling training time gave +0.3pp on MNIST with *no* count growth. That's the signature of a niche that doesn't want more patches — selection doesn't reward them. Group B B25's finding that MNIST gains from *depth*, not more patches, lines up: depth is the next capacity axis, not patch count.

4. **Mixed niche shows the cleanest result.** +1.74pp accuracy at +10 patches against a baseline that was *worse* than the per-task averages. Mixed has the widest fitness headroom because it's the only niche carrying all four tasks; warm-start exploits that.

5. **Sanitize stayed at 0/0/0 across 4.5M steps.** No invariant violations from warm-start at any budget. The mechanism is well-behaved.

### Where this leaves Group E

E1 + E2 together establish:
- Warm-start (Net2Net-style) **unblocks the cold-mutation problem** (E1) and the unblock **translates into measurable accuracy gain** on non-saturated niches given enough training time (E2).
- The mechanism interacts well with ecological speciation: each niche's *own* headroom determines whether count growth pays off.
- Two of D1/D2's predicted patterns ("EMNIST should grow most"; "MNIST should grow least") were inverted in E1 due to budget, and are restored in E2.

### Updated next-step priority

E3 (split-ratio ablation) is now a *refinement* question, not a load-bearing one. The Net2Net 0.5/0.5 split works; the question is whether asymmetric splits (0.7/0.3, 0.9/0.1) get the same translation in less wall time. Worth running because the answer affects how quickly downstream experiments can iterate — but no longer central to whether warm-start "works."

Three new questions surface from E2 that probably matter more than E3:
- **E4 (capacity ceiling sweep)**: where does EMNIST's accuracy plateau if we let it keep growing? E2 shows 151 patches at 79%. With seed=128 + warm-start at 1.8M steps, does it find 175 patches at 80%? 200 at 81%? Knowing the asymptote bounds the "value of warm-start for this task."
- **E5 (warm-start + depth)**: D3 showed depth=32 hidden layer gives +3.3pp on KMNIST. Combine warm-start patches with the depth=32 architecture — does count evolution under depth find a smaller or larger patch count optimum?
- **E6 (continual learning)**: hand E2's per-niche populations Permuted-MNIST or rotated-MNIST as a stream; do warm-start mutants buffer against forgetting better than D1's fixed-count populations? This is the bridge to the continual-learning literature from the earlier strategy conversation.

Will run E3 next anyway because the binary is built and CPU is free, but expect it to be a refinement signal not a load-bearing result.

## 2026-05-14 — cycle bug resurfaces in E3 (parent_ratio=0.7), defensive patch

First E3 cell (Fashion, warm_parent_ratio=0.5) completed clean — 86.63% test, 129 patches, sanitize stats 0/0/0. Then the second cell (Fashion, warm_parent_ratio=0.7) panicked during gen 1 at `phenotype.rs:209` with the same "no entry found for key" signature as the D2 cycle bug.

Backtrace (with `RUST_BACKTRACE=1`):
```
synth::network::phenotype::Network::from_genome (line 213)
synth::population::individual::Individual::from_genome (line 14)
synth::population::population::Population::evolve (line 159)
```

So it's a crossover+mutate cycle that survives the Phase D `genome.sanitize()` at the end of `mutate()`. Two interesting facts:

1. **The bug appeared at parent_ratio=0.7 but not at 0.5.** Same seed family (`SEED + 17` derivation), same niche (Fashion), same hyperparameters except the warm split ratio. The split ratio only affects head-weight values during `add_patch_warm`; it does not change the topology produced. So the topology distribution is identical between the two cells — what differs is the RNG cascade *after* `warm_parent_ratio` is consulted, which shifts subsequent random draws.
2. **E1 and E2 ran 4.5M steps clean without tripping this.** Either the bug is genuinely rare (D2's 1-in-1.5M-steps rate would fit a Poisson tail at this budget) or the warm-start path makes it slightly more likely than cold via some interaction.

**Applied fix**: defensive `genome.sanitize()` call inside `Individual::from_genome`, right before `Network::from_genome`. Cheap (one Kahn pass on what should already be a DAG), and absorbs any residual invariant gap. Documented in the code that this is a guard against a known unresolved bug in mutate's sanitize path.

**What this defers**: identifying the exact crossover/mutate sequence that produces a cycle the inner sanitize misses. The sanitize logic looks correct on paper — it iteratively disables one inter-cycle edge per pass, up to 256 passes, breaking out when `sorted.len() == nodes.len()`. The most plausible miss is a subtle ordering issue between the dangling-prune step and the cycle-break step, or a connection that's marked enabled but references a node that was just removed. Worth a focused root-cause investigation when we're not mid-experiment.

Re-running E3 with the defensive sanitize. Expect it to complete cleanly with non-zero sanitize stats in at least the parent_ratio=0.7 and 0.9 cells.

## 2026-05-14 — E3 results: 0.5/0.5 is Pareto-optimal, my hypothesis was inverted

E3 retry completed cleanly across all 6 cells. Defensive sanitize fired 1849 times total — the cycle bug was real and frequent. Findings:

**Asymmetric splits do not unlock more patch growth.** Only the 0.5/0.5 cells produced top individuals with 129 patches; both 0.7/0.3 and 0.9/0.1 stayed at 128 on both niches. My hypothesis (higher parent_ratio reduces halving tax) was inverted: at parent_ratio > 0.5, the child gets too little weight (30% or 10% of original) to be a viable lineage. Selection treats it as overhead and never rewards count growth.

**Test accuracy is flat across ratios** (~0.3pp variance, within seed noise). The Net2Net 0.5/0.5 ratio is the right design choice — its behavior-preservation guarantee isn't just convenient, it's optimal because it gives the child enough downstream influence to specialize.

**Surprising decoupling on Fashion**: 0.7/0.3 had highest training-window fitness (0.8903) but lower test (86.37%) than 0.5/0.5 (0.8773 / 86.63%). Possibly a population diversity effect — asymmetric splits create more parent-child correlation, narrowing the population's coverage of the data distribution.

**Cycle bug is seed-dominated, not ratio-dominated.** Counts across cells: 0/621/137 (Fashion) and 0/0/1091 (KMNIST). The bug fires when the RNG cascade hits a crossover pattern that closes a cycle in the enabled subgraph; the defensive `Individual::from_genome` sanitize handles all of them transparently.

### Where E1-E3 leaves Group E

The core hypothesis is now settled:

1. **Warm-start (Net2Net at 0.5/0.5) unblocks the cold-mutation problem.** E1 demonstrated survival; E2 demonstrated accuracy translation given enough training time; E3 showed the 0.5/0.5 ratio is Pareto-optimal among the tested alternatives.
2. **The mechanism is task-conditional via ecological speciation.** EMNIST (most under-capacitied) gains most; MNIST (saturated) gains nothing on patch count. The niche's own headroom determines the outcome — selection only rewards extra capacity where there's accuracy headroom to gain.
3. **There is a sanitize bug that the mutate-end pass misses.** The defensive `Individual::from_genome` sanitize handles it but adds a per-individual cost. Worth root-causing.

The four open follow-ups, in rough priority order:

- **Root-cause the cycle bug.** Every future run pays a small per-individual sanitize cost. Worth identifying the exact crossover/mutation sequence so the bug can be fixed at its source, not at its consumer.
- **E4: EMNIST capacity ceiling.** E2 showed 79.07% at 151 patches. Where does it plateau at 1.8M steps? Bounds the value of warm-start on the highest-headroom niche.
- **E5: warm-start + depth.** D3 showed depth=32 gives +3.3pp on KMNIST. Combine with warm-start; does count evolution find a smaller or larger optimum under depth? Tests whether the patch-count axis interacts with the depth axis.
- **Permuted-MNIST continual learning.** Tests the "population diversity buffers catastrophic forgetting" claim against a standard CL benchmark. The directionally most-valuable experiment per the earlier strategy conversation.

## 2026-05-14 — E4, E5, cycle-bug root-cause + fix, E6, and tests landed

All four follow-ups closed in a ~50-minute push on M4 Pro. Throughput note: my E2 wall-time estimates were off by 4-5×; M4 is doing ~10K aggregate steps/second on the pop=50 patches-only topology. E2's 4.5M total steps actually ran in ~20 min, not the 95 I journaled. Recalibrated mental model: a "300K-step single-niche cell" is ~30s of wall time, not 5 min.

### E4 (EMNIST capacity ceiling at 1.8M, 178s wall)

Top individual: 79.90% at 161 patches. Top *test accuracy* (rank-3 by fit): 80.09% at 156 patches. Compared to E2 (900K, 79.07% / 151 patches): +0.83pp accuracy and +10 patches for 2× the budget. Returns diminishing but not exhausted. Best estimate for the asymptote on this LR/seed configuration: ~80-81% at ~170-180 patches.

A new pattern surfaced: top-by-test-accuracy is *not* top-by-fitness above the saturation point. The rolling-window training fitness loses discriminative power above ~80%; multiple near-tied individuals at the top have visibly different test rankings. Future high-budget runs should report top-by-fit AND top-by-test as separate readings.

### E5 (warm-start + depth=32, 110s wall for 2 cells)

| Niche  | D3 (depth, no warm, 300K)  | E2 (no depth, warm, 900K) | E5 (depth+warm, 900K)        |
|--------|----------------------------|---------------------------|------------------------------|
| KMNIST | **93.49%** / 128p / 6669c  | 90.29% / 136p / 10550c    | 91.91% / **128p** / 6669c    |
| EMNIST | 75.56% / 128p / 6669c      | **79.07%** / 151p / 11705c | 74.89% / 139p / 7021c       |

Two distinct patterns:
- **KMNIST**: depth caps count growth. With depth=32, patches stay at 128 (no warm-start mutants survive selection). D3-alone beats E5. Conclusion: when depth gives the right inductive bias, warm-start adds overhead without benefit.
- **EMNIST**: count grows under depth (128 → 139) but depth itself hurts accuracy (E2 79.07% → E5 74.89%). Group B B34's depth-hurts-EMNIST finding is robust to warm-start.

The headline: **depth and count evolution are substitutive, not additive**. Each task wants one or the other, not both. The ecological speciation framing remains right — different niches want different architectures — and a future system should pick *between* depth and warm-start per niche, not stack them.

### Cycle-bug root-cause + fix

E3's defensive sanitize was working but I hadn't proven it. Added a separate `LATE_CYCLE_BREAKS` atomic that counts cycles caught in the `Individual::from_genome` sanitize call (i.e., cycles that *escaped* the prior `mutate()` sanitize). Re-ran E3 with instrumentation: **1849 total cycle breaks, 116 late** — 6.3% of cycles slipped past mutate's sanitize. Proof that the bug existed.

Then E5 launched on a depth=32 genome and panicked immediately at gen 1, even with the defensive sanitize. Some cycle was escaping *both* sanitize calls. Theory: the depth=32 topology is denser (more cross-layer edges potentially involved in crossover-induced cycles), and the original "disable one edge per pass × 256-pass cap" sanitize was hitting the cap before fully cleaning a multi-edge SCC.

**Fix**: changed sanitize to "disable ALL inter-cycle edges per pass × 16-pass cap." Algorithmically equivalent — both versions break cycles until no inter-cycle enabled edges remain — but the new version makes progress on every pass instead of one edge at a time. Two passes typically suffice.

Empirical validation: E5 retry produced 15,072 cycle breaks across the 2-niche run with **0 late breaks**. The aggressive sanitize fully resolves cycles in the call where they're first detected.

Locked the fix in with 7 unit tests covering:
- DAG sanitize is a no-op (correctness)
- 3-cycle gets broken (basic functionality)
- Idempotency: sanitize twice = sanitize once (the load-bearing property)
- Two independent cycles both get cleaned
- Dense 5-node SCC fully resolved (regression for E5's depth-genome failure mode)
- Dangling connections dropped
- Self-loop disabled

All 7 pass. The `Individual::from_genome` defensive sanitize stays in place (cheap, belt-and-braces), but the late-cycle counter is now 0 across all subsequent runs.

### E6 (Permuted-MNIST continual learning, 38s wall)

Tests "population diversity buffers catastrophic forgetting" directly. 3 sequential permuted-MNIST tasks, 300K steps each.

| Condition       | Final avg acc | Avg forgetting |
|-----------------|--------------:|---------------:|
| A: pop=1 no warm | 50.07%       | 45.18pp        |
| B: pop=50 warm   | 51.53%       | 44.22pp        |

Population gives **+1.5pp final accuracy and −1pp forgetting** — within noise. Both conditions still catastrophically forget about half their prior-task knowledge.

This is a **negative-leaning result for the informal hypothesis**. Population dynamics on top of gradient descent do not preserve historical task knowledge in any meaningful way. Selection during task k drives the population toward task-k specialists; prior-task knowledge survives only incidentally.

Important implication for the broader research direction (re: the earlier "AGI will probably be online" conversation): if continual learning is the goal, the current ecological-speciation mechanism is *not* a forgetting-protection substrate. Three credible additions that *would* protect against forgetting:
1. **Replay buffer** — sample from prior-task data during current-task training.
2. **Task-aware speciation** — at task boundaries, freeze best-of-task individuals in a protected niche.
3. **EWC-style regularization** — penalize weight updates by per-weight Fisher information from prior tasks.

Ecological speciation as currently implemented is a *task-partitioning* mechanism (different niches handle different tasks via independent populations), not a *forgetting-protection* mechanism (single niche seeing tasks sequentially).

### Where E1-E6 leaves Group E

The Group E hypothesis (warm-start unblocks cold-mutation problem) is **confirmed**:
- E1: warm-start mutants survive selection where cold mutants get culled.
- E2: with enough training time, count growth translates to accuracy on non-saturated niches (EMNIST +1.6pp, Mixed +1.7pp).
- E3: 0.5/0.5 (Net2Net) is the Pareto-optimal split ratio.
- E4: returns are diminishing but not exhausted at 1.8M steps; ~80-81% looks like the EMNIST asymptote.

Two limit findings:
- E5: warm-start does not stack with depth. They are substitutive, not additive. Per-niche architecture choice matters.
- E6: population dynamics alone do not buffer catastrophic forgetting. Need an explicit mechanism.

Methodological wins:
- Aggressive sanitize fully resolves the cycle bug (7 tests locking in the fix).
- M4 Pro throughput: ~10K aggregate steps/sec on the small-genome workload; 300K-single-niche cells take ~30s.

### Updated next directions

The continual-learning negative in E6 reframes the research priorities. The interesting next experiments, ranked:

1. **E7: replay-based continual learning.** Take E6's setup and add a replay buffer that samples from prior-task data during current-task training. This is the easy-to-implement baseline that the CL literature has used for 30+ years. If a small replay buffer (say 100 examples per prior task) closes most of the 45pp forgetting gap, we have a real CL system. If even with replay we plateau well below per-task ceiling, we have a harder structural problem.

2. **E8: task-aware speciation for CL.** Modify the niche structure to handle task transitions: at task boundary, save the best-of-task individuals to a "memory niche" that isn't subject to current-task selection. Re-eval them periodically. Tests whether *explicit* preservation works where implicit (population diversity alone) didn't.

3. **Cross-niche transfer (originally queued, still relevant).** Take E2's per-niche populations, transplant individuals across niches, measure recovery time. Tests whether the per-task evolved architectures function as priors for related tasks.

4. **Larger-scale warm-start sweep.** 256-patch seed + warm-start at 1.8M steps on KMNIST + Fashion. Pushes the count axis past the seed-doubling threshold to see if warm-start can match Group C's C5d 512-patch seed result while *evolving* the count rather than seeding it.

E1-E6 took about 50 minutes of wall time on M4 Pro and a total of ~3M+ training steps. Throughput allows rapid iteration. The bottleneck is design and analysis, not compute.

