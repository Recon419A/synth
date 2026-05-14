---
layout: default
title: Group E
nav_order: 13
---

# Group E: Cold-Mutation Rescue

The fourth research stream, opened 2026-05-14 after Group C / Phase D closed. Phase D had nailed the per-task locality (D1/C8) and per-task depth (D3) findings, but left one stubborn structural blocker: patch-count evolution doesn't work. Every Group C variant (C3 single +1, C4 head-weight=0, C5a 4× rate, C7 burst of 8, D2 in-niche) ended with the top of the population pinned at the seed count. Group E names the mechanism that breaks the blocker and characterises where it does and doesn't help.

## The hypothesis

Group C's negative was that cold structural mutations get culled before they can train. A freshly-inserted patch has random indices, random internal weights, and a random downstream contribution; its host's fitness drops at insertion; selection happens before the patch matures; the macro-mutant gets bred out.

**Group E**: warm-start the insertion. Instead of fresh random patches, clone an existing patch's indices and weights with a small perturbation, halve the parent's outgoing weights, and add identical-but-halved outgoing edges for the child. At insertion the network's forward pass is mathematically unchanged (Net2Net behavior preservation) — the host's fitness doesn't drop. SGD then has gradient signal on the perturbed indices to differentiate the two patches.

Predict: with warm-start enabled, macro-mutants survive selection; on niches with accuracy headroom, count growth translates to accuracy gain.

## The pages

- **[Group E Journal](group_e_journal)** — chronological narrative.
- **[Group E Experiments](group_e_experiments)** — structured records (E0, E1, E2, E3, E4, E5, E6).

## Headline result

**E2 — warm-start delivers headroom-driven accuracy gains.**

Same 5 niches as Group C, same warm-start mechanism, 900K steps each. Niches sort cleanly by accuracy headroom on *both* count growth and accuracy gain:

| Niche  | E1 (300K) | **E2 (900K)** | Δ accuracy | E1 patches | E2 patches |
|--------|-----------|--------------:|-----------:|-----------:|-----------:|
| mnist  | 96.50%    | 96.83%        | +0.3pp     | 129        | 129        |
| fashion| 86.72%    | 86.59%        | -0.1pp     | 129        | 131        |
| kmnist | 90.01%    | 90.29%        | +0.3pp     | 132        | 136        |
| emnist | 77.48%    | **79.07%**    | **+1.6pp** | 128        | **151**    |
| mixed  | 81.46%    | **83.20%**    | **+1.7pp** | 129        | **139**    |

EMNIST (the most under-capacitied niche) gains the most. Mixed (carrying all four tasks, widest aggregate headroom) gains nearly as much. MNIST is saturated and shows neither count nor accuracy growth — exactly as the headroom hypothesis predicts.

Population-level: EMNIST went from avg 128 patches → avg 152.5. KMNIST → 135.5. Mixed → 140.9. Saturated niches stayed at 128-131.

## Experiment table

| Exp | Setup | Wall (M4 Pro) | Result |
|--|--|--:|--:|
| E0 | EMNIST data sanity check — D1 reproduction on parquet-derived data | 178 s | 77.72% top — within 0.6pp of original-IDX D1; minor parquet train/test ordering drift, no orientation issue |
| E1 | Warm-start 5 niches × 300K steps, identical to D2 except `warm_patch_insertion=true` | ~30 min | **Survival positive**: 4/5 niches show >128-patch individuals in top-3 (D2: 1/5). KMNIST top *and* rank-2 at 132 patches. **Accuracy flat**: all niches within noise of D1/D2 — halving tax not yet repaid in 300K steps |
| E2 | E1 with 3× training budget (900K steps per niche) | ~20 min | **Translation positive on non-saturated niches**: EMNIST +1.6pp/+23 patches, mixed +1.7pp/+10 patches. MNIST saturated (+0.3pp / 0 count). Headroom-driven shape confirmed |
| E3 | Split-ratio ablation on Fashion + KMNIST: parent_ratio ∈ {0.5, 0.7, 0.9} | 151 s | **Clean negative for asymmetric**: only 0.5/0.5 grew count. At higher ratios the child is too weak a lineage to specialize. Net2Net's behavior-preserving 0.5/0.5 is Pareto-optimal. Surfaced + diagnosed the residual cycle bug along the way |
| E4 | EMNIST capacity ceiling — 1.8M steps, single niche | 178 s | **Asymptote bounded**: 79.90% top / 161 patches; rank-3 by fit hits **80.09% / 156 patches**. Doubling budget gave +0.83pp and +10 patches — returns diminishing but not exhausted. Asymptote ~80-81% at ~170-180 patches |
| E5 | Warm-start + depth=32 hidden layer on KMNIST and EMNIST | 110 s | **Depth and count evolution are substitutive**, not additive. KMNIST: depth caps count growth (128 patches), D3 alone (93.49%) still beats E5 (91.91%). EMNIST: count grows under depth (139p) but depth itself hurts accuracy (74.89% vs E2 79.07%) — Group B B34 robust to warm-start |
| E6 | Permuted-MNIST CL, 3 sequential tasks × 300K, pop=1 vs pop=50+warm | 38 s | **Negative-leaning for the "population buffers forgetting" hypothesis**. pop=50 vs pop=1: +1.5pp final accuracy, −1pp forgetting. Both lose ~45pp to catastrophic forgetting. Ecological speciation as currently implemented is a *task-partitioning* mechanism, not a *forgetting-protection* mechanism |

All Group E runs were on a single Apple M4 Pro (14 cores, 48 GB unified memory). Total compute for E1-E6 across ~5M training steps: under one hour wall.

## Three headline scientific findings

### 1. Warm-start (Net2Net) unblocks patch-count evolution

C3-C7 + D2 had established that cold structural mutations get culled before training matures them. E1's survival result — 4 of 5 niches with >128-patch individuals in top-3, where D2 had 1 of 5 — closes the loop. The mechanism works in the predicted direction: by making insertion behavior-preserving (parent halved + child clone halved = same downstream signal), the host's fitness doesn't drop at insertion, so selection doesn't immediately cull the larger architecture.

This makes Group C's biggest negative result reversible. The patch-count axis is evolvable; it just needs a smarter insertion than fresh-random.

### 2. The translation to accuracy is gated by training time *and* by niche headroom

E1 grew count but didn't translate to accuracy. E2 with 3× more steps did — but only on niches with accuracy headroom. The pattern that emerged in E2 is robust:

| Niche state          | Count growth | Accuracy gain |
|----------------------|--------------|---------------|
| Saturated (MNIST)    | No           | Minimal (existing-patch tuning) |
| Near-saturated (Fashion) | Small    | Noise         |
| Mid-room (KMNIST)    | Clear (+5-8) | Modest (+0.3pp) |
| Headroom (Mixed)     | Big (+11)    | **+1.7pp**    |
| Most headroom (EMNIST) | Biggest (+24) | **+1.6pp** |

The mechanism interacts with ecological speciation in exactly the predicted way: each niche's own headroom determines whether extra capacity pays off. Where it doesn't, the count axis is correctly inert — no fitness signal for capacity, selection doesn't reward it.

### 3. Depth and warm-start are substitutive, not additive

D3 had shown depth=32 gives +3.3pp on KMNIST. The natural follow-up was to stack: warm-start patches feeding a hidden layer. E5 ran this on KMNIST and EMNIST. The results:

| Niche  | D3 (depth, no warm, 300K) | E2 (no depth, warm, 900K) | **E5 (both, 900K)**     |
|--------|--------------------------:|--------------------------:|------------------------:|
| KMNIST | **93.49% / 128p**         | 90.29% / 136p             | 91.91% / 128p           |
| EMNIST | 75.56% / 128p             | **79.07% / 151p**         | 74.89% / 139p           |

Stacking doesn't help. On KMNIST the 32-node hidden bottleneck caps useful patch count at 128 (no warm-start mutants survive) and depth-alone still wins; warm-start adds overhead without benefit. On EMNIST depth itself hurts the task (Group B B34's finding, robust to warm-start), and combined performance is worse than either alone.

The right frame is that **each niche wants one of depth or warm-start, not both** — another instance of per-task architectural conditionality. A future system that picks between them per niche would Pareto-dominate any single-architecture configuration.

## The E6 continual-learning result is worth its own callout

E6 is a *negative-leaning* result and the most strategically important.

The informal background hypothesis behind Group E was that population diversity should naturally buffer catastrophic forgetting: 50 individuals carrying slightly different solutions ought to preserve more historical task knowledge than 1 individual. E6 ran 3 sequential permuted-MNIST tasks (300K steps each) under two conditions:

- **A**: pop=1, no warm-start (single-individual baseline).
- **B**: pop=50 with warm-start (full Group E machinery).

After all 3 tasks:

|                | Final avg accuracy | Avg forgetting |
|----------------|------------------:|---------------:|
| A: pop=1 no warm | 50.07%          | 45.18pp        |
| B: pop=50 warm   | 51.53%          | 44.22pp        |

The population condition gives **+1.5pp final accuracy and −1pp forgetting** — within seed noise. Both conditions still lose ~45pp on average to catastrophic forgetting.

The interpretation: catastrophic forgetting is fundamentally an *optimization* problem (gradient descent on task k overwrites task k-1 features). Population dynamics on top of gradient descent don't fix that, because under selection pressure during task k, the population converges on task-k specialists — discarding individuals that retain task-(k-1) knowledge.

This reframes the broader direction. Ecological speciation as currently implemented is a *task-partitioning* mechanism: different niches handle different tasks because they see different data. It is *not* a *forgetting-protection* mechanism for sequential exposure within a single niche. The next experiments along this line need an explicit preservation mechanism — replay buffer, task-aware speciation, EWC-style regularization, or something equivalent. Population dynamics alone are not it.

## What Group E resolved and what's still open

Resolved:
- **Cold-mutation problem (E1 + E2)** — warm-start Net2Net insertion lets macro-mutants survive selection; given enough training time, count growth translates to accuracy on niches with headroom.
- **Split-ratio choice (E3)** — 0.5/0.5 (canonical Net2Net behavior-preserving) is Pareto-optimal. Asymmetric splits make the child too weak to specialize.
- **EMNIST capacity ceiling (E4)** — ~80-81% at ~170-180 patches on this LR/seed configuration. Diminishing returns past 150 patches.
- **Depth vs warm-start interaction (E5)** — substitutive, not additive. Per-niche architecture choice matters; stacking them is worse than either alone.
- **The cycle bug (Group C / Phase D leftover)** — root-caused as a sanitize-iteration completeness issue under dense SCCs. Fix: aggressive sanitize that disables all inter-cycle edges per pass instead of one. 15K+ cycle breaks in E5 all resolved in the first call; the `Individual::from_genome` defensive sanitize now reports 0 late-cycle breaks. 7 unit tests lock the fix in.

Still open:
- **Continual learning (E6 negative)** — population dynamics alone don't buffer catastrophic forgetting. The next experiment, E7, would add a small replay buffer (e.g., 100 examples per prior task mixed into current-task training) and see whether basic rehearsal closes most of the 45pp forgetting gap.
- **Cross-niche transfer.** Take E2's best EMNIST individual, transplant its patch geometry into a fresh genome, train on KMNIST. Does the geometry transfer as a useful prior or does it have to re-evolve from scratch?
- **Larger-scale warm-start.** 256-patch or 512-patch seed + warm-start at extended budgets, see if warm-start can match Group C's C5d 512-patch seed result via *evolution* rather than seeding.

## What this implies for the broader research direction

Three things shifted in priority based on E1-E6:

1. **The patch-count evolution story is now a positive finding to publish.** Group C documented the negative; Group E supplies the mechanism (warm-start) and characterises where it applies (headroom-driven, per-task). The Group B → Group C → Group E arc — *manual mapping → emergent discovery → mechanistic resolution* — is a coherent research narrative.

2. **The "AGI will be online" thesis needs an explicit forgetting-protection mechanism.** The informal "population dynamics buffer forgetting" claim doesn't survive E6. If continual learning is a load-bearing claim for the broader direction, the next concrete work is E7 (replay) and E8 (task-aware speciation), not more warm-start scaling.

3. **The system's runtime envelope is much larger than expected.** M4 Pro on the patches-only topology pushes ~10K aggregate steps/sec; a 300K single-niche cell takes ~30 seconds. Compute is no longer the bottleneck for the experiments at this scale. Design and analysis time is.
