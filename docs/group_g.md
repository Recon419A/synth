---
layout: default
title: Group G
nav_order: 19
---

# Group G: Ecological Speciation and the Neural Ecosystem

The sixth research stream, opened 2026-05-18. Direct response to a question that hovered across all five prior streams: **does evolutionary pressure from differing data distributions actually create speciation per se, or are observed inter-niche differences just isolated-population drift?** And if speciation is real — can we route across the resulting "neural ecosystem" to outperform any single network?

## The pages

- **[Group G Journal](group_g_journal)** — chronological narrative.
- **[Group G Experiments](group_g_experiments)** — structured records (G1, G3, G4, G4b, G5).

## Headline results

**Yes, mix-pressure creates speciation per se.** The variance ratio between varied-mix and isolated-drift conditions on MNIST accuracy is **199×**; on Fashion accuracy, **94×**. The five varied-mix niches are genuine ecological species — *networkae mnistia* (100/0) and *networkae fashionmnistia* (0/100) at the extremes, with smoothly interpolated intermediate forms.

**The static ecosystem works — collectively the specialists beat any individual.** Naive softmax averaging across 5 specialists gives **88.42% joint accuracy** vs the strongest single specialist's 85.76% (+2.66pp) and vs an oracle upper bound of 93.55% (+7.79pp headroom).

**Under temporal regime shift, the ecosystem adapts in two distinct ways.** G4 shows existing species can adapt via dead-time training on a failure buffer (becomes generalist). G4b shows that with frozen species, **a new species emerges in response to the novel task** (true speciation event) — spawn fires automatically when rolling accuracy collapses. G5 adds knowledge-aware self-abstention and demonstrates **multi-speciation under graded environmental pressure**: two new species emerged at the two regime shifts (KMNIST introduction, then KMNIST-dominant phase).

## G1: speciation null test

The clean control experiment that prior streams had only approached indirectly. Two conditions, same 30-individual 64-patch seed population, same evolution config, same training budget:

- **A (varied)**: 5 niches at MNIST/Fashion ratios [100/0, 75/25, 50/50, 25/75, 0/100].
- **B (uniform)**: 5 niches all at 50/50, otherwise identical.

After 150K steps per niche, evaluate each best individual on held-out MNIST and Fashion test sets.

### Varied condition — extreme specialization

| niche | MNIST | Fashion | edge_frac |
|-------|------:|--------:|----------:|
| 100/0 | 93.07% | **0.00%** | 0.707 |
| 75/25 | 92.26% | 80.33% | 0.704 |
| 50/50 | 91.37% | 82.09% | 0.665 |
| 25/75 | 90.01% | 82.94% | 0.701 |
| 0/100 | **0.00%** | 83.85% | **1.000** |

The pure-task niches physically cannot classify the other task — they've never received gradient signal on the unseen output classes. Mixed niches sit on the trade-off curve.

### Uniform control — near-zero divergence

All 5 niches landed at 91.4-91.9% MNIST and 81.0-82.0% Fashion. Connection count varies in a ±20-range. They are functionally identical. Isolated training on identical data does not produce meaningful divergence.

### Variance ratios

| metric | σ_varied / σ_uniform |
|--------|----:|
| MNIST accuracy | **199×** |
| Fashion accuracy | **94×** |
| edge_frac | 2.66× |
| avg connections | 1.69× |
| avg patches | 1.27× |
| row_std | 1.52× |

Functional speciation is the dominant signal: orders of magnitude beyond what isolated-population drift produces. Architectural divergence (connections, patches, geometry) is real but modest — consistent with prior findings that selection drives divergence, not mutation.

## G3: the neural ecosystem

Take the 5 G1A specialists. Build a joint test set (10K MNIST + 10K Fashion = 20K examples with labels in [0..20)). Evaluate routing strategies.

### Single-specialist baselines

| specialist | joint | MNIST | Fashion |
|------------|------:|------:|--------:|
| 100/0 | 46.74% | 93.49% | 0.00% |
| 75/25 | 85.76% | 92.94% | 78.59% |
| 50/50 | 85.76% | 89.98% | 81.55% |
| 25/75 | 85.73% | 88.68% | 82.79% |
| 0/100 | 41.74% | 0.00% | 83.48% |

Best single specialist on the joint task: 85.76% (mixed niches).

### Routing strategies

| strategy | joint | MNIST | Fashion |
|----------|------:|------:|--------:|
| **oracle (upper bound)** | **93.55%** | 96.85% | 90.24% |
| confidence (max softmax) | 76.41% | 90.21% | 62.60% |
| entropy (min entropy) | 76.68% | 90.41% | 62.96% |
| **naive ensemble (avg softmax)** | **88.42%** | 93.48% | 83.36% |
| masked ensemble (class-aware) | 88.42% | 93.48% | 83.36% |

### Three findings

1. **Naive ensemble: +2.66pp over the best single specialist.** Collective beats individual. The neural-ecosystem framing pays off in practice.

2. **Oracle ceiling: +7.79pp above the best single specialist.** A 5pp gap remains between naive ensemble and oracle — better routing is the unsolved problem.

3. **Confidence routing fails by 9pp** below the best single specialist. The pure-task 100/0 specialist was picked for 2973 of the 10000 Fashion images — confidently misclassifying them as digits. Pure-task specialists are overconfident on out-of-distribution inputs because they've never been told to abstain.

### Why naive ensemble works despite confidence failing

Averaging softmaxes is robust against minority overconfidence. For a Fashion shoe shown to the ecosystem:
- 100/0 confidently says "digit 1: 0.92" — wrong, but loud
- 0/100 says "Coat: 0.83" — right, also loud
- Mixed specialists distribute across both halves

Averaged: the wrong-class "digit 1" gets (0.92+0+0+0+0)/5 = 0.184. The right-class "Coat" gets contributions from all five and ends around 0.27. Argmax picks Coat.

Pick-the-most-confident routing picks 100/0 and reports digit 1. Averaging implicitly weighs *consensus*, not the loudest single vote.

## G4: ecological routing with dead-time adaptation

User-redirected from G1/G3 to a richer "ecosystem under regime shift" question: what happens when novel data arrives that no specialist was trained for? The mechanism design: per-population liveness state with exponential-backoff death on failure, dead-time training on a failure buffer, automatic spawning of new species when ensemble fails sustainedly.

G4 pre-trains two populations on MNIST and Fashion, then runs a 3-phase online stream:
- Phase A (30K): MNIST/Fashion 50/50 — steady state
- Phase B (30K): introduce KMNIST 1/3 each task
- Phase C (200K): KMNIST-heavy 60% K + 20/20 M/F

**Result: no new species spawned, but both pre-trained populations adapted via failure-buffer training during their dead-time intervals.** By Phase C end:

| species | MNIST acc | Fashion acc | KMNIST acc |
|---------|----------:|------------:|-----------:|
| mnist (pretrained) | 83.4% | 71.8% | 71.7% |
| fashion (pretrained) | 79.2% | 72.6% | 72.5% |

Both became generalists. The anteater learned to eat capuchin food. Rolling ensemble accuracy 78-82%. This is *adaptation*, not *speciation* — the framework provides online continual learning via implicit replay (failure buffer + dead-time training), but doesn't demonstrate new-species emergence because at least one species was usually correct.

## G4b v2: frozen specialists force speciation

To isolate the speciation question, G4b freezes the pre-trained populations — no online weight updates allowed. The only way to handle KMNIST is for a new species to emerge from the ecosystem's failure buffer.

**Spawn fired at step 20,103** — only 103 steps into Phase B (KMNIST introduction). The rolling-100-example ensemble accuracy dropped below 55% for 30 consecutive steps as both frozen specialists failed every KMNIST example. species2 (parent=mnist) was spawned with mnist's genome population, inheriting the failure buffer, trained silently for 2000 steps, then joined ensemble voting.

End of Phase C:

| species | MNIST | Fashion | KMNIST | conn |
|---------|------:|--------:|-------:|-----:|
| mnist (frozen) | 92.4% | 0.0% | 0.0% | 1999 |
| fashion (frozen) | 0.0% | 83.6% | 0.0% | 1953 |
| **species2 (new)** | 65.0% | 57.2% | **77.2%** | 2599 |

But ensemble Phase C KMNIST accuracy was only **66%** — 11pp below species2's individual KMNIST competence. The G3 confidence-wrong-vote problem in temporal form: frozen specialists' overconfident wrong votes on MNIST/Fashion classes dilute species2's correct KMNIST predictions in the averaging.

## G5 v2: knowledge-aware self-abstention + multi-speciation

G5 adds per-species "class diet" tracking. Each **frozen** species suppresses its softmax outputs on classes outside its training diet (×0.1, then renormalize). New species use raw softmax (their diet is still being built).

**Two new species spawned across the run** in response to graded environmental pressure:
- **species2** at step 20,087 — Phase B KMNIST introduction
- **species3** at step 56,906 — Phase B → C transition (KMNIST becomes dominant)

| condition | Phase A rolling | Phase C KMNIST | n_species spawned |
|-----------|----------------:|---------------:|------------------:|
| G4 (adaptive) | 80% | 72% | 0 (both pops became generalists) |
| G4b v2 (frozen + spawn) | 70% | 66% | 1 |
| **G5 v2 (frozen + diet + spawn)** | **88%** | **79.5%** | **2** |

Final per-species accuracies (run completed at step 200K):

| species | parent | M acc | F acc | K acc |
|---------|--------|------:|------:|------:|
| mnist (frozen) | — | 91.7% | 0% | 0% |
| fashion (frozen) | — | 0% | 83.7% | 0% |
| species2 | mnist | 62.4% | 57.2% | **72.8%** |
| species3 | mnist | 62.7% | 56.2% | **70.9%** |

Phase C ensemble: 88% rolling, M=89%, F=82%, **K=79.5%** — a **+13.5pp improvement** on KMNIST over G4b v2's 66% plateau. The ecosystem is now **compositional**: multiple species can co-emerge in response to distinct stress events, sharing ancestral lineage (both spawned from MNIST parent) but training under different selection pressures and converging to similar KMNIST specializations through parallel evolution.

## What Group G establishes

The user's "neural ecosystem" hypothesis is supported across the full battery:

1. **G1**: speciation is real and task-driven (199× variance ratio vs same-data control).
2. **G3**: a static ecosystem of evolved specialists beats any single network via naive averaging (+2.66pp; oracle ceiling +7.79pp).
3. **G4**: under temporal regime shift, the ecosystem adapts — existing species generalize via dead-time failure-buffer training.
4. **G4b**: with frozen specialists, **new species spawn automatically** when ensemble fails sustainedly. The spawn mechanism is self-organizing (no external task labels needed).
5. **G5**: knowledge-aware self-abstention reduces dilution; **multiple species can co-emerge under graded pressure** (one per regime shift).

The biological metaphor holds: existing species (anteaters, capuchins) handle their respective foods. Novel food arrives. The ecosystem responds either by adapting existing species (G4) or by spawning new species (G4b, G5). Both happen in real ecology; both work here.

The "lottery ticket for novel tasks" isn't just selected from an existing ensemble — it's **evolved into existence** by the ecological pressure of failure. That's the meaningful contribution.

## Still open

1. **G4c — single-network-with-replay baseline**: does the ecosystem framework actually outperform a single network trained on the same failure buffer? The fair comparison vs standard online continual learning.
2. **G6 — combined adapt + speciate**: allow existing species slow adaptation AND new species spawn. Should outperform either alone.
3. **Longer task sequences with multiple novel foods**: introduce a 4th task after Phase C. Does the ecosystem keep speciating?
4. **Lateral gene transfer**: species don't currently interact. Migration/crossover across species might enable more efficient adaptation.

## Compute and methodology

G1 + G3 + G4 + G4b v2 + G5 v2 together: ~75 minutes wall time on a 16-thread i9-9900K (pre-training dominated by the multi-niche setups; online phases are mostly forward passes and small failure-buffer batch updates). The load-bearing work was experimental design — particularly the same-data control condition for G1 and the spawn-trigger criterion for G4b/G5.
