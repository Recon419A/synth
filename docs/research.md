---
layout: default
title: What We Found
nav_order: 3
---

# What We Found

14 experiments on a NEAT-style neuroevolution system, from first working prototype to 96% MNIST accuracy.

---

## The System

Synth evolves small neural network topologies using [NEAT](https://nn.cs.utexas.edu/downloads/papers/stanley.cec02.pdf)-style genetic algorithms while training connection weights via per-example stochastic gradient descent. A population of networks all train on the same data stream. Periodically, the worst performers are culled and replaced with mutated offspring of the survivors.

The key design choice: **evolution handles topology (what connects to what), SGD handles weights (how strong each connection is).** This division of labor exploits what each method is good at. Gradient descent is excellent at continuous optimization but can't add or remove connections. Evolutionary search is excellent at discrete combinatorial problems but inefficient at tuning thousands of continuous parameters.

For the multi-task experiments (1-13), the population splits into ecological niches with different data mix ratios of MNIST and Fashion-MNIST. Each niche evolves independently under its own data distribution — a form of speciation driven by environment rather than genome similarity.

Written in Rust. ~2,000 lines. No tensor libraries. CPU only.

## The Experiment Arc

### Phase 1: Building and Calibrating (Experiments 1-4)

The first experiments established the baseline system. Key early lessons:

- **SGD and evolution conflict on weights.** Weight mutation is almost always harmful because SGD has already optimized the weights. Reducing `per_weight_perturb_prob` from 1.0 to 0.10 was critical — it turned weight mutation from a catastrophic reset into a mild regularizer. (Experiment 1)

- **Multi-task learning works out of the box.** The 50/50 niche (equal MNIST and Fashion-MNIST) achieved ~66% on both tasks simultaneously with only 50 individuals. No special multi-task architecture needed — the ecological niche pressure naturally drives multi-task capability. (Experiment 4)

- **Zero cross-task transfer between pure niches.** The 100% MNIST niche scores ~0% on Fashion-MNIST and vice versa. The networks specialize completely to their niche's data distribution. (Experiment 4)

### Phase 2: Scaling and Tuning (Experiments 5-8)

Population size and learning rate schedule tuning. This phase produced the strongest baseline.

- **Population size is the strongest lever.** 50→100 individuals gave +4-6pp accuracy across all niches. More individuals = better sampling of the fitness landscape = better selection = better offspring. (Experiment 5)

- **Learning rate decay has a Goldilocks zone.** Decay from 0.01→0.001 in the niche phase produced the most structural divergence between niches (17-connection spread) while maintaining accuracy. Decaying to 0.0001 froze the fitness landscape — too little gradient signal for either weights or topology to improve. (Experiments 6-8)

- **Warm-up quality dominates final accuracy.** Across experiments 5-8, the single best predictor of post-split accuracy was how well the warm-up phase trained the initial population. Constant lr=0.01 during warm-up + decay during niche phase became the default. (Experiment 8)

### Phase 3: The Plateau (Experiments 9-12)

Four consecutive negative results. Every variation from the Experiment 8 baseline made things worse.

| Experiment | What We Tried | Result | Why It Failed |
|-----------|---------------|--------|---------------|
| 9 | Cross-niche ring migration | -0.6 to -1.6pp (4/5 niches) | Disrupts ecological isolation. Foreign genomes are maladapted to the receiving niche's data distribution. |
| 10 | Aggressive structural mutation (2x rates) | -0.2 to -0.9pp (mixed niches) | More mutations add bulk complexity uniformly. Ecological divergence comes from differential *selection*, not more *mutation*. |
| 11 | Aggressive LR decay (0.01→0.0001) | -1.2 to -2.3pp | LR drops below effectiveness threshold. Networks freeze in late training — no signal for selection to differentiate niches. |
| 12 | Extended warm-up (600K→1M max steps) | -0.2 to -1.5pp | Over-converged warm-up population loses plasticity. A population still improving at the split point adapts better to new data. |

These experiments were individually disappointing but collectively illuminating. They revealed that the system was at a **local optimum for hyperparameter tuning** within its current architecture. The sparse linear classifier (direct input→output connections with a few isolated hidden nodes) had a hard ceiling around 78% MNIST.

The meta-lesson: when every variation makes things worse, the problem isn't the hyperparameters. It's the architecture.

### Phase 4: Breaking Through (Experiments 13-14)

- **Population 200** gave +1-2pp (Experiment 13). Diminishing returns compared to the 50→100 jump, but the only consistently positive lever across all experiments. Interestingly, larger populations produced *smaller* networks — more competition means leaner survivors.

- **Seeded hidden layer: 78% → 96%** (Experiment 14). Instead of evolving topology from sparse input→output connections, seed every network with a 784→32→10 architecture (32 hidden nodes with ReLU, each connected to ~10% of inputs). One change. +18 percentage points. More than all 12 previous tuning experiments combined.

## The Big Insights

### 1. Architecture >> Hyperparameters

One structural change (the seeded hidden layer) outweighed 12 experiments of hyperparameter tuning. The sparse linear classifier couldn't exceed ~85% MNIST regardless of population size, mutation rates, or learning schedule. The hidden layer provides nonlinear feature extraction — the thing that makes neural networks *neural networks* rather than fancy logistic regression.

This echoes a broader lesson in machine learning: model capacity and architecture choices dominate training procedure choices. The best optimizer can't compensate for an inadequate model.

### 2. NEAT as Sparse Subnetwork Discovery

With the seeded hidden layer, NEAT's role shifted from "evolve a network from scratch" to "discover the optimal sparse subnetwork." The system starts with ~2,800 connections and converges to ~2,940 — roughly 11% of a fully-connected 784→32→10 network's 25,760 weights — while achieving 96% accuracy (vs. ~97% for the full dense network).

This is essentially the [lottery ticket hypothesis](https://arxiv.org/abs/1803.03635) implemented via evolution rather than magnitude-based pruning. The evolutionary system finds a "winning ticket" — a sparse subnetwork that performs nearly as well as the dense original — through selection pressure rather than post-hoc pruning.

### 3. Negative Results Have Structure

The four negative experiments (9-12) weren't random failures. They followed a pattern:

- **Migration hurts** because ecological speciation *requires* isolation. The system works precisely because each niche evolves independently.
- **More mutation doesn't mean more diversity** because diversity comes from differential selection, not more variation. Adding noise uniformly washes out the ecological signal.
- **Stronger decay freezes the landscape** because there's a minimum gradient signal needed for selection to differentiate variants.
- **Over-training the warm-up kills plasticity** because a fully-converged population is too specialized to adapt to new data distributions.

Each negative result constrained the design space and clarified why the positive results (population scaling, moderate LR decay) worked.

### 4. The Only Consistently Positive Lever: Population Size

Across all 14 experiments, increasing population size was the only intervention that always helped:

| Change | Pop 50→100 | Pop 100→200 |
|--------|-----------|-------------|
| MNIST (100/0 niche) | +5.7pp | +2.8pp |
| Multi-task (50/50) | +4.2pp | +1.1pp |

Diminishing returns, but always positive. Larger populations improve evolutionary search quality without changing the learning dynamics — the only intervention that doesn't disrupt the SGD/evolution balance.

## The Numbers

### Final Results (Experiment 14)

Best individual on full 60,000-image MNIST evaluation:

| Metric | Value |
|--------|-------|
| MNIST accuracy | 95.87% (57,522 / 60,000) |
| Connections | 2,943 |
| Nodes | 831 (784 input + 1 bias + 32 hidden + ~14 evolved hidden + 10 output) |
| Parameters as % of dense equivalent | 11.4% |
| Training steps | 1,800,000 (online, one example at a time) |
| Population size | 200 |
| Generations | 179 |
| Runtime | ~5.5 minutes (CPU, 16 threads) |

### Accuracy Progression Across Experiments

| Experiment | Key Change | Best MNIST | Connections |
|-----------|-----------|-----------|-------------|
| 1-3 | Initial system (50 pop, 10 outputs) | ~72% | ~400 |
| 4 | 20 outputs, 4 niches | ~70% | ~785 |
| 5 | Population 100 | ~75% | ~866 |
| 8 | Decoupled LR decay | ~75% | ~858 |
| 13 | Population 200 | ~78% | ~838 |
| 14 | Seeded hidden layer (784→32→10) | **~96%** | **~2,943** |

---

*The raw data: [Experiment Notes](experiments) and [Research Journal](journal).*
