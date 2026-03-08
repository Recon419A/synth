# Experiment Log

Structured records of experiments with parameters, results, and analysis.

---

## Experiment 1: Baseline Single-Population MNIST

**Date**: 2024-03-08
**Commit**: 13d79b0
**Goal**: Validate basic pipeline — sparse network trains on MNIST via online SGD.

**Parameters**:
- Population: 50 individuals
- Inputs: 784, Outputs: 10
- Initial connection fraction: 5% (~400 connections)
- Learning rate: 0.01
- Evolve interval: 10,000 steps
- Max steps: 600,000
- Fitness window: 1000

**Results**:
- Peak best fitness: ~0.77
- Average fitness at convergence: ~0.72
- Hidden nodes appeared: 796-798 per individual
- Connections grew from ~400 to ~400 (stable after initial structural mutations)
- Generations completed: ~60

**Analysis**:
Sparse linear classifier baseline works. The system evolves topology and trains weights simultaneously. Weight mutation was the main bottleneck — had to add per_weight_perturb_prob to prevent SGD work from being destroyed.

---

## Experiment 2: Multi-Niche Ecological Speciation (First Run)

**Date**: 2024-03-08
**Commit**: (pending)
**Goal**: Test warm-up → niche split pipeline with MNIST + Fashion-MNIST.

**Parameters**:
- Population: 50 individuals per niche (4 niches)
- Inputs: 784, Outputs: 20 (MNIST 0-9, Fashion 10-19)
- Initial connection fraction: 5% (~785 connections with 20 outputs)
- Learning rate: 0.01
- Evolve interval: 10,000 steps
- Stabilization: delta < 0.01 for 3 consecutive intervals
- Niche ratios: [1.0/0.0], [0.8/0.2], [0.5/0.5], [0.2/0.8]

**Results** (full run — 710K total steps: 110K warmup + 600K niche):
- Warm-up stabilized at step 110,000 (gen 10), fitness ~0.71
- 69 generations completed per niche (59 during niche phase)
- Total runtime: ~12 minutes in release mode

**Final fitness by niche**:
| Niche | Final best_fit | Mean | Std | Max | Late-phase mean | Step-wins |
|-------|---------------|------|-----|-----|-----------------|-----------|
| 100/0 | 0.7121 | 0.7021 | 0.020 | 0.7686 | 0.7100 | 230 (38%) |
| 80/20 | 0.6914 | 0.6818 | 0.025 | 0.7298 | 0.6943 | 50 (8%) |
| 50/50 | 0.7082 | 0.6876 | 0.030 | 0.7382 | 0.7013 | 74 (12%) |
| 20/80 | 0.7135 | 0.7020 | 0.034 | 0.7563 | 0.7153 | 248 (41%) |

**Structural divergence**:
| Niche | Final conn | Final nodes |
|-------|-----------|-------------|
| 100/0 | 843-844 | 807 |
| 80/20 | 841-842 | 807 |
| 50/50 | 843-844 | 808 |
| 20/80 | 844-845 | 809-810 |

**Analysis**:

1. **U-shaped fitness curve**: The extreme niches (100/0 and 20/80) outperform the mixed ones (80/20 and 50/50). This is surprising — I expected specialization niches to do better, but didn't expect the 50/50 niche to outperform 80/20. The U-shape suggests that task mixing at intermediate ratios is particularly harmful.

2. **20/80 is the strongest late-game niche**: Despite starting weakest (early mean 0.6673), the Fashion-dominant niche shows the strongest improvement trajectory (+0.048) and ends with the highest late-phase fitness (0.7153). It also wins the most per-step comparisons (41%). This suggests Fashion-MNIST may actually be _easier_ for these evolved sparse networks than MNIST, or that the diversity of Fashion images promotes better generalization.

3. **80/20 is the weakest niche**: Lowest mean (0.6818), lowest late-phase (0.6943), fewest step-wins (8%). The small amount of Fashion data (20%) may be just enough to confuse but not enough to learn from — worst of both worlds.

4. **No meaningful structural divergence**: All niches ended at ~842-845 connections and 807-810 nodes. The ecological pressure created by different data distributions didn't drive topological specialization — the genomes are evolving their weights via SGD to adapt, not their structure. This is a key insight: with SGD handling weight optimization, structural evolution may be too slow or too conservative to differentiate niches.

5. **High variance across all niches**: All niches show significant fitness oscillation (std 0.02-0.034). The rolling window of 1000 samples over 50 individuals creates noise. Individual variability dominates.

**Key insight**: The composite fitness metric (accuracy - energy) doesn't differentiate tasks. A network in the 20/80 niche gets credit for correct predictions on Fashion-MNIST the same as MNIST. We can't tell if the 20/80 niche's networks are actually learning Fashion categories vs just exploiting Fashion-MNIST being easier for sparse linear classifiers.

**Suggested improvements**:
1. Track per-dataset accuracy separately to measure actual multi-task capability
2. Evaluate each niche's best individual on both pure MNIST and pure Fashion test sets
3. Consider larger population per niche (50 may be too small for meaningful evolution)
4. Try a 0/100 niche (pure Fashion) as additional control
5. Consider whether the fitness function needs task-specific components
