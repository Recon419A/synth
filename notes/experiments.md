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

**Results** (partial — run terminated at step 87K of 600K niche phase):
- Warm-up stabilized at step 110,000 (gen 10), fitness ~0.71
- Initial connection count: ~785 (vs ~400 with 10 outputs)
- All niches performing similarly after 87K steps (0.63-0.73 range)
- Connection counts: 832-836 across all niches
- Node counts: 805-806 (minimal structural growth)

**Analysis**:
The pipeline works end-to-end. Warm-up fitness is lower than Exp 1 (0.71 vs 0.77) because of the expanded 20-output softmax. Niches haven't diverged meaningfully yet — likely need the full 600K steps. The fact that 20/80 performs as well as 100/0 early on is surprising and suggests Fashion-MNIST may be comparably easy for these networks, or that the shared low-level features (28x28 grayscale) transfer well.

**Next steps**:
- Run to completion (will take ~25 minutes in release mode)
- Add per-dataset accuracy tracking to measure specialization
- Consider whether convergence is too slow and if hyperparameters need adjustment
