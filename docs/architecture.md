# Architecture

## System Overview

Synth is a hybrid neuroevolution + online learning system. The fundamental insight: topology optimization is a hard discrete problem best solved by evolution, while weight optimization is an easy continuous problem best solved by gradient descent. By combining both, we get the exploration benefits of evolutionary search with the exploitation efficiency of SGD.

## Data Flow

```
[MNIST] [Fashion-MNIST]
    \       /
     DataStream (ratio-based sampling, label offsets)
         |
    [Example: input + label]
         |
    Individual.train_on_example()
         |
    ┌────┴────┐
    │ Network │
    │ forward │ → softmax probabilities → prediction → correct?
    │backward │ → cross-entropy loss → reverse topo backprop → SGD
    └────┬────┘
         |
    FitnessTracker.record(correct)
         |
    [every evolve_interval steps]
         |
    write_weights_to_genome()
    cull bottom 30%
    tournament select parents from survivors
    crossover + mutate → new genomes
    compile new Networks
```

## Genome ↔ Network Lifecycle

The Genome is the persistent, evolvable representation. The Network is a disposable, compiled form optimized for fast forward/backward passes.

1. **Genome created** (via `new_minimal()` or crossover+mutation)
2. **Network compiled** from Genome via `Network::from_genome()`:
   - Topological sort (Kahn's algorithm)
   - Partition into inputs/bias → hidden → outputs
   - Compile connections with precomputed ranges per destination node
3. **Training**: Network runs forward/backward passes, modifying its own weight array
4. **Before evolution**: `write_weights_to_genome()` copies trained weights back
5. **Evolution**: Crossover and mutation operate on Genomes
6. **Goto 2** for offspring

Survivors keep their Network and FitnessTracker intact across generations. Only offspring get fresh Networks.

## Innovation Numbers

NEAT's key insight: structural mutations are tracked globally so that crossover can align matching genes. When a connection from node A to node B is created, it gets an innovation number. If the same A→B connection is created independently in another genome during the same generation, it gets the same innovation number.

The InnovationTracker maintains:
- A per-generation cache of (from, to) → innovation number
- A global counter for new innovations
- A per-split cache of old_innovation → new_node_id (for add_node mutations)

## Ecological Speciation

Traditional NEAT uses genome distance (excess genes, disjoint genes, weight differences) to group organisms into species. Synth replaces this with **ecological niches**: each niche is a sub-population that sees a different data distribution.

After warm-up on a single dataset, the population is cloned into N niches. Each niche gets its own DataStream with different dataset mix ratios. Evolution proceeds independently within each niche. This creates natural specialization pressure without any explicit genome comparison.

## Fitness Function

Half-cosine weighted rolling window over last 1000 predictions:
- Weight function: `w(t) = (1 - cos(π * t)) / 2` where t ∈ [0, 1]
- At t=0 (oldest): weight ≈ 0 (negligible)
- At t=1 (newest): weight = 1 (full)
- Smooth ramp — no hard cutoff artifacts

Composite: `fitness = weighted_accuracy - active_connections * 1e-6`

The energy penalty creates mild pressure toward smaller networks (1% penalty at 10K connections).
