# Synth

An online-learning neuroevolution system. Evolves small neural network topologies using NEAT-style genetic algorithms while training connection weights via per-example stochastic gradient descent.

## Core Idea

Evolution handles the hard discrete optimization (what connects to what, which activation functions to use, how many hidden nodes), while gradient descent handles the easy continuous optimization (connection weights). A population of ~50 small networks all train on the same interleaved data stream. Periodic culling and breeding drives topological evolution. Catastrophic forgetting is used as evolutionary pressure — models that lose accuracy on earlier tasks when learning new ones get culled.

## Ecological Speciation

Instead of traditional NEAT speciation (grouping by genome similarity), synth uses **ecological niches**: sub-populations exposed to different data distributions. After an initial warm-up phase on MNIST, the population splits into niches with varying mix ratios of MNIST and Fashion-MNIST (e.g., 100/0, 80/20, 50/50, 20/80). Each niche evolves independently under its own data pressure, creating natural specialization without explicit genome distance metrics.

## Architecture

```
Genome (source of truth)
  ├── NodeGenes: id, kind (Input/Output/Hidden/Bias), activation (ReLU/Sigmoid/Tanh/Identity)
  └── ConnectionGenes: innovation number, from_node, to_node, weight, enabled
        ↓ compile (topological sort)
Network (disposable phenotype)
  ├── Forward pass: weighted sums through DAG, softmax on outputs
  └── Backward pass: cross-entropy loss, reverse topo order backprop, SGD weight update
        ↓ after training
write_weights_to_genome() → crossover/mutation → new Genome → new Network
```

**Fitness**: Rolling window of last 1000 predictions, weighted by half-cosine (recent results matter more). Composite score = weighted accuracy - energy penalty (active_connections * 1e-6).

**Evolution**: Tournament selection from survivors, bottom 30% culled each generation. Mutations: add connection, add node (split existing connection), perturb weights, toggle connection, change activation function. NEAT crossover aligns genes by innovation number.

## Running

```bash
# Download MNIST
mkdir -p data
# Place train-images-idx3-ubyte and train-labels-idx1-ubyte in data/
# Place fashion-train-images-idx3-ubyte and fashion-train-labels-idx1-ubyte in data/

cargo run --release
```

The system runs a two-phase training loop:
1. **Warm-up**: Single population trains on MNIST until fitness stabilizes (~110K steps)
2. **Niche split**: Population cloned into 4 niches with different MNIST/Fashion-MNIST mix ratios, each evolving independently

## Dependencies

- `rand 0.9` — random number generation
- `byteorder 1.5` — MNIST IDX binary format parsing

Everything else built from scratch. No tensor libraries — arbitrary DAG topologies don't map to regular matrix operations.

## Project Structure

```
src/
  main.rs              Entry point, two-phase training loop
  config.rs            All hyperparameters
  genome/              Genetic representation
    node.rs            Node genes, activation functions
    connection.rs      Connection genes with innovation numbers
    genome.rs          Genome struct, minimal topology constructor
    innovation.rs      Global innovation tracker (deduplicates per generation)
    mutation.rs        5 mutation operators
    crossover.rs       NEAT-style crossover
  network/             Compiled phenotype
    phenotype.rs       Topological sort, connection compilation
    forward.rs         Forward pass with softmax
    backward.rs        Backprop + SGD
  population/          Evolutionary dynamics
    individual.rs      Individual = Genome + Network + FitnessTracker
    population.rs      Population management, evolve()
    selection.rs       Tournament selection, culling
    niche.rs           Ecological niches (data distribution speciation)
  data/                Data loading
    mnist.rs           IDX binary format loader
    stream.rs          Ratio-based multi-dataset streaming
  fitness/             Fitness evaluation
    tracker.rs         Rolling window with half-cosine weighting
docs/                  Design documentation
notes/                 Research journal and experiment logs
```
