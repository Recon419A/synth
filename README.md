# Synth

> **Finished, December 2026.** [How it ended](https://recon419a.github.io/synth/closing) covers what held up and what didn't. [Try the demo](https://recon419a.github.io/synth/free-form/).

An online-learning neuroevolution system that evolves neural network topologies using NEAT-style genetic algorithms while training connection weights via per-example stochastic gradient descent. 14 experiments, from 78% to 96% training-set accuracy on MNIST, all designed and run by Claude Code.

**[Read the full write-up](https://recon419a.github.io/synth/)** — how the research worked, what we found, and how a plain lab notebook carried the research from session to session.

## Highlights

- **95.87% training-set accuracy on MNIST** (measured on the 60,000 images it trained on) with 2,943 connections (11.4% of a dense equivalent). A rerun with the same settings scored **94.64% on the 10,000-image test set**
- **14 experiments** autonomously designed, run, and analyzed by Claude Code
- **The notebook method**: a `journal.md` + `experiments.md` was the only memory carried between LLM sessions in this project. We didn't compare it with retrieval (RAG), a vector database, or no notebook at all, so this is an observation from one project
- **Architecture >> hyperparameters**: one structural change (+18pp) outweighed 12 experiments of tuning (+8pp combined)

## Running

```bash
./scripts/fetch_data.sh          # MNIST, Fashion-MNIST, KMNIST into data/
cargo run --release              # the original neuroevolution run

# Same training loop, also scored on the test set
cargo run --release --bin stream_a_test_eval 128,64

# Group H: held-out comparisons at equal parameter counts
cargo run --release --bin lab -- frontier 60000 1    # quick look, under a minute
cargo run --release --bin lab -- frontier 600000 5   # the published version
```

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

Networks start with a seeded hidden layer (784→32→10, sparse input→hidden connections with ReLU) and evolve from there. Evolution adds connections, removes connections, splits connections through new hidden nodes, and changes activation functions. SGD trains the weights. The population is culled and bred every 10,000 training steps.

## Project Structure

```
src/
  main.rs              Entry point, training loop
  config.rs            All hyperparameters
  genome/              Genetic representation
    genome.rs          Genome struct, seeded topology constructor
    mutation.rs        6 mutation operators (add/remove connection, add node, etc.)
    crossover.rs       NEAT-style crossover
    innovation.rs      Global innovation tracker
  network/             Compiled phenotype
    phenotype.rs       Topological sort, connection compilation
    forward.rs         Forward pass with softmax
    backward.rs        Backprop + SGD
  population/          Evolutionary dynamics
    population.rs      Population management, evolve()
    selection.rs       Tournament selection, culling
    niche.rs           Ecological niches (data distribution speciation)
  data/                MNIST loading, ratio-based data streaming
  fitness/             Rolling window accuracy with half-cosine weighting
notes/                 Research journal and experiment logs
docs/                  GitHub Pages site
```

## Dependencies

- `rand 0.10` — random number generation
- `rayon 1.12` — parallel training

Everything else built from scratch. No tensor libraries — arbitrary DAG topologies don't map to regular matrix operations.
