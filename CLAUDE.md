# CLAUDE.md — Instructions for Claude Code

## Project Overview
Synth is an online-learning neuroevolution system written in Rust (edition 2024). It evolves small neural network topologies via NEAT-style genetic algorithms while training weights via per-example SGD. The key innovation is "ecological speciation" — sub-populations exposed to different data distributions rather than traditional genome-similarity speciation.

## Build & Run
```bash
cargo build --release
cargo run --release
```
No tests yet. Validation is done by running and observing output behavior.

## Rust Edition 2024 / Rand 0.9 Notes
- `choose()`, `choose_multiple()` require `use rand::seq::IndexedRandom` (NOT `SliceRandom`)
- `shuffle()` still uses `use rand::seq::SliceRandom`
- `rng.random::<usize>()` does NOT work — use `rng.random_range(0..n)`
- `rng.random::<f32>()` works fine (returns [0,1))
- Method names: `random()` not `gen()`, `random_range()` not `gen_range()`

## Key Design Invariants
- Genome is source of truth for topology. Network is rebuilt from Genome after every structural change.
- `write_weights_to_genome()` must be called before crossover/mutation so trained weights are preserved.
- Connections are sorted by innovation number in the genome (required for O(n+m) crossover).
- Output nodes use Identity activation — softmax is applied collectively in forward pass.
- Datasets shared via `Arc<Vec<Dataset>>` for thread-safe sharing across rayon parallel iterators.

## Research Notes
This is a research project. When running experiments or observing behaviors, ALWAYS record observations in `notes/journal.md` (chronological entries) and structured experiment records in `notes/experiments.md`. Include:
- What was tried and why
- What worked and what didn't
- Observed behaviors (expected and surprising)
- Commit hashes associated with experiments
- Quantitative results (fitness values, convergence rates, etc.)

## Architecture Quick Reference
- `genome/` — genetic representation (nodes, connections, innovation tracking, mutation, crossover)
- `network/` — compiled phenotype (topo sort, forward pass with softmax, backward pass with CE+SGD)
- `population/` — evolutionary dynamics (individuals, selection, population, ecological niches)
- `data/` — MNIST/Fashion-MNIST loading, ratio-based data streaming
- `fitness/` — rolling window tracker with half-cosine weighting
