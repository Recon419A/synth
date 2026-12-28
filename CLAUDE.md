# CLAUDE.md — Instructions for Claude Code

## Project Overview
Synth is an online-learning neuroevolution system written in Rust (edition 2024). It evolves small neural network topologies via NEAT-style genetic algorithms while training weights via per-example SGD. The key innovation is "ecological speciation" — sub-populations exposed to different data distributions rather than traditional genome-similarity speciation.

## Build & Run
```bash
cargo build --release
cargo run --release
```

## Tests, lint, fmt

```bash
cargo test --release --lib       # unit tests, a few seconds
cargo clippy --lib -- -D warnings # lib must be warning-free
cargo fmt --check                # all source under src/ must be formatted
```

CI (`.github/workflows/ci.yml`) runs all four on every push/PR. Lib + lib-tests
are the contract; research binaries in `src/bin/` are *not* gated for style
(they accumulate noise from being cloned across experiments) but the full
release build must succeed.

When adding behaviour to the lib, add or extend tests in the same file as
the change. See `src/genome/genome.rs` (sanitize), `src/genome/mutation.rs`
(warm-patch), `src/genome/crossover.rs`, `src/fitness/tracker.rs`,
`src/network/forward.rs` for existing test modules — they all use small
hand-built genomes (`skeleton`/`skeleton_with` helpers) plus seeded RNGs
to stay deterministic.

## Data
`./scripts/fetch_data.sh` downloads MNIST, Fashion-MNIST and KMNIST (train and
official test) into `data/`.

**Never quote accuracy on training images as a result.** Choose on validation
images, report on the official test set, over several seeds, next to a control.
`src/bin/lab.rs` is the template.

## Rust Edition 2024 / Rand 0.10 Notes
- `random()`, `random_range()` come from `rand::RngExt`; `rand::Rng` is the trait
  bound for `&mut impl Rng` parameters. Most files need both.
- `choose()` and `sample()` (formerly `choose_multiple()`) require
  `use rand::seq::IndexedRandom`; `shuffle()` requires `use rand::seq::SliceRandom`
- `rng.random::<f32>()` returns [0,1); for integers use `rng.random_range(0..n)`

## Key Design Invariants
- Genome is source of truth for topology. Network is rebuilt from Genome after every structural change.
- `write_weights_to_genome()` must be called before crossover/mutation so trained weights are preserved.
- In the compiled network, edges leaving inputs are grouped by source and all others by target. Zero pixels and inactive ReLUs are skipped, which is exact, not an approximation (`matches_naive_reference_with_zero_inputs`).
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
- `genome/rewire.rs` — drop weak edges, regrow new ones (random or gradient-guided), with or without layers
- `network/` — compiled phenotype (topo sort, forward pass with softmax, backward pass with CE+SGD)
- `population/` — evolutionary dynamics (individuals, selection, population, ecological niches)
- `data/` — MNIST/Fashion-MNIST loading, ratio-based data streaming
- `fitness/` — rolling window tracker with half-cosine weighting
