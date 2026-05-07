# Group B Experiments

A separate research stream from the main NEAT/neuroevolution work.

**Hypothesis**: heterogeneous neuron *species* — nodes with non-scalar I/O signatures or specialized computational primitives — provide useful inductive biases that homogeneous ReLU/Sigmoid/Tanh networks lack.

**Strategy**: prove the inductive bias pays *before* building evolutionary machinery for typed species. The first species under investigation is the "patch matcher" (a learnable convolutional kernel as a single node).

## Stream layout

- `journal.md` — chronological observations, per-experiment narrative
- `experiments.md` — structured experiment records
- Binaries in `src/bin/` (one per experiment): `proto.rs`, etc.

## Run

```bash
cargo run --release --bin proto       # Experiment B1: prototype matcher
```

## Relationship to main stream

Group B does not share the genome / phenotype / population machinery with the main NEAT system. The stripped-down trainers exist to test ideas in isolation. If a Group B result is strong enough to justify the integration cost, the relevant primitive can be lifted into the main genome representation later.
