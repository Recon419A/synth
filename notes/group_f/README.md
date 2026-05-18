# Group F: Online vs Offline SGD

The fifth research stream. Tests the foundational positioning claim that Synth's distinguishing feature — online per-example SGD + evolutionary topology change — actually contributes something measurable. Groups A through E all assumed online SGD throughout; Group F ablates it.

## The question

Does training a fixed neural architecture via online per-example SGD outperform standard mini-batch SGD on the same architecture? If yes, by how much, and under what regime? If no, the "online learning" framing of the project is unnecessary and the system's positioning weakens.

## Strategy

1. **F1**: equal-LR-per-step ablation. Naive comparison; expected outcome is online wins on convergence per example because per-example update count is higher. Useful sanity check.
2. **F2**: linear-LR-scaling ablation. Scale `lr_batch = lr_online * B` so each batched update has the same total weight-change magnitude as B sequential online updates. Tests whether the online-vs-batch gap survives standard LR scaling — the canonical "is batching equivalent" experiment.
3. **F3 (conditional)**: if F2 shows online still has an edge, sweep architectures/datasets to characterize where it does and doesn't matter.
4. **F4 (conditional)**: if F2 shows online ≈ batch, test whether *evolution* still benefits from online updates even though weight learning doesn't.

## Setup

- Architecture: fixed seeded 784→128→10 MLP, sparse input layer (input_fraction=0.10), dense interlayer. ~11K connections. No evolution, no patches.
- Dataset: MNIST, 50K train / 10K test, lightly shuffled once.
- Budget: 500K examples (~10 epochs) per condition.
- Seeds: 3 per condition.
- Pure training comparison — no evolutionary machinery in the loop.

## Stream layout

- `README.md` — this file
- `journal.md` — chronological observations
- `experiments.md` — structured experiment records
- Binaries in `src/bin/group_f_*.rs`

## Relationship to prior streams

Group F isolates a single mechanism (online vs batched SGD) that Groups A-E held fixed. It tests an assumption rather than developing a feature. The result is directly relevant to how the project should describe itself: if online updates matter, "online learning" is a real claim; if not, the project's mechanism is "NEAT-style topology change with standard backprop training."
