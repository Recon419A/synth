# Group C: Typed-Species Neuroevolution

A third research stream, lifting Group B's findings into the main NEAT system.

## Hypothesis

Group B established that the patch-matcher primitive is the only architectural detail that transferred cleanly across all four datasets (MNIST, KMNIST, EMNIST-balanced, Fashion-MNIST). Every other parameter — patch size, aspect ratio, spatial vs distributed placement, depth, training schedule — was task-conditional, with KMNIST in particular flipping signs on multiple axes.

The Group C hypothesis: **a NEAT system whose genome can encode patch-matcher nodes alongside scalar nodes, and whose mutations can vary patch geometry and placement, will outperform pure-scalar NEAT on the joint 4-way task and will discover per-niche patch parameters that match the task.**

## Strategy

1. **Baselines** — run fixed-architecture dense MLPs and the current scalar-only NEAT on the 4-way joint task (77 classes total: MNIST 10 + Fashion 10 + KMNIST 10 + EMNIST-balanced 47). This sets the floor.
2. **Design** — extend the genome so a node can be a patch matcher: K pixel indices + K weights + bias stored on the node, no incoming Connection genes. Outgoing connections normal.
3. **Implement** — touch every layer (`genome/node.rs`, phenotype compilation, forward/backward, mutation, crossover) without breaking the existing scalar-only path.
4. **Evolve** — see whether NEAT discovers good patches and whether different niches discover different patch parameters.

## Stream layout

- `README.md` — this file
- `journal.md` — chronological observations
- `experiments.md` — structured experiment records
- Binaries in `src/bin/group_c_*.rs`

## Relationship to other streams

Unlike Group B (which deliberately did not share the NEAT machinery), Group C *is* the integration. Code lives in the main library tree.
