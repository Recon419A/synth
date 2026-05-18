# Group G: Ecological Speciation and Neural Ecosystems

The sixth research stream. Follow-up to a question that has been hovering across all prior streams: **does evolutionary pressure from differing data distributions actually create speciation in the population, or are observed inter-niche differences just isolated-population drift?** And if speciation is real, can we build a "neural ecosystem" — a team of specialists that, given the right routing, outperforms any single generalist?

## The questions

1. **G1 — does mix-pressure cause speciation per se?** The clean control experiment that prior streams danced around. Conditions: (A) 5 niches with varied MNIST/Fashion mix ratios, (B) 5 niches all at the same 50/50 mix. Same starting population, same training budget, same evolution config. Measure cross-niche variance under each condition. If A's variance significantly exceeds B's, the apparent speciation is task-driven, not drift.

2. **G2 — what are the species?** Conditional on G1 positive. Cross-evaluation matrix (each niche's best on each task), patch coverage maps, weight statistics. Demonstrate that the species are genuinely specialized (best at their own task and worse at others).

3. **G3 — can we route?** Build the ecosystem: oracle routing (upper bound), confidence-based routing, ensemble averaging. Compare to single-niche-on-joint-data baseline. Does evolved specialization plus routing beat a single generalist?

## Background: what's been observed

Prior streams have *suggested* speciation without isolating it from drift:

- **Group A early experiments**: 5 niches at varied MNIST/Fashion mix ratios produced a 17-connection-spread structural divergence (out of ~870 connections). Modest but real. Migration collapsed the spread to 11. More mutation reduced divergence. Selection drives it, not mutation.
- **Group C C8**: 4 pure-task niches + 1 mixed niche produced visibly different patch geometries — MNIST→spatial (edge_frac 0.70), KMNIST→random (1.00), Fashion→random (1.00), EMNIST→spatial-anisotropic (0.86). Independently rediscovered Group B's per-task locality findings.
- **Group D / D3**: niches respond differently to a hidden layer — KMNIST +3.3pp, EMNIST −2.7pp.

None of these had a "same-data control" — 5 niches with identical task distributions, otherwise identical setup. So we don't know whether the differences in C8 are *task-driven* speciation or just amplified drift in 5 independent populations.

## Strategy

Each experiment isolates one question. Compute is cheap (12 minutes per battery on the i9), so the bottleneck is design and analysis.

## Stream layout

- `README.md` — this file
- `journal.md` — chronological observations
- `experiments.md` — structured experiment records
- Binaries in `src/bin/group_g_*.rs`

## Connection to prior streams

G1's positive finding (if it happens) is the foundation that Groups A-E all assumed but never directly tested. G3's routing question is a practical application of the speciation-is-real finding — and if successful, gives the project a defensible "neural ecosystem" story that goes beyond the disrupted "online learning" framing from Group F.
