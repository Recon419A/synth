# Design Decisions

Key technical choices and their rationale.

## No Tensor Library
Arbitrary DAG topologies don't map to regular matrix operations. Each network has a unique topology determined by evolution, so we can't batch connections into weight matrices. Instead, connections are compiled into a flat array sorted by destination node, with precomputed ranges for efficient iteration.

## f32 Everywhere
Networks are small (hundreds to low thousands of parameters). f32 gives plenty of precision and halves memory vs f64. Cache efficiency matters more than numerical precision at this scale.

## Genome as Source of Truth
The Network (compiled phenotype) is always derived from the Genome. After structural mutations or crossover, the old Network is discarded and a new one is compiled. This avoids the complexity of incremental Network updates when topology changes.

Weight training happens in the Network's weight array (for speed), but `write_weights_to_genome()` copies them back before evolution so crossover operates on trained weights.

## Innovation Numbers for Crossover
NEAT's core contribution: structural mutations are globally tracked so matching genes can be identified during crossover. This lets us combine topologies from different parents meaningfully — matching genes are randomly inherited, disjoint/excess genes come from the fitter parent.

The InnovationTracker deduplicates within a generation (same structural mutation in different genomes gets the same innovation number) but not across generations.

## Half-Cosine Fitness Weighting
A smooth weighting function that:
- Gives near-zero weight to the oldest samples in the window
- Ramps smoothly to full weight for the newest samples
- Has no hard cutoff (unlike e.g., exponential moving average with a floor)

This balances responsiveness to recent performance with stability from a large sample window.

## Ecological Speciation over Genome Distance
Traditional NEAT speciation protects novel topologies from being outcompeted before they can learn. In synth, SGD trains weights fast enough that novel topologies can compete immediately (they're only structurally different, not randomly weighted). So instead of speciation-for-protection, we use speciation-for-ecological-diversity: different niches see different data distributions, creating natural pressure toward specialization.

## Per-Weight Perturbation Probability
The original design perturbed ALL weights when weight mutation fired. This was catastrophic because SGD had already optimized them — a random perturbation to 400 weights at stddev=0.1 has L2 norm ~2.0, enough to destroy learned representations. The fix: only perturb ~10% of weights per mutation event, making weight mutation a mild regularizer rather than a reset.

## Single-Threaded Design
50 individuals × 800 connections = 40K total parameters. Forward + backward pass per individual is ~microseconds. The entire population trains on one example in well under a millisecond. There's no performance justification for parallelism at this scale — the complexity cost of thread safety (especially for the shared InnovationTracker) isn't worth it.
