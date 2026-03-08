# Research Journal

Chronological observations, decisions, and discoveries.

---

## 2024-03-08: Initial System Build (commit 13d79b0)

### Phase 1: Static sparse network on MNIST
- Built genome/network/data pipeline from scratch. 784 inputs + bias → 10 outputs.
- 5% initial_connection_fraction gives ~400 connections per network.
- Reached ~72% accuracy on MNIST — reasonable for a sparse linear classifier (full dense linear would get ~92%).
- Forward pass: topological sort → weighted sums → softmax. Backward: cross-entropy → reverse topo backprop → SGD.
- Half-cosine weighted fitness over rolling window of 1000 samples.

### Phase 2-4: Evolution + Population
- First evolutionary run showed **three major problems**:
  1. **Survivor fitness wipe**: evolve() was rebuilding all individuals from genomes, resetting fitness trackers even for survivors. Fixed by moving survivors intact.
  2. **Over-aggressive weight mutation**: mutate_weights() was perturbing ALL ~400 connections when triggered. At stddev=0.1 this was an L2 perturbation of ~2.0 per mutation event — enough to destroy SGD-learned weights. Fixed by adding `per_weight_perturb_prob = 0.10` so only ~40 weights get perturbed.
  3. **No hidden nodes**: population converging to uniform topology. Fixed by increasing structural mutation rates (add_node 3%→10%, add_connection 5%→15%) and evolve_interval (5000→10000).
- After fixes: hidden nodes appearing (796-798 nodes), peak fitness ~0.77, healthy population dynamics.

### Key insight: SGD and evolution conflict on weights
Weight mutation is almost always harmful in this system because SGD has already optimized the weights. The per_weight_perturb_prob fix was critical — it means weight mutation now acts as a mild regularizer (perturbing ~10% of weights) rather than a catastrophic reset. The real value of mutation is in structural changes (new connections, new nodes, activation function changes).

---

## 2024-03-08: Ecological Speciation (this session)

### Expanding to 20 outputs
- Changed from 10 to 20 output nodes to support both MNIST (labels 0-9) and Fashion-MNIST (labels 10-19).
- Initial connection count jumped from ~400 to ~785 (2x outputs = 2x connections from each input/bias to outputs).
- Softmax over 20 outputs during MNIST-only warm-up: the 10 Fashion outputs are essentially random noise. Softmax naturally suppresses them as the MNIST outputs learn to produce higher logits.

### DataStream refactoring
- Replaced shuffle-all-and-iterate approach with ratio-based weighted random sampling.
- Datasets shared via `Rc<Vec<Dataset>>` so 4 niches don't quadruple the ~94MB memory footprint.
- Label offset mechanism: Fashion-MNIST labels (0-9 in raw data) get +10 offset to map to output nodes 10-19.

### Warm-up phase observations
- Stabilization detection: best fitness delta < 0.01 for 3 consecutive evolve intervals.
- Warm-up stabilized at step 110,000 (generation 10), fitness ~0.71.
- This is lower than the previous 10-output run (~0.77). Expected: with 20 outputs the softmax denominator is larger, diluting probability mass. The network must learn to suppress 10 irrelevant outputs.

### Early niche behavior (first ~87K steps after split)
- All 4 niches started from the same MNIST-trained population (fitness trackers reset).
- Early fitness across niches (sampled at various points):
  - 100/0 (pure MNIST): 0.66-0.73
  - 80/20: 0.63-0.69
  - 50/50: 0.64-0.72
  - 20/80: 0.67-0.73
- The 20/80 niche (mostly Fashion) performs comparably to 100/0 (pure MNIST). Two possible explanations:
  1. Fashion-MNIST may be slightly easier for these sparse linear-ish networks
  2. The MNIST-pretrained weights provide a useful initialization even for Fashion tasks (both are 28x28 grayscale images with similar low-level features)
- Connection counts are ~832-836 across all niches, up from warm-up's ~785. Structural mutations adding connections steadily.
- Node counts barely changed (805-806). Node addition mutations are rarer (10% prob) and many may get culled.
- **No clear divergence yet** — all niches performing similarly. Need longer runs to see if ecological pressure creates measurable specialization.

### Open questions
1. Will niches actually diverge in topology, or just in weights?
2. Is 50/50 the hardest niche? It has to maintain two tasks simultaneously.
3. Would cross-niche migration help or hurt specialization?
4. Should we track per-dataset accuracy separately to measure multi-task capability?
