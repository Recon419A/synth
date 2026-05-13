# Group C — Patch-Matcher Node Integration Design

Working design for lifting Group B's patch-matcher primitive into the main NEAT genome/network. Subject to revision as implementation surfaces problems.

## 1. What a patch-matcher node is

A single node whose **fan-in is not via Connection genes**. Instead, the node owns:

- `K` pixel indices into the *input* layer (subset of `0..input_count`).
- `K` learnable weights, one per index.
- A learnable bias.
- An activation (default ReLU).

The node's pre-activation is `bias + Σ_k weights[k] * input[indices[k]]`. Post-activation runs through the node's activation function. Outgoing connections from the patch node into the rest of the network use ordinary `ConnectionGene`s — no change there.

This matches the Group B prototype: indices and weights are per-patch, weights are SGD-trained, indices change only via mutation.

## 2. Genome representation

Two options were considered:

- **A.** Add a variant to `NodeKind`: `NodeKind::PatchMatcher`, with patch parameters stored on a sibling field on `NodeGene`.
- **B.** Replace `NodeKind` with a tagged body: `NodeBody::Scalar(Activation) | NodeBody::PatchMatcher(PatchParams)`.

Going with **A**. `NodeKind` stays a simple enum used for topology classification (input vs hidden vs output); patch parameters live in a new `Option<PatchParams>` slot on `NodeGene`. Reasons:

- Minimal disruption to existing matching/filtering by `NodeKind`.
- `NodeKind::Input | NodeKind::Output | NodeKind::Hidden | NodeKind::Bias` continues to drive topo sort, output-layer selection, etc.
- Patch nodes are a *subtype* of `NodeKind::Hidden` — they live in the hidden layer of the topo sort. The `patch` slot says "this hidden node computes its pre-activation differently."

```rust
pub struct PatchParams {
    pub indices: Vec<u32>,   // pixel indices into the input layer
    pub weights: Vec<f32>,   // K learnable weights
    pub bias: f32,
}

pub struct NodeGene {
    pub id: u32,
    pub kind: NodeKind,
    pub activation: Activation,
    pub patch: Option<PatchParams>, // Some => fan-in by index, not by Connection
}
```

Invariant: if `patch.is_some()`, then `kind == NodeKind::Hidden` and **no `ConnectionGene` has `to_node == this.id`**. The patch's fan-in is exclusively through its `indices`.

## 3. Innovation tracking

Matching nodes across genomes is already done by node `id`. Patch nodes get IDs from the same `InnovationTracker` (so they're disjoint from existing hidden node IDs). We add a new lookup so that "patch matcher inserted feeding output `o` of generation `g`" gets a stable ID within a generation — analogous to `get_node_id_for_split`.

```rust
pub fn get_patch_node_id(&mut self, target_node: u32) -> u32 { ... }
```

Keyed by target node id; in the same generation, two mutations adding a patch matcher with `target_node = T` will produce the same patch node id. This is the same convention NEAT uses for `add_node`-via-split.

## 4. Phenotype compilation

Network gets a parallel structure for patch fan-in. Concretely:

```rust
pub struct PatchTopo {
    /// For each patch node (by topo index), packed (input_topo_idx, weight) pairs.
    pub entries: Vec<PatchEntry>,
    /// For each patch node, range [start, end) into `entries`.
    pub ranges: Vec<(u32, u32)>,
    /// Topo indices of patch nodes, ascending. Forward iterates this.
    pub node_indices: Vec<u32>,
    /// Per-patch-node bias.
    pub biases: Vec<f32>,
    /// Per-patch-node gradient w.r.t. bias (scratch).
    pub bias_grads: Vec<f32>,
    /// Cold-path: maps each entry back to (genome_node_idx, k) for write-back.
    pub entry_genome: Vec<(u32, u32)>,
}

#[repr(C)]
pub struct PatchEntry {
    pub input_topo_idx: u32,
    pub weight: f32,
}
```

This deliberately mirrors `HotConnection` + `conn_ranges`: 8-byte packed entries, sorted by patch-node, weight inline.

The `PatchTopo` lives next to `connections`/`conn_ranges` on `Network`. Non-patch nodes use the existing connection machinery; patch nodes use this. **There is no per-step branch on `NodeKind` in the inner loop** — the forward pass runs two separate passes over the *small set* of patch nodes (a few dozen tops) plus the original loop over all connections.

### Forward pass shape

```text
1. Initialize input + bias activations (unchanged).
2. For each topo idx in input_bias_count..node_count, in order:
     if it's a patch node (look up in patch_topo):
       sum = patch_bias + Σ entries[i].weight * post_act[entries[i].input_topo_idx]
     else:
       sum = Σ conn[i].weight * post_act[conn[i].from_idx]   (existing loop)
     post_act[topo_idx] = activation.apply(sum)
3. Softmax over outputs (unchanged).
```

The "is it a patch node" check is one bit per topo index. Cleanest implementation: have `Network` carry a `Vec<bool>` (or `Vec<u8>`) `is_patch_node` indexed by topo position, and dispatch.

Optimization for later: since patches must come *before* their consumers and only consume inputs, they form a contiguous initial slab of hidden topo positions. Forward becomes: input slab → patch slab (one loop) → connection slab (existing loop). No per-node branch. Defer until correctness is settled.

### Backward pass shape

Patch-node delta is computed the same way as any hidden node:
- `delta_n = grad_n * activation_derivative(pre_n, post_n)`

Updates:
- `bias_grad += delta_n`, then `bias -= lr * delta_n`.
- For each patch entry `(input_idx, weight)`: `weight -= lr * delta_n * post_act[input_idx]`. We do **not** propagate gradient back into input activations (they're inputs — there's nothing to update upstream).

This is symmetric with the connection backward: connection updates `delta * post_act[from]` and propagates `delta * weight` back to `from`. The patch backward updates `delta * post_act[input_idx]` and **does not** propagate (inputs have no gradient consumer).

Order matters: patch deltas need to be computed in the same reverse-topo pass as connection deltas, because a patch node's outgoing *Connection* genes contribute to its `grad_n` exactly the same way scalar hidden nodes do.

## 5. Mutations

Five new mutation operators, each behind a probability gate in `MutationConfig`:

1. **`add_patch_matcher`** — pick a non-input target node `T` (hidden or output). Construct a patch with random indices, He-init weights, zero bias. Add a connection from the new patch node to `T` with random weight. Innovation: `get_patch_node_id(T)`. *Analog of `add_node`.*

2. **`mutate_patch_indices`** — for each index in each patch (independently, with `per_index_swap_prob`), replace with a uniformly random unused pixel index. Patch geometry erodes over time; this is the Group B "indexed" placement style learned by mutation.

3. **`mutate_patch_geometry`** — with some probability, add or remove an index from a patch (K ± 1), reinitializing the weight for added indices.

4. **`mutate_patch_weights`** — Gaussian perturbation of patch weights (mirrors `mutate_weights` for connections, including reset prob and per-weight gate).

5. **`remove_patch_matcher`** — pruning analog of `remove_connection` applied to patch-target Connection genes. Patch node remains in the genome but is dead; it'll be garbage-collected on crossover when no Connection gene references it as a `from_node`.

Mutation operators must respect the invariant from §2: never give a patch node an incoming Connection gene.

## 6. Crossover

`crossover.rs` walks ConnectionGene innovations in lockstep. Patch params live on nodes, not connections. We need a small extension:

When the child collects its nodes (currently: nodes from fitter parent + needed-from-other parent), for each child node that is a patch node and exists in *both* parents, pick the patch params (indices, weights, bias) from either parent with 50/50 chance. When the patch node exists in only one parent, copy from that parent — same as the existing "missing hidden nodes from parent_b" logic.

## 7. Seeded genomes

A new constructor `Genome::new_seeded_with_patches(input_count, output_count, n_patches, patch_size_init, output_layer_size, ...)`:

- Inputs + bias as usual.
- `n_patches` patch nodes with random initial 5×5 spatial indices (top-left uniform in `[0, 28-5]^2`, indices computed from the 5×5 box).
- (Optional) one downstream hidden layer of size `output_layer_size`, dense from patches.
- Output layer, dense from hidden.

This gives the evolutionary system a non-trivial starting point, matching the Group B "320 patches → linear classifier" recipe but as a genome the system can mutate.

## 8. Open questions

- **K mutation policy.** How aggressively should `mutate_patch_geometry` change `K`? Group B's `proto_patches_size.rs` swept K and Group C should probably let evolution find the right K rather than dictating. Suggested: very rare (≤5%) per generation; lets selection rather than mutation drive K.
- **Spatial bias on initial indices.** Initialize as 5×5 contiguous (favoring locality) or fully random? Per Group B's KMNIST result, the *right* initial bias is task-dependent. Defer: initialize both styles in different niches and let evolution decide.
- **Trained weights write-back at crossover.** Same problem as the existing system: `Network::write_weights_to_genome` exists for connection weights. Add `write_patch_weights_to_genome` for patch weights and bias.

## 9. Implementation order

1. Extend `NodeGene` with `Option<PatchParams>`; default `None` everywhere existing code constructs nodes. Should be no behavior change.
2. Extend `Network` with `PatchTopo`; phenotype compilation populates it from genome's patch nodes. With zero patch nodes, behavior is byte-identical.
3. Implement patch forward/backward inside the existing forward/backward functions (branch on `is_patch_node[i]`).
4. Add `write_patch_weights_to_genome` and call it alongside the existing write-back.
5. Add `Genome::new_seeded_with_patches`. Build a unit-test binary that constructs a genome with 16 patches and trains it. Expected: matches Group B's `proto_patches.rs` numbers on MNIST.
6. Add mutations gated to zero probability initially. Verify behavior unchanged on a long run.
7. Turn mutation probabilities up to small values; observe evolution.
8. Crossover patch-node handling. Pop run.
9. First Group C experiment: 4-way joint task with patch-seeded population vs scalar-seeded baseline.

Steps 1-4 are mechanical and can ship in one commit. Step 5 is the first real "does this work end-to-end" check. Steps 6-9 are the actual research.
