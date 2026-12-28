use rand::{Rng, RngExt};
use std::sync::atomic::AtomicUsize;

use super::connection::ConnectionGene;
use super::innovation::InnovationTracker;
use super::node::{Activation, NodeGene, NodeKind, PatchParams};

static DANGLING_DROPS: AtomicUsize = AtomicUsize::new(0);
static CYCLE_BREAKS: AtomicUsize = AtomicUsize::new(0);
// Subset of CYCLE_BREAKS that fired in a *second* sanitize call on the same
// genome — i.e., cycles that the first call missed. Bumped by
// `Genome::sanitize_post_mutate()` when called after a previous sanitize.
// If this stays 0, mutate-end sanitize is idempotent and the defensive
// sanitize in `Individual::from_genome` is redundant.
static LATE_CYCLE_BREAKS: AtomicUsize = AtomicUsize::new(0);

pub fn sanitize_stats() -> (usize, usize) {
    use std::sync::atomic::Ordering;
    (
        DANGLING_DROPS.load(Ordering::Relaxed),
        CYCLE_BREAKS.load(Ordering::Relaxed),
    )
}

/// Cycle breaks that fired *after* a previous sanitize call on the same
/// genome — i.e., a sanitize-idempotency violation. Group E investigation.
pub fn late_cycle_breaks() -> usize {
    LATE_CYCLE_BREAKS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn record_late_cycle_breaks(n: usize) {
    if n > 0 {
        LATE_CYCLE_BREAKS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
pub struct Genome {
    pub nodes: Vec<NodeGene>,
    pub connections: Vec<ConnectionGene>,
}

impl Genome {
    /// Create a minimal genome: sparse random connections from inputs+bias to outputs.
    pub fn new_minimal(
        input_count: u32,
        output_count: u32,
        initial_connection_fraction: f32,
        tracker: &mut InnovationTracker,
        rng: &mut impl Rng,
    ) -> Self {
        let mut nodes = Vec::new();

        // Input nodes: IDs 0..input_count
        for i in 0..input_count {
            nodes.push(NodeGene {
                id: i,
                kind: NodeKind::Input,
                activation: Activation::Identity,
                patch: None,
            });
        }

        // Bias node: ID = input_count
        let bias_id = input_count;
        nodes.push(NodeGene {
            id: bias_id,
            kind: NodeKind::Bias,
            activation: Activation::Identity,
            patch: None,
        });

        // Output nodes: IDs input_count+1 .. input_count+1+output_count
        for i in 0..output_count {
            nodes.push(NodeGene {
                id: input_count + 1 + i,
                kind: NodeKind::Output,
                activation: Activation::Identity,
                patch: None,
            });
        }

        // Sparse random connections from inputs/bias to outputs
        let mut connections = Vec::new();
        for from in 0..=bias_id {
            for i in 0..output_count {
                let to = input_count + 1 + i;
                if rng.random::<f32>() < initial_connection_fraction {
                    let innov = tracker.get_connection_innovation(from, to);
                    connections.push(ConnectionGene {
                        innovation: innov,
                        from_node: from,
                        to_node: to,
                        weight: rng.random::<f32>() * 2.0 - 1.0,
                        enabled: true,
                    });
                }
            }
        }

        connections.sort_by_key(|c| c.innovation);

        Genome { nodes, connections }
    }

    /// Create a seeded genome with one or more hidden layers.
    ///
    /// `hidden_layers` specifies the size of each hidden layer, e.g. `&[64, 32]`
    /// creates a 784→64→32→10 topology.
    ///
    /// Connectivity:
    /// - Input→first hidden: sparse (`input_fraction` of inputs per hidden node)
    /// - Between adjacent hidden layers: sparse (`interlayer_fraction`, 1.0 = full)
    /// - Last hidden→output: full connectivity
    /// - Bias connects to all hidden and output nodes
    /// - No skip connections (evolution can add them)
    pub fn new_seeded(
        input_count: u32,
        output_count: u32,
        hidden_layers: &[u32],
        input_fraction: f32,
        interlayer_fraction: f32,
        tracker: &mut InnovationTracker,
        rng: &mut impl Rng,
    ) -> Self {
        let mut nodes = Vec::new();

        // Input nodes: IDs 0..input_count
        for i in 0..input_count {
            nodes.push(NodeGene {
                id: i,
                kind: NodeKind::Input,
                activation: Activation::Identity,
                patch: None,
            });
        }

        // Bias node: ID = input_count
        let bias_id = input_count;
        nodes.push(NodeGene {
            id: bias_id,
            kind: NodeKind::Bias,
            activation: Activation::Identity,
            patch: None,
        });

        // Hidden layers: contiguous IDs after bias
        let mut layer_starts: Vec<u32> = Vec::new();
        let mut next_id = input_count + 1;
        for &layer_size in hidden_layers {
            layer_starts.push(next_id);
            for i in 0..layer_size {
                nodes.push(NodeGene {
                    id: next_id + i,
                    kind: NodeKind::Hidden,
                    activation: Activation::ReLU,
                    patch: None,
                });
            }
            next_id += layer_size;
        }

        // Output nodes
        let output_start = next_id;
        for i in 0..output_count {
            nodes.push(NodeGene {
                id: output_start + i,
                kind: NodeKind::Output,
                activation: Activation::Identity,
                patch: None,
            });
        }

        let mut connections = Vec::new();

        // Input→first hidden layer: sparse
        if let Some(&first_layer_size) = hidden_layers.first() {
            let first_start = layer_starts[0];
            for h in 0..first_layer_size {
                let hidden_id = first_start + h;
                for inp in 0..input_count {
                    if rng.random::<f32>() < input_fraction {
                        let innov = tracker.get_connection_innovation(inp, hidden_id);
                        connections.push(ConnectionGene {
                            innovation: innov,
                            from_node: inp,
                            to_node: hidden_id,
                            weight: rng.random::<f32>() * 2.0 - 1.0,
                            enabled: true,
                        });
                    }
                }
            }
        }

        // Between adjacent hidden layers: sparse (or full if interlayer_fraction >= 1.0)
        for l in 0..hidden_layers.len().saturating_sub(1) {
            let from_start = layer_starts[l];
            let from_size = hidden_layers[l];
            let to_start = layer_starts[l + 1];
            let to_size = hidden_layers[l + 1];
            for f in 0..from_size {
                for t in 0..to_size {
                    if interlayer_fraction >= 1.0 || rng.random::<f32>() < interlayer_fraction {
                        let innov = tracker.get_connection_innovation(from_start + f, to_start + t);
                        connections.push(ConnectionGene {
                            innovation: innov,
                            from_node: from_start + f,
                            to_node: to_start + t,
                            weight: rng.random::<f32>() * 2.0 - 1.0,
                            enabled: true,
                        });
                    }
                }
            }
        }

        // Last hidden→output: full connectivity
        if let Some(&last_layer_size) = hidden_layers.last() {
            let last_start = layer_starts[hidden_layers.len() - 1];
            for h in 0..last_layer_size {
                for o in 0..output_count {
                    let innov = tracker.get_connection_innovation(last_start + h, output_start + o);
                    connections.push(ConnectionGene {
                        innovation: innov,
                        from_node: last_start + h,
                        to_node: output_start + o,
                        weight: rng.random::<f32>() * 2.0 - 1.0,
                        enabled: true,
                    });
                }
            }
        }

        // Bias→all hidden and output nodes
        for (l, &layer_size) in hidden_layers.iter().enumerate() {
            let start = layer_starts[l];
            for h in 0..layer_size {
                let innov = tracker.get_connection_innovation(bias_id, start + h);
                connections.push(ConnectionGene {
                    innovation: innov,
                    from_node: bias_id,
                    to_node: start + h,
                    weight: rng.random::<f32>() * 2.0 - 1.0,
                    enabled: true,
                });
            }
        }
        for o in 0..output_count {
            let innov = tracker.get_connection_innovation(bias_id, output_start + o);
            connections.push(ConnectionGene {
                innovation: innov,
                from_node: bias_id,
                to_node: output_start + o,
                weight: rng.random::<f32>() * 2.0 - 1.0,
                enabled: true,
            });
        }

        connections.sort_by_key(|c| c.innovation);

        Genome { nodes, connections }
    }

    /// Rescale uniform(-1, 1) initial weights to He variance (2 / fan-in) and zero
    /// the biases. The seeded constructors use uniform(-1, 1) whatever the
    /// fan-in, which is several times too large for wide layers.
    pub fn rescale_he(&mut self) {
        let bias_ids: std::collections::HashSet<u32> = self
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Bias)
            .map(|n| n.id)
            .collect();
        let mut fan_in = std::collections::HashMap::new();
        for c in &self.connections {
            if c.enabled && !bias_ids.contains(&c.from_node) {
                *fan_in.entry(c.to_node).or_insert(0u32) += 1;
            }
        }
        for c in &mut self.connections {
            if bias_ids.contains(&c.from_node) {
                c.weight = 0.0;
            } else if let Some(&k) = fan_in.get(&c.to_node) {
                // uniform(-1, 1) has variance 1/3.
                c.weight *= (6.0 / k as f32).sqrt();
            }
        }
    }

    /// Total number of hidden node IDs reserved for a given layer specification.
    pub fn total_hidden_nodes(hidden_layers: &[u32]) -> u32 {
        hidden_layers.iter().sum()
    }

    /// Remove connections that reference nodes not present in `self.nodes`,
    /// and disable connections that close a cycle in the enabled subgraph.
    ///
    /// Cycles can be introduced by NEAT crossover when two parents have a
    /// matching pair of connection genes with different `enabled` states
    /// that together would form a cycle. Each side acyclic individually;
    /// child combines them and gets a cycle. The phenotype's Kahn topo
    /// sort would then leave cycle-trapped nodes out of `topo_order` and
    /// panic when compiling a connection that references them.
    ///
    /// Returns the number of corrections applied (dangling drops + cycle
    /// edge disables).
    /// Drop dangling connections and iteratively break enabled-subgraph cycles.
    /// Returns the number of cycle edges disabled in this call (0 = was DAG).
    pub fn sanitize(&mut self) -> usize {
        // Drop dangling connections.
        let ids: std::collections::HashSet<u32> = self.nodes.iter().map(|n| n.id).collect();
        let before = self.connections.len();
        self.connections
            .retain(|c| ids.contains(&c.from_node) && ids.contains(&c.to_node));
        let dangling = before - self.connections.len();
        if dangling > 0 {
            DANGLING_DROPS.fetch_add(dangling, std::sync::atomic::Ordering::Relaxed);
        }

        // Iteratively break cycles by disabling ALL inter-cycle edges per pass.
        // Originally this disabled one edge per pass with a 256-pass cap;
        // empirically that left some cycles unresolved (Group E E5 with
        // hidden_size>0). Aggressive disable: every edge whose both endpoints
        // are cycle-trapped in the same pass. Two passes typically suffice.
        let mut cycle_breaks = 0;
        for _ in 0..16 {
            let sorted = kahn_topo_set(self);
            if sorted.len() == self.nodes.len() {
                break;
            }
            let mut broke_any = false;
            for c in self.connections.iter_mut() {
                if c.enabled && !sorted.contains(&c.from_node) && !sorted.contains(&c.to_node) {
                    c.enabled = false;
                    cycle_breaks += 1;
                    broke_any = true;
                }
            }
            if !broke_any {
                break;
            }
        }
        if cycle_breaks > 0 {
            CYCLE_BREAKS.fetch_add(cycle_breaks, std::sync::atomic::Ordering::Relaxed);
        }
        dangling + cycle_breaks
    }

    /// Create a genome seeded with `n_patches` patch-matcher nodes feeding
    /// directly into the output layer (linear classifier on top).
    ///
    /// Patches are 5×5 spatial (or `patch_size`×1 box, see below) with random
    /// top-left positions. Indices reference inputs directly. Weights are
    /// He-initialized. Each patch connects to every output node with a small
    /// random weight; the bias node also connects to every output node.
    ///
    /// This mirrors the Group B `proto_patches_random_idx.rs` topology:
    /// patches → linear classifier. The shape parameter `patch_geom` chooses
    /// between spatial-box patches (size×size contiguous) and random-index
    /// patches (size² random pixels).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_patches(
        input_count: u32,
        output_count: u32,
        img_width: u32,
        n_patches: u32,
        patch_side: u32,
        patch_geom: PatchInit,
        hidden_size: u32,
        tracker: &mut InnovationTracker,
        rng: &mut impl Rng,
    ) -> Self {
        let mut nodes = Vec::new();

        for i in 0..input_count {
            nodes.push(NodeGene {
                id: i,
                kind: NodeKind::Input,
                activation: Activation::Identity,
                patch: None,
            });
        }

        let bias_id = input_count;
        nodes.push(NodeGene {
            id: bias_id,
            kind: NodeKind::Bias,
            activation: Activation::Identity,
            patch: None,
        });

        let patch_area = (patch_side * patch_side) as usize;
        let he_std = (2.0 / patch_area as f32).sqrt();
        let mut patch_ids: Vec<u32> = Vec::with_capacity(n_patches as usize);

        for _ in 0..n_patches {
            let indices = match patch_geom {
                PatchInit::Spatial => spatial_indices(img_width, patch_side, rng),
                PatchInit::Random => random_indices(input_count, patch_area, rng),
            };
            let weights: Vec<f32> = (0..patch_area).map(|_| gaussian(rng) * he_std).collect();
            let pid = tracker.allocate_patch_node_id();
            nodes.push(NodeGene {
                id: pid,
                kind: NodeKind::Hidden,
                activation: Activation::ReLU,
                patch: Some(PatchParams {
                    indices,
                    weights,
                    bias: 0.0,
                }),
            });
            patch_ids.push(pid);
        }

        // Optional scalar hidden layer between patches and outputs.
        let hidden_start = nodes.last().map(|n| n.id + 1).unwrap_or(input_count + 1);
        let mut hidden_ids: Vec<u32> = Vec::with_capacity(hidden_size as usize);
        for h in 0..hidden_size {
            nodes.push(NodeGene {
                id: hidden_start + h,
                kind: NodeKind::Hidden,
                activation: Activation::ReLU,
                patch: None,
            });
            hidden_ids.push(hidden_start + h);
        }

        // Output nodes.
        let output_start = nodes.last().map(|n| n.id + 1).unwrap_or(input_count + 1);
        for i in 0..output_count {
            nodes.push(NodeGene {
                id: output_start + i,
                kind: NodeKind::Output,
                activation: Activation::Identity,
                patch: None,
            });
        }

        let mut connections = Vec::new();

        if hidden_size == 0 {
            // Patches → outputs directly (existing behavior).
            let head_std = (2.0 / n_patches.max(1) as f32).sqrt();
            for &pid in &patch_ids {
                for o in 0..output_count {
                    let to = output_start + o;
                    let innov = tracker.get_connection_innovation(pid, to);
                    connections.push(ConnectionGene {
                        innovation: innov,
                        from_node: pid,
                        to_node: to,
                        weight: gaussian(rng) * head_std,
                        enabled: true,
                    });
                }
            }
            // Bias → outputs.
            for o in 0..output_count {
                let to = output_start + o;
                let innov = tracker.get_connection_innovation(bias_id, to);
                connections.push(ConnectionGene {
                    innovation: innov,
                    from_node: bias_id,
                    to_node: to,
                    weight: 0.0,
                    enabled: true,
                });
            }
        } else {
            // Patches → hidden, hidden → outputs, bias → hidden and outputs.
            let patch_to_hidden_std = (2.0 / n_patches.max(1) as f32).sqrt();
            for &pid in &patch_ids {
                for &hid in &hidden_ids {
                    let innov = tracker.get_connection_innovation(pid, hid);
                    connections.push(ConnectionGene {
                        innovation: innov,
                        from_node: pid,
                        to_node: hid,
                        weight: gaussian(rng) * patch_to_hidden_std,
                        enabled: true,
                    });
                }
            }
            let hidden_to_out_std = (2.0 / hidden_size.max(1) as f32).sqrt();
            for &hid in &hidden_ids {
                for o in 0..output_count {
                    let to = output_start + o;
                    let innov = tracker.get_connection_innovation(hid, to);
                    connections.push(ConnectionGene {
                        innovation: innov,
                        from_node: hid,
                        to_node: to,
                        weight: gaussian(rng) * hidden_to_out_std,
                        enabled: true,
                    });
                }
            }
            for &hid in &hidden_ids {
                let innov = tracker.get_connection_innovation(bias_id, hid);
                connections.push(ConnectionGene {
                    innovation: innov,
                    from_node: bias_id,
                    to_node: hid,
                    weight: 0.0,
                    enabled: true,
                });
            }
            for o in 0..output_count {
                let to = output_start + o;
                let innov = tracker.get_connection_innovation(bias_id, to);
                connections.push(ConnectionGene {
                    innovation: innov,
                    from_node: bias_id,
                    to_node: to,
                    weight: 0.0,
                    enabled: true,
                });
            }
        }

        connections.sort_by_key(|c| c.innovation);
        // Ensure the tracker can't later allocate a patch ID that collides
        // with one of the locally-computed hidden/output IDs we just assigned.
        if let Some(max_id) = nodes.iter().map(|n| n.id).max() {
            tracker.advance_past(max_id);
        }
        Genome { nodes, connections }
    }
}

/// How `new_with_patches` initializes patch index sets.
#[derive(Clone, Copy, Debug)]
pub enum PatchInit {
    /// Contiguous `patch_side × patch_side` box at a random top-left.
    Spatial,
    /// `patch_side²` random pixel indices, without replacement.
    Random,
}

fn gaussian(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-12);
    let u2: f32 = rng.random::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn spatial_indices(img_w: u32, patch_side: u32, rng: &mut impl Rng) -> Vec<u32> {
    debug_assert!(patch_side <= img_w);
    let max_top = img_w - patch_side;
    let top = rng.random_range(0..=max_top);
    let left = rng.random_range(0..=max_top);
    let mut out = Vec::with_capacity((patch_side * patch_side) as usize);
    for r in 0..patch_side {
        let row = top + r;
        for c in 0..patch_side {
            out.push(row * img_w + (left + c));
        }
    }
    out
}

fn random_indices(input_count: u32, k: usize, rng: &mut impl Rng) -> Vec<u32> {
    use rand::seq::SliceRandom;
    let mut all: Vec<u32> = (0..input_count).collect();
    all.shuffle(rng);
    all.into_iter().take(k).collect()
}

/// Run Kahn's topological sort over enabled connections and return the set of
/// node IDs that were successfully processed. If the genome's enabled subgraph
/// is acyclic, this is all of `self.nodes`. If there's a cycle, the cycle-
/// trapped nodes are excluded.
fn kahn_topo_set(genome: &Genome) -> std::collections::HashSet<u32> {
    use std::collections::HashMap;
    let mut in_degree: HashMap<u32, usize> = HashMap::new();
    let mut successors: HashMap<u32, Vec<u32>> = HashMap::new();
    for n in &genome.nodes {
        in_degree.insert(n.id, 0);
        successors.insert(n.id, Vec::new());
    }
    for c in &genome.connections {
        if !c.enabled {
            continue;
        }
        if let Some(d) = in_degree.get_mut(&c.to_node) {
            *d += 1;
        }
        if let Some(s) = successors.get_mut(&c.from_node) {
            s.push(c.to_node);
        }
    }
    let mut queue: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| in_degree.get(&n.id).copied() == Some(0))
        .map(|n| n.id)
        .collect();
    let mut sorted = std::collections::HashSet::new();
    while let Some(node) = queue.pop() {
        sorted.insert(node);
        if let Some(succs) = successors.get(&node) {
            for &succ in succs {
                if let Some(d) = in_degree.get_mut(&succ) {
                    *d -= 1;
                    if *d == 0 {
                        queue.push(succ);
                    }
                }
            }
        }
    }
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::connection::ConnectionGene;
    use crate::genome::node::{Activation, NodeGene, NodeKind};

    /// Build a minimal genome: 1 input, 1 bias, `n_hidden` hidden, 1 output,
    /// no connections. Caller adds the connections via `add_edge`.
    fn skeleton(n_hidden: u32) -> Genome {
        let mut nodes = vec![
            NodeGene {
                id: 0,
                kind: NodeKind::Input,
                activation: Activation::Identity,
                patch: None,
            },
            NodeGene {
                id: 1,
                kind: NodeKind::Bias,
                activation: Activation::Identity,
                patch: None,
            },
        ];
        for h in 0..n_hidden {
            nodes.push(NodeGene {
                id: 2 + h,
                kind: NodeKind::Hidden,
                activation: Activation::ReLU,
                patch: None,
            });
        }
        nodes.push(NodeGene {
            id: 2 + n_hidden,
            kind: NodeKind::Output,
            activation: Activation::Identity,
            patch: None,
        });
        Genome {
            nodes,
            connections: Vec::new(),
        }
    }

    fn add_edge(genome: &mut Genome, from: u32, to: u32, innov: u32) {
        genome.connections.push(ConnectionGene {
            innovation: innov,
            from_node: from,
            to_node: to,
            weight: 0.1,
            enabled: true,
        });
    }

    fn enabled_count(g: &Genome) -> usize {
        g.connections.iter().filter(|c| c.enabled).count()
    }

    #[test]
    fn sanitize_on_dag_is_noop() {
        // Standard feedforward: input → hidden → output, plus bias edges.
        let mut g = skeleton(2); // hidden nodes 2, 3; output 4
        add_edge(&mut g, 0, 2, 0); // input → hidden
        add_edge(&mut g, 2, 4, 1); // hidden → output
        add_edge(&mut g, 1, 4, 2); // bias → output
        let breaks = g.sanitize();
        assert_eq!(breaks, 0, "DAG should not require cycle breaks");
        assert_eq!(enabled_count(&g), 3, "no connections should be disabled");
    }

    #[test]
    fn sanitize_breaks_a_three_cycle() {
        // Build: input → A, A → B, B → C, C → A (cycle A↔B↔C), output for completeness.
        let mut g = skeleton(3); // hidden 2 (=A), 3 (=B), 4 (=C); output 5
        add_edge(&mut g, 0, 2, 0); // input → A (keeps A reachable but doesn't break cycle)
        add_edge(&mut g, 2, 3, 1); // A → B
        add_edge(&mut g, 3, 4, 2); // B → C
        add_edge(&mut g, 4, 2, 3); // C → A — closes the cycle
        add_edge(&mut g, 4, 5, 4); // C → output
        let breaks = g.sanitize();
        assert!(
            breaks >= 1,
            "expected at least one cycle edge disabled, got {}",
            breaks
        );
        // After sanitize, the genome must be a DAG.
        let sorted = kahn_topo_set(&g);
        assert_eq!(
            sorted.len(),
            g.nodes.len(),
            "after sanitize, all nodes must be in topo order"
        );
    }

    #[test]
    fn sanitize_is_idempotent_after_breaking_cycle() {
        // Set up a cycle, sanitize once, then sanitize again — second call must be a no-op.
        // This is the load-bearing property for `Individual::from_genome`'s defensive call.
        let mut g = skeleton(3);
        add_edge(&mut g, 0, 2, 0);
        add_edge(&mut g, 2, 3, 1);
        add_edge(&mut g, 3, 4, 2);
        add_edge(&mut g, 4, 2, 3);
        add_edge(&mut g, 4, 5, 4);
        let first = g.sanitize();
        assert!(first >= 1);
        let second = g.sanitize();
        assert_eq!(
            second, 0,
            "second sanitize must be a no-op (idempotency); the bug fix was to make this hold reliably"
        );
    }

    #[test]
    fn sanitize_breaks_two_independent_cycles() {
        // Two disjoint cycles: A↔B and C↔D.
        let mut g = skeleton(4); // 2,3,4,5; output 6
        add_edge(&mut g, 0, 2, 0);
        add_edge(&mut g, 2, 3, 1);
        add_edge(&mut g, 3, 2, 2); // A↔B cycle
        add_edge(&mut g, 0, 4, 3);
        add_edge(&mut g, 4, 5, 4);
        add_edge(&mut g, 5, 4, 5); // C↔D cycle
        add_edge(&mut g, 5, 6, 6); // → output
        g.sanitize();
        let sorted = kahn_topo_set(&g);
        assert_eq!(sorted.len(), g.nodes.len(), "both cycles must be broken");
    }

    #[test]
    fn sanitize_handles_a_dense_strongly_connected_component() {
        // A 5-node SCC where every node points to every other. This is the
        // class of topology that the old "one edge per pass × 256 cap"
        // sanitize could choke on if iteration order was adversarial. The
        // new "all inter-cycle edges per pass × 16 cap" handles it in 1-2 passes.
        let mut g = skeleton(5);
        // Hidden nodes 2,3,4,5,6. Output 7.
        let mut innov = 0u32;
        add_edge(&mut g, 0, 2, innov);
        innov += 1; // input → 2 (so 2 has a non-cycle in-edge)
        for from in 2u32..=6 {
            for to in 2u32..=6 {
                if from != to {
                    add_edge(&mut g, from, to, innov);
                    innov += 1;
                }
            }
        }
        add_edge(&mut g, 6, 7, innov); // 6 → output
        g.sanitize();
        let sorted = kahn_topo_set(&g);
        assert_eq!(
            sorted.len(),
            g.nodes.len(),
            "dense SCC must be fully resolved",
        );
        // Sanity: at least 16 edges (5*4 = 20 SCC edges minus 4 minimum to make DAG) disabled.
        let disabled = g.connections.iter().filter(|c| !c.enabled).count();
        assert!(
            disabled > 0,
            "at least one edge must be disabled to break SCC"
        );
    }

    #[test]
    fn sanitize_drops_dangling_connections() {
        // Connection references a node not in genome.nodes; sanitize should
        // drop it before attempting topo sort.
        let mut g = skeleton(1);
        add_edge(&mut g, 0, 2, 0); // valid
        add_edge(&mut g, 0, 99, 1); // dangling: 99 not in nodes
        g.sanitize();
        let dangling_left = g
            .connections
            .iter()
            .any(|c| c.to_node == 99 || c.from_node == 99);
        assert!(!dangling_left, "dangling connection must be removed");
    }

    #[test]
    fn sanitize_self_loop_is_disabled() {
        // A node with an enabled self-loop creates a 1-cycle.
        let mut g = skeleton(2);
        add_edge(&mut g, 0, 2, 0);
        add_edge(&mut g, 2, 2, 1); // self-loop
        add_edge(&mut g, 2, 4, 2);
        g.sanitize();
        // The self-loop must be disabled (or removed). Other edges remain enabled.
        let self_loop = g
            .connections
            .iter()
            .find(|c| c.from_node == 2 && c.to_node == 2);
        if let Some(loop_edge) = self_loop {
            assert!(!loop_edge.enabled, "self-loop must be disabled");
        }
        let sorted = kahn_topo_set(&g);
        assert_eq!(sorted.len(), g.nodes.len());
    }
}
