use rand::seq::IndexedRandom;
use rand::{Rng, RngExt};
use std::collections::{HashMap, HashSet, VecDeque};

use super::connection::ConnectionGene;
use super::genome::Genome;
use super::innovation::InnovationTracker;
use super::node::{Activation, NodeGene, NodeKind, PatchParams};

pub struct MutationConfig {
    pub add_connection_prob: f32,
    pub add_node_prob: f32,
    pub mutate_weight_prob: f32,
    /// Per-weight chance of being perturbed when weight mutation fires.
    /// Previous behavior was effectively 1.0 (all weights), which is
    /// far too aggressive for a system where SGD already trains weights.
    pub per_weight_perturb_prob: f32,
    pub weight_perturb_stddev: f32,
    pub weight_reset_prob: f32,
    pub toggle_connection_prob: f32,
    pub remove_connection_prob: f32,
    pub mutate_activation_prob: f32,
    /// Chance of inserting a new patch-matcher node feeding a random non-input target.
    pub add_patch_prob: f32,
    /// Chance of running per-patch index reassignment.
    pub mutate_patch_indices_prob: f32,
    /// When index mutation fires, per-index probability of swapping that index.
    pub per_patch_index_swap_prob: f32,
    /// Image width for spatial patch initialization in `add_patch_matcher`.
    pub patch_img_width: u32,
    /// Default side length for newly-added patches.
    pub patch_side: u32,
    /// Per-connection per-generation disable probability. Independent draw for
    /// every enabled connection — total prunes per individual per gen scale
    /// with connection count, unlike `remove_connection_prob` (per-genome).
    /// Use to actually exercise the lottery-ticket pattern.
    pub per_conn_remove_prob: f32,
    /// Per-generation chance of firing a *burst* add: insert `add_patch_burst_count`
    /// patch matchers at once (instead of `add_patch_matcher`'s single insertion).
    /// Tests whether macro architectural jumps can sidestep the per-+1 fitness-noise
    /// floor that traps the system at the initial patch count (see C4/C5a journal).
    pub add_patch_burst_prob: f32,
    pub add_patch_burst_count: u32,
    /// When true, route patch insertions (both single and burst) through
    /// `add_patch_warm` (Net2Net-style: clone a random existing patch's
    /// indices+weights with index perturbation, split the outgoing head
    /// weight between parent and child). Falls back to cold insertion
    /// when no eligible parent exists. See Group E.
    pub warm_patch_insertion: bool,
    /// Fraction of the parent patch's outgoing weight kept by the parent
    /// during a warm-start insertion. The child gets `1.0 - warm_parent_ratio`.
    /// 0.5 = exact Net2Net (behavior-preserving at insertion); 0.9 = parent
    /// barely perturbed, child weak but cheap to integrate. See Group E / E3.
    pub warm_parent_ratio: f32,
}

impl Default for MutationConfig {
    fn default() -> Self {
        MutationConfig {
            add_connection_prob: 0.15,
            add_node_prob: 0.10,
            mutate_weight_prob: 0.8,
            per_weight_perturb_prob: 0.10,
            weight_perturb_stddev: 0.1,
            weight_reset_prob: 0.01,
            toggle_connection_prob: 0.01,
            remove_connection_prob: 0.05,
            mutate_activation_prob: 0.10,
            // Patch mutations off by default — existing scalar-NEAT path unchanged.
            add_patch_prob: 0.0,
            mutate_patch_indices_prob: 0.0,
            per_patch_index_swap_prob: 0.02,
            patch_img_width: 28,
            patch_side: 5,
            // Per-connection pruning off by default. Pair with `remove_connection_prob = 0`
            // when using this to avoid double-counting.
            per_conn_remove_prob: 0.0,
            // Macro patch additions off by default.
            add_patch_burst_prob: 0.0,
            add_patch_burst_count: 8,
            warm_patch_insertion: false,
            warm_parent_ratio: 0.5,
        }
    }
}

/// Check if adding an edge from -> to would create a cycle in the DAG.
fn would_create_cycle(genome: &Genome, from: u32, to: u32) -> bool {
    // BFS from `to` following enabled connections: if we can reach `from`, adding
    // from -> to would create a cycle.
    let mut adjacency: HashMap<u32, Vec<u32>> = HashMap::new();
    for conn in &genome.connections {
        if conn.enabled {
            adjacency
                .entry(conn.from_node)
                .or_default()
                .push(conn.to_node);
        }
    }

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(to);
    visited.insert(to);

    while let Some(node) = queue.pop_front() {
        if node == from {
            return true;
        }
        if let Some(succs) = adjacency.get(&node) {
            for &succ in succs {
                if visited.insert(succ) {
                    queue.push_back(succ);
                }
            }
        }
    }

    false
}

/// Add a connection between two previously unconnected nodes.
pub fn add_connection(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    rng: &mut impl Rng,
) -> bool {
    let existing: HashSet<(u32, u32)> = genome
        .connections
        .iter()
        .map(|c| (c.from_node, c.to_node))
        .collect();

    // Collect valid source nodes (anything) and target nodes.
    // Target exclusions:
    //   - Input/Bias: would invert the DAG.
    //   - Patch nodes: their fan-in is exclusively via PatchTopo.indices, not
    //     ConnectionGene. Adding an incoming edge here would be a silent no-op
    //     in the forward pass — the phenotype only walks conn_ranges for
    //     non-patch nodes. (Pre-bugfix Group C runs accumulated a small number
    //     of such inert connections.)
    let sources: Vec<u32> = genome.nodes.iter().map(|n| n.id).collect();
    let targets: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| n.kind != NodeKind::Input && n.kind != NodeKind::Bias && n.patch.is_none())
        .map(|n| n.id)
        .collect();

    // Try up to 20 random pairs
    for _ in 0..20 {
        let &from = sources.choose(rng).unwrap();
        let &to = targets.choose(rng).unwrap();

        if from == to {
            continue;
        }
        if existing.contains(&(from, to)) {
            continue;
        }
        if would_create_cycle(genome, from, to) {
            continue;
        }

        let innov = tracker.get_connection_innovation(from, to);
        genome.connections.push(ConnectionGene {
            innovation: innov,
            from_node: from,
            to_node: to,
            weight: rng.random::<f32>() * 2.0 - 1.0,
            enabled: true,
        });
        genome.connections.sort_by_key(|c| c.innovation);
        return true;
    }

    false
}

/// Split an existing connection: disable it, add a new hidden node,
/// add two connections through the new node preserving behavior.
pub fn add_node(genome: &mut Genome, tracker: &mut InnovationTracker, rng: &mut impl Rng) -> bool {
    let enabled_indices: Vec<usize> = genome
        .connections
        .iter()
        .enumerate()
        .filter(|(_, c)| c.enabled)
        .map(|(i, _)| i)
        .collect();

    if enabled_indices.is_empty() {
        return false;
    }

    let &conn_idx = enabled_indices.choose(rng).unwrap();
    let old_from = genome.connections[conn_idx].from_node;
    let old_to = genome.connections[conn_idx].to_node;
    let old_weight = genome.connections[conn_idx].weight;
    let old_innovation = genome.connections[conn_idx].innovation;

    // Disable the old connection
    genome.connections[conn_idx].enabled = false;

    // Create new hidden node
    let new_node_id = tracker.get_node_id_for_split(old_innovation);
    genome.nodes.push(NodeGene {
        id: new_node_id,
        kind: NodeKind::Hidden,
        activation: Activation::ReLU,
        patch: None,
    });

    // Connection from old_from -> new_node with weight 1.0 (preserves behavior)
    let innov_a = tracker.get_connection_innovation(old_from, new_node_id);
    genome.connections.push(ConnectionGene {
        innovation: innov_a,
        from_node: old_from,
        to_node: new_node_id,
        weight: 1.0,
        enabled: true,
    });

    // Connection from new_node -> old_to with the original weight
    let innov_b = tracker.get_connection_innovation(new_node_id, old_to);
    genome.connections.push(ConnectionGene {
        innovation: innov_b,
        from_node: new_node_id,
        to_node: old_to,
        weight: old_weight,
        enabled: true,
    });

    genome.connections.sort_by_key(|c| c.innovation);
    true
}

/// Perturb a subset of connection weights with gaussian noise, or rarely reset them.
/// Only touches each weight with probability `per_weight_perturb_prob`.
pub fn mutate_weights(genome: &mut Genome, config: &MutationConfig, rng: &mut impl Rng) {
    for conn in &mut genome.connections {
        if rng.random::<f32>() >= config.per_weight_perturb_prob {
            continue;
        }
        if rng.random::<f32>() < config.weight_reset_prob {
            conn.weight = rng.random::<f32>() * 2.0 - 1.0;
        } else {
            // Box-Muller for gaussian noise
            let u1: f32 = rng.random::<f32>().max(1e-7);
            let u2: f32 = rng.random::<f32>();
            let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            conn.weight += normal * config.weight_perturb_stddev;
        }
    }
}

/// Toggle a random connection's enabled/disabled status.
pub fn toggle_connection(genome: &mut Genome, rng: &mut impl Rng) {
    if genome.connections.is_empty() {
        return;
    }
    let idx = rng.random_range(0..genome.connections.len());
    genome.connections[idx].enabled = !genome.connections[idx].enabled;
}

/// Per-connection independent prune. Every enabled connection rolls a separate
/// `per_conn_remove_prob` to disable. Unlike `remove_connection` (one disable
/// per genome per call), expected disables scale with the connection count —
/// suitable for the lottery-ticket regime where the genome starts massively
/// over-parameterized.
pub fn prune_connections_per_conn(
    genome: &mut Genome,
    config: &MutationConfig,
    rng: &mut impl Rng,
) -> usize {
    if config.per_conn_remove_prob <= 0.0 {
        return 0;
    }
    let mut disabled = 0;
    for conn in &mut genome.connections {
        if conn.enabled && rng.random::<f32>() < config.per_conn_remove_prob {
            conn.enabled = false;
            disabled += 1;
        }
    }
    disabled
}

/// Disable a random enabled connection (pruning mutation).
pub fn remove_connection(genome: &mut Genome, rng: &mut impl Rng) -> bool {
    let enabled_indices: Vec<usize> = genome
        .connections
        .iter()
        .enumerate()
        .filter(|(_, c)| c.enabled)
        .map(|(i, _)| i)
        .collect();

    if enabled_indices.is_empty() {
        return false;
    }

    let &idx = enabled_indices.choose(rng).unwrap();
    genome.connections[idx].enabled = false;
    true
}

/// Change a random hidden node's activation function.
pub fn mutate_activation(genome: &mut Genome, rng: &mut impl Rng) {
    let hidden_indices: Vec<usize> = genome
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.kind == NodeKind::Hidden)
        .map(|(i, _)| i)
        .collect();

    if hidden_indices.is_empty() {
        return;
    }

    let &idx = hidden_indices.choose(rng).unwrap();
    let options = [Activation::ReLU, Activation::Sigmoid, Activation::Tanh];
    let &new_act = options.choose(rng).unwrap();
    genome.nodes[idx].activation = new_act;
}

/// Insert a new patch-matcher node feeding a random non-input target.
/// The patch's indices are a contiguous `patch_side × patch_side` spatial box
/// at a random top-left; weights are He-initialized; bias is 0.
pub fn add_patch_matcher(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    config: &MutationConfig,
    rng: &mut impl Rng,
) -> bool {
    // Pick a target node: any non-input, non-bias, non-patch node.
    let targets: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| !matches!(n.kind, NodeKind::Input | NodeKind::Bias) && n.patch.is_none())
        .map(|n| n.id)
        .collect();
    if targets.is_empty() {
        return false;
    }
    let &target = targets.choose(rng).unwrap();

    // Input count = number of NodeKind::Input nodes; assumed to be 0..input_count.
    let input_count = genome
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Input)
        .count() as u32;
    let img_w = config.patch_img_width;
    debug_assert!(
        img_w * img_w <= input_count,
        "patch_img_width too large for input count"
    );

    let side = config.patch_side.max(1);
    let max_top = img_w.saturating_sub(side);
    let top = if max_top == 0 {
        0
    } else {
        rng.random_range(0..=max_top)
    };
    let left = if max_top == 0 {
        0
    } else {
        rng.random_range(0..=max_top)
    };

    let area = (side * side) as usize;
    let mut indices = Vec::with_capacity(area);
    for r in 0..side {
        let row = top + r;
        for c in 0..side {
            indices.push(row * img_w + (left + c));
        }
    }
    let he_std = (2.0 / area as f32).sqrt();
    let weights: Vec<f32> = (0..area).map(|_| gaussian(rng) * he_std).collect();

    let pid = tracker.allocate_patch_node_id();
    genome.nodes.push(NodeGene {
        id: pid,
        kind: NodeKind::Hidden,
        activation: Activation::ReLU,
        patch: Some(PatchParams {
            indices,
            weights,
            bias: 0.0,
        }),
    });

    // Behavior-preserving insertion: head weight = 0 so the new patch
    // contributes 0 to its target at insertion time. SGD then trains the
    // weight upward iff the patch's feature is useful — without this, the
    // patch adds random output noise on insertion, drops fitness, and gets
    // culled before its internal weights can train (observed in C3).
    let innov = tracker.get_connection_innovation(pid, target);
    genome.connections.push(ConnectionGene {
        innovation: innov,
        from_node: pid,
        to_node: target,
        weight: 0.0,
        enabled: true,
    });
    genome.connections.sort_by_key(|c| c.innovation);
    true
}

/// Insert `add_patch_burst_count` patch matchers at once. Same per-patch
/// initialization as `add_patch_matcher`. Returns how many were actually
/// added (could be 0 if no valid targets exist).
pub fn add_patch_burst(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    config: &MutationConfig,
    rng: &mut impl Rng,
) -> u32 {
    let mut added = 0u32;
    for _ in 0..config.add_patch_burst_count {
        if add_patch_matcher(genome, tracker, config, rng) {
            added += 1;
        }
    }
    added
}

/// Warm-start patch insertion (Net2Net-style). Picks a random existing
/// patch in this genome that has at least one enabled outgoing connection,
/// clones its `(indices, weights, bias, activation)` with a small per-index
/// 2D perturbation, and splits each outgoing head-weight 50/50 between
/// parent and child. The forward pass is mathematically unchanged at
/// insertion time (two halved copies sum to the original), but the
/// perturbed indices give SGD gradient to differentiate parent from child.
///
/// Falls back to cold `add_patch_matcher` if no eligible parent exists
/// (no patches yet, or every patch has all-disabled outgoing connections).
///
/// Returns true if a patch was added.
pub fn add_patch_warm(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    config: &MutationConfig,
    rng: &mut impl Rng,
) -> bool {
    // Eligible parents: patch nodes with at least one enabled outgoing connection.
    let parent_ids: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .filter(|n| {
            genome
                .connections
                .iter()
                .any(|c| c.enabled && c.from_node == n.id)
        })
        .map(|n| n.id)
        .collect();
    if parent_ids.is_empty() {
        return add_patch_matcher(genome, tracker, config, rng);
    }
    let &parent_id = parent_ids.choose(rng).unwrap();

    // Snapshot parent before any mutation.
    let (parent_patch, parent_activation) = {
        let n = genome
            .nodes
            .iter()
            .find(|n| n.id == parent_id)
            .expect("parent_id came from this genome");
        (
            n.patch.as_ref().expect("eligible parent has patch").clone(),
            n.activation,
        )
    };

    // Perturb indices: each index moves to a 2D-adjacent pixel (±2 rows/cols)
    // with 50% probability, clamped to image bounds and deduped within the patch.
    let img_w = config.patch_img_width as i32;
    let input_count = genome
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Input)
        .count() as u32;
    let mut new_indices = parent_patch.indices.clone();
    let mut used: HashSet<u32> = new_indices.iter().copied().collect();
    for elem in &mut new_indices {
        if rng.random::<f32>() < 0.5 {
            let old = *elem;
            let row = (old as i32) / img_w;
            let col = (old as i32) % img_w;
            let dr = rng.random_range(-2..=2);
            let dc = rng.random_range(-2..=2);
            let nr = (row + dr).clamp(0, img_w - 1) as u32;
            let nc = (col + dc).clamp(0, img_w - 1) as u32;
            let new_idx = nr * (img_w as u32) + nc;
            if new_idx < input_count && !used.contains(&new_idx) {
                used.remove(&old);
                used.insert(new_idx);
                *elem = new_idx;
            }
        }
    }

    let child_id = tracker.allocate_patch_node_id();
    genome.nodes.push(NodeGene {
        id: child_id,
        kind: NodeKind::Hidden,
        activation: parent_activation,
        patch: Some(PatchParams {
            indices: new_indices,
            weights: parent_patch.weights.clone(),
            bias: parent_patch.bias,
        }),
    });

    // Net2Net split: snapshot parent's enabled outgoing connections, halve
    // them in place, then add matching child→target connections at the
    // halved weight.
    let outgoing: Vec<(u32, f32)> = genome
        .connections
        .iter()
        .filter(|c| c.enabled && c.from_node == parent_id)
        .map(|c| (c.to_node, c.weight))
        .collect();

    let parent_ratio = config.warm_parent_ratio.clamp(0.0, 1.0);
    let child_ratio = 1.0 - parent_ratio;
    for c in genome.connections.iter_mut() {
        if c.enabled && c.from_node == parent_id {
            c.weight *= parent_ratio;
        }
    }

    for (target, w) in outgoing {
        let innov = tracker.get_connection_innovation(child_id, target);
        genome.connections.push(ConnectionGene {
            innovation: innov,
            from_node: child_id,
            to_node: target,
            weight: w * child_ratio,
            enabled: true,
        });
    }
    genome.connections.sort_by_key(|c| c.innovation);
    true
}

/// Burst variant of `add_patch_warm`.
pub fn add_patch_warm_burst(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    config: &MutationConfig,
    rng: &mut impl Rng,
) -> u32 {
    let mut added = 0u32;
    for _ in 0..config.add_patch_burst_count {
        if add_patch_warm(genome, tracker, config, rng) {
            added += 1;
        }
    }
    added
}

/// For each patch-matcher node, with `per_patch_index_swap_prob` per index,
/// swap that index for a random pixel not currently in the patch.
pub fn mutate_patch_indices(genome: &mut Genome, config: &MutationConfig, rng: &mut impl Rng) {
    let input_count = genome
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Input)
        .count() as u32;
    if input_count == 0 {
        return;
    }
    for node in genome.nodes.iter_mut() {
        let Some(p) = node.patch.as_mut() else {
            continue;
        };
        let used: HashSet<u32> = p.indices.iter().copied().collect();
        let candidates: Vec<u32> = (0..input_count).filter(|i| !used.contains(i)).collect();
        if candidates.is_empty() {
            continue;
        }
        for k in 0..p.indices.len() {
            if rng.random::<f32>() < config.per_patch_index_swap_prob {
                let &new_idx = candidates.choose(rng).unwrap();
                p.indices[k] = new_idx;
                // Reset the weight at this position — old weight was tuned for old pixel.
                let area = p.indices.len() as f32;
                let he_std = (2.0 / area).sqrt();
                p.weights[k] = gaussian(rng) * he_std;
            }
        }
    }
}

fn gaussian(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-12);
    let u2: f32 = rng.random::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Apply mutations to a genome with configured probabilities.
pub fn mutate(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    config: &MutationConfig,
    rng: &mut impl Rng,
) {
    if rng.random::<f32>() < config.add_connection_prob {
        add_connection(genome, tracker, rng);
    }
    if rng.random::<f32>() < config.add_node_prob {
        add_node(genome, tracker, rng);
    }
    if rng.random::<f32>() < config.mutate_weight_prob {
        mutate_weights(genome, config, rng);
    }
    if rng.random::<f32>() < config.toggle_connection_prob {
        toggle_connection(genome, rng);
    }
    if rng.random::<f32>() < config.remove_connection_prob {
        remove_connection(genome, rng);
    }
    if rng.random::<f32>() < config.mutate_activation_prob {
        mutate_activation(genome, rng);
    }
    if rng.random::<f32>() < config.add_patch_prob {
        if config.warm_patch_insertion {
            add_patch_warm(genome, tracker, config, rng);
        } else {
            add_patch_matcher(genome, tracker, config, rng);
        }
    }
    if rng.random::<f32>() < config.add_patch_burst_prob {
        if config.warm_patch_insertion {
            add_patch_warm_burst(genome, tracker, config, rng);
        } else {
            add_patch_burst(genome, tracker, config, rng);
        }
    }
    if rng.random::<f32>() < config.mutate_patch_indices_prob {
        mutate_patch_indices(genome, config, rng);
    }
    // Per-connection pruning — fires every generation when enabled (no outer gate),
    // each connection's disable is an independent draw.
    if config.per_conn_remove_prob > 0.0 {
        prune_connections_per_conn(genome, config, rng);
    }
    // Defensive sanitization — should be a no-op by construction, but a
    // belt-and-braces guard against any mutation/crossover-induced
    // invariant violations.
    let _ = genome.sanitize();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::genome::{Genome, PatchInit};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn config_with_warm() -> MutationConfig {
        let mut c = MutationConfig::default();
        c.warm_patch_insertion = true;
        c.warm_parent_ratio = 0.5;
        c.patch_img_width = 28;
        c.patch_side = 5;
        c
    }

    fn seeded_genome(n_patches: u32, hidden: u32, seed: u64) -> (Genome, InnovationTracker) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut tracker = InnovationTracker::new(784 + 1 + 10);
        let g = Genome::new_with_patches(
            784,
            10,
            28,
            n_patches,
            5,
            PatchInit::Spatial,
            hidden,
            &mut tracker,
            &mut rng,
        );
        (g, tracker)
    }

    #[test]
    fn warm_patch_adds_exactly_one_node() {
        let (mut g, mut tracker) = seeded_genome(8, 0, 0xA1);
        let config = config_with_warm();
        let n_before = g.nodes.len();
        let mut rng = StdRng::seed_from_u64(0xA2);
        let added = add_patch_warm(&mut g, &mut tracker, &config, &mut rng);
        assert!(
            added,
            "warm insert should succeed on a seeded patch population"
        );
        assert_eq!(g.nodes.len(), n_before + 1, "exactly one node added");
        let patches = g.nodes.iter().filter(|n| n.patch.is_some()).count();
        assert_eq!(patches, 9, "patch count should increment from 8 to 9");
    }

    #[test]
    fn warm_patch_splits_outgoing_weight_at_ratio_0_5() {
        // Set up a tiny genome (4 patches → 10 outputs), record one parent's
        // outgoing weight pre-insertion, fire warm-insert, verify the parent's
        // outgoing weight is halved AND the child has matching halved-weight
        // outgoing edges to the same targets.
        let (mut g, mut tracker) = seeded_genome(4, 0, 0xB1);
        let config = config_with_warm();

        // Snapshot every (from_node, to_node) → weight mapping for *enabled* edges
        // from patch nodes. We'll diff this after the warm insert.
        let before: Vec<(u32, u32, f32)> = g
            .connections
            .iter()
            .filter(|c| c.enabled)
            .filter(|c| {
                g.nodes
                    .iter()
                    .any(|n| n.id == c.from_node && n.patch.is_some())
            })
            .map(|c| (c.from_node, c.to_node, c.weight))
            .collect();

        let mut rng = StdRng::seed_from_u64(0xB2);
        let added = add_patch_warm(&mut g, &mut tracker, &config, &mut rng);
        assert!(added);

        // Find the parent: the patch whose outgoing weights were halved.
        // (One of the 4 originals will have weight ≈ 0.5 × pre value for every target.)
        let halved_candidates: Vec<u32> = g
            .nodes
            .iter()
            .filter(|n| n.patch.is_some())
            .map(|n| n.id)
            .filter(|&pid| {
                let before_for_pid: Vec<&(u32, u32, f32)> =
                    before.iter().filter(|(f, _, _)| *f == pid).collect();
                if before_for_pid.is_empty() {
                    return false;
                }
                before_for_pid.iter().all(|(_, to, w_before)| {
                    let w_after = g
                        .connections
                        .iter()
                        .find(|c| c.from_node == pid && c.to_node == *to && c.enabled)
                        .map(|c| c.weight)
                        .unwrap_or(f32::NAN);
                    (w_after - w_before * 0.5).abs() < 1e-6
                })
            })
            .collect();
        assert_eq!(
            halved_candidates.len(),
            1,
            "exactly one parent's outgoing weights should be halved (found {})",
            halved_candidates.len()
        );
        let parent_id = halved_candidates[0];

        // The new child is the patch node with the highest ID (last allocated).
        let child_id = g
            .nodes
            .iter()
            .filter(|n| n.patch.is_some())
            .map(|n| n.id)
            .max()
            .unwrap();
        assert_ne!(child_id, parent_id);

        // Child's outgoing edges must mirror the parent's (same targets, half the original weight).
        for (_, to, w_before) in before.iter().filter(|(f, _, _)| *f == parent_id) {
            let child_w = g
                .connections
                .iter()
                .find(|c| c.from_node == child_id && c.to_node == *to && c.enabled)
                .map(|c| c.weight);
            assert!(
                child_w.is_some(),
                "child should have an outgoing edge to target {}",
                to
            );
            let diff = (child_w.unwrap() - w_before * 0.5).abs();
            assert!(
                diff < 1e-6,
                "child weight to {} should be {} (half of {}), got {}",
                to,
                w_before * 0.5,
                w_before,
                child_w.unwrap()
            );
        }
    }

    #[test]
    fn warm_patch_falls_back_to_cold_when_no_parent() {
        // Start with a genome that has NO patches (just nodes/connections by
        // the test scaffold) and call add_patch_warm. It should fall back to
        // cold add_patch_matcher and still produce a new patch node.
        let mut rng = StdRng::seed_from_u64(0xC1);
        let mut tracker = InnovationTracker::new(784 + 1 + 10);
        // Build a minimal patchless genome manually.
        let mut g = Genome::new_with_patches(
            784,
            10,
            28,
            0,
            5,
            PatchInit::Spatial,
            0,
            &mut tracker,
            &mut rng,
        );
        assert_eq!(
            g.nodes.iter().filter(|n| n.patch.is_some()).count(),
            0,
            "scaffold should have zero patches"
        );

        let config = config_with_warm();
        let added = add_patch_warm(&mut g, &mut tracker, &config, &mut rng);
        assert!(added, "should fall back and still add a patch");
        let patches = g.nodes.iter().filter(|n| n.patch.is_some()).count();
        assert_eq!(patches, 1, "fallback should produce one cold patch");
    }

    #[test]
    fn warm_patch_preserves_dag_invariant() {
        // Warm insert must never introduce a cycle. Construct a normal genome,
        // fire many warm-inserts, verify the resulting genome is still a DAG.
        let (mut g, mut tracker) = seeded_genome(8, 0, 0xD1);
        let config = config_with_warm();
        let mut rng = StdRng::seed_from_u64(0xD2);
        for _ in 0..50 {
            let _ = add_patch_warm(&mut g, &mut tracker, &config, &mut rng);
        }
        // Sanitize should report 0 cycle breaks: warm-insert can't create cycles
        // because the child is a freshly-allocated node with only outgoing edges
        // to existing-non-source targets.
        let breaks = g.sanitize();
        assert_eq!(
            breaks, 0,
            "warm-insert never introduces cycles, expected 0 cycle breaks, got {}",
            breaks
        );
    }
}
