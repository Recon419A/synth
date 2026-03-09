use rand::Rng;
use rand::seq::IndexedRandom;
use std::collections::{HashMap, HashSet, VecDeque};

use super::connection::ConnectionGene;
use super::genome::Genome;
use super::innovation::InnovationTracker;
use super::node::{Activation, NodeGene, NodeKind};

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
            adjacency.entry(conn.from_node).or_default().push(conn.to_node);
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

    // Collect valid source nodes (anything) and target nodes (non-input, non-bias)
    let sources: Vec<u32> = genome.nodes.iter().map(|n| n.id).collect();
    let targets: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| n.kind != NodeKind::Input && n.kind != NodeKind::Bias)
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
pub fn add_node(
    genome: &mut Genome,
    tracker: &mut InnovationTracker,
    rng: &mut impl Rng,
) -> bool {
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
}
