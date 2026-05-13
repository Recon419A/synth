use rand::Rng;
use std::collections::HashSet;

use super::genome::Genome;
use super::node::NodeKind;

/// NEAT-style crossover. `parent_a` is the fitter parent.
/// Matching genes: randomly inherited from either parent.
/// Disjoint/excess genes: inherited from the fitter parent only.
///
/// `disable_inheritance_prob`: NEAT-classic sticky-disabled rule. When
/// matching genes have at least one parent disabled, the child inherits
/// disabled with this probability; otherwise the normal 50/50 random pick
/// stands. Set 0.0 to recover prior behavior, 0.75 for NEAT-classic.
pub fn crossover(
    parent_a: &Genome,
    parent_b: &Genome,
    disable_inheritance_prob: f32,
    rng: &mut impl Rng,
) -> Genome {
    let mut child_connections = Vec::new();

    let mut i = 0;
    let mut j = 0;

    while i < parent_a.connections.len() && j < parent_b.connections.len() {
        let a_innov = parent_a.connections[i].innovation;
        let b_innov = parent_b.connections[j].innovation;

        if a_innov == b_innov {
            // Matching gene: randomly pick from either parent
            let mut chosen = if rng.random::<f32>() < 0.5 {
                parent_a.connections[i].clone()
            } else {
                parent_b.connections[j].clone()
            };
            // Sticky-disabled: if either parent has the gene disabled,
            // bias the child toward inheriting disabled.
            let either_disabled =
                !parent_a.connections[i].enabled || !parent_b.connections[j].enabled;
            if either_disabled
                && disable_inheritance_prob > 0.0
                && rng.random::<f32>() < disable_inheritance_prob
            {
                chosen.enabled = false;
            }
            child_connections.push(chosen);
            i += 1;
            j += 1;
        } else if a_innov < b_innov {
            // Disjoint from fitter parent: inherit
            child_connections.push(parent_a.connections[i].clone());
            i += 1;
        } else {
            // Disjoint from less-fit parent: skip
            j += 1;
        }
    }

    // Excess genes from fitter parent
    while i < parent_a.connections.len() {
        child_connections.push(parent_a.connections[i].clone());
        i += 1;
    }

    // Collect all node IDs referenced by child connections
    let mut needed_ids: HashSet<u32> = HashSet::new();
    for conn in &child_connections {
        needed_ids.insert(conn.from_node);
        needed_ids.insert(conn.to_node);
    }
    // Always include all input, bias, and output nodes
    for node in &parent_a.nodes {
        if node.kind == NodeKind::Input || node.kind == NodeKind::Bias || node.kind == NodeKind::Output
        {
            needed_ids.insert(node.id);
        }
    }

    // Build child nodes from fitter parent, falling back to parent_b for missing hidden nodes.
    // For matching patch nodes (both parents have a node with the same id and patch.is_some()),
    // randomly inherit the patch params from either parent — analogous to how matching
    // Connection genes are picked.
    let mut child_nodes = Vec::new();
    let b_node_map: std::collections::HashMap<u32, _> =
        parent_b.nodes.iter().map(|n| (n.id, n)).collect();
    for node in &parent_a.nodes {
        if needed_ids.contains(&node.id) {
            let mut chosen = node.clone();
            if chosen.patch.is_some() {
                if let Some(b_node) = b_node_map.get(&node.id) {
                    if b_node.patch.is_some() && rng.random::<f32>() < 0.5 {
                        chosen.patch = b_node.patch.clone();
                    }
                }
            }
            child_nodes.push(chosen);
        }
    }
    // Add any hidden nodes from parent_b that we need but parent_a doesn't have
    let a_ids: HashSet<u32> = parent_a.nodes.iter().map(|n| n.id).collect();
    for &id in &needed_ids {
        if !a_ids.contains(&id) {
            if let Some(node) = b_node_map.get(&id) {
                child_nodes.push((*node).clone());
            }
        }
    }
    child_nodes.sort_by_key(|n| n.id);

    Genome {
        nodes: child_nodes,
        connections: child_connections,
    }
}
