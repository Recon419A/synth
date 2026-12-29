use rand::{Rng, RngExt};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::genome::Genome;
use super::node::NodeKind;

static DANGLING_PRUNES: AtomicUsize = AtomicUsize::new(0);

/// How many dangling connections crossover has pruned so far in this process.
/// If this stays at 0, the connection/node invariant holds across the run.
pub fn dangling_prune_count() -> usize {
    DANGLING_PRUNES.load(Ordering::Relaxed)
}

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
        if node.kind == NodeKind::Input
            || node.kind == NodeKind::Bias
            || node.kind == NodeKind::Output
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
            if chosen.patch.is_some()
                && let Some(b_node) = b_node_map.get(&node.id)
                && b_node.patch.is_some()
                && rng.random::<f32>() < 0.5
            {
                chosen.patch = b_node.patch.clone();
            }
            child_nodes.push(chosen);
        }
    }
    // Add any hidden nodes from parent_b that we need but parent_a doesn't have
    let a_ids: HashSet<u32> = parent_a.nodes.iter().map(|n| n.id).collect();
    for &id in &needed_ids {
        if !a_ids.contains(&id)
            && let Some(node) = b_node_map.get(&id)
        {
            child_nodes.push((*node).clone());
        }
    }
    child_nodes.sort_by_key(|n| n.id);

    // Defensive: drop any connection referencing a node not in child_nodes.
    // This shouldn't happen given the invariants above (matching genes
    // guarantee both parents have the from/to; disjoint A means parent_a
    // has them) — but we've observed rare cases after many generations of
    // patch evolution. Pruning is safe (the bad connection couldn't have
    // contributed anyway) and the global counter lets us notice if this
    // ever fires.
    let node_ids: HashSet<u32> = child_nodes.iter().map(|n| n.id).collect();
    let mut pruned = 0usize;
    child_connections.retain(|c| {
        let ok = node_ids.contains(&c.from_node) && node_ids.contains(&c.to_node);
        if !ok {
            pruned += 1;
        }
        ok
    });
    if pruned > 0 {
        DANGLING_PRUNES.fetch_add(pruned, Ordering::Relaxed);
    }

    Genome {
        nodes: child_nodes,
        connections: child_connections,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::connection::ConnectionGene;
    use crate::genome::node::{Activation, NodeGene, NodeKind};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn node(id: u32, kind: NodeKind) -> NodeGene {
        NodeGene {
            id,
            kind,
            activation: Activation::Identity,
            patch: None,
        }
    }

    fn conn(innov: u32, from: u32, to: u32, weight: f32, enabled: bool) -> ConnectionGene {
        ConnectionGene {
            innovation: innov,
            from_node: from,
            to_node: to,
            weight,
            enabled,
        }
    }

    /// Skeleton: input 0, bias 1, hidden 2, output 3.
    fn skeleton_with(connections: Vec<ConnectionGene>) -> Genome {
        Genome {
            nodes: vec![
                node(0, NodeKind::Input),
                node(1, NodeKind::Bias),
                node(2, NodeKind::Hidden),
                node(3, NodeKind::Output),
            ],
            connections,
        }
    }

    #[test]
    fn crossover_inherits_matching_genes() {
        let parent_a = skeleton_with(vec![conn(0, 0, 2, 0.1, true), conn(1, 2, 3, 0.2, true)]);
        let parent_b = skeleton_with(vec![
            conn(0, 0, 2, 0.9, true), // matching innov 0, different weight
            conn(1, 2, 3, 0.8, true), // matching innov 1
        ]);
        let mut rng = StdRng::seed_from_u64(7);
        let child = crossover(&parent_a, &parent_b, 0.0, &mut rng);
        // Matching genes survive (innovations 0 and 1).
        let innovs: std::collections::HashSet<u32> =
            child.connections.iter().map(|c| c.innovation).collect();
        assert!(innovs.contains(&0));
        assert!(innovs.contains(&1));
        assert_eq!(child.connections.len(), 2);
    }

    #[test]
    fn crossover_keeps_disjoint_genes_from_fitter_parent() {
        // parent_a (fitter) has an extra connection that B doesn't.
        // It must survive in the child as a disjoint gene from A.
        let parent_a = skeleton_with(vec![
            conn(0, 0, 2, 0.1, true),
            conn(1, 2, 3, 0.2, true),
            conn(2, 1, 3, 0.3, true), // disjoint to A: bias→output, innov 2
        ]);
        let parent_b = skeleton_with(vec![conn(0, 0, 2, 0.9, true), conn(1, 2, 3, 0.8, true)]);
        let mut rng = StdRng::seed_from_u64(11);
        let child = crossover(&parent_a, &parent_b, 0.0, &mut rng);
        let has_disjoint = child.connections.iter().any(|c| c.innovation == 2);
        assert!(
            has_disjoint,
            "disjoint gene from fitter parent must survive"
        );
    }

    #[test]
    fn crossover_drops_disjoint_genes_from_less_fit_parent() {
        // parent_b (less fit) has innov 99 that A doesn't. Must be dropped.
        let parent_a = skeleton_with(vec![conn(0, 0, 2, 0.1, true), conn(1, 2, 3, 0.2, true)]);
        let parent_b = skeleton_with(vec![
            conn(0, 0, 2, 0.9, true),
            conn(1, 2, 3, 0.8, true),
            conn(99, 1, 3, 0.5, true), // disjoint to B
        ]);
        let mut rng = StdRng::seed_from_u64(13);
        let child = crossover(&parent_a, &parent_b, 0.0, &mut rng);
        let has_99 = child.connections.iter().any(|c| c.innovation == 99);
        assert!(
            !has_99,
            "disjoint gene from less-fit parent must not appear"
        );
    }

    #[test]
    fn crossover_inherits_excess_genes_from_fitter() {
        // Fitter A has high-innov genes B doesn't reach.
        let parent_a = skeleton_with(vec![
            conn(0, 0, 2, 0.1, true),
            conn(1, 2, 3, 0.2, true),
            conn(50, 1, 3, 0.4, true),
            conn(51, 1, 2, 0.5, true),
        ]);
        let parent_b = skeleton_with(vec![conn(0, 0, 2, 0.9, true), conn(1, 2, 3, 0.8, true)]);
        let mut rng = StdRng::seed_from_u64(17);
        let child = crossover(&parent_a, &parent_b, 0.0, &mut rng);
        for innov in &[50u32, 51] {
            assert!(
                child.connections.iter().any(|c| c.innovation == *innov),
                "excess gene innov={} should survive from fitter parent",
                innov
            );
        }
    }

    #[test]
    fn crossover_child_has_no_dangling_connections() {
        // Build two parents with the same node IDs but different connection patterns.
        // Crossover output must never have a connection whose endpoints aren't in nodes.
        let parent_a = skeleton_with(vec![conn(0, 0, 2, 0.1, true), conn(1, 2, 3, 0.2, true)]);
        let parent_b = skeleton_with(vec![conn(0, 0, 2, 0.9, true), conn(1, 2, 3, 0.8, true)]);
        let mut rng = StdRng::seed_from_u64(19);
        let child = crossover(&parent_a, &parent_b, 0.0, &mut rng);
        let node_ids: std::collections::HashSet<u32> = child.nodes.iter().map(|n| n.id).collect();
        for c in &child.connections {
            assert!(
                node_ids.contains(&c.from_node),
                "from_node {} dangling",
                c.from_node
            );
            assert!(
                node_ids.contains(&c.to_node),
                "to_node {} dangling",
                c.to_node
            );
        }
    }

    #[test]
    fn sticky_disabled_inheritance_obeys_probability() {
        // Half-disabled matching gene, disable_inheritance_prob=1.0: child must inherit disabled.
        let parent_a = skeleton_with(vec![
            conn(0, 0, 2, 0.1, false), // disabled in A
            conn(1, 2, 3, 0.2, true),
        ]);
        let parent_b = skeleton_with(vec![
            conn(0, 0, 2, 0.9, true), // enabled in B (matching)
            conn(1, 2, 3, 0.8, true),
        ]);
        let mut rng = StdRng::seed_from_u64(23);
        let child = crossover(&parent_a, &parent_b, 1.0, &mut rng);
        let innov0 = child
            .connections
            .iter()
            .find(|c| c.innovation == 0)
            .unwrap();
        assert!(
            !innov0.enabled,
            "with disable_inheritance_prob=1.0, child must inherit disabled"
        );
    }
}
