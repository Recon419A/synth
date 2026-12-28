//! Gradient-guided rewiring: move edges to where the loss wants them.
//!
//! Classic NEAT adds edges at random and lets selection sort them out. With
//! thousands of edges and a noisy accuracy signal, selection cannot see the
//! effect of one edge. SGD can: the gradient of an absent edge is available
//! almost for free. This is the drop/grow idea of RigL (Evci et al., 2020) and
//! SET (Mocanu et al., 2018) as an operation on genomes. Unlike those, it can
//! also work without layers: with `Scope::AnyForward` an edge may join any two
//! nodes that respect the current topological order.

use std::collections::{HashMap, HashSet};

use rand::{Rng, RngExt};

use super::connection::ConnectionGene;
use super::genome::Genome;
use super::innovation::InnovationTracker;
use crate::network::probe::Probe;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Growth {
    /// Largest |gradient| among absent edges.
    Gradient,
    /// Uniformly random absent edges (the control).
    Random,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Only input -> hidden edges move; the layers stay as they were built.
    InputToHidden,
    /// Any non-bias edge may go, and any forward edge may appear: skips,
    /// hidden -> hidden, new depth.
    AnyForward,
}

/// Replace the least useful `fraction` of in-scope edges with new ones, keeping
/// the edge count fixed. Usefulness is |weight| * mean |source activation|.
/// New edges start at weight 0, so growing them does not change the function.
/// `probe` must come from a network compiled from this genome. Returns the
/// number of edges moved.
pub fn rewire(
    genome: &mut Genome,
    probe: &Probe,
    growth: Growth,
    scope: Scope,
    fraction: f32,
    tracker: &mut InnovationTracker,
    rng: &mut impl Rng,
) -> usize {
    let topo: HashMap<u32, usize> = probe
        .topo_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    // Bias edges are never moved; the bias is the last pre-hidden topo index.
    let n_inputs = probe.first_target - 1;
    let patches: HashSet<u32> = genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .map(|n| n.id)
        .collect();
    let in_scope = |from: usize, to: usize| match scope {
        Scope::InputToHidden => from < n_inputs && to < probe.n_sources,
        Scope::AnyForward => from != n_inputs,
    };

    // Rank present edges, least useful first.
    let mut present: Vec<(f32, usize)> = genome
        .connections
        .iter()
        .enumerate()
        .filter(|(_, c)| c.enabled && in_scope(topo[&c.from_node], topo[&c.to_node]))
        .map(|(i, c)| (c.weight.abs() * probe.activity[topo[&c.from_node]], i))
        .collect();
    present.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n_move = (present.len() as f32 * fraction) as usize;

    // Edges about to be dropped still count as existing: regrowing one
    // immediately would be a wasted move.
    let existing: HashSet<(usize, usize)> = genome
        .connections
        .iter()
        .map(|c| (topo[&c.from_node], topo[&c.to_node]))
        .collect();

    let targets: Vec<usize> = (probe.first_target..probe.topo_ids.len())
        .filter(|&t| !patches.contains(&probe.topo_ids[t]))
        .collect();
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for &to in &targets {
        for (from, g) in probe.row(to)[..to.min(probe.n_sources)].iter().enumerate() {
            if in_scope(from, to) && !existing.contains(&(from, to)) {
                let score = match growth {
                    Growth::Gradient => g.abs(),
                    Growth::Random => rng.random::<f32>(),
                };
                if score > 0.0 {
                    candidates.push((score, from, to));
                }
            }
        }
    }
    let n_move = n_move.min(candidates.len());
    if n_move == 0 {
        return 0;
    }
    candidates.select_nth_unstable_by(n_move - 1, |a, b| b.0.total_cmp(&a.0));
    candidates.truncate(n_move);

    // Delete rather than disable, so repeated rewiring doesn't bloat the genome.
    let drop: HashSet<usize> = present[..n_move].iter().map(|&(_, i)| i).collect();
    let mut index = 0;
    genome.connections.retain(|_| {
        index += 1;
        !drop.contains(&(index - 1))
    });
    for (_, from, to) in candidates {
        let (from, to) = (probe.topo_ids[from], probe.topo_ids[to]);
        genome.connections.push(ConnectionGene {
            innovation: tracker.get_connection_innovation(from, to),
            from_node: from,
            to_node: to,
            weight: 0.0,
            enabled: true,
        });
    }
    genome.connections.sort_by_key(|c| c.innovation);
    n_move
}

impl Genome {
    /// Number of enabled edges, bias edges included.
    pub fn enabled_connections(&self) -> usize {
        self.connections.iter().filter(|c| c.enabled).count()
    }

    /// Longest input-to-output path, in edges. 1 = linear classifier,
    /// 2 = one hidden layer. Bias edges don't count.
    pub fn depth(&self) -> usize {
        let net = crate::network::phenotype::Network::from_genome(self);
        let mut d: Vec<Option<usize>> = vec![None; net.node_count];
        d[..net.input_count].fill(Some(0));
        let index: HashMap<u32, usize> = net
            .topo_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); net.node_count];
        for c in self.connections.iter().filter(|c| c.enabled) {
            incoming[index[&c.to_node]].push(index[&c.from_node]);
        }
        for t in net.input_bias_count..net.node_count {
            d[t] = incoming[t]
                .iter()
                .filter_map(|&s| d[s])
                .max()
                .map(|x| x + 1);
        }
        d[net.output_start..]
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::phenotype::Network;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn seeded() -> (Genome, InnovationTracker, StdRng) {
        let mut rng = StdRng::seed_from_u64(7);
        let mut tracker = InnovationTracker::new(16 + 1 + 6 + 3);
        let g = Genome::new_seeded(16, 3, &[4, 2], 0.4, 0.5, &mut tracker, &mut rng);
        tracker.new_generation();
        (g, tracker, rng)
    }

    fn example() -> Vec<f32> {
        (0..16)
            .map(|i| if i % 3 == 0 { 0.0 } else { 0.1 * i as f32 })
            .collect()
    }

    #[test]
    fn rewiring_keeps_budget_dag_and_uniqueness() {
        for growth in [Growth::Gradient, Growth::Random] {
            for scope in [Scope::InputToHidden, Scope::AnyForward] {
                let (mut g, mut tracker, mut rng) = seeded();
                let before = g.enabled_connections();
                let x = example();
                for _ in 0..20 {
                    let p = Network::from_genome(&g).probe([(&x[..], 1)].into_iter());
                    rewire(&mut g, &p, growth, scope, 0.3, &mut tracker, &mut rng);
                    tracker.new_generation();
                    assert_eq!(g.clone().sanitize(), 0, "introduced a cycle");
                }
                assert_eq!(g.enabled_connections(), before);
                let unique: HashSet<_> = g
                    .connections
                    .iter()
                    .map(|c| (c.from_node, c.to_node))
                    .collect();
                assert_eq!(unique.len(), g.connections.len());
            }
        }
    }

    #[test]
    fn grown_edges_do_not_change_the_function() {
        let (g, _, _) = seeded();
        let x = example();
        let before = Network::from_genome(&g).forward(&x).to_vec();
        let p = Network::from_genome(&g).probe([(&x[..], 1)].into_iter());
        let mut grown = g.clone();
        for (k, t) in (p.first_target..p.topo_ids.len()).enumerate() {
            for s in 0..t.min(p.n_sources) {
                let (from, to) = (p.topo_ids[s], p.topo_ids[t]);
                if !g
                    .connections
                    .iter()
                    .any(|c| (c.from_node, c.to_node) == (from, to))
                {
                    grown.connections.push(ConnectionGene {
                        innovation: 1_000 + (k * 100 + s) as u32,
                        from_node: from,
                        to_node: to,
                        weight: 0.0,
                        enabled: true,
                    });
                }
            }
        }
        let after = Network::from_genome(&grown).forward(&x).to_vec();
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    /// The probe must report the true loss gradient for edges that don't exist:
    /// check against finite differences on genomes where the edge was added.
    #[test]
    fn probed_gradient_of_absent_edge_matches_finite_difference() {
        let (g, _, _) = seeded();
        let x = example();
        let p = Network::from_genome(&g).probe([(&x[..], 1)].into_iter());
        let mut checked = 0;
        for t in p.first_target..p.topo_ids.len() {
            for s in 0..t.min(p.n_sources) {
                let (from, to) = (p.topo_ids[s], p.topo_ids[t]);
                if g.connections
                    .iter()
                    .any(|c| (c.from_node, c.to_node) == (from, to))
                {
                    continue;
                }
                let loss = |w: f32| {
                    let mut g2 = g.clone();
                    g2.connections.push(ConnectionGene {
                        innovation: u32::MAX,
                        from_node: from,
                        to_node: to,
                        weight: w,
                        enabled: true,
                    });
                    -(Network::from_genome(&g2).forward(&x)[1] as f64).ln()
                };
                let eps = 1e-2;
                let numeric = (loss(eps) - loss(-eps)) / (2.0 * eps as f64);
                let probed = p.row(t)[s] as f64;
                assert!(
                    (numeric - probed).abs() < 1e-2,
                    "edge {from}->{to}: numeric {numeric} probed {probed}"
                );
                checked += usize::from(probed.abs() > 1e-2);
            }
        }
        assert!(checked > 10, "only {checked} non-trivial gradients");
    }

    #[test]
    fn depth_counts_the_longest_path() {
        let (g, _, _) = seeded();
        assert_eq!(g.depth(), 3);
    }
}
