use std::collections::HashMap;

use crate::genome::genome::Genome;
use crate::genome::node::{Activation, NodeKind};

#[derive(Clone, Debug)]
pub struct CompiledConnection {
    pub from_idx: usize,
    pub to_idx: usize,
    pub weight_idx: usize,
    pub genome_conn_index: usize,
}

pub struct Network {
    pub input_count: usize,
    pub output_count: usize,
    pub node_count: usize,
    /// Number of input + bias nodes (contiguous at start of topo order).
    pub input_bias_count: usize,
    pub activations: Vec<Activation>,
    pub node_kinds: Vec<NodeKind>,
    pub connections: Vec<CompiledConnection>,
    /// For each topo index, the range [start, end) into `connections` that feed into it.
    pub conn_ranges: Vec<(usize, usize)>,
    pub weights: Vec<f32>,
    pub pre_activations: Vec<f32>,
    pub post_activations: Vec<f32>,
    pub gradients: Vec<f32>,
    pub softmax_output: Vec<f32>,
    /// Topo index where output nodes begin.
    pub output_start: usize,
    pub connection_count: usize,
}

impl Network {
    pub fn from_genome(genome: &Genome) -> Self {
        let input_count = genome
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Input)
            .count();
        let output_count = genome
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Output)
            .count();

        // Collect node metadata
        let node_kind_map: HashMap<u32, NodeKind> =
            genome.nodes.iter().map(|n| (n.id, n.kind)).collect();
        let node_activation_map: HashMap<u32, Activation> =
            genome.nodes.iter().map(|n| (n.id, n.activation)).collect();

        // Build adjacency and in-degree from enabled connections only
        let enabled_conns: Vec<(usize, &_)> = genome
            .connections
            .iter()
            .enumerate()
            .filter(|(_, c)| c.enabled)
            .collect();

        let mut in_degree: HashMap<u32, usize> = HashMap::new();
        let mut successors: HashMap<u32, Vec<u32>> = HashMap::new();
        for n in &genome.nodes {
            in_degree.insert(n.id, 0);
            successors.insert(n.id, Vec::new());
        }
        for (_, conn) in &enabled_conns {
            *in_degree.get_mut(&conn.to_node).unwrap() += 1;
            successors.get_mut(&conn.from_node).unwrap().push(conn.to_node);
        }

        // Kahn's algorithm
        let mut queue: Vec<u32> = genome
            .nodes
            .iter()
            .filter(|n| in_degree[&n.id] == 0)
            .map(|n| n.id)
            .collect();
        queue.sort();
        let mut sorted = Vec::with_capacity(genome.nodes.len());

        while let Some(node) = queue.pop() {
            sorted.push(node);
            if let Some(succs) = successors.get(&node) {
                let mut newly_ready = Vec::new();
                for &succ in succs {
                    let deg = in_degree.get_mut(&succ).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        newly_ready.push(succ);
                    }
                }
                newly_ready.sort();
                // Push in reverse so smallest ID pops first (stack is LIFO)
                for &n in newly_ready.iter().rev() {
                    queue.push(n);
                }
            }
        }

        // Partition into inputs/bias, hidden, outputs (preserving relative order)
        let mut inputs_bias = Vec::new();
        let mut hidden = Vec::new();
        let mut outputs = Vec::new();
        for &id in &sorted {
            match node_kind_map[&id] {
                NodeKind::Input | NodeKind::Bias => inputs_bias.push(id),
                NodeKind::Hidden => hidden.push(id),
                NodeKind::Output => outputs.push(id),
            }
        }
        // Sort inputs and outputs for deterministic mapping
        inputs_bias.sort();
        outputs.sort();

        let topo_order: Vec<u32> = inputs_bias
            .iter()
            .chain(hidden.iter())
            .chain(outputs.iter())
            .copied()
            .collect();

        let input_bias_count = inputs_bias.len();
        let output_start = topo_order.len() - output_count;

        // Build index map: node_id -> position in topo_order
        let node_index: HashMap<u32, usize> = topo_order
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();

        let activations: Vec<Activation> = topo_order
            .iter()
            .map(|&id| node_activation_map[&id])
            .collect();
        let node_kinds: Vec<NodeKind> = topo_order
            .iter()
            .map(|&id| node_kind_map[&id])
            .collect();

        // Compile connections
        let mut compiled = Vec::with_capacity(enabled_conns.len());
        let mut weights = Vec::with_capacity(enabled_conns.len());
        for (genome_idx, conn) in &enabled_conns {
            let from_idx = node_index[&conn.from_node];
            let to_idx = node_index[&conn.to_node];
            let weight_idx = weights.len();
            weights.push(conn.weight);
            compiled.push(CompiledConnection {
                from_idx,
                to_idx,
                weight_idx,
                genome_conn_index: *genome_idx,
            });
        }
        compiled.sort_by_key(|c| c.to_idx);

        // Build per-node connection ranges
        let node_count = topo_order.len();
        let mut conn_ranges = vec![(0usize, 0usize); node_count];
        let mut i = 0;
        while i < compiled.len() {
            let to = compiled[i].to_idx;
            let start = i;
            while i < compiled.len() && compiled[i].to_idx == to {
                i += 1;
            }
            conn_ranges[to] = (start, i);
        }

        let connection_count = compiled.len();

        Network {
            input_count,
            output_count,
            node_count,
            input_bias_count,
            activations,
            node_kinds,
            connections: compiled,
            conn_ranges,
            weights,
            pre_activations: vec![0.0; node_count],
            post_activations: vec![0.0; node_count],
            gradients: vec![0.0; node_count],
            softmax_output: vec![0.0; output_count],
            output_start,
            connection_count,
        }
    }

    /// Write trained weights back to the genome for crossover/mutation.
    pub fn write_weights_to_genome(&self, genome: &mut Genome) {
        for conn in &self.connections {
            genome.connections[conn.genome_conn_index].weight = self.weights[conn.weight_idx];
        }
    }
}
