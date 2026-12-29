use std::collections::HashMap;

use crate::genome::genome::Genome;
use crate::genome::node::{Activation, NodeKind};

/// Hot-path connection data: 8 bytes, cache-friendly.
/// Weight is stored inline to avoid a separate random access.
///
/// `peer_idx` is the end of the edge that isn't implied by the range the
/// connection sits in: the *target* for input edges (grouped by source, see
/// `Network::input_edge_ranges`), the *source* for all others (grouped by
/// target, see `Network::conn_ranges`).
#[derive(Clone, Debug)]
#[repr(C)]
pub struct HotConnection {
    pub peer_idx: u32,
    pub weight: f32,
}

/// Hot-path patch fan-in entry: one input-topo-position + inline weight.
/// Same 8-byte shape as `HotConnection` for cache parity.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct PatchEntry {
    pub input_topo_idx: u32,
    pub weight: f32,
}

/// Per-network patch-matcher data, sized by the number of patch nodes.
/// Empty when the genome contains no patch nodes — non-patch networks
/// pay only `Vec` overhead and a zero-length range lookup.
pub struct PatchTopo {
    /// Topo indices of patch nodes, ascending (one per patch node).
    pub node_indices: Vec<u32>,
    /// Packed (input_topo_idx, weight) entries; `entries[ranges[p].0..ranges[p].1]`
    /// is patch `p`'s fan-in.
    pub entries: Vec<PatchEntry>,
    /// For each patch node `p`, range `[start, end)` into `entries`.
    pub ranges: Vec<(u32, u32)>,
    /// Per-patch-node bias (parallels `node_indices`).
    pub biases: Vec<f32>,
    /// Cold-path: for each patch node, the genome node index it came from.
    /// Used by weight write-back. Same length as `node_indices`.
    pub genome_node_indices: Vec<u32>,
}

impl PatchTopo {
    fn new() -> Self {
        PatchTopo {
            node_indices: Vec::new(),
            entries: Vec::new(),
            ranges: Vec::new(),
            biases: Vec::new(),
            genome_node_indices: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.node_indices.is_empty()
    }
}

pub struct Network {
    pub input_count: usize,
    pub output_count: usize,
    pub node_count: usize,
    /// Number of input + bias nodes (contiguous at start of topo order).
    pub input_bias_count: usize,
    /// Genome node id at each topo index.
    pub topo_ids: Vec<u32>,
    pub activations: Vec<Activation>,
    pub node_kinds: Vec<NodeKind>,
    /// Hot-path connection data. Edges leaving an input or bias node come first,
    /// grouped by source; all other edges follow, grouped by target.
    ///
    /// The split is what makes training cheap: about 80% of MNIST pixels are
    /// zero, and an edge from a zero input contributes nothing to the forward
    /// sum *and* has a zero gradient, so whole source groups can be skipped in
    /// both directions with no approximation.
    pub connections: Vec<HotConnection>,
    /// For each input/bias topo index, the range of `connections` leaving it.
    pub input_edge_ranges: Vec<(u32, u32)>,
    /// For each topo index, the range of non-input `connections` that feed it.
    pub conn_ranges: Vec<(usize, usize)>,
    /// Scratch: input/bias topo indices with a non-zero value in the last
    /// forward pass and at least one outgoing edge.
    pub active_inputs: Vec<u32>,
    /// Cold-path: maps each compiled connection back to its genome connection index.
    /// Same length and order as `connections`. Only used in write_weights_to_genome().
    pub genome_conn_indices: Vec<u32>,
    /// Patch-matcher fan-in (empty when no patch nodes exist in the genome).
    pub patches: PatchTopo,
    /// For each topo index, `true` iff that node is a patch matcher. Drives the
    /// forward/backward branch.
    pub is_patch_node: Vec<bool>,
    /// For each topo index, index into `patches.node_indices` if it's a patch
    /// matcher; ignored otherwise. Avoids a search in the hot path.
    pub patch_slot: Vec<u32>,
    pub pre_activations: Vec<f32>,
    pub post_activations: Vec<f32>,
    pub gradients: Vec<f32>,
    pub softmax_output: Vec<f32>,
    /// Topo index where output nodes begin.
    pub output_start: usize,
    pub connection_count: usize,

    // ---- Batched-SGD gradient accumulators (zero-cost when only online training is used).
    // Parallel to `connections`, `patches.entries`, `patches.biases`.
    // Populated by `backward_accumulate`, consumed by `apply_accumulated`.
    pub conn_grad_accum: Vec<f32>,
    pub patch_entry_grad_accum: Vec<f32>,
    pub patch_bias_grad_accum: Vec<f32>,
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
            successors
                .get_mut(&conn.from_node)
                .unwrap()
                .push(conn.to_node);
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
        let node_kinds: Vec<NodeKind> = topo_order.iter().map(|&id| node_kind_map[&id]).collect();

        // Compile connections: sort by to_idx for conn_ranges grouping
        struct TempConn {
            from_idx: u32,
            to_idx: u32,
            weight: f32,
            genome_idx: u32,
        }
        let mut temp: Vec<TempConn> = enabled_conns
            .iter()
            .map(|&(genome_idx, conn)| TempConn {
                from_idx: node_index[&conn.from_node] as u32,
                to_idx: node_index[&conn.to_node] as u32,
                weight: conn.weight,
                genome_idx: genome_idx as u32,
            })
            .collect();
        // Input edges first (by source), then the rest (by target).
        temp.sort_by_key(|c| {
            let from_input = (c.from_idx as usize) < input_bias_count;
            (!from_input, if from_input { c.from_idx } else { c.to_idx })
        });
        let input_edge_count = temp
            .iter()
            .take_while(|c| (c.from_idx as usize) < input_bias_count)
            .count();

        let mut connections = Vec::with_capacity(temp.len());
        let mut genome_conn_indices = Vec::with_capacity(temp.len());
        for (k, tc) in temp.iter().enumerate() {
            connections.push(HotConnection {
                peer_idx: if k < input_edge_count {
                    tc.to_idx
                } else {
                    tc.from_idx
                },
                weight: tc.weight,
            });
            genome_conn_indices.push(tc.genome_idx);
        }

        let mut input_edge_ranges = vec![(0u32, 0u32); input_bias_count];
        for (k, tc) in temp[..input_edge_count].iter().enumerate() {
            let r = &mut input_edge_ranges[tc.from_idx as usize];
            if r.1 == 0 {
                r.0 = k as u32;
            }
            r.1 = k as u32 + 1;
        }

        // Build per-node connection ranges
        let node_count = topo_order.len();
        let mut conn_ranges = vec![(0usize, 0usize); node_count];
        let mut i = input_edge_count;
        while i < temp.len() {
            let to = temp[i].to_idx as usize;
            let start = i;
            while i < temp.len() && temp[i].to_idx as usize == to {
                i += 1;
            }
            conn_ranges[to] = (start, i);
        }

        let connection_count = connections.len();

        // Compile patch-matcher nodes.
        let mut patches = PatchTopo::new();
        let mut is_patch_node = vec![false; node_count];
        let mut patch_slot = vec![0u32; node_count];

        // Build genome_node_idx_map: node id -> index in genome.nodes
        let genome_node_idx_map: HashMap<u32, usize> = genome
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i))
            .collect();

        // Which node IDs appear as the source of any enabled outgoing connection?
        // Used to skip orphaned patches — patches whose only outgoing edges have
        // been pruned. Compiling them as patch nodes is wasted work; their pre-
        // and post-activations would be computed but consumed by nothing.
        // Treating them as scalar nodes (zero conn_ranges → pre_act = 0,
        // post_act = ReLU(0) = 0) is equally correct and slightly cheaper.
        let nodes_with_outgoing: std::collections::HashSet<u32> = genome
            .connections
            .iter()
            .filter(|c| c.enabled)
            .map(|c| c.from_node)
            .collect();

        // Walk patch nodes in topo order so node_indices is ascending.
        for (topo_idx, &node_id) in topo_order.iter().enumerate() {
            let genome_idx = genome_node_idx_map[&node_id];
            let node = &genome.nodes[genome_idx];
            if let Some(p) = &node.patch {
                if !nodes_with_outgoing.contains(&node_id) {
                    // Orphaned patch — skip compilation.
                    continue;
                }
                let start = patches.entries.len() as u32;
                for (k, &input_id) in p.indices.iter().enumerate() {
                    // input_id must be the id of an Input node (topo position 0..input_count).
                    // Look up its topo position; for Input nodes this is just its id since
                    // inputs occupy contiguous IDs 0..input_count.
                    let input_topo = node_index[&input_id] as u32;
                    patches.entries.push(PatchEntry {
                        input_topo_idx: input_topo,
                        weight: p.weights[k],
                    });
                }
                let end = patches.entries.len() as u32;
                let slot = patches.node_indices.len() as u32;
                patches.node_indices.push(topo_idx as u32);
                patches.ranges.push((start, end));
                patches.biases.push(p.bias);
                patches.genome_node_indices.push(genome_idx as u32);
                is_patch_node[topo_idx] = true;
                patch_slot[topo_idx] = slot;
            }
        }

        let conn_count = connections.len();
        let patch_entry_count = patches.entries.len();
        let patch_bias_count = patches.biases.len();
        Network {
            input_count,
            output_count,
            node_count,
            input_bias_count,
            topo_ids: topo_order,
            activations,
            node_kinds,
            connections,
            input_edge_ranges,
            conn_ranges,
            active_inputs: Vec::with_capacity(input_bias_count),
            genome_conn_indices,
            patches,
            is_patch_node,
            patch_slot,
            pre_activations: vec![0.0; node_count],
            post_activations: vec![0.0; node_count],
            gradients: vec![0.0; node_count],
            softmax_output: vec![0.0; output_count],
            output_start,
            connection_count,
            conn_grad_accum: vec![0.0; conn_count],
            patch_entry_grad_accum: vec![0.0; patch_entry_count],
            patch_bias_grad_accum: vec![0.0; patch_bias_count],
        }
    }

    /// Write trained weights back to the genome for crossover/mutation.
    /// Updates both connection weights and any patch-matcher weights/biases.
    pub fn write_weights_to_genome(&self, genome: &mut Genome) {
        for (conn, &genome_idx) in self.connections.iter().zip(self.genome_conn_indices.iter()) {
            genome.connections[genome_idx as usize].weight = conn.weight;
        }
        // Patch weights/bias write-back.
        for (p, &node_idx) in self.patches.node_indices.iter().enumerate() {
            let _ = node_idx; // topo position, only used for forward
            let genome_idx = self.patches.genome_node_indices[p] as usize;
            let (start, end) = self.patches.ranges[p];
            if let Some(patch) = genome.nodes[genome_idx].patch.as_mut() {
                for (k, entry_i) in (start..end).enumerate() {
                    patch.weights[k] = self.patches.entries[entry_i as usize].weight;
                }
                patch.bias = self.patches.biases[p];
            }
        }
    }
}
