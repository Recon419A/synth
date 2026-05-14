use std::collections::HashMap;

pub struct InnovationTracker {
    next_innovation: u32,
    next_node_id: u32,
    connection_history: HashMap<(u32, u32), u32>,
    node_history: HashMap<u32, u32>,
}

impl InnovationTracker {
    /// Create a tracker with node IDs 0..reserved_node_ids already taken.
    pub fn new(reserved_node_ids: u32) -> Self {
        InnovationTracker {
            next_innovation: 0,
            next_node_id: reserved_node_ids,
            connection_history: HashMap::new(),
            node_history: HashMap::new(),
        }
    }

    /// Get or assign an innovation number for a connection.
    /// Same (from, to) pair within one generation reuses the same number.
    pub fn get_connection_innovation(&mut self, from: u32, to: u32) -> u32 {
        if let Some(&innov) = self.connection_history.get(&(from, to)) {
            innov
        } else {
            let innov = self.next_innovation;
            self.next_innovation += 1;
            self.connection_history.insert((from, to), innov);
            innov
        }
    }

    /// Get or assign a node ID for splitting a connection.
    pub fn get_node_id_for_split(&mut self, connection_innovation: u32) -> u32 {
        if let Some(&id) = self.node_history.get(&connection_innovation) {
            id
        } else {
            let id = self.next_node_id;
            self.next_node_id += 1;
            self.node_history.insert(connection_innovation, id);
            id
        }
    }

    /// Clear per-generation history. Call at start of each generation.
    pub fn new_generation(&mut self) {
        self.connection_history.clear();
        self.node_history.clear();
    }

    pub fn current_innovation(&self) -> u32 {
        self.next_innovation
    }

    /// Allocate a fresh node ID for a patch-matcher node. Unlike
    /// `get_node_id_for_split`, this is unconditional — every call returns a
    /// new ID. Used for seeded patch genomes where ID-deduping across genomes
    /// in a generation doesn't help (each genome's patches are independent).
    pub fn allocate_patch_node_id(&mut self) -> u32 {
        let id = self.next_node_id;
        self.next_node_id += 1;
        id
    }

    /// Ensure subsequent allocations return IDs strictly greater than `id`.
    /// Called by `Genome::new_with_patches` after assigning locally-computed
    /// hidden/output node IDs so the tracker doesn't later collide with them
    /// in `allocate_patch_node_id`. Without this, a small-genome run can have
    /// the tracker return an ID that already exists as an output node,
    /// producing two `NodeGene`s with the same id in `genome.nodes`.
    pub fn advance_past(&mut self, id: u32) {
        if self.next_node_id <= id {
            self.next_node_id = id + 1;
        }
    }
}
