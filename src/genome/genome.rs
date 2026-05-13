use rand::Rng;

use super::connection::ConnectionGene;
use super::innovation::InnovationTracker;
use super::node::{Activation, NodeGene, NodeKind, PatchParams};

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
                    let innov =
                        tracker.get_connection_innovation(last_start + h, output_start + o);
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

    /// Total number of hidden node IDs reserved for a given layer specification.
    pub fn total_hidden_nodes(hidden_layers: &[u32]) -> u32 {
        hidden_layers.iter().sum()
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

        // Output nodes, after patches.
        let output_start = nodes.last().map(|n| n.id + 1).unwrap_or(input_count + 1);
        for i in 0..output_count {
            nodes.push(NodeGene {
                id: output_start + i,
                kind: NodeKind::Output,
                activation: Activation::Identity,
                patch: None,
            });
        }

        // Fully-connect patches and bias to outputs.
        let head_std = (2.0 / n_patches.max(1) as f32).sqrt();
        let mut connections = Vec::new();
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

        connections.sort_by_key(|c| c.innovation);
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
