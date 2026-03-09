use rand::Rng;

use super::connection::ConnectionGene;
use super::innovation::InnovationTracker;
use super::node::{Activation, NodeGene, NodeKind};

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
            });
        }

        // Bias node: ID = input_count
        let bias_id = input_count;
        nodes.push(NodeGene {
            id: bias_id,
            kind: NodeKind::Bias,
            activation: Activation::Identity,
        });

        // Output nodes: IDs input_count+1 .. input_count+1+output_count
        for i in 0..output_count {
            nodes.push(NodeGene {
                id: input_count + 1 + i,
                kind: NodeKind::Output,
                activation: Activation::Identity,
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

    /// Create a seeded genome with a sparse hidden layer: input→hidden→output.
    /// Each hidden node connects to a random subset of inputs (fraction = hidden_input_fraction).
    /// All hidden nodes connect to all outputs. No direct input→output skip connections.
    pub fn new_seeded(
        input_count: u32,
        output_count: u32,
        hidden_count: u32,
        hidden_input_fraction: f32,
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
            });
        }

        // Bias node: ID = input_count
        let bias_id = input_count;
        nodes.push(NodeGene {
            id: bias_id,
            kind: NodeKind::Bias,
            activation: Activation::Identity,
        });

        // Hidden nodes: IDs input_count+1 .. input_count+1+hidden_count
        let hidden_start = input_count + 1;
        for i in 0..hidden_count {
            nodes.push(NodeGene {
                id: hidden_start + i,
                kind: NodeKind::Hidden,
                activation: Activation::ReLU,
            });
        }

        // Output nodes: IDs input_count+1+hidden_count .. input_count+1+hidden_count+output_count
        let output_start = hidden_start + hidden_count;
        for i in 0..output_count {
            nodes.push(NodeGene {
                id: output_start + i,
                kind: NodeKind::Output,
                activation: Activation::Identity,
            });
        }

        let mut connections = Vec::new();

        // Sparse input→hidden: each hidden node connects to a random subset of inputs
        for h in 0..hidden_count {
            let hidden_id = hidden_start + h;
            for inp in 0..input_count {
                if rng.random::<f32>() < hidden_input_fraction {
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

        // Bias→hidden: bias connects to all hidden nodes
        for h in 0..hidden_count {
            let hidden_id = hidden_start + h;
            let innov = tracker.get_connection_innovation(bias_id, hidden_id);
            connections.push(ConnectionGene {
                innovation: innov,
                from_node: bias_id,
                to_node: hidden_id,
                weight: rng.random::<f32>() * 2.0 - 1.0,
                enabled: true,
            });
        }

        // Full hidden→output: all hidden nodes connect to all output nodes
        for h in 0..hidden_count {
            let hidden_id = hidden_start + h;
            for o in 0..output_count {
                let output_id = output_start + o;
                let innov = tracker.get_connection_innovation(hidden_id, output_id);
                connections.push(ConnectionGene {
                    innovation: innov,
                    from_node: hidden_id,
                    to_node: output_id,
                    weight: rng.random::<f32>() * 2.0 - 1.0,
                    enabled: true,
                });
            }
        }

        // Bias→output: bias connects to all output nodes
        for o in 0..output_count {
            let output_id = output_start + o;
            let innov = tracker.get_connection_innovation(bias_id, output_id);
            connections.push(ConnectionGene {
                innovation: innov,
                from_node: bias_id,
                to_node: output_id,
                weight: rng.random::<f32>() * 2.0 - 1.0,
                enabled: true,
            });
        }

        connections.sort_by_key(|c| c.innovation);

        Genome { nodes, connections }
    }
}
