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
}
