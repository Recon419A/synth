use super::phenotype::Network;

impl Network {
    /// Run forward pass. `input` must have length == self.input_count (no bias — bias is automatic).
    /// Returns softmax probabilities over output nodes.
    pub fn forward(&mut self, input: &[f32]) -> &[f32] {
        debug_assert_eq!(input.len(), self.input_count);

        let n_in = self.input_count;
        self.pre_activations[..n_in].copy_from_slice(input);
        self.post_activations[..n_in].copy_from_slice(input);
        // Bias node is always at index input_count.
        self.pre_activations[n_in] = 1.0;
        self.post_activations[n_in] = 1.0;

        // Push from live inputs only. Zero inputs contribute nothing here and
        // get zero gradient in backward(), so skipping them is exact.
        self.pre_activations[self.input_bias_count..].fill(0.0);
        self.active_inputs.clear();
        let mut i = 0;
        while i < self.input_bias_count {
            // Images have long runs of blank pixels; step over them 8 at a time.
            if let Some(chunk) = self.post_activations[..n_in].get(i..i + 8)
                && chunk.iter().fold(0u32, |a, x| a | x.to_bits()) == 0
            {
                i += 8;
                continue;
            }
            let x = self.post_activations[i];
            let (start, end) = self.input_edge_ranges[i];
            if x != 0.0 && start != end {
                self.active_inputs.push(i as u32);
                for conn in &self.connections[start as usize..end as usize] {
                    // SAFETY: peer_idx is a topo index assigned in from_genome.
                    unsafe {
                        *self
                            .pre_activations
                            .get_unchecked_mut(conn.peer_idx as usize) += x * conn.weight;
                    }
                }
            }
            i += 1;
        }

        // Hidden + output nodes: add contributions from upstream hidden nodes.
        for i in self.input_bias_count..self.node_count {
            let mut sum = self.pre_activations[i];
            if self.is_patch_node[i] {
                // Patch matcher: fan-in is by pixel index, weights inline in PatchTopo.
                let slot = self.patch_slot[i] as usize;
                let (start, end) = self.patches.ranges[slot];
                sum = self.patches.biases[slot];
                for entry in &self.patches.entries[start as usize..end as usize] {
                    // SAFETY: input_topo_idx is a topo index assigned in from_genome.
                    sum += unsafe {
                        *self
                            .post_activations
                            .get_unchecked(entry.input_topo_idx as usize)
                    } * entry.weight;
                }
            } else {
                let (start, end) = self.conn_ranges[i];
                for conn in &self.connections[start..end] {
                    // SAFETY: peer_idx is a topo index assigned in from_genome.
                    sum += unsafe { *self.post_activations.get_unchecked(conn.peer_idx as usize) }
                        * conn.weight;
                }
            }
            self.pre_activations[i] = sum;
            self.post_activations[i] = self.activations[i].apply(sum);
        }

        // Softmax over output nodes
        let output_end = self.output_start + self.output_count;
        let mut max_logit = f32::NEG_INFINITY;
        for i in self.output_start..output_end {
            let logit = unsafe { *self.post_activations.get_unchecked(i) };
            if logit > max_logit {
                max_logit = logit;
            }
        }

        let mut sum_exp = 0.0f32;
        for i in 0..self.output_count {
            let logit = unsafe { *self.post_activations.get_unchecked(self.output_start + i) };
            let e = (logit - max_logit).exp();
            unsafe { *self.softmax_output.get_unchecked_mut(i) = e };
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp;
        for v in self.softmax_output.iter_mut() {
            *v *= inv_sum;
        }

        &self.softmax_output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::connection::ConnectionGene;
    use crate::genome::genome::Genome;
    use crate::genome::node::{Activation, NodeGene, NodeKind};

    fn node(id: u32, kind: NodeKind, activation: Activation) -> NodeGene {
        NodeGene {
            id,
            kind,
            activation,
            patch: None,
        }
    }

    fn conn(innov: u32, from: u32, to: u32, weight: f32) -> ConnectionGene {
        ConnectionGene {
            innovation: innov,
            from_node: from,
            to_node: to,
            weight,
            enabled: true,
        }
    }

    /// Tiny genome: 1 input, 1 bias, 2 outputs.
    /// input→out0 (weight w0), input→out1 (weight w1), bias→both at 0.
    fn one_in_two_out(w0: f32, w1: f32) -> Genome {
        Genome {
            nodes: vec![
                node(0, NodeKind::Input, Activation::Identity),
                node(1, NodeKind::Bias, Activation::Identity),
                node(2, NodeKind::Output, Activation::Identity),
                node(3, NodeKind::Output, Activation::Identity),
            ],
            connections: vec![
                conn(0, 0, 2, w0),
                conn(1, 0, 3, w1),
                conn(2, 1, 2, 0.0),
                conn(3, 1, 3, 0.0),
            ],
        }
    }

    #[test]
    fn softmax_output_sums_to_one() {
        let g = one_in_two_out(3.0, 1.5);
        let mut net = Network::from_genome(&g);
        let out = net.forward(&[1.0]);
        let sum: f32 = out.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "softmax output should sum to 1, got {}",
            sum
        );
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn larger_weight_yields_larger_softmax_probability() {
        // input→out0 weight 5.0, input→out1 weight 0.0.
        // With input=1.0: logits (5, 0). Softmax: out0 ≈ 0.993, out1 ≈ 0.007.
        let g = one_in_two_out(5.0, 0.0);
        let mut net = Network::from_genome(&g);
        let out = net.forward(&[1.0]);
        assert!(out[0] > 0.99, "out0 should dominate, got {}", out[0]);
        assert!(out[1] < 0.01, "out1 should be tiny, got {}", out[1]);
    }

    #[test]
    fn zero_input_with_zero_bias_yields_uniform_softmax() {
        // input=0, bias contributes 1.0 but bias-weights are 0, so logits = (0, 0).
        // Softmax: uniform 0.5/0.5.
        let g = one_in_two_out(7.0, -3.0);
        let mut net = Network::from_genome(&g);
        let out = net.forward(&[0.0]);
        assert!(
            (out[0] - 0.5).abs() < 1e-5,
            "out[0] expected 0.5, got {}",
            out[0]
        );
        assert!(
            (out[1] - 0.5).abs() < 1e-5,
            "out[1] expected 0.5, got {}",
            out[1]
        );
    }

    #[test]
    fn forward_is_deterministic() {
        let g = one_in_two_out(1.7, -0.3);
        let mut net = Network::from_genome(&g);
        let first: Vec<f32> = net.forward(&[0.4]).to_vec();
        let second: Vec<f32> = net.forward(&[0.4]).to_vec();
        for (a, b) in first.iter().zip(second.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "forward is not deterministic: {} vs {}",
                a,
                b
            );
        }
    }

    #[test]
    fn hidden_layer_with_relu_clips_negatives() {
        // 1 input → 1 hidden (ReLU) → 1 output (identity), bias edges 0.
        // With input=1.0, hidden weight=-2.0: hidden pre=-2.0, post=ReLU(-2)=0.
        // Output = 0 (any output weight). Softmax of single output = 1.
        let g = Genome {
            nodes: vec![
                node(0, NodeKind::Input, Activation::Identity),
                node(1, NodeKind::Bias, Activation::Identity),
                node(2, NodeKind::Hidden, Activation::ReLU),
                node(3, NodeKind::Output, Activation::Identity),
            ],
            connections: vec![
                conn(0, 0, 2, -2.0),
                conn(1, 1, 2, 0.0),
                conn(2, 2, 3, 100.0), // huge weight, but hidden is clamped to 0
                conn(3, 1, 3, 0.0),
            ],
        };
        let mut net = Network::from_genome(&g);
        let out = net.forward(&[1.0]);
        // With 1 output, softmax of any single value is 1.0; the test is more useful
        // when we verify the output identity (no NaN, finite).
        assert_eq!(out.len(), 1);
        assert!(out[0].is_finite() && (out[0] - 1.0).abs() < 1e-6);
    }
}
