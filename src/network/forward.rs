use super::phenotype::Network;
use crate::genome::node::NodeKind;

impl Network {
    /// Run forward pass. `input` must have length == self.input_count (no bias — bias is automatic).
    /// Returns softmax probabilities over output nodes.
    pub fn forward(&mut self, input: &[f32]) -> &[f32] {
        assert_eq!(input.len(), self.input_count);

        let mut input_idx = 0;
        for i in 0..self.node_count {
            match self.node_kinds[i] {
                NodeKind::Input => {
                    self.pre_activations[i] = input[input_idx];
                    self.post_activations[i] = input[input_idx];
                    input_idx += 1;
                }
                NodeKind::Bias => {
                    self.pre_activations[i] = 1.0;
                    self.post_activations[i] = 1.0;
                }
                _ => {
                    // Weighted sum of incoming connections
                    let (start, end) = self.conn_ranges[i];
                    let mut sum = 0.0f32;
                    for j in start..end {
                        let conn = &self.connections[j];
                        sum += self.post_activations[conn.from_idx] * self.weights[conn.weight_idx];
                    }
                    self.pre_activations[i] = sum;
                    self.post_activations[i] = self.activations[i].apply(sum);
                }
            }
        }

        // Softmax over output nodes
        let output_end = self.output_start + self.output_count;
        let mut max_logit = f32::NEG_INFINITY;
        for i in self.output_start..output_end {
            if self.post_activations[i] > max_logit {
                max_logit = self.post_activations[i];
            }
        }

        let mut sum_exp = 0.0f32;
        for i in 0..self.output_count {
            let logit = self.post_activations[self.output_start + i];
            self.softmax_output[i] = (logit - max_logit).exp();
            sum_exp += self.softmax_output[i];
        }
        for v in self.softmax_output.iter_mut() {
            *v /= sum_exp;
        }

        &self.softmax_output
    }
}
