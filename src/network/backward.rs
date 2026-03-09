use super::phenotype::Network;

impl Network {
    /// Backpropagate cross-entropy loss and update weights via SGD.
    /// `target` is the correct class index. Must be called after forward().
    /// Returns the cross-entropy loss.
    pub fn backward(&mut self, target: usize, learning_rate: f32) -> f32 {
        // Cross-entropy loss: -log(softmax[target])
        let loss = -(self.softmax_output[target].max(1e-7)).ln();

        // Output gradient: softmax - one_hot
        for i in 0..self.output_count {
            let topo_idx = self.output_start + i;
            self.gradients[topo_idx] =
                self.softmax_output[i] - if i == target { 1.0 } else { 0.0 };
        }

        // Reverse topo order: only hidden and output nodes (input/bias are contiguous at front)
        for ni in (self.input_bias_count..self.node_count).rev() {
            // Safety: ni < node_count, all arrays have node_count entries
            let act_deriv = unsafe {
                self.activations.get_unchecked(ni).derivative(
                    *self.pre_activations.get_unchecked(ni),
                    *self.post_activations.get_unchecked(ni),
                )
            };
            let delta = unsafe { *self.gradients.get_unchecked(ni) } * act_deriv;

            let (start, end) = unsafe { *self.conn_ranges.get_unchecked(ni) };
            for j in start..end {
                // Safety: j in valid connection range, from_idx < node_count, weight_idx < weights.len()
                unsafe {
                    let conn = self.connections.get_unchecked(j);
                    let from_idx = conn.from_idx;
                    let w_idx = conn.weight_idx;
                    let old_weight = *self.weights.get_unchecked(w_idx);

                    // Propagate gradient upstream before modifying weight
                    *self.gradients.get_unchecked_mut(from_idx) += delta * old_weight;

                    // SGD weight update
                    let dw = delta * *self.post_activations.get_unchecked(from_idx);
                    *self.weights.get_unchecked_mut(w_idx) -= learning_rate * dw;
                }
            }
        }

        // Clear gradients for next pass
        for g in self.gradients.iter_mut() {
            *g = 0.0;
        }

        loss
    }
}
