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
            let act_deriv = unsafe {
                self.activations.get_unchecked(ni).derivative(
                    *self.pre_activations.get_unchecked(ni),
                    *self.post_activations.get_unchecked(ni),
                )
            };
            let delta = unsafe { *self.gradients.get_unchecked(ni) } * act_deriv;

            if unsafe { *self.is_patch_node.get_unchecked(ni) } {
                // Patch matcher: update inline weights and bias. No upstream
                // gradient propagation — patch fan-in is from the input layer
                // and inputs have no learnable predecessors.
                let slot = unsafe { *self.patch_slot.get_unchecked(ni) } as usize;
                let (start, end) = unsafe { *self.patches.ranges.get_unchecked(slot) };
                unsafe {
                    *self.patches.biases.get_unchecked_mut(slot) -= learning_rate * delta;
                }
                for j in start as usize..end as usize {
                    unsafe {
                        let entry = self.patches.entries.get_unchecked_mut(j);
                        let input_idx = entry.input_topo_idx as usize;
                        let dw = delta * *self.post_activations.get_unchecked(input_idx);
                        entry.weight -= learning_rate * dw;
                    }
                }
            } else {
                let (start, end) = unsafe { *self.conn_ranges.get_unchecked(ni) };
                for j in start..end {
                    unsafe {
                        let conn = self.connections.get_unchecked_mut(j);
                        let from_idx = conn.from_idx as usize;
                        let old_weight = conn.weight;

                        // Propagate gradient upstream
                        *self.gradients.get_unchecked_mut(from_idx) += delta * old_weight;

                        // SGD weight update (inline)
                        let dw = delta * *self.post_activations.get_unchecked(from_idx);
                        conn.weight -= learning_rate * dw;
                    }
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
