use super::phenotype::Network;

impl Network {
    /// Run forward pass. `input` must have length == self.input_count (no bias — bias is automatic).
    /// Returns softmax probabilities over output nodes.
    pub fn forward(&mut self, input: &[f32]) -> &[f32] {
        debug_assert_eq!(input.len(), self.input_count);

        // Set input node activations (contiguous at start of topo order)
        unsafe {
            for i in 0..self.input_count {
                let val = *input.get_unchecked(i);
                *self.pre_activations.get_unchecked_mut(i) = val;
                *self.post_activations.get_unchecked_mut(i) = val;
            }
            // Bias node is always at index input_count
            *self.pre_activations.get_unchecked_mut(self.input_count) = 1.0;
            *self.post_activations.get_unchecked_mut(self.input_count) = 1.0;
        }

        // Hidden + output nodes: weighted-sum computation
        for i in self.input_bias_count..self.node_count {
            let mut sum = 0.0f32;
            if unsafe { *self.is_patch_node.get_unchecked(i) } {
                // Patch matcher: fan-in is by pixel index, weights inline in PatchTopo.
                let slot = unsafe { *self.patch_slot.get_unchecked(i) } as usize;
                let (start, end) = unsafe { *self.patches.ranges.get_unchecked(slot) };
                sum = unsafe { *self.patches.biases.get_unchecked(slot) };
                for j in start as usize..end as usize {
                    unsafe {
                        let entry = self.patches.entries.get_unchecked(j);
                        sum += *self.post_activations.get_unchecked(entry.input_topo_idx as usize)
                            * entry.weight;
                    }
                }
            } else {
                let (start, end) = unsafe { *self.conn_ranges.get_unchecked(i) };
                for j in start..end {
                    unsafe {
                        let conn = self.connections.get_unchecked(j);
                        sum += *self.post_activations.get_unchecked(conn.from_idx as usize)
                            * conn.weight;
                    }
                }
            }
            unsafe {
                *self.pre_activations.get_unchecked_mut(i) = sum;
                *self.post_activations.get_unchecked_mut(i) =
                    self.activations.get_unchecked(i).apply(sum);
            }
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
