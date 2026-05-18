use super::phenotype::Network;

impl Network {
    /// Backpropagate cross-entropy loss and accumulate per-weight gradients into
    /// `conn_grad_accum` / `patch_entry_grad_accum` / `patch_bias_grad_accum`
    /// without modifying weights. Pair with `apply_accumulated(lr, batch_size)`
    /// to realize true mini-batch SGD. Must be called after forward(). Returns
    /// the cross-entropy loss.
    ///
    /// Mathematical equivalence note: for batch_size = 1, the sequence
    /// `forward; backward_accumulate; apply_accumulated(lr, 1)` produces the
    /// same weight update as `forward; backward(lr)` modulo floating-point
    /// associativity. Verified by `online_offline_equivalent_at_bs1` unit test.
    pub fn backward_accumulate(&mut self, target: usize) -> f32 {
        let loss = -(self.softmax_output[target].max(1e-7)).ln();

        for i in 0..self.output_count {
            let topo_idx = self.output_start + i;
            self.gradients[topo_idx] = self.softmax_output[i] - if i == target { 1.0 } else { 0.0 };
        }

        for ni in (self.input_bias_count..self.node_count).rev() {
            let act_deriv = unsafe {
                self.activations.get_unchecked(ni).derivative(
                    *self.pre_activations.get_unchecked(ni),
                    *self.post_activations.get_unchecked(ni),
                )
            };
            let delta = unsafe { *self.gradients.get_unchecked(ni) } * act_deriv;

            if unsafe { *self.is_patch_node.get_unchecked(ni) } {
                let slot = unsafe { *self.patch_slot.get_unchecked(ni) } as usize;
                let (start, end) = unsafe { *self.patches.ranges.get_unchecked(slot) };
                unsafe {
                    *self.patch_bias_grad_accum.get_unchecked_mut(slot) += delta;
                }
                for j in start as usize..end as usize {
                    unsafe {
                        let entry = self.patches.entries.get_unchecked(j);
                        let input_idx = entry.input_topo_idx as usize;
                        let dw = delta * *self.post_activations.get_unchecked(input_idx);
                        *self.patch_entry_grad_accum.get_unchecked_mut(j) += dw;
                    }
                }
            } else {
                let (start, end) = unsafe { *self.conn_ranges.get_unchecked(ni) };
                for j in start..end {
                    unsafe {
                        let conn = self.connections.get_unchecked(j);
                        let from_idx = conn.from_idx as usize;
                        let old_weight = conn.weight;

                        *self.gradients.get_unchecked_mut(from_idx) += delta * old_weight;

                        let dw = delta * *self.post_activations.get_unchecked(from_idx);
                        *self.conn_grad_accum.get_unchecked_mut(j) += dw;
                    }
                }
            }
        }

        for g in self.gradients.iter_mut() {
            *g = 0.0;
        }

        loss
    }

    /// Apply accumulated gradients as a single SGD step: `weight -= lr/batch_size * accum`.
    /// Zeros the accumulators after applying.
    pub fn apply_accumulated(&mut self, learning_rate: f32, batch_size: usize) {
        debug_assert!(batch_size > 0);
        let scale = learning_rate / batch_size as f32;

        for j in 0..self.connections.len() {
            unsafe {
                let conn = self.connections.get_unchecked_mut(j);
                let g = *self.conn_grad_accum.get_unchecked(j);
                conn.weight -= scale * g;
                *self.conn_grad_accum.get_unchecked_mut(j) = 0.0;
            }
        }
        for j in 0..self.patches.entries.len() {
            unsafe {
                let entry = self.patches.entries.get_unchecked_mut(j);
                let g = *self.patch_entry_grad_accum.get_unchecked(j);
                entry.weight -= scale * g;
                *self.patch_entry_grad_accum.get_unchecked_mut(j) = 0.0;
            }
        }
        for j in 0..self.patches.biases.len() {
            unsafe {
                let b = self.patches.biases.get_unchecked_mut(j);
                let g = *self.patch_bias_grad_accum.get_unchecked(j);
                *b -= scale * g;
                *self.patch_bias_grad_accum.get_unchecked_mut(j) = 0.0;
            }
        }
    }

    /// Backpropagate cross-entropy loss and update weights via SGD.
    /// `target` is the correct class index. Must be called after forward().
    /// Returns the cross-entropy loss.
    pub fn backward(&mut self, target: usize, learning_rate: f32) -> f32 {
        // Cross-entropy loss: -log(softmax[target])
        let loss = -(self.softmax_output[target].max(1e-7)).ln();

        // Output gradient: softmax - one_hot
        for i in 0..self.output_count {
            let topo_idx = self.output_start + i;
            self.gradients[topo_idx] = self.softmax_output[i] - if i == target { 1.0 } else { 0.0 };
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

    /// 2-input → 3-hidden(ReLU) → 2-output(Identity); biases zero, weights varied.
    /// Small enough to inspect manually, large enough to exercise the multi-edge path.
    fn small_net_genome() -> Genome {
        Genome {
            nodes: vec![
                node(0, NodeKind::Input, Activation::Identity),
                node(1, NodeKind::Input, Activation::Identity),
                node(2, NodeKind::Bias, Activation::Identity),
                node(3, NodeKind::Hidden, Activation::ReLU),
                node(4, NodeKind::Hidden, Activation::ReLU),
                node(5, NodeKind::Hidden, Activation::ReLU),
                node(6, NodeKind::Output, Activation::Identity),
                node(7, NodeKind::Output, Activation::Identity),
            ],
            connections: vec![
                conn(0, 0, 3, 0.3),
                conn(1, 0, 4, -0.2),
                conn(2, 0, 5, 0.5),
                conn(3, 1, 3, 0.1),
                conn(4, 1, 4, 0.4),
                conn(5, 1, 5, -0.3),
                conn(6, 2, 3, 0.0),
                conn(7, 2, 4, 0.0),
                conn(8, 2, 5, 0.0),
                conn(9, 3, 6, 0.7),
                conn(10, 4, 6, -0.4),
                conn(11, 5, 6, 0.2),
                conn(12, 3, 7, -0.1),
                conn(13, 4, 7, 0.5),
                conn(14, 5, 7, 0.3),
                conn(15, 2, 6, 0.0),
                conn(16, 2, 7, 0.0),
            ],
        }
    }

    /// At batch_size=1, online and batched paths must produce identical weights.
    /// Run B=1 across many examples and compare weight states.
    #[test]
    fn online_offline_equivalent_at_bs1() {
        let g = small_net_genome();
        let mut net_online = Network::from_genome(&g);
        let mut net_batched = Network::from_genome(&g);

        let examples = [
            ([0.6f32, -0.2], 0usize),
            ([-0.3, 0.8], 1),
            ([0.4, 0.4], 0),
            ([-0.7, 0.1], 1),
            ([0.9, 0.5], 0),
        ];
        let lr = 0.05f32;

        for (input, target) in examples.iter() {
            net_online.forward(input);
            net_online.backward(*target, lr);

            net_batched.forward(input);
            net_batched.backward_accumulate(*target);
            net_batched.apply_accumulated(lr, 1);
        }

        // Compare connection weights
        assert_eq!(net_online.connections.len(), net_batched.connections.len());
        for (i, (a, b)) in net_online
            .connections
            .iter()
            .zip(net_batched.connections.iter())
            .enumerate()
        {
            assert!(
                (a.weight - b.weight).abs() < 1e-6,
                "conn {} diverged: online={} batched={}",
                i,
                a.weight,
                b.weight
            );
        }
    }

    /// Batched B=N over identical examples should equal one update at lr_eff = lr * N / N = lr
    /// applied to the same starting weights — i.e., batching is the average. Test that
    /// accumulating B copies of the same example then dividing by B equals one step.
    #[test]
    fn batched_average_matches_single_step_when_examples_identical() {
        let g = small_net_genome();
        let mut net_single = Network::from_genome(&g);
        let mut net_batch = Network::from_genome(&g);

        let input = [0.5f32, -0.3];
        let target = 1usize;
        let lr = 0.05f32;
        let batch_size = 4usize;

        // Single step: one forward+backward at the starting weights.
        net_single.forward(&input);
        net_single.backward(target, lr);

        // Batched: B copies of the same example accumulate, then apply at lr/B.
        for _ in 0..batch_size {
            net_batch.forward(&input);
            net_batch.backward_accumulate(target);
        }
        net_batch.apply_accumulated(lr, batch_size);

        for (i, (a, b)) in net_single
            .connections
            .iter()
            .zip(net_batch.connections.iter())
            .enumerate()
        {
            assert!(
                (a.weight - b.weight).abs() < 1e-5,
                "conn {} diverged: single={} batched_avg={}",
                i,
                a.weight,
                b.weight
            );
        }
    }
}
