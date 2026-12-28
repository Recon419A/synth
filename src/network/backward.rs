use super::phenotype::Network;

impl Network {
    /// Backpropagate cross-entropy loss and accumulate per-weight gradients into
    /// `conn_grad_accum` / `patch_entry_grad_accum` / `patch_bias_grad_accum`
    /// without modifying weights. Pair with `apply_accumulated(lr, batch_size)`
    /// to realize true mini-batch SGD. Must be called after forward(). Returns
    /// the cross-entropy loss.
    ///
    /// For batch_size = 1, `forward; backward_accumulate; apply_accumulated(lr, 1)`
    /// matches `forward; backward(lr)` up to floating-point associativity
    /// (`online_offline_equivalent_at_bs1`).
    pub fn backward_accumulate(&mut self, target: usize) -> f32 {
        self.backward_impl::<true>(target, 0.0)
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
        self.backward_impl::<false>(target, learning_rate)
    }

    /// Shared backward pass. `ACCUMULATE` adds gradients to the accumulators;
    /// otherwise each weight takes its SGD step in place.
    fn backward_impl<const ACCUMULATE: bool>(&mut self, target: usize, learning_rate: f32) -> f32 {
        let loss = -(self.softmax_output[target].max(1e-7)).ln();

        // Output gradient: softmax - one_hot
        for i in 0..self.output_count {
            self.gradients[self.output_start + i] =
                self.softmax_output[i] - if i == target { 1.0 } else { 0.0 };
        }

        // Reverse topo order. After a node is visited its `gradients` slot holds
        // delta (dL/d pre-activation), which the input-edge pass below reuses.
        for ni in (self.input_bias_count..self.node_count).rev() {
            let delta = self.gradients[ni]
                * self.activations[ni]
                    .derivative(self.pre_activations[ni], self.post_activations[ni]);
            self.gradients[ni] = delta;
            // Inactive ReLUs (roughly half the hidden layer) have no gradient.
            if delta == 0.0 {
                continue;
            }

            if self.is_patch_node[ni] {
                // Patch fan-in comes straight from the input layer, so there is
                // nothing upstream to propagate to.
                let slot = self.patch_slot[ni] as usize;
                let (start, end) = self.patches.ranges[slot];
                if ACCUMULATE {
                    self.patch_bias_grad_accum[slot] += delta;
                } else {
                    self.patches.biases[slot] -= learning_rate * delta;
                }
                for j in start as usize..end as usize {
                    // SAFETY: ranges and input_topo_idx were built in from_genome.
                    unsafe {
                        let entry = self.patches.entries.get_unchecked_mut(j);
                        let g = delta
                            * *self
                                .post_activations
                                .get_unchecked(entry.input_topo_idx as usize);
                        if ACCUMULATE {
                            *self.patch_entry_grad_accum.get_unchecked_mut(j) += g;
                        } else {
                            entry.weight -= learning_rate * g;
                        }
                    }
                }
            } else {
                let (start, end) = self.conn_ranges[ni];
                for j in start..end {
                    // SAFETY: ranges and peer_idx were built in from_genome.
                    unsafe {
                        let conn = self.connections.get_unchecked_mut(j);
                        let from = conn.peer_idx as usize;
                        // Propagate with the pre-update weight.
                        *self.gradients.get_unchecked_mut(from) += delta * conn.weight;
                        let g = delta * *self.post_activations.get_unchecked(from);
                        if ACCUMULATE {
                            *self.conn_grad_accum.get_unchecked_mut(j) += g;
                        } else {
                            conn.weight -= learning_rate * g;
                        }
                    }
                }
            }
        }

        // Edges leaving live inputs. Zero inputs have zero gradient by definition.
        for &i in &self.active_inputs {
            let x = self.post_activations[i as usize];
            let (start, end) = self.input_edge_ranges[i as usize];
            for j in start as usize..end as usize {
                // SAFETY: ranges and peer_idx were built in from_genome.
                unsafe {
                    let conn = self.connections.get_unchecked_mut(j);
                    let g = *self.gradients.get_unchecked(conn.peer_idx as usize) * x;
                    if ACCUMULATE {
                        *self.conn_grad_accum.get_unchecked_mut(j) += g;
                    } else {
                        conn.weight -= learning_rate * g;
                    }
                }
            }
        }

        self.gradients.fill(0.0);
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

    /// The sparse-input kernels must train exactly like textbook backprop. The
    /// reference walks the genome directly in f64 and knows nothing about edge
    /// layout or skipping. Includes zero inputs, a skip connection, and a
    /// hidden-to-hidden edge.
    #[test]
    fn matches_naive_reference_with_zero_inputs() {
        let mut g = small_net_genome();
        g.nodes[4].activation = Activation::Tanh;
        g.connections.push(conn(17, 0, 7, 0.25)); // input -> output skip
        g.connections.push(conn(18, 3, 4, -0.6)); // hidden -> hidden
        let mut net = Network::from_genome(&g);
        let mut w: Vec<f64> = g.connections.iter().map(|c| c.weight as f64).collect();
        let lr = 0.05;

        let examples = [
            ([0.0f32, 0.7], 0usize),
            ([0.9, 0.0], 1),
            ([0.0, 0.0], 1),
            ([0.4, 0.6], 0),
            ([0.8, 0.3], 1),
        ];
        for (x, target) in examples.iter().cycle().take(50) {
            net.forward(x);
            net.backward(*target, lr as f32);

            // Node ids are already in topological order in this genome.
            let n = g.nodes.len();
            let (mut pre, mut post, mut grad) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            (post[0], post[1], post[2]) = (x[0] as f64, x[1] as f64, 1.0);
            for i in 3..n {
                for (k, c) in g.connections.iter().enumerate() {
                    if c.to_node as usize == i {
                        pre[i] += w[k] * post[c.from_node as usize];
                    }
                }
                post[i] = match g.nodes[i].activation {
                    Activation::ReLU => f64::max(pre[i], 0.0),
                    Activation::Tanh => pre[i].tanh(),
                    _ => pre[i],
                };
            }
            let z = post[6].exp() + post[7].exp();
            for o in 0..2 {
                grad[6 + o] = post[6 + o].exp() / z - f64::from(o == *target);
            }
            let old = w.clone();
            for i in (3..n).rev() {
                grad[i] *= match g.nodes[i].activation {
                    Activation::ReLU => f64::from(pre[i] > 0.0),
                    Activation::Tanh => 1.0 - post[i] * post[i],
                    _ => 1.0,
                };
                for (k, c) in g.connections.iter().enumerate() {
                    if c.to_node as usize == i {
                        grad[c.from_node as usize] += grad[i] * old[k];
                        w[k] -= lr * grad[i] * post[c.from_node as usize];
                    }
                }
            }
        }

        let mut trained = g.clone();
        net.write_weights_to_genome(&mut trained);
        for (k, c) in trained.connections.iter().enumerate() {
            assert!(
                (c.weight as f64 - w[k]).abs() < 1e-4,
                "edge {}->{}: network {} vs reference {}",
                c.from_node,
                c.to_node,
                c.weight,
                w[k]
            );
        }
    }
}
