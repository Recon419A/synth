use super::phenotype::Network;

/// Gradient of the loss with respect to every *possible* forward edge, present
/// or not, summed over probed examples.
///
/// An absent edge behaves like a present one with weight 0, so its gradient is
/// still delta(target) * activation(source). A large value means "SGD would use
/// this edge if it existed", which is what `genome::rewire` grows from.
pub struct Probe {
    /// Genome node id at each topo index of the probed network.
    pub topo_ids: Vec<u32>,
    /// Topo index of the first non-input, non-bias node.
    pub first_target: usize,
    /// Topo index of the first output. Everything before it can be a source.
    pub n_sources: usize,
    /// Row-major: one row of `n_sources` per node from `first_target` on.
    pub grad: Vec<f32>,
    /// Summed |activation| per source.
    pub activity: Vec<f32>,
}

impl Probe {
    pub fn row(&self, target_topo: usize) -> &[f32] {
        let start = (target_topo - self.first_target) * self.n_sources;
        &self.grad[start..start + self.n_sources]
    }
}

impl Network {
    /// Probe `examples` without touching any weights.
    pub fn probe<'a>(&mut self, examples: impl Iterator<Item = (&'a [f32], usize)>) -> Probe {
        let first_target = self.input_bias_count;
        let n_sources = self.output_start;
        let mut p = Probe {
            topo_ids: self.topo_ids.clone(),
            first_target,
            n_sources,
            grad: vec![0.0; (self.node_count - first_target) * n_sources],
            activity: vec![0.0; n_sources],
        };

        for (input, target) in examples {
            self.forward(input);
            for (a, x) in p.activity.iter_mut().zip(&self.post_activations) {
                *a += x.abs();
            }
            for i in 0..self.output_count {
                self.gradients[self.output_start + i] =
                    self.softmax_output[i] - if i == target { 1.0 } else { 0.0 };
            }
            for ni in (first_target..self.node_count).rev() {
                let delta = self.gradients[ni]
                    * self.activations[ni]
                        .derivative(self.pre_activations[ni], self.post_activations[ni]);
                if delta == 0.0 {
                    continue;
                }
                // Only earlier nodes can feed this one without risking a cycle.
                let sources = ni.min(n_sources);
                let row = (ni - first_target) * n_sources;
                for (g, x) in p.grad[row..row + sources]
                    .iter_mut()
                    .zip(&self.post_activations)
                {
                    *g += delta * x;
                }
                if !self.is_patch_node[ni] {
                    let (start, end) = self.conn_ranges[ni];
                    for conn in &self.connections[start..end] {
                        self.gradients[conn.peer_idx as usize] += delta * conn.weight;
                    }
                }
            }
            self.gradients.fill(0.0);
        }
        p
    }
}
