use super::phenotype::Network;
use crate::genome::node::NodeKind;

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

        // Reverse topo order: backpropagate through hidden and output nodes
        for ni in (0..self.node_count).rev() {
            match self.node_kinds[ni] {
                NodeKind::Input | NodeKind::Bias => continue,
                _ => {}
            }

            let act_deriv = self.activations[ni].derivative(
                self.pre_activations[ni],
                self.post_activations[ni],
            );
            let delta = self.gradients[ni] * act_deriv;

            let (start, end) = self.conn_ranges[ni];
            for j in start..end {
                let from_idx = self.connections[j].from_idx;
                let w_idx = self.connections[j].weight_idx;
                let old_weight = self.weights[w_idx];

                // Propagate gradient upstream before modifying weight
                self.gradients[from_idx] += delta * old_weight;

                // SGD weight update
                let dw = delta * self.post_activations[from_idx];
                self.weights[w_idx] -= learning_rate * dw;
            }
        }

        // Clear gradients for next pass
        for g in self.gradients.iter_mut() {
            *g = 0.0;
        }

        loss
    }
}
