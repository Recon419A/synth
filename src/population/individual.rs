use crate::fitness::tracker::FitnessTracker;
use crate::genome::genome::Genome;
use crate::network::phenotype::Network;

pub struct Individual {
    pub genome: Genome,
    pub network: Network,
    pub fitness: FitnessTracker,
    pub id: u32,
}

impl Individual {
    pub fn from_genome(mut genome: Genome, id: u32, fitness_window: usize, num_datasets: usize) -> Self {
        // Defensive guard: ensure the genome is a DAG before building the
        // phenotype. `mutate()` ends with `sanitize()` and `crossover()` calls
        // it implicitly, but E3 (split-ratio 0.7 warm-start) tripped a cycle
        // that Network::from_genome panicked on — the post-mutate sanitize
        // missed the case. Re-running sanitize here is cheap (one Kahn pass
        // on a known-DAG is O(n+m)) and absorbs any residual invariant gap
        // until the underlying mutate/crossover cycle source is identified.
        let _ = genome.sanitize();
        let network = Network::from_genome(&genome);
        Individual {
            genome,
            network,
            fitness: FitnessTracker::new(fitness_window, num_datasets),
            id,
        }
    }

    /// Process one training example: forward, check prediction, backward, record fitness.
    pub fn train_on_example(&mut self, input: &[f32], label: usize, learning_rate: f32, dataset_id: usize) {
        let output = self.network.forward(input);
        let prediction = output
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let correct = prediction == label;
        self.network.backward(label, learning_rate);
        self.fitness.record(correct, dataset_id);
    }

    pub fn fitness_score(&self) -> f32 {
        self.fitness.score(self.network.connection_count)
    }

    /// Per-dataset accuracy over the rolling window.
    pub fn dataset_accuracy(&self, dataset_id: usize) -> f32 {
        self.fitness.dataset_accuracy(dataset_id)
    }

    /// Evaluate accuracy on a batch of examples (forward only, no training).
    /// `label_offset` is added to raw labels to match output node indices.
    pub fn evaluate(&mut self, images: &[Vec<f32>], labels: &[u8], label_offset: usize) -> f32 {
        if images.is_empty() {
            return 0.0;
        }
        let mut correct = 0usize;
        for (img, &lbl) in images.iter().zip(labels.iter()) {
            let output = self.network.forward(img);
            let prediction = output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            if prediction == lbl as usize + label_offset {
                correct += 1;
            }
        }
        correct as f32 / images.len() as f32
    }
}
