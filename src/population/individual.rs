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
    pub fn from_genome(genome: Genome, id: u32, fitness_window: usize) -> Self {
        let network = Network::from_genome(&genome);
        Individual {
            genome,
            network,
            fitness: FitnessTracker::new(fitness_window),
            id,
        }
    }

    /// Process one training example: forward, check prediction, backward, record fitness.
    pub fn train_on_example(&mut self, input: &[f32], label: usize, learning_rate: f32) {
        let output = self.network.forward(input);
        let prediction = output
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let correct = prediction == label;
        self.network.backward(label, learning_rate);
        self.fitness.record(correct);
    }

    pub fn fitness_score(&self) -> f32 {
        self.fitness.score(self.network.connection_count)
    }
}
