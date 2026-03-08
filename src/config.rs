use crate::population::population::EvolutionConfig;

pub struct Config {
    pub seed: u64,
    pub mnist_images_path: String,
    pub mnist_labels_path: String,
    pub initial_connection_fraction: f32,
    pub learning_rate: f32,
    pub log_interval: u64,
    pub evolve_interval: u64,
    pub max_steps: u64,
    pub evolution: EvolutionConfig,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 42,
            mnist_images_path: "data/train-images-idx3-ubyte".into(),
            mnist_labels_path: "data/train-labels-idx1-ubyte".into(),
            initial_connection_fraction: 0.05,
            learning_rate: 0.01,
            log_interval: 1000,
            evolve_interval: 5000,
            max_steps: 600_000,
            evolution: EvolutionConfig::default(),
        }
    }
}
