use crate::population::population::EvolutionConfig;

pub struct Config {
    pub seed: u64,
    pub mnist_images_path: String,
    pub mnist_labels_path: String,
    pub input_count: u32,
    pub output_count: u32,
    /// Hidden layer sizes, e.g. vec![64, 32] for a 784→64→32→10 topology.
    pub hidden_layers: Vec<u32>,
    pub hidden_input_fraction: f32,
    pub learning_rate_start: f32,
    pub learning_rate_end: f32,
    pub log_interval: u64,
    pub evolve_interval: u64,
    pub training_steps: u64,
    pub evolution: EvolutionConfig,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 42,
            mnist_images_path: "data/train-images-idx3-ubyte".into(),
            mnist_labels_path: "data/train-labels-idx1-ubyte".into(),
            input_count: 784,
            output_count: 10,
            hidden_layers: vec![32],
            hidden_input_fraction: 0.10,
            learning_rate_start: 0.01,
            learning_rate_end: 0.001,
            log_interval: 5000,
            evolve_interval: 10_000,
            training_steps: 1_800_000,
            evolution: EvolutionConfig::default(),
        }
    }
}
