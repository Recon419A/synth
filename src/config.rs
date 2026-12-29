use crate::population::population::EvolutionConfig;

pub struct Config {
    pub seed: u64,
    pub mnist_images_path: String,
    pub mnist_labels_path: String,
    pub mnist_test_images_path: String,
    pub mnist_test_labels_path: String,
    pub fashion_images_path: String,
    pub fashion_labels_path: String,
    pub input_count: u32,
    pub output_count: u32,
    /// Hidden layer sizes, e.g. vec![64, 32] for a 784→64→32→10 topology.
    pub hidden_layers: Vec<u32>,
    pub hidden_input_fraction: f32,
    /// Fraction of connections between adjacent hidden layers (1.0 = fully connected).
    pub interlayer_fraction: f32,
    pub learning_rate_start: f32,
    pub learning_rate_end: f32,
    pub log_interval: u64,
    pub evolve_interval: u64,
    /// Maximum warm-up steps before forcing niche split.
    pub max_warmup_steps: u64,
    /// Minimum warm-up steps before stabilization detection.
    pub min_warmup_steps: u64,
    pub stabilization_threshold: f32,
    pub stabilization_patience: u32,
    /// Steps per niche after split.
    pub niche_steps: u64,
    pub evolution: EvolutionConfig,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 42,
            mnist_images_path: "data/train-images-idx3-ubyte".into(),
            mnist_labels_path: "data/train-labels-idx1-ubyte".into(),
            mnist_test_images_path: "data/t10k-images-idx3-ubyte".into(),
            mnist_test_labels_path: "data/t10k-labels-idx1-ubyte".into(),
            fashion_images_path: "data/fashion-train-images-idx3-ubyte".into(),
            fashion_labels_path: "data/fashion-train-labels-idx1-ubyte".into(),
            input_count: 784,
            output_count: 10,
            hidden_layers: vec![32],
            hidden_input_fraction: 0.10,
            interlayer_fraction: 1.0,
            learning_rate_start: 0.01,
            learning_rate_end: 0.001,
            log_interval: 5000,
            evolve_interval: 10_000,
            max_warmup_steps: 600_000,
            min_warmup_steps: 400_000,
            stabilization_threshold: 0.01,
            stabilization_patience: 3,
            niche_steps: 1_200_000,
            evolution: EvolutionConfig::default(),
        }
    }
}
