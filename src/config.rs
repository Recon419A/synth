use crate::population::population::EvolutionConfig;

pub struct Config {
    pub seed: u64,
    pub mnist_images_path: String,
    pub mnist_labels_path: String,
    pub fashion_images_path: String,
    pub fashion_labels_path: String,
    pub input_count: u32,
    pub output_count: u32,
    pub initial_connection_fraction: f32,
    pub learning_rate_start: f32,
    pub learning_rate_end: f32,
    pub log_interval: u64,
    pub evolve_interval: u64,
    pub max_steps: u64,
    /// After warm-up stabilizes, how many more steps to run each niche.
    pub niche_steps: u64,
    /// Minimum warm-up steps before stabilization detection begins.
    pub min_warmup_steps: u64,
    /// Avg fitness delta below this for `stabilization_patience` consecutive
    /// evolve intervals triggers the split.
    pub stabilization_threshold: f32,
    pub stabilization_patience: u32,
    /// Ring migration every N niche-phase steps (0 = disabled).
    pub migration_interval: u64,
    pub evolution: EvolutionConfig,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 42,
            mnist_images_path: "data/train-images-idx3-ubyte".into(),
            mnist_labels_path: "data/train-labels-idx1-ubyte".into(),
            fashion_images_path: "data/fashion-train-images-idx3-ubyte".into(),
            fashion_labels_path: "data/fashion-train-labels-idx1-ubyte".into(),
            input_count: 784,
            output_count: 20,
            initial_connection_fraction: 0.05,
            learning_rate_start: 0.01,
            learning_rate_end: 0.001,
            log_interval: 5000,
            evolve_interval: 10_000,
            max_steps: 600_000,
            niche_steps: 1_200_000,
            min_warmup_steps: 400_000,
            stabilization_threshold: 0.01,
            stabilization_patience: 3,
            migration_interval: 0, // disabled — Experiment 9 showed ring migration hurts
            evolution: EvolutionConfig::default(),
        }
    }
}
