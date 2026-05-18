use rand::rngs::StdRng;

use super::individual::Individual;
use super::population::{EvolutionConfig, Population};
use crate::data::stream::DataStream;
use crate::genome::innovation::InnovationTracker;

/// An ecological niche: a population evolving under a specific data distribution.
/// Each niche owns its own RNG for deterministic, thread-safe sampling.
pub struct Niche {
    pub population: Population,
    pub stream: DataStream,
    pub name: String,
    pub rng: StdRng,
}

impl Niche {
    pub fn new(population: Population, stream: DataStream, name: String, rng: StdRng) -> Self {
        Niche {
            population,
            stream,
            name,
            rng,
        }
    }

    /// Train all individuals on one example drawn from this niche's data stream.
    pub fn train_step(&mut self, learning_rate: f32) {
        let sample = self.stream.sample(&mut self.rng);
        let input = self.stream.get_input(&sample);
        self.population
            .train_step(input, sample.label, learning_rate, sample.dataset_id);
    }

    /// Train all individuals on `batch_size` examples.
    /// Pre-samples all examples, then trains individuals in parallel — each rayon task
    /// processes all batch_size examples for one individual, amortizing dispatch overhead.
    pub fn train_batch(&mut self, learning_rate: f32, batch_size: usize) {
        // Destructure to get independent borrows of stream, rng, and population
        let Niche {
            stream,
            rng,
            population,
            ..
        } = self;

        let mut samples = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            samples.push(stream.sample(rng));
        }

        let datasets = stream.datasets();
        let examples: Vec<(&[f32], usize, usize)> = samples
            .iter()
            .map(|s| {
                let input: &[f32] = &datasets[s.dataset_idx].images[s.example_idx];
                (input, s.label, s.dataset_id)
            })
            .collect();

        population.train_batch(&examples, learning_rate);
    }

    /// Mini-batch SGD variant: accumulate gradients across `batch_size` examples and
    /// apply a single weight update per individual. Use with linear LR scaling
    /// (`learning_rate = base_lr * batch_size`) to match online's per-example update
    /// magnitude.
    pub fn train_batch_accumulated(&mut self, learning_rate: f32, batch_size: usize) {
        let Niche {
            stream,
            rng,
            population,
            ..
        } = self;

        let mut samples = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            samples.push(stream.sample(rng));
        }

        let datasets = stream.datasets();
        let examples: Vec<(&[f32], usize, usize)> = samples
            .iter()
            .map(|s| {
                let input: &[f32] = &datasets[s.dataset_idx].images[s.example_idx];
                (input, s.label, s.dataset_id)
            })
            .collect();

        population.train_batch_accumulated(&examples, learning_rate);
    }

    /// Run one evolutionary cycle on this niche's population.
    pub fn evolve(&mut self, tracker: &mut InnovationTracker, config: &EvolutionConfig) {
        self.population.evolve(tracker, config, &mut self.rng);
    }

    pub fn best_fitness(&self) -> f32 {
        self.population.best_fitness()
    }

    pub fn avg_fitness(&self) -> f32 {
        self.population.avg_fitness()
    }

    pub fn avg_connections(&self) -> f32 {
        self.population.avg_connections()
    }

    pub fn best_individual(&self) -> &Individual {
        self.population
            .individuals
            .iter()
            .max_by(|a, b| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
            .unwrap()
    }
}

/// Clone a population's genomes into a new population with fresh networks and fitness trackers.
/// Used when splitting into niches — each niche gets the same starting genomes but fresh state,
/// since the data distribution is changing.
pub fn clone_population(
    source: &Population,
    fitness_window: usize,
    num_datasets: usize,
    next_id_start: &mut u32,
) -> Population {
    let individuals: Vec<Individual> = source
        .individuals
        .iter()
        .map(|ind| {
            let id = *next_id_start;
            *next_id_start += 1;
            Individual::from_genome(ind.genome.clone(), id, fitness_window, num_datasets)
        })
        .collect();

    Population {
        individuals,
        generation: source.generation,
        next_individual_id: *next_id_start,
    }
}
