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

    /// Run one evolutionary cycle on this niche's population.
    pub fn evolve(
        &mut self,
        tracker: &mut InnovationTracker,
        config: &EvolutionConfig,
    ) {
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
