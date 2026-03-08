use rand::Rng;

use super::individual::Individual;
use super::population::{EvolutionConfig, Population};
use crate::data::stream::DataStream;
use crate::genome::innovation::InnovationTracker;

/// An ecological niche: a population evolving under a specific data distribution.
pub struct Niche {
    pub population: Population,
    pub stream: DataStream,
    pub name: String,
}

impl Niche {
    pub fn new(population: Population, stream: DataStream, name: String) -> Self {
        Niche {
            population,
            stream,
            name,
        }
    }

    /// Train all individuals on one example drawn from this niche's data stream.
    pub fn train_step(&mut self, learning_rate: f32, rng: &mut impl Rng) {
        let example = self.stream.next_example(rng);
        self.population
            .train_step(&example.input, example.label, learning_rate, example.dataset_id);
    }

    /// Run one evolutionary cycle on this niche's population.
    pub fn evolve(
        &mut self,
        tracker: &mut InnovationTracker,
        config: &EvolutionConfig,
        rng: &mut impl Rng,
    ) {
        self.population.evolve(tracker, config, rng);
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
