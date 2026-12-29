use rand::{Rng, RngExt};
use rayon::prelude::*;

use super::individual::Individual;
use super::selection::{cull, tournament_select};
use crate::genome::crossover::crossover;
use crate::genome::genome::Genome;
use crate::genome::innovation::InnovationTracker;
use crate::genome::mutation::{MutationConfig, mutate};

pub struct EvolutionConfig {
    pub population_size: usize,
    pub cull_fraction: f32,
    pub tournament_size: usize,
    pub mutation: MutationConfig,
    pub fitness_window: usize,
    /// NEAT-classic disable-inheritance: when both parents have a matching
    /// connection gene and *either* parent has it disabled, the child
    /// inherits the disabled state with this probability (else falls back
    /// to the normal 50/50 random pick). Lets pruning accumulate across
    /// generations instead of being undone by the lesser parent's
    /// `enabled = true` half the time. Default 0.0 keeps prior behavior.
    pub disable_inheritance_prob: f32,
    /// Probability that a child is bred by crossover; otherwise it is a mutated
    /// copy of a single tournament winner. Default 1.0 keeps prior behavior.
    pub crossover_prob: f32,
}

impl Default for EvolutionConfig {
    fn default() -> Self {
        EvolutionConfig {
            population_size: 200,
            cull_fraction: 0.3,
            tournament_size: 3,
            mutation: MutationConfig::default(),
            fitness_window: 1000,
            disable_inheritance_prob: 0.0,
            crossover_prob: 1.0,
        }
    }
}

pub struct Population {
    pub individuals: Vec<Individual>,
    pub generation: u32,
    pub next_individual_id: u32,
}

impl Population {
    pub fn new(
        size: usize,
        input_count: u32,
        output_count: u32,
        hidden_layers: &[u32],
        hidden_input_fraction: f32,
        interlayer_fraction: f32,
        fitness_window: usize,
        num_datasets: usize,
        tracker: &mut InnovationTracker,
        rng: &mut impl Rng,
    ) -> Self {
        let mut individuals = Vec::with_capacity(size);
        for i in 0..size {
            let genome = Genome::new_seeded(
                input_count,
                output_count,
                hidden_layers,
                hidden_input_fraction,
                interlayer_fraction,
                tracker,
                rng,
            );
            individuals.push(Individual::from_genome(
                genome,
                i as u32,
                fitness_window,
                num_datasets,
            ));
        }

        Population {
            individuals,
            generation: 0,
            next_individual_id: size as u32,
        }
    }

    /// Train all individuals on one example (parallelized with rayon).
    pub fn train_step(
        &mut self,
        input: &[f32],
        label: usize,
        learning_rate: f32,
        dataset_id: usize,
    ) {
        self.individuals.par_iter_mut().for_each(|individual| {
            individual.train_on_example(input, label, learning_rate, dataset_id);
        });
    }

    /// Train all individuals on a batch of examples (parallelized with rayon).
    /// Each rayon task processes all examples for one individual, giving each task
    /// batch_size× more work to amortize scheduling overhead.
    pub fn train_batch(&mut self, examples: &[(&[f32], usize, usize)], learning_rate: f32) {
        self.individuals.par_iter_mut().for_each(|individual| {
            for &(input, label, dataset_id) in examples {
                individual.train_on_example(input, label, learning_rate, dataset_id);
            }
        });
    }

    /// Train all individuals via mini-batch SGD: accumulate gradients across the batch,
    /// apply a single weight update per individual. `learning_rate` is the post-scale
    /// LR — apply_accumulated will divide by `examples.len()` internally to use the
    /// average gradient. To match the per-example "online" update magnitude, callers
    /// implementing the linear-scaling rule should pass `learning_rate = base_lr * B`.
    pub fn train_batch_accumulated(
        &mut self,
        examples: &[(&[f32], usize, usize)],
        learning_rate: f32,
    ) {
        let batch_size = examples.len();
        self.individuals.par_iter_mut().for_each(|individual| {
            for &(input, label, dataset_id) in examples {
                individual.accumulate_example(input, label, dataset_id);
            }
            individual
                .network
                .apply_accumulated(learning_rate, batch_size);
        });
    }

    /// Evolutionary step: cull bottom performers, breed replacements from top performers.
    /// Survivors keep their networks and fitness trackers intact.
    pub fn evolve(
        &mut self,
        tracker: &mut InnovationTracker,
        config: &EvolutionConfig,
        rng: &mut impl Rng,
    ) {
        // Write trained weights back to genomes (needed for crossover)
        for ind in &mut self.individuals {
            ind.network.write_weights_to_genome(&mut ind.genome);
        }

        // Identify survivors (top performers)
        let survivor_indices = cull(&self.individuals, config.cull_fraction);
        let survivor_set: std::collections::HashSet<usize> =
            survivor_indices.iter().copied().collect();

        // Partition: move survivors out intact, drop the rest
        let old = std::mem::take(&mut self.individuals);
        let mut survivors: Vec<Individual> = Vec::with_capacity(survivor_indices.len());
        for (i, ind) in old.into_iter().enumerate() {
            if survivor_set.contains(&i) {
                survivors.push(ind);
            }
        }

        let survivor_count = survivors.len();

        // Breed offspring from survivors only
        let target_size = config.population_size;
        let mut new_pop = survivors;

        while new_pop.len() < target_size {
            // Select parents from survivors only (indices 0..survivor_count)
            let idx_a = tournament_select(
                &new_pop[..survivor_count],
                config.tournament_size.min(survivor_count),
                rng,
            );
            let idx_b = tournament_select(
                &new_pop[..survivor_count],
                config.tournament_size.min(survivor_count),
                rng,
            );

            let (fitter, lesser) =
                if new_pop[idx_a].fitness_score() >= new_pop[idx_b].fitness_score() {
                    (&new_pop[idx_a], &new_pop[idx_b])
                } else {
                    (&new_pop[idx_b], &new_pop[idx_a])
                };

            // Short-circuit so the default draws no extra random number and
            // seeded runs from before this option existed stay comparable.
            let sexual =
                config.crossover_prob >= 1.0 || rng.random::<f32>() < config.crossover_prob;
            let (mut child_genome, parents) = if sexual {
                (
                    crossover(
                        &fitter.genome,
                        &lesser.genome,
                        config.disable_inheritance_prob,
                        rng,
                    ),
                    (fitter.id, lesser.id),
                )
            } else {
                (fitter.genome.clone(), (fitter.id, fitter.id))
            };
            mutate(&mut child_genome, tracker, &config.mutation, rng);

            let num_datasets = new_pop[0].fitness.num_datasets();
            let mut child = Individual::from_genome(
                child_genome,
                self.next_individual_id,
                config.fitness_window,
                num_datasets,
            );
            child.parents = Some(parents);
            self.next_individual_id += 1;
            new_pop.push(child);
        }

        self.individuals = new_pop;
        self.generation += 1;
        tracker.new_generation();
    }

    /// Best individual's fitness score.
    pub fn best_fitness(&self) -> f32 {
        self.individuals
            .iter()
            .map(|i| i.fitness_score())
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Average fitness across the population.
    pub fn avg_fitness(&self) -> f32 {
        let sum: f32 = self.individuals.iter().map(|i| i.fitness_score()).sum();
        sum / self.individuals.len() as f32
    }

    /// Average number of connections across the population.
    pub fn avg_connections(&self) -> f32 {
        let sum: f32 = self
            .individuals
            .iter()
            .map(|i| i.network.connection_count as f32)
            .sum();
        sum / self.individuals.len() as f32
    }
}
