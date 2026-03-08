use rand::Rng;
use rand::seq::IndexedRandom;

use super::individual::Individual;

/// Tournament selection: pick `tournament_size` random individuals, return index of the best.
pub fn tournament_select(
    population: &[Individual],
    tournament_size: usize,
    rng: &mut impl Rng,
) -> usize {
    let indices: Vec<usize> = (0..population.len()).collect();
    let contestants: Vec<&usize> = indices.choose_multiple(rng, tournament_size).collect();
    *contestants
        .into_iter()
        .max_by(|a, b| {
            population[**a]
                .fitness_score()
                .partial_cmp(&population[**b].fitness_score())
                .unwrap()
        })
        .unwrap()
}

/// Return indices of survivors after culling the bottom fraction.
pub fn cull(population: &[Individual], cull_fraction: f32) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..population.len()).collect();
    indices.sort_by(|&a, &b| {
        population[b]
            .fitness_score()
            .partial_cmp(&population[a].fitness_score())
            .unwrap()
    });
    let keep = ((population.len() as f32) * (1.0 - cull_fraction)).ceil() as usize;
    indices.truncate(keep);
    indices
}
