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
    let contestants: Vec<&usize> = indices.sample(rng, tournament_size).collect();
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
    // Score once per individual: each score walks the whole fitness window.
    let scores: Vec<f32> = population.iter().map(Individual::fitness_score).collect();
    let mut indices: Vec<usize> = (0..population.len()).collect();
    indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let keep = ((population.len() as f32) * (1.0 - cull_fraction)).ceil() as usize;
    indices.truncate(keep);
    indices
}
