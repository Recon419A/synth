//! Group E / E4: EMNIST capacity ceiling under warm-start.
//!
//! E2 showed EMNIST goes from 77.48% / 128 patches → 79.07% / 151 patches
//! at 900K steps. The trajectory hadn't plateaued. E4 doubles the budget
//! again (1.8M steps, single EMNIST niche) to trace the count/accuracy
//! curve far enough to find its plateau.
//!
//! Setup: identical to E2 EMNIST cell except TOTAL_STEPS = 1_800_000.
//! Single niche, no other niches sharing CPU. Denser logging (every 60K
//! steps) so we get a clean trajectory.
//!
//! Predict: count keeps climbing until ~200 patches, accuracy plateaus
//! somewhere between 79% and 81%. The "where does it stop" is the
//! interesting answer.
//!
//! Run:
//!   cargo run --release --bin group_e_emnist_ceiling

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::crossover::dangling_prune_count;
use synth::genome::genome::{Genome, PatchInit, sanitize_stats};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::Niche;
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 77;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 128;
const PATCH_SIDE: u32 = 5;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const POP_SIZE: usize = 50;
const FITNESS_WINDOW: usize = 1000;
const TOTAL_STEPS: u64 = 1_800_000;
const BATCH_SIZE: u64 = 100;
const LOG_INTERVAL: u64 = 60_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const SEED: u64 = 0xE401;

const DATASET_KINDS: &[DatasetKind] = &[
    DatasetKind::Mnist,
    DatasetKind::FashionMnist,
    DatasetKind::Kmnist,
    DatasetKind::EmnistBalanced,
];
const LABEL_OFFSETS: &[usize] = &[0, 10, 20, 30];
const N_DATASETS: usize = 4;
const EMNIST_LABEL_OFFSET: usize = 30;

fn lr_at(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let t = (step as f32 / total as f32).min(1.0);
    start + (end - start) * t
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

struct DatasetParts {
    train_images: Vec<Vec<f32>>,
    train_labels: Vec<u8>,
    test_images: Vec<Vec<f32>>,
    test_labels: Vec<u8>,
}

fn load_parts(kind: DatasetKind, train_fraction: f32) -> std::io::Result<DatasetParts> {
    let imgs = mixed::load_idx_images(kind.images_path(), kind.transpose())?;
    let lbls = mixed::load_idx_labels(kind.labels_path())?;
    assert_eq!(imgs.len(), lbls.len());
    let n = imgs.len();
    let train_n = (n as f32 * train_fraction) as usize;
    let mut train_images = Vec::with_capacity(train_n);
    let mut train_labels = Vec::with_capacity(train_n);
    let mut test_images = Vec::with_capacity(n - train_n);
    let mut test_labels = Vec::with_capacity(n - train_n);
    for (i, (img, lbl)) in imgs.into_iter().zip(lbls.into_iter()).enumerate() {
        if i < train_n {
            train_images.push(img);
            train_labels.push(lbl);
        } else {
            test_images.push(img);
            test_labels.push(lbl);
        }
    }
    Ok(DatasetParts {
        train_images,
        train_labels,
        test_images,
        test_labels,
    })
}

fn count_patches(ind: &Individual) -> usize {
    ind.genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .count()
}

fn main() {
    println!("=== Group E / E4: EMNIST capacity ceiling under warm-start ===");
    println!(
        "POP={} STEPS={} SEED_PATCHES={} ADD_PATCH=0.10 BURST(4)=0.05 WARM=true",
        POP_SIZE, TOTAL_STEPS, N_SEED_PATCHES,
    );

    println!("\nLoading datasets...");
    let mut parts: Vec<DatasetParts> = Vec::with_capacity(N_DATASETS);
    for &kind in DATASET_KINDS {
        let p = load_parts(kind, TRAIN_FRACTION).expect("load");
        println!(
            "  {:<8} train={}  test={}",
            kind.short_name(),
            p.train_images.len(),
            p.test_images.len(),
        );
        parts.push(p);
    }
    let train_datasets: Vec<Dataset> = parts
        .iter()
        .map(|p| Dataset {
            images: p.train_images.clone(),
            labels: p.train_labels.clone(),
        })
        .collect();
    let train_datasets_arc = Arc::new(train_datasets);
    let emnist_test = {
        let p = parts.into_iter().nth(3).expect("emnist parts");
        (p.test_images, p.test_labels)
    };

    let mut rng = StdRng::seed_from_u64(SEED);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);

    let mut individuals = Vec::with_capacity(POP_SIZE);
    for i in 0..POP_SIZE {
        let init = if i % 2 == 0 {
            PatchInit::Spatial
        } else {
            PatchInit::Random
        };
        let genome = Genome::new_with_patches(
            INPUT_COUNT,
            OUTPUT_COUNT,
            IMG_WIDTH,
            N_SEED_PATCHES,
            PATCH_SIDE,
            init,
            0,
            &mut tracker,
            &mut rng,
        );
        individuals.push(Individual::from_genome(
            genome,
            i as u32,
            FITNESS_WINDOW,
            N_DATASETS,
        ));
    }
    let population = Population {
        individuals,
        generation: 0,
        next_individual_id: POP_SIZE as u32,
    };

    let stream = DataStream::new(
        Arc::clone(&train_datasets_arc),
        vec![0.0, 0.0, 0.0, 1.0],
        LABEL_OFFSETS.iter().copied().collect(),
    );
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(population, stream, "emnist".into(), niche_rng);

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = POP_SIZE;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = 0.10;
    evolution.mutation.add_patch_burst_prob = 0.05;
    evolution.mutation.add_patch_burst_count = 4;
    evolution.mutation.warm_patch_insertion = true;
    evolution.mutation.warm_parent_ratio = 0.5;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let mut step = 0u64;
    while step < TOTAL_STEPS {
        let lr = lr_at(LR_START, LR_END, step, TOTAL_STEPS);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;
        if step % LOG_INTERVAL == 0 {
            let total_patches: usize = niche.population.individuals.iter().map(count_patches).sum();
            let avg_patches = total_patches as f32 / niche.population.individuals.len() as f32;
            let best_patches = count_patches(niche.best_individual());
            println!(
                "  step {:>7} gen {:>3} lr={:.4} best_fit={:.4} avg_fit={:.4}  best_patches={} avg_patches={:.1}",
                step,
                niche.population.generation,
                lr,
                niche.best_fitness(),
                niche.avg_fitness(),
                best_patches,
                avg_patches,
            );
        }
        if step % EVOLVE_INTERVAL == 0 && step < TOTAL_STEPS {
            niche.evolve(&mut tracker, &evolution);
        }
    }

    // Top-3 cross-eval on EMNIST test.
    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });
    println!("\n--- Top 5 on EMNIST test set ---");
    for &idx in indices.iter().take(5) {
        let p = count_patches(&niche.population.individuals[idx]);
        let ind = &mut niche.population.individuals[idx];
        let id = ind.id;
        let fit = ind.fitness_score();
        let mut correct = 0usize;
        for (img, &lbl) in emnist_test.0.iter().zip(emnist_test.1.iter()) {
            let probs = ind.network.forward(img);
            let target = lbl as usize + EMNIST_LABEL_OFFSET;
            if argmax(probs) == target {
                correct += 1;
            }
        }
        let acc = correct as f32 / emnist_test.0.len() as f32;
        println!(
            "  id={:>5} fit={:.4}  test_emnist={:.4} ({}/{})  patches={} conn={}",
            id,
            fit,
            acc,
            correct,
            emnist_test.0.len(),
            p,
            ind.network.connection_count,
        );
    }

    let (dangling, cycle_breaks) = sanitize_stats();
    println!(
        "\nsanitize stats: dangling_drops={} cycle_breaks={} (crossover-pruned={})",
        dangling,
        cycle_breaks,
        dangling_prune_count(),
    );
}
