//! Group E / E0: EMNIST data sanity check.
//!
//! Reproduces the C8/D1 setup for the EMNIST niche only — same 128-patch
//! seed, same 300K steps, *no* add_patch mutations. If accuracy matches
//! D1's 78.3% reference, the parquet-derived EMNIST data is fine and E1's
//! EMNIST anomaly is a real signal (the warm-start mechanism is failing on
//! this niche for some reason). If accuracy lands materially below 78%,
//! the parquet conversion drifted from Group B's original IDX and E1's
//! EMNIST result is artifact, not signal.
//!
//! Run:
//!   cargo run --release --bin group_e_emnist_check

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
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
const TOTAL_STEPS: u64 = 300_000;
const BATCH_SIZE: u64 = 100;
const LOG_INTERVAL: u64 = 30_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const SEED: u64 = 0xE001;

const DATASET_KINDS: &[DatasetKind] = &[
    DatasetKind::Mnist,
    DatasetKind::FashionMnist,
    DatasetKind::Kmnist,
    DatasetKind::EmnistBalanced,
];
const LABEL_OFFSETS: &[usize] = &[0, 10, 20, 30];
const N_DATASETS: usize = 4;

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

fn main() {
    println!("=== Group E / E0: EMNIST data sanity check (C8/D1 reproduction) ===");
    println!(
        "POP={} STEPS={} SEED_PATCHES={} ADD_PATCH=0.0 (no mutation)",
        POP_SIZE, TOTAL_STEPS, N_SEED_PATCHES
    );

    // Load all 4 datasets so label-offsets match the 4-way setup (only EMNIST is used).
    let mut all_train: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut all_labels: Vec<Vec<u8>> = Vec::new();
    let mut emnist_test: Option<(Vec<Vec<f32>>, Vec<u8>)> = None;
    for &kind in DATASET_KINDS.iter() {
        let imgs = mixed::load_idx_images(kind.images_path(), kind.transpose()).expect("load imgs");
        let lbls = mixed::load_idx_labels(kind.labels_path()).expect("load lbls");
        let n = imgs.len();
        let train_n = (n as f32 * TRAIN_FRACTION) as usize;
        let mut train_imgs = Vec::with_capacity(train_n);
        let mut train_lbls = Vec::with_capacity(train_n);
        let mut test_imgs = Vec::with_capacity(n - train_n);
        let mut test_lbls = Vec::with_capacity(n - train_n);
        for (j, (img, lbl)) in imgs.into_iter().zip(lbls.into_iter()).enumerate() {
            if j < train_n {
                train_imgs.push(img);
                train_lbls.push(lbl);
            } else {
                test_imgs.push(img);
                test_lbls.push(lbl);
            }
        }
        println!(
            "  {:<8} train={}  test={}",
            kind.short_name(),
            train_imgs.len(),
            test_imgs.len()
        );
        all_train.push(train_imgs);
        all_labels.push(train_lbls);
        if kind == DatasetKind::EmnistBalanced {
            emnist_test = Some((test_imgs, test_lbls));
        }
    }

    let train_datasets: Vec<Dataset> = all_train
        .iter()
        .zip(all_labels.iter())
        .map(|(imgs, lbls)| Dataset {
            images: imgs.clone(),
            labels: lbls.clone(),
        })
        .collect();
    let train_datasets_arc = Arc::new(train_datasets);
    let (test_images, test_labels) = emnist_test.expect("emnist test loaded");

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

    // Pure EMNIST niche (ratios [0, 0, 0, 1]).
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
    // No patch-count mutations — D1 baseline.
    evolution.mutation.add_patch_prob = 0.0;
    evolution.mutation.add_patch_burst_prob = 0.0;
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
            let best = niche.best_individual();
            println!(
                "  step {:>7} gen {:>3} lr={:.4} best_fit={:.4} avg_fit={:.4}  conn={}",
                step,
                niche.population.generation,
                lr,
                niche.best_fitness(),
                niche.avg_fitness(),
                best.network.connection_count,
            );
        }
        if step % EVOLVE_INTERVAL == 0 && step < TOTAL_STEPS {
            niche.evolve(&mut tracker, &evolution);
        }
    }

    // Top-3 cross-eval on EMNIST test set only.
    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });

    println!("\n--- Top 3 on EMNIST test set ---");
    for &idx in indices.iter().take(3) {
        let ind = &mut niche.population.individuals[idx];
        let id = ind.id;
        let fit = ind.fitness_score();
        let mut correct = 0usize;
        for (img, &lbl) in test_images.iter().zip(test_labels.iter()) {
            let probs = ind.network.forward(img);
            let target = lbl as usize + LABEL_OFFSETS[3];
            if argmax(probs) == target {
                correct += 1;
            }
        }
        let acc = correct as f32 / test_images.len() as f32;
        println!(
            "  id={:>5} fit={:.4}  test_emnist={:.4}  ({}/{})  conn={}",
            id,
            fit,
            acc,
            correct,
            test_images.len(),
            ind.network.connection_count,
        );
    }
    println!(
        "\nReference: D1/C8 baseline was 78.3% on EMNIST. Pass band: 77.5%+ → parquet OK; <77% → likely drift."
    );
}
