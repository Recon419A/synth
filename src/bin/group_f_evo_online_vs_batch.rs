//! Group F / F3: Online vs batched SGD *under evolution*.
//!
//! F1+F2 established that on a fixed architecture, online per-example SGD
//! is statistically equivalent to mini-batch SGD with linear LR scaling
//! (B=16 lr=0.16 and B=64 lr=0.64 match B=1 lr=0.01 within noise on MNIST).
//! F3 asks whether this conclusion survives the introduction of evolutionary
//! topology change.
//!
//! Plausible mechanism for online > batch under evolution: structural
//! mutations (warm-patch insertion, add_connection, add_node) introduce
//! fresh weights with no training history. Online SGD updates them
//! immediately on every example; batched SGD averages their gradients
//! across the batch, which may suppress signal during the critical
//! few-steps-after-mutation window where the lineage's survival depends
//! on fast adaptation.
//!
//! Conditions, single MNIST niche, seeded [128] hidden layer with patches:
//!   A: online (current Niche.train_batch path)             lr=0.01
//!   B: batched B=64                                        lr=0.64
//!
//! Same population size, evolution interval, mutation config, and total
//! example budget per condition. 2 seeds per condition (compute budget;
//! variance is small in F1+F2).
//!
//! Outputs: fitness trajectory + final test accuracy + best-patch-count
//! per condition.
//!
//! Run:
//!   cargo run --release --bin group_f_evo_online_vs_batch

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit, late_cycle_breaks, sanitize_stats};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::Niche;
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 10;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 128;
const PATCH_SIDE: u32 = 5;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const POP_SIZE: usize = 50;
const TRAINING_STEPS: u64 = 600_000;
const BATCH_SIZE_DISPATCH: u64 = 100; // rayon dispatch batch — independent of SGD batch
const BATCH_SIZE_SGD: usize = 64;
const LR_ONLINE: f32 = 0.01;
const LR_BATCHED: f32 = LR_ONLINE * BATCH_SIZE_SGD as f32; // linear scaling: 0.64
const FITNESS_WINDOW: usize = 1000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LOG_INTERVAL: u64 = 100_000;
const N_SEEDS: usize = 2;
const SEED_BASE: u64 = 0xF301;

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

fn build_population(
    pop_size: usize,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
) -> Population {
    let mut individuals = Vec::with_capacity(pop_size);
    for i in 0..pop_size {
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
            tracker,
            rng,
        );
        individuals.push(Individual::from_genome(genome, i as u32, FITNESS_WINDOW, 1));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Online,
    Batched,
}

#[derive(Clone)]
struct EvoResult {
    mode: Mode,
    seed: u64,
    final_test_acc: f32,
    best_fitness_curve: Vec<(u64, f32)>,
    avg_fitness_curve: Vec<(u64, f32)>,
    avg_patches_curve: Vec<(u64, f32)>,
    best_patches_final: usize,
}

fn run_condition(
    mode: Mode,
    seed: u64,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
) -> EvoResult {
    let mode_label = if mode == Mode::Online {
        "online"
    } else {
        "batched B=64"
    };
    println!("\n--- mode={} seed={:#x} ---", mode_label, seed);

    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let pop = build_population(POP_SIZE, &mut tracker, &mut rng);

    let dataset = Dataset {
        images: train_imgs.to_vec(),
        labels: train_lbls.to_vec(),
    };
    let arc = Arc::new(vec![dataset]);
    let stream = DataStream::new(Arc::clone(&arc), vec![1.0], vec![0]);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(pop, stream, "mnist".to_string(), niche_rng);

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

    let mut best_curve: Vec<(u64, f32)> = Vec::new();
    let mut avg_curve: Vec<(u64, f32)> = Vec::new();
    let mut patches_curve: Vec<(u64, f32)> = Vec::new();

    let mut step = 0u64;
    // Threshold-based evolve/log schedule — robust to step increments that don't divide
    // evenly into EVOLVE_INTERVAL / LOG_INTERVAL.
    let mut next_evolve = EVOLVE_INTERVAL;
    let mut next_log = LOG_INTERVAL;
    while step < TRAINING_STEPS {
        match mode {
            Mode::Online => {
                niche.train_batch(LR_ONLINE, BATCH_SIZE_DISPATCH as usize);
                step += BATCH_SIZE_DISPATCH;
            }
            Mode::Batched => {
                // Each batch_accumulated call processes BATCH_SIZE_SGD examples and does one
                // weight update. Run enough batches per outer iteration to roughly match
                // online's BATCH_SIZE_DISPATCH examples-per-round.
                let n_batches = (BATCH_SIZE_DISPATCH as usize) / BATCH_SIZE_SGD;
                for _ in 0..n_batches.max(1) {
                    niche.train_batch_accumulated(LR_BATCHED, BATCH_SIZE_SGD);
                    step += BATCH_SIZE_SGD as u64;
                }
            }
        }

        if step >= next_evolve && step < TRAINING_STEPS {
            niche.evolve(&mut tracker, &evolution);
            next_evolve += EVOLVE_INTERVAL;
        }

        if step >= next_log || step >= TRAINING_STEPS {
            let best = niche.best_fitness();
            let avg = niche.avg_fitness();
            let avg_conns = niche.avg_connections();
            // Avg patches = each individual's count of patch nodes; approximate via
            // (avg_conns - baseline)/something. Easier: scan individuals directly.
            let avg_patches = niche
                .population
                .individuals
                .iter()
                .map(|ind| {
                    ind.genome
                        .nodes
                        .iter()
                        .filter(|n| n.patch.is_some())
                        .count()
                })
                .sum::<usize>() as f32
                / niche.population.individuals.len() as f32;
            best_curve.push((step, best));
            avg_curve.push((step, avg));
            patches_curve.push((step, avg_patches));
            println!(
                "  step {:>7} gen {:>3} best_fit={:.4} avg_fit={:.4} avg_conn={:.0} avg_patches={:.1}",
                step, niche.population.generation, best, avg, avg_conns, avg_patches,
            );
            next_log += LOG_INTERVAL;
        }
    }

    // Final: evaluate best individual on test set
    let best_idx = niche
        .population
        .individuals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    let best_test_acc = niche.population.individuals[best_idx].evaluate(test_imgs, test_lbls, 0);
    let best_patches = niche.population.individuals[best_idx]
        .genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .count();
    println!(
        "  >>> best test acc = {:.4}  best_patches = {}",
        best_test_acc, best_patches
    );

    EvoResult {
        mode,
        seed,
        final_test_acc: best_test_acc,
        best_fitness_curve: best_curve,
        avg_fitness_curve: avg_curve,
        avg_patches_curve: patches_curve,
        best_patches_final: best_patches,
    }
}

fn main() {
    println!("=== Group F / F3: Online vs batched SGD under evolution ===");
    println!(
        "POP_SIZE={} TRAINING_STEPS={} BATCH_SGD={} LR_ON={} LR_BATCH={} N_SEEDS={}",
        POP_SIZE, TRAINING_STEPS, BATCH_SIZE_SGD, LR_ONLINE, LR_BATCHED, N_SEEDS,
    );

    println!("\nLoading MNIST...");
    let imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("load mnist images");
    let lbls = mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("load mnist labels");
    let n = imgs.len();
    let train_n = (n as f32 * TRAIN_FRACTION) as usize;

    let (mut train_imgs, mut test_imgs): (Vec<_>, Vec<_>) = imgs
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let mut train_imgs: Vec<Vec<f32>> = train_imgs.drain(..).map(|(_, v)| v).collect();
    let test_imgs: Vec<Vec<f32>> = test_imgs.drain(..).map(|(_, v)| v).collect();
    let (mut train_lbls, mut test_lbls): (Vec<_>, Vec<_>) = lbls
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let mut train_lbls: Vec<u8> = train_lbls.drain(..).map(|(_, v)| v).collect();
    let test_lbls: Vec<u8> = test_lbls.drain(..).map(|(_, v)| v).collect();

    let mut shuffler = StdRng::seed_from_u64(0xF300);
    {
        let mut idxs: Vec<usize> = (0..train_imgs.len()).collect();
        idxs.shuffle(&mut shuffler);
        let new_imgs: Vec<Vec<f32>> = idxs.iter().map(|&i| train_imgs[i].clone()).collect();
        let new_lbls: Vec<u8> = idxs.iter().map(|&i| train_lbls[i]).collect();
        train_imgs = new_imgs;
        train_lbls = new_lbls;
    }
    println!("  train={} test={}", train_imgs.len(), test_imgs.len());

    let mut results: Vec<EvoResult> = Vec::new();
    for mode in [Mode::Online, Mode::Batched] {
        for s in 0..N_SEEDS {
            let seed = SEED_BASE + (mode as u64) * 1000 + s as u64;
            let r = run_condition(mode, seed, &train_imgs, &train_lbls, &test_imgs, &test_lbls);
            results.push(r);
        }
    }

    println!("\n############### SUMMARY ###############");
    println!(
        "{:<20}{:<10}{:<14}{:<14}{:<14}",
        "mode", "seed", "final_test", "best_patches", "best_fitness"
    );
    for r in &results {
        let label = if r.mode == Mode::Online {
            "online"
        } else {
            "batched B=64"
        };
        let last_best = r.best_fitness_curve.last().map(|(_, f)| *f).unwrap_or(0.0);
        println!(
            "{:<20}{:#010x} {:<14.4}{:<14}{:<14.4}",
            label, r.seed, r.final_test_acc, r.best_patches_final, last_best
        );
    }

    // Mean per mode
    println!("\n--- per-mode mean ---");
    for mode in [Mode::Online, Mode::Batched] {
        let label = if mode == Mode::Online {
            "online"
        } else {
            "batched B=64"
        };
        let runs: Vec<&EvoResult> = results.iter().filter(|r| r.mode == mode).collect();
        let mean_test: f32 = runs.iter().map(|r| r.final_test_acc).sum::<f32>() / runs.len() as f32;
        let mean_patches: f32 = runs
            .iter()
            .map(|r| r.best_patches_final as f32)
            .sum::<f32>()
            / runs.len() as f32;
        let mean_best: f32 = runs
            .iter()
            .map(|r| r.best_fitness_curve.last().map(|(_, f)| *f).unwrap_or(0.0))
            .sum::<f32>()
            / runs.len() as f32;
        println!(
            "  {:<14} mean_test_acc={:.4} mean_patches={:.1} mean_best_fitness={:.4}",
            label, mean_test, mean_patches, mean_best
        );
    }

    // Fitness curves side-by-side
    println!("\n--- best-fitness curves (mean across seeds) ---");
    let online_first = results.iter().find(|r| r.mode == Mode::Online).unwrap();
    let xs: Vec<u64> = online_first
        .best_fitness_curve
        .iter()
        .map(|(s, _)| *s)
        .collect();
    print!(
        "{:<10}{:<20}{:<20}{:<14}{:<14}",
        "step", "online best", "batched best", "online patches", "batched patches"
    );
    println!();
    for (i, &x) in xs.iter().enumerate() {
        let avg_for = |mode: Mode, field: usize| -> f32 {
            let runs: Vec<&EvoResult> = results.iter().filter(|r| r.mode == mode).collect();
            let vals: Vec<f32> = runs
                .iter()
                .map(|r| {
                    let v = match field {
                        0 => r.best_fitness_curve.get(i).map(|(_, f)| *f),
                        1 => r.avg_patches_curve.get(i).map(|(_, p)| *p),
                        _ => None,
                    };
                    v.unwrap_or(0.0)
                })
                .collect();
            vals.iter().sum::<f32>() / vals.len() as f32
        };
        print!(
            "{:<10}{:<20.4}{:<20.4}{:<14.1}{:<14.1}",
            x,
            avg_for(Mode::Online, 0),
            avg_for(Mode::Batched, 0),
            avg_for(Mode::Online, 1),
            avg_for(Mode::Batched, 1),
        );
        println!();
    }

    let (dangling, cycle_breaks) = sanitize_stats();
    let late = late_cycle_breaks();
    println!(
        "\nsanitize stats: dangling_drops={} cycle_breaks={} late={}",
        dangling, cycle_breaks, late,
    );
}
