//! Group E / E6: Permuted-MNIST continual learning.
//!
//! Tests the "population diversity buffers catastrophic forgetting" claim
//! that's been informal background for Group E. Setup: 3 sequential tasks,
//! each is MNIST with a fixed random pixel permutation. Train each task
//! for 300K steps then evaluate on all 3 tasks. Compare:
//!
//!   Condition A: single individual (pop=1) — baseline catastrophic forgetting.
//!   Condition B: population (pop=50) with warm-start — does population
//!                dynamics + count evolution buffer forgetting?
//!
//! The classic continual-learning question: after training tasks 1→2→3,
//! how much of task 1 is preserved? A high-quality result is "small loss
//! on earlier tasks." Industry CL methods (EWC, replay) attack this with
//! regularization or rehearsal. Our hypothesis is that population diversity
//! — multiple individuals carrying slightly different solutions —
//! naturally preserves more historical knowledge than a single network.
//!
//! Output is an accuracy matrix per condition:
//!
//!   After training task k, evaluate every individual on every task,
//!   take the BEST per (training_task, eval_task) cell.
//!
//! Forgetting per task i = max_k acc[k, i] - acc[K-1, i]
//! Average final accuracy = mean(acc[K-1, :])
//!
//! Setup: 3 tasks (permutations of MNIST), 300K steps each.
//!
//! Run:
//!   cargo run --release --bin group_e_permuted_mnist

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::crossover::dangling_prune_count;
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

const FITNESS_WINDOW: usize = 1000;
const STEPS_PER_TASK: u64 = 300_000;
const BATCH_SIZE: u64 = 100;
const LOG_INTERVAL: u64 = 60_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const N_TASKS: usize = 3;
const SEED: u64 = 0xE601;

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

/// Apply a permutation `perm` (where perm[i] = j means pixel i maps to pixel j)
/// to every image in `imgs`.
fn permute_images(imgs: &[Vec<f32>], perm: &[u32]) -> Vec<Vec<f32>> {
    let n_pix = perm.len();
    imgs.iter()
        .map(|img| {
            let mut out = vec![0.0f32; n_pix];
            for i in 0..n_pix {
                out[i] = img[perm[i] as usize];
            }
            out
        })
        .collect()
}

fn build_permutation(seed: u64, n: usize) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut perm: Vec<u32> = (0..n as u32).collect();
    perm.shuffle(&mut rng);
    perm
}

fn evaluate_on(ind: &mut Individual, test_imgs: &[Vec<f32>], test_lbls: &[u8]) -> f32 {
    let mut correct = 0usize;
    for (img, &lbl) in test_imgs.iter().zip(test_lbls.iter()) {
        let probs = ind.network.forward(img);
        if argmax(probs) == lbl as usize {
            correct += 1;
        }
    }
    correct as f32 / test_imgs.len() as f32
}

fn build_population(
    pop_size: usize,
    n_seed_patches: u32,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    num_datasets: usize,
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
            n_seed_patches,
            PATCH_SIDE,
            init,
            0,
            tracker,
            rng,
        );
        individuals.push(Individual::from_genome(
            genome,
            i as u32,
            FITNESS_WINDOW,
            num_datasets,
        ));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

fn run_condition(
    condition: &str,
    pop_size: usize,
    warm: bool,
    train_per_task: &[Vec<Vec<f32>>],
    train_labels: &[Vec<u8>],
    test_per_task: &[(Vec<Vec<f32>>, Vec<u8>)],
    seed: u64,
) -> Vec<Vec<f32>> {
    println!(
        "\n=== Condition {}: pop={} warm={} ===",
        condition, pop_size, warm
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let pop = build_population(pop_size, N_SEED_PATCHES, &mut tracker, &mut rng, 1);

    // Wrap a single-dataset stream per task. We'll rebuild the niche each task.
    let mut evolution = EvolutionConfig::default();
    evolution.population_size = pop_size;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = if warm { 0.10 } else { 0.0 };
    evolution.mutation.add_patch_burst_prob = if warm { 0.05 } else { 0.0 };
    evolution.mutation.add_patch_burst_count = 4;
    evolution.mutation.warm_patch_insertion = warm;
    evolution.mutation.warm_parent_ratio = 0.5;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    // Accuracy matrix: [training_task][eval_task] = best accuracy across population.
    let mut acc_matrix: Vec<Vec<f32>> = vec![vec![0.0; N_TASKS]; N_TASKS];

    let mut population = pop;

    for task_idx in 0..N_TASKS {
        // Build per-task stream (single dataset).
        let dataset = Dataset {
            images: train_per_task[task_idx].clone(),
            labels: train_labels[task_idx].clone(),
        };
        let arc_datasets = Arc::new(vec![dataset]);
        let stream = DataStream::new(Arc::clone(&arc_datasets), vec![1.0], vec![0]);
        let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
        let mut niche = Niche::new(population, stream, format!("task_{}", task_idx), niche_rng);

        println!("  --- training on task {} ---", task_idx);
        let mut step = 0u64;
        while step < STEPS_PER_TASK {
            let lr = lr_at(LR_START, LR_END, step, STEPS_PER_TASK);
            niche.train_batch(lr, BATCH_SIZE as usize);
            step += BATCH_SIZE;
            if step % LOG_INTERVAL == 0 {
                println!(
                    "    step {:>7} gen {:>3} lr={:.4} best_fit={:.4} avg_fit={:.4}",
                    step,
                    niche.population.generation,
                    lr,
                    niche.best_fitness(),
                    niche.avg_fitness(),
                );
            }
            if step % EVOLVE_INTERVAL == 0 && step < STEPS_PER_TASK {
                niche.evolve(&mut tracker, &evolution);
            }
        }

        // Evaluate on all tasks: take BEST individual's accuracy per task.
        population = niche.population;
        for eval_idx in 0..N_TASKS {
            let mut best_acc = 0.0f32;
            for ind in population.individuals.iter_mut() {
                let a = evaluate_on(ind, &test_per_task[eval_idx].0, &test_per_task[eval_idx].1);
                if a > best_acc {
                    best_acc = a;
                }
            }
            acc_matrix[task_idx][eval_idx] = best_acc;
        }
        println!(
            "  after task {}: acc on tasks 0..{} = {:?}",
            task_idx,
            N_TASKS - 1,
            acc_matrix[task_idx]
                .iter()
                .map(|a| (a * 1000.0).round() / 1000.0)
                .collect::<Vec<f32>>(),
        );
    }

    acc_matrix
}

fn print_matrix(label: &str, matrix: &[Vec<f32>]) {
    println!("\n--- {} accuracy matrix ---", label);
    print!("                 ");
    for j in 0..N_TASKS {
        print!("  eval task {} ", j);
    }
    println!();
    for (i, row) in matrix.iter().enumerate() {
        print!("  after task {}: ", i);
        for &v in row {
            print!("    {:.3}    ", v);
        }
        println!();
    }
    let final_row = matrix.last().unwrap();
    let avg_final: f32 = final_row.iter().sum::<f32>() / final_row.len() as f32;
    println!("  avg final acc: {:.4}", avg_final);
    // Forgetting per task i = max over training task k of acc[k,i] minus acc[K-1,i].
    let mut fwd_max: Vec<f32> = vec![0.0; N_TASKS];
    for row in matrix.iter() {
        for (j, &v) in row.iter().enumerate() {
            if v > fwd_max[j] {
                fwd_max[j] = v;
            }
        }
    }
    let forgetting: Vec<f32> = (0..N_TASKS).map(|j| fwd_max[j] - final_row[j]).collect();
    println!(
        "  per-task forgetting (max-acc - final): {:?}",
        forgetting
            .iter()
            .map(|f| (f * 1000.0).round() / 1000.0)
            .collect::<Vec<f32>>(),
    );
    let avg_forget: f32 = forgetting.iter().sum::<f32>() / forgetting.len() as f32;
    println!("  avg forgetting: {:.4}", avg_forget);
}

fn main() {
    println!("=== Group E / E6: Permuted-MNIST continual learning ===");
    println!(
        "N_TASKS={} STEPS_PER_TASK={} SEED_PATCHES={}",
        N_TASKS, STEPS_PER_TASK, N_SEED_PATCHES,
    );

    println!("\nLoading MNIST...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("load mnist images");
    let mnist_lbls =
        mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("load mnist labels");
    assert_eq!(mnist_imgs.len(), mnist_lbls.len());
    let n = mnist_imgs.len();
    let train_n = (n as f32 * TRAIN_FRACTION) as usize;

    // Split into train and test once; permute both.
    let (base_train_imgs, base_test_imgs): (Vec<_>, Vec<_>) = mnist_imgs
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let base_train_imgs: Vec<Vec<f32>> = base_train_imgs.into_iter().map(|(_, v)| v).collect();
    let base_test_imgs: Vec<Vec<f32>> = base_test_imgs.into_iter().map(|(_, v)| v).collect();
    let (base_train_lbls, base_test_lbls): (Vec<_>, Vec<_>) = mnist_lbls
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let base_train_lbls: Vec<u8> = base_train_lbls.into_iter().map(|(_, v)| v).collect();
    let base_test_lbls: Vec<u8> = base_test_lbls.into_iter().map(|(_, v)| v).collect();
    println!(
        "  train={} test={} (split fraction {})",
        base_train_imgs.len(),
        base_test_imgs.len(),
        TRAIN_FRACTION,
    );

    // Build N_TASKS permutations (task 0 = identity).
    let mut train_per_task: Vec<Vec<Vec<f32>>> = Vec::with_capacity(N_TASKS);
    let mut test_per_task: Vec<(Vec<Vec<f32>>, Vec<u8>)> = Vec::with_capacity(N_TASKS);
    let train_labels: Vec<Vec<u8>> = (0..N_TASKS).map(|_| base_train_lbls.clone()).collect();
    for t in 0..N_TASKS {
        let perm = if t == 0 {
            (0..(IMG_WIDTH * IMG_WIDTH)).collect()
        } else {
            build_permutation(SEED + 100 + t as u64, (IMG_WIDTH * IMG_WIDTH) as usize)
        };
        train_per_task.push(permute_images(&base_train_imgs, &perm));
        test_per_task.push((
            permute_images(&base_test_imgs, &perm),
            base_test_lbls.clone(),
        ));
        println!(
            "  task {} ready (perm seed {})",
            t,
            if t == 0 { 0 } else { SEED + 100 + t as u64 }
        );
    }

    // Condition A: single individual, no warm-start (pop=1).
    let acc_a = run_condition(
        "A (pop=1 no warm)",
        1,
        false,
        &train_per_task,
        &train_labels,
        &test_per_task,
        SEED,
    );

    // Condition B: population, warm-start enabled (pop=50).
    let acc_b = run_condition(
        "B (pop=50 warm)",
        50,
        true,
        &train_per_task,
        &train_labels,
        &test_per_task,
        SEED + 1,
    );

    print_matrix("A (pop=1 no warm)", &acc_a);
    print_matrix("B (pop=50 warm)", &acc_b);

    let (dangling, cycle_breaks) = sanitize_stats();
    let late = late_cycle_breaks();
    println!(
        "\nsanitize stats: dangling_drops={} cycle_breaks={} late={} (crossover-pruned={})",
        dangling,
        cycle_breaks,
        late,
        dangling_prune_count(),
    );
}
