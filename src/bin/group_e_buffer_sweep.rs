//! Group E / E9: Replay buffer size sweep at N=8.
//!
//! E8 left a fork: replay-100 forgetting climbs ~linearly with task count
//! (15pp at N=3, 23pp at N=5, 27pp at N=8). Either the problem is buffer
//! size (fixable by scaling — uninteresting from a mechanism standpoint)
//! or compounding interference replay alone can't fix (motivates structural
//! CL mechanisms in E10+).
//!
//! E9 holds N_TASKS=8 fixed and sweeps replay buffer size: 100, 300, 1000,
//! 3000 examples per prior task. Pop=1 throughout (population effect is
//! settled small from E6+E7+E8; isolating the buffer axis here).
//!
//! Prediction:
//!   - If forgetting drops smoothly with buffer size (e.g. 27pp → 15pp → 8pp → 5pp),
//!     replay alone is sufficient and the recipe is "scale buffer with task count."
//!   - If forgetting plateaus (e.g. 27pp → 22pp → 20pp → 19pp), there's
//!     compounding interference that replay alone cannot fix; E10 structural
//!     mechanisms become well-motivated.
//!
//! Run:
//!   cargo run --release --bin group_e_buffer_sweep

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
const LOG_INTERVAL: u64 = 150_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const N_TASKS: usize = 8;
const SEED: u64 = 0xE901;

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
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    num_datasets: usize,
) -> Population {
    let init = PatchInit::Spatial;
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
    let individuals = vec![Individual::from_genome(
        genome,
        0,
        FITNESS_WINDOW,
        num_datasets,
    )];
    Population {
        individuals,
        generation: 0,
        next_individual_id: 1,
    }
}

fn build_stream_for_task(
    task_idx: usize,
    replay_buffers: &[Dataset],
    current_train_imgs: Vec<Vec<f32>>,
    current_train_lbls: Vec<u8>,
) -> DataStream {
    let mut datasets: Vec<Dataset> = Vec::with_capacity(task_idx + 1);
    for buf in replay_buffers.iter().take(task_idx) {
        datasets.push(Dataset {
            images: buf.images.clone(),
            labels: buf.labels.clone(),
        });
    }
    datasets.push(Dataset {
        images: current_train_imgs,
        labels: current_train_lbls,
    });
    let n = datasets.len();
    let r = 1.0 / n as f32;
    let ratios = vec![r; n];
    let label_offsets = vec![0usize; n];
    DataStream::new(Arc::new(datasets), ratios, label_offsets)
}

fn run_for_buffer_size(
    buffer_size: usize,
    train_per_task: &[Vec<Vec<f32>>],
    train_labels: &[Vec<u8>],
    test_per_task: &[(Vec<Vec<f32>>, Vec<u8>)],
    seed: u64,
) -> Vec<Vec<f32>> {
    println!(
        "\n=== Replay buffer = {} examples/task (N_TASKS={}) ===",
        buffer_size, N_TASKS
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let pop = build_population(&mut tracker, &mut rng, N_TASKS);

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = 1;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = 0.0;
    evolution.mutation.add_patch_burst_prob = 0.0;
    evolution.mutation.warm_patch_insertion = false;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let replay_buffers: Vec<Dataset> = (0..N_TASKS)
        .map(|t| {
            let take = buffer_size.min(train_per_task[t].len());
            Dataset {
                images: train_per_task[t][..take].to_vec(),
                labels: train_labels[t][..take].to_vec(),
            }
        })
        .collect();

    let mut acc_matrix: Vec<Vec<f32>> = vec![vec![0.0; N_TASKS]; N_TASKS];
    let mut population = pop;

    for task_idx in 0..N_TASKS {
        let stream = build_stream_for_task(
            task_idx,
            &replay_buffers,
            train_per_task[task_idx].clone(),
            train_labels[task_idx].clone(),
        );
        let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
        let mut niche = Niche::new(population, stream, format!("task_{}", task_idx), niche_rng);

        let mut step = 0u64;
        while step < STEPS_PER_TASK {
            let lr = lr_at(LR_START, LR_END, step, STEPS_PER_TASK);
            niche.train_batch(lr, BATCH_SIZE as usize);
            step += BATCH_SIZE;
            if step % LOG_INTERVAL == 0 {
                println!(
                    "  task {} step {:>7} lr={:.4} best_fit={:.4}",
                    task_idx,
                    step,
                    lr,
                    niche.best_fitness(),
                );
            }
            if step % EVOLVE_INTERVAL == 0 && step < STEPS_PER_TASK {
                niche.evolve(&mut tracker, &evolution);
            }
        }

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
        let partial_final: f32 =
            acc_matrix[task_idx][..=task_idx].iter().sum::<f32>() / (task_idx + 1) as f32;
        let task0_drop = acc_matrix[0][0] - acc_matrix[task_idx][0];
        println!(
            "  after task {}: partial_avg[0..={}]={:.3}  task0_drop={:.3}",
            task_idx, task_idx, partial_final, task0_drop,
        );
    }

    acc_matrix
}

fn summarize(matrix: &[Vec<f32>]) -> (f32, f32, f32) {
    let n = matrix.len();
    let final_row = matrix.last().unwrap();
    let avg_final: f32 = final_row.iter().sum::<f32>() / n as f32;
    let mut fwd_max: Vec<f32> = vec![0.0; n];
    for row in matrix.iter() {
        for (j, &v) in row.iter().enumerate() {
            if v > fwd_max[j] {
                fwd_max[j] = v;
            }
        }
    }
    let avg_forget: f32 = (0..n).map(|j| fwd_max[j] - final_row[j]).sum::<f32>() / n as f32;
    let task0_drop = matrix[0][0] - final_row[0];
    (avg_final, avg_forget, task0_drop)
}

fn print_matrix(label: &str, matrix: &[Vec<f32>]) {
    let n = matrix.len();
    println!("\n--- {} ({} tasks) ---", label, n);
    print!("              ");
    for j in 0..n {
        print!(" t{:>2}  ", j);
    }
    println!();
    for (i, row) in matrix.iter().enumerate() {
        print!("  after t{:>2}: ", i);
        for &v in row {
            print!(" {:.3}", v);
        }
        println!();
    }
    let (avg_final, avg_forget, task0_drop) = summarize(matrix);
    println!(
        "  avg_final={:.4}  avg_forget={:.4}  task0_drop={:.4}",
        avg_final, avg_forget, task0_drop
    );
}

fn main() {
    println!(
        "=== Group E / E9: Replay buffer size sweep at N={} ===",
        N_TASKS
    );
    println!(
        "STEPS_PER_TASK={} SEED_PATCHES={}",
        STEPS_PER_TASK, N_SEED_PATCHES
    );

    println!("\nLoading MNIST...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("load mnist images");
    let mnist_lbls =
        mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("load mnist labels");
    let n = mnist_imgs.len();
    let train_n = (n as f32 * TRAIN_FRACTION) as usize;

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

    const PERM_BASE: u64 = 0xE601;
    let mut train_per_task: Vec<Vec<Vec<f32>>> = Vec::with_capacity(N_TASKS);
    let mut test_per_task: Vec<(Vec<Vec<f32>>, Vec<u8>)> = Vec::with_capacity(N_TASKS);
    let train_labels: Vec<Vec<u8>> = (0..N_TASKS).map(|_| base_train_lbls.clone()).collect();
    for t in 0..N_TASKS {
        let perm = if t == 0 {
            (0..(IMG_WIDTH * IMG_WIDTH)).collect()
        } else {
            build_permutation(PERM_BASE + 100 + t as u64, (IMG_WIDTH * IMG_WIDTH) as usize)
        };
        train_per_task.push(permute_images(&base_train_imgs, &perm));
        test_per_task.push((
            permute_images(&base_test_imgs, &perm),
            base_test_lbls.clone(),
        ));
    }

    let buffer_sizes = [100usize, 300, 1000, 3000];
    let mut results: Vec<(usize, Vec<Vec<f32>>)> = Vec::with_capacity(buffer_sizes.len());
    for (i, &bs) in buffer_sizes.iter().enumerate() {
        let m = run_for_buffer_size(
            bs,
            &train_per_task,
            &train_labels,
            &test_per_task,
            SEED + i as u64,
        );
        results.push((bs, m));
    }

    println!("\n############### MATRICES ###############");
    for (bs, m) in &results {
        print_matrix(&format!("buffer={}/task", bs), m);
    }

    println!("\n############### SUMMARY ###############");
    println!(
        "{:<12}{:<14}{:<14}{:<14}",
        "buffer", "avg_final", "avg_forget", "task0_drop"
    );
    for (bs, m) in &results {
        let (avg_final, avg_forget, task0_drop) = summarize(m);
        println!(
            "{:<12}{:<14.4}{:<14.4}{:<14.4}",
            bs, avg_final, avg_forget, task0_drop
        );
    }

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
