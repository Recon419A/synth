//! Group E / E8: Long-sequence continual learning with replay.
//!
//! Follow-on to E7. E7 showed that a 100-example replay buffer per prior task
//! closes 64% of the catastrophic-forgetting gap on a 3-task permuted-MNIST
//! sequence, and a 1000-example buffer closes it almost entirely. Population
//! diversity is a small modulator (+2pp) on top.
//!
//! E8 asks: does this hold at longer sequence lengths? CL literature's
//! standard difficulty knob is task count. 3 tasks is toy; 5–10 tasks is
//! where interference compounds and naive replay can fail. Two questions:
//!
//!   1. Does forgetting stay bounded as N_TASKS grows, or does it climb?
//!   2. Does the +2pp population effect from E7's D-vs-B widen at longer
//!      sequences, or stay flat? Population-as-CL-mechanism gets its second
//!      chance here.
//!
//! Conditions per N_TASKS in {5, 8}:
//!   B*: pop=1,  replay=100/task  (E7 condition B at this sequence length)
//!   D*: pop=50, warm, replay=100/task  (E7 condition D at this sequence length)
//!
//! Buffer size held at 100/task so total replay mass grows linearly with task
//! count — at task k, the current task gets 1/(k+1) of training. By the
//! final task in an 8-task sequence, only 12.5% of training is on current
//! data. That's the regime stress test.
//!
//! Run:
//!   cargo run --release --bin group_e_long_cl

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
const LOG_INTERVAL: u64 = 120_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const REPLAY_PER_TASK: usize = 100;
const SEED: u64 = 0xE801;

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

#[derive(Clone, Copy)]
struct ConditionSpec {
    label: &'static str,
    pop_size: usize,
    warm: bool,
}

fn run_condition(
    spec: ConditionSpec,
    n_tasks: usize,
    train_per_task: &[Vec<Vec<f32>>],
    train_labels: &[Vec<u8>],
    test_per_task: &[(Vec<Vec<f32>>, Vec<u8>)],
    seed: u64,
) -> Vec<Vec<f32>> {
    println!(
        "\n=== Condition {}: pop={} warm={} N_TASKS={} replay={} ===",
        spec.label, spec.pop_size, spec.warm, n_tasks, REPLAY_PER_TASK,
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    // num_datasets sized for worst case: at task n_tasks-1 the stream has n_tasks datasets.
    let pop = build_population(
        spec.pop_size,
        N_SEED_PATCHES,
        &mut tracker,
        &mut rng,
        n_tasks,
    );

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = spec.pop_size;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = if spec.warm { 0.10 } else { 0.0 };
    evolution.mutation.add_patch_burst_prob = if spec.warm { 0.05 } else { 0.0 };
    evolution.mutation.add_patch_burst_count = 4;
    evolution.mutation.warm_patch_insertion = spec.warm;
    evolution.mutation.warm_parent_ratio = 0.5;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let replay_buffers: Vec<Dataset> = (0..n_tasks)
        .map(|t| {
            let take = REPLAY_PER_TASK.min(train_per_task[t].len());
            Dataset {
                images: train_per_task[t][..take].to_vec(),
                labels: train_labels[t][..take].to_vec(),
            }
        })
        .collect();

    let mut acc_matrix: Vec<Vec<f32>> = vec![vec![0.0; n_tasks]; n_tasks];
    let mut population = pop;

    for task_idx in 0..n_tasks {
        let stream = build_stream_for_task(
            task_idx,
            &replay_buffers,
            train_per_task[task_idx].clone(),
            train_labels[task_idx].clone(),
        );
        let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
        let mut niche = Niche::new(population, stream, format!("task_{}", task_idx), niche_rng);

        let n_datasets_this_task = task_idx + 1;
        println!(
            "  --- training on task {} ({} datasets in stream, each @ {:.3}) ---",
            task_idx,
            n_datasets_this_task,
            1.0 / n_datasets_this_task as f32,
        );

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

        population = niche.population;
        for eval_idx in 0..n_tasks {
            let mut best_acc = 0.0f32;
            for ind in population.individuals.iter_mut() {
                let a = evaluate_on(ind, &test_per_task[eval_idx].0, &test_per_task[eval_idx].1);
                if a > best_acc {
                    best_acc = a;
                }
            }
            acc_matrix[task_idx][eval_idx] = best_acc;
        }
        // Compact summary: just final-row partial average up to this task and forgetting on task 0.
        let partial_final: f32 =
            acc_matrix[task_idx][..=task_idx].iter().sum::<f32>() / (task_idx + 1) as f32;
        let task0_drop = acc_matrix[0][0] - acc_matrix[task_idx][0];
        println!(
            "  after task {}: partial_avg_acc[0..={}]={:.3}  task0_drop={:.3}",
            task_idx, task_idx, partial_final, task0_drop,
        );
    }

    acc_matrix
}

fn print_matrix(label: &str, matrix: &[Vec<f32>]) {
    let n = matrix.len();
    println!("\n--- {} accuracy matrix ({} tasks) ---", label, n);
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
    let final_row = matrix.last().unwrap();
    let avg_final: f32 = final_row.iter().sum::<f32>() / final_row.len() as f32;
    println!("  avg final acc: {:.4}", avg_final);
    let mut fwd_max: Vec<f32> = vec![0.0; n];
    for row in matrix.iter() {
        for (j, &v) in row.iter().enumerate() {
            if v > fwd_max[j] {
                fwd_max[j] = v;
            }
        }
    }
    let forgetting: Vec<f32> = (0..n).map(|j| fwd_max[j] - final_row[j]).collect();
    let avg_forget: f32 = forgetting.iter().sum::<f32>() / forgetting.len() as f32;
    println!(
        "  per-task forgetting: {:?}",
        forgetting
            .iter()
            .map(|f| (f * 1000.0).round() / 1000.0)
            .collect::<Vec<f32>>(),
    );
    println!("  avg forgetting: {:.4}", avg_forget);
}

fn run_for_n_tasks(
    n_tasks: usize,
    base_train_imgs: &[Vec<f32>],
    base_train_lbls: &[u8],
    base_test_imgs: &[Vec<f32>],
    base_test_lbls: &[u8],
) -> Vec<(ConditionSpec, Vec<Vec<f32>>)> {
    println!("\n############### N_TASKS = {} ###############", n_tasks);

    // Use the same E6/E7 perm-seed family for compatibility: 0xE601 + 100 + t.
    const PERM_BASE: u64 = 0xE601;
    let mut train_per_task: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_tasks);
    let mut test_per_task: Vec<(Vec<Vec<f32>>, Vec<u8>)> = Vec::with_capacity(n_tasks);
    let train_labels: Vec<Vec<u8>> = (0..n_tasks).map(|_| base_train_lbls.to_vec()).collect();

    for t in 0..n_tasks {
        let perm = if t == 0 {
            (0..(IMG_WIDTH * IMG_WIDTH)).collect()
        } else {
            build_permutation(PERM_BASE + 100 + t as u64, (IMG_WIDTH * IMG_WIDTH) as usize)
        };
        train_per_task.push(permute_images(base_train_imgs, &perm));
        test_per_task.push((
            permute_images(base_test_imgs, &perm),
            base_test_lbls.to_vec(),
        ));
    }

    let conditions = [
        ConditionSpec {
            label: "B (pop=1 replay=100)",
            pop_size: 1,
            warm: false,
        },
        ConditionSpec {
            label: "D (pop=50 warm replay=100)",
            pop_size: 50,
            warm: true,
        },
    ];

    let mut out: Vec<(ConditionSpec, Vec<Vec<f32>>)> = Vec::with_capacity(conditions.len());
    for (i, spec) in conditions.iter().enumerate() {
        let m = run_condition(
            *spec,
            n_tasks,
            &train_per_task,
            &train_labels,
            &test_per_task,
            SEED + (n_tasks as u64) * 1000 + i as u64,
        );
        out.push((*spec, m));
    }
    out
}

fn main() {
    println!("=== Group E / E8: Long-sequence replay-based CL ===");
    println!(
        "STEPS_PER_TASK={} REPLAY_PER_TASK={} SEED_PATCHES={}",
        STEPS_PER_TASK, REPLAY_PER_TASK, N_SEED_PATCHES,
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

    let mut all_runs: Vec<(usize, Vec<(ConditionSpec, Vec<Vec<f32>>)>)> = Vec::new();
    for &n_tasks in &[5usize, 8] {
        let runs = run_for_n_tasks(
            n_tasks,
            &base_train_imgs,
            &base_train_lbls,
            &base_test_imgs,
            &base_test_lbls,
        );
        all_runs.push((n_tasks, runs));
    }

    println!("\n############### MATRICES ###############");
    for (n_tasks, runs) in &all_runs {
        for (spec, m) in runs {
            print_matrix(&format!("N={} {}", n_tasks, spec.label), m);
        }
    }

    println!("\n############### SUMMARY ###############");
    println!(
        "{:<8}{:<32}{:<14}{:<14}{:<14}",
        "N_tasks", "condition", "avg_final", "avg_forget", "task0_drop"
    );
    for (n_tasks, runs) in &all_runs {
        for (spec, m) in runs {
            let n = m.len();
            let final_row = m.last().unwrap();
            let avg_final: f32 = final_row.iter().sum::<f32>() / n as f32;
            let mut fwd_max: Vec<f32> = vec![0.0; n];
            for row in m.iter() {
                for (j, &v) in row.iter().enumerate() {
                    if v > fwd_max[j] {
                        fwd_max[j] = v;
                    }
                }
            }
            let avg_forget: f32 = (0..n).map(|j| fwd_max[j] - final_row[j]).sum::<f32>() / n as f32;
            let task0_drop = m[0][0] - final_row[0];
            println!(
                "{:<8}{:<32}{:<14.4}{:<14.4}{:<14.4}",
                n_tasks, spec.label, avg_final, avg_forget, task0_drop
            );
        }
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
