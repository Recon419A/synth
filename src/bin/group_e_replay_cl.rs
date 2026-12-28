//! Group E / E7: Replay-based continual learning.
//!
//! Direct follow-on to E6. E6 showed that population dynamics alone do not
//! buffer catastrophic forgetting on Permuted-MNIST (pop=50 gave +1.5pp final
//! accuracy and only −1pp forgetting vs pop=1, well within noise). E7 asks:
//! does adding a small replay buffer close the 45pp forgetting gap?
//!
//! Conditions (same 3 sequential permuted-MNIST tasks as E6, 300K steps each):
//!
//!   A: pop=1,  replay=0           (E6 baseline reproduction)
//!   B: pop=1,  replay=100/task    (small buffer — minimum-credible CL baseline)
//!   C: pop=1,  replay=1000/task   (medium buffer — bounds the budget story)
//!   D: pop=50, replay=100/task    (does population stack with replay?)
//!
//! Replay strategy is "balanced replay": at task k, every prior task's buffer
//! plus the current task's full training data are sampled with equal
//! probability 1/(k+1). At task 0 there is no replay. The buffer for task k
//! is the first `replay_per_task` examples of its training split (fixed,
//! not resampled per task — this is the simplest possible buffer).
//!
//! Outputs the same accuracy matrix and forgetting summary as E6.
//!
//! Run:
//!   cargo run --release --bin group_e_replay_cl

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
const SEED: u64 = 0xE701;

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

/// Build a DataStream for training on task `task_idx` given prior-task replay buffers.
///
/// `replay_buffers[i]` is the buffered subset of task i's training data (i < task_idx).
/// `current_train` is the full training split for the current task.
///
/// The stream is laid out as [buffer_task_0, buffer_task_1, ..., buffer_task_{k-1}, current_full_k]
/// with each entry sampled at probability 1/(k+1) — balanced replay.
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
    replay_per_task: usize,
}

fn run_condition(
    spec: ConditionSpec,
    train_per_task: &[Vec<Vec<f32>>],
    train_labels: &[Vec<u8>],
    test_per_task: &[(Vec<Vec<f32>>, Vec<u8>)],
    seed: u64,
) -> Vec<Vec<f32>> {
    println!(
        "\n=== Condition {}: pop={} warm={} replay={}/task ===",
        spec.label, spec.pop_size, spec.warm, spec.replay_per_task,
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    // num_datasets sized for the worst case: at task K-1 we'll have K datasets in the stream.
    let pop = build_population(
        spec.pop_size,
        N_SEED_PATCHES,
        &mut tracker,
        &mut rng,
        N_TASKS,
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

    // Pre-build replay buffers (first N examples of each task's training data).
    // Buffer for task i is stored regardless of whether it'll be used (cheap, simplifies code).
    let replay_buffers: Vec<Dataset> = if spec.replay_per_task > 0 {
        (0..N_TASKS)
            .map(|t| {
                let take = spec.replay_per_task.min(train_per_task[t].len());
                Dataset {
                    images: train_per_task[t][..take].to_vec(),
                    labels: train_labels[t][..take].to_vec(),
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut acc_matrix: Vec<Vec<f32>> = vec![vec![0.0; N_TASKS]; N_TASKS];
    let mut population = pop;

    for task_idx in 0..N_TASKS {
        // Build a fresh per-task stream. If replay is disabled, this is just the current task.
        let stream = build_stream_for_task(
            task_idx,
            &replay_buffers,
            train_per_task[task_idx].clone(),
            train_labels[task_idx].clone(),
        );
        let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
        let mut niche = Niche::new(population, stream, format!("task_{}", task_idx), niche_rng);

        let n_datasets_this_task = if spec.replay_per_task > 0 {
            task_idx + 1
        } else {
            1
        };
        println!(
            "  --- training on task {} ({} dataset(s) in stream, each sampled @ {:.3}) ---",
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

        // Evaluate on all tasks: BEST individual's accuracy per task.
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
    println!("=== Group E / E7: Replay-based continual learning ===");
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

    // Match E6's perm seeds exactly so condition A reproduces E6's pop=1 result.
    let mut train_per_task: Vec<Vec<Vec<f32>>> = Vec::with_capacity(N_TASKS);
    let mut test_per_task: Vec<(Vec<Vec<f32>>, Vec<u8>)> = Vec::with_capacity(N_TASKS);
    let train_labels: Vec<Vec<u8>> = (0..N_TASKS).map(|_| base_train_lbls.clone()).collect();
    const E6_PERM_BASE: u64 = 0xE601;
    for t in 0..N_TASKS {
        let perm = if t == 0 {
            (0..(IMG_WIDTH * IMG_WIDTH)).collect()
        } else {
            build_permutation(
                E6_PERM_BASE + 100 + t as u64,
                (IMG_WIDTH * IMG_WIDTH) as usize,
            )
        };
        train_per_task.push(permute_images(&base_train_imgs, &perm));
        test_per_task.push((
            permute_images(&base_test_imgs, &perm),
            base_test_lbls.clone(),
        ));
        println!(
            "  task {} ready (perm seed {})",
            t,
            if t == 0 {
                0
            } else {
                E6_PERM_BASE + 100 + t as u64
            }
        );
    }

    let conditions = [
        ConditionSpec {
            label: "A (pop=1 no replay)",
            pop_size: 1,
            warm: false,
            replay_per_task: 0,
        },
        ConditionSpec {
            label: "B (pop=1 replay=100)",
            pop_size: 1,
            warm: false,
            replay_per_task: 100,
        },
        ConditionSpec {
            label: "C (pop=1 replay=1000)",
            pop_size: 1,
            warm: false,
            replay_per_task: 1000,
        },
        ConditionSpec {
            label: "D (pop=50 warm replay=100)",
            pop_size: 50,
            warm: true,
            replay_per_task: 100,
        },
    ];

    let mut all_matrices: Vec<(ConditionSpec, Vec<Vec<f32>>)> =
        Vec::with_capacity(conditions.len());
    for (i, spec) in conditions.iter().enumerate() {
        let m = run_condition(
            *spec,
            &train_per_task,
            &train_labels,
            &test_per_task,
            SEED + i as u64,
        );
        all_matrices.push((*spec, m));
    }

    for (spec, m) in &all_matrices {
        print_matrix(spec.label, m);
    }

    println!("\n--- summary (final-row avg acc & avg forgetting) ---");
    for (spec, m) in &all_matrices {
        let final_row = m.last().unwrap();
        let avg_final: f32 = final_row.iter().sum::<f32>() / final_row.len() as f32;
        let mut fwd_max: Vec<f32> = vec![0.0; N_TASKS];
        for row in m.iter() {
            for (j, &v) in row.iter().enumerate() {
                if v > fwd_max[j] {
                    fwd_max[j] = v;
                }
            }
        }
        let avg_forget: f32 =
            (0..N_TASKS).map(|j| fwd_max[j] - final_row[j]).sum::<f32>() / N_TASKS as f32;
        println!(
            "  {:<32}  avg_final={:.4}  avg_forget={:.4}",
            spec.label, avg_final, avg_forget,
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
