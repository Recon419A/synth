//! Group G / G4c: Single-niche replay baseline for the ecosystem framework.
//!
//! G4-G5 established that an ecosystem of specialists with failure-buffer-driven
//! speciation handles temporal regime shifts well (G5 v2: 79.5% KMNIST on the
//! 3-phase MNIST+Fashion+KMNIST stream). But does the *partitioning* into
//! species actually buy anything over a single monolithic network with the
//! same failure-buffer replay mechanism?
//!
//! G4c isolates the partitioning axis. Single niche of 60 individuals (matches
//! G5's 2×30 specialist budget), pre-trained on 50/50 MNIST+Fashion (matches
//! G5's two pre-trained species combined), then run on the same 3-phase
//! online stream with failure-buffer replay enabled.
//!
//! Same data, same total compute, same failure-buffer mechanism. The only
//! difference is the ecosystem partitioning.
//!
//! Run:
//!   cargo run --release --bin group_g_baseline_single

use std::collections::VecDeque;
use std::sync::Arc;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::Niche;
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 30;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 64;
const PATCH_SIDE: u32 = 5;

const MNIST_LABEL_OFFSET: usize = 0;
const FASHION_LABEL_OFFSET: usize = 10;
const KMNIST_LABEL_OFFSET: usize = 20;

const POP_SIZE: usize = 60; // matches G5's 2×30 frozen specialists
const FITNESS_WINDOW: usize = 1000;
const PRETRAIN_STEPS: u64 = 200_000; // matches G5's 2×100K
const PRETRAIN_BATCH: u64 = 100;
const PRETRAIN_EVOLVE_INTERVAL: u64 = 10_000;
const PRETRAIN_LR_START: f32 = 0.01;
const PRETRAIN_LR_END: f32 = 0.001;

const PHASE_A_STEPS: u64 = 20_000;
const PHASE_B_STEPS: u64 = 30_000;
const PHASE_C_STEPS: u64 = 150_000;
const ONLINE_LR: f32 = 0.005;
const ONLINE_EVOLVE_INTERVAL: u64 = 10_000;
const FAILURE_BUFFER_SIZE: usize = 1000;
const REPLAY_BATCH_SIZE: usize = 16;
const REPORT_INTERVAL: u64 = 5_000;
const SEED: u64 = 0x64c1;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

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

struct PhaseStream {
    datasets: Vec<Dataset>,
    offsets: Vec<usize>,
    ratios: Vec<f32>,
}

impl PhaseStream {
    fn sample(&self, rng: &mut StdRng) -> (Vec<f32>, usize, usize) {
        let mut cum = Vec::with_capacity(self.ratios.len());
        let mut running = 0.0f32;
        for &r in &self.ratios {
            running += r;
            cum.push(running);
        }
        let total = running;
        let roll: f32 = rng.random::<f32>() * total;
        let ds_idx = cum.iter().position(|&c| roll < c).unwrap_or(cum.len() - 1);
        let ex_idx = rng.random_range(0..self.datasets[ds_idx].images.len());
        let raw_label = self.datasets[ds_idx].labels[ex_idx] as usize;
        let joint_label = raw_label + self.offsets[ds_idx];
        let img = self.datasets[ds_idx].images[ex_idx].clone();
        (img, joint_label, ds_idx)
    }
}

fn best_individual_predict(pop: &mut Population, x: &[f32]) -> (usize, Vec<f32>) {
    let best_idx = pop
        .individuals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    let probs = pop.individuals[best_idx].network.forward(x).to_vec();
    (argmax(&probs), probs)
}

fn main() {
    println!("=== Group G / G4c: Single-niche replay baseline ===");
    println!(
        "POP_SIZE={} PRETRAIN_STEPS={} PHASE_A/B/C={}/{}/{}",
        POP_SIZE, PRETRAIN_STEPS, PHASE_A_STEPS, PHASE_B_STEPS, PHASE_C_STEPS
    );

    println!("\nLoading MNIST + Fashion + KMNIST...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("mnist");
    let mnist_lbls = mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("mnist");
    let fashion_imgs = mixed::load_idx_images(
        DatasetKind::FashionMnist.images_path(),
        DatasetKind::FashionMnist.transpose(),
    )
    .expect("fashion");
    let fashion_lbls =
        mixed::load_idx_labels(DatasetKind::FashionMnist.labels_path()).expect("fashion");
    let kmnist_imgs = mixed::load_idx_images(
        DatasetKind::Kmnist.images_path(),
        DatasetKind::Kmnist.transpose(),
    )
    .expect("kmnist");
    let kmnist_lbls = mixed::load_idx_labels(DatasetKind::Kmnist.labels_path()).expect("kmnist");

    fn split(
        imgs: Vec<Vec<f32>>,
        lbls: Vec<u8>,
    ) -> (Vec<Vec<f32>>, Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
        let n = imgs.len();
        let tr = (n as f32 * TRAIN_FRACTION) as usize;
        let (a, _): (Vec<_>, Vec<_>) = imgs.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let a_i: Vec<Vec<f32>> = a.into_iter().map(|(_, v)| v).collect();
        let (la, _): (Vec<_>, Vec<_>) = lbls.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let la_l: Vec<u8> = la.into_iter().map(|(_, v)| v).collect();
        // We only need the training splits for this baseline (test sets unused).
        (a_i, la_l, vec![], vec![])
    }
    let (mn_i, mn_l, _, _) = split(mnist_imgs, mnist_lbls);
    let (fa_i, fa_l, _, _) = split(fashion_imgs, fashion_lbls);
    let (km_i, km_l, _, _) = split(kmnist_imgs, kmnist_lbls);

    let mnist_train = Dataset {
        images: mn_i,
        labels: mn_l,
    };
    let fashion_train = Dataset {
        images: fa_i,
        labels: fa_l,
    };
    let kmnist_train = Dataset {
        images: km_i,
        labels: km_l,
    };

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

    // ---- Pre-train on 50/50 MNIST+Fashion (no KMNIST yet) ----
    println!("\n--- Pre-training single niche on 50/50 MNIST+Fashion ---");
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let pop = build_population(POP_SIZE, &mut tracker, &mut rng);

    let pretrain_datasets = Arc::new(vec![
        Dataset {
            images: mnist_train.images.clone(),
            labels: mnist_train.labels.clone(),
        },
        Dataset {
            images: fashion_train.images.clone(),
            labels: fashion_train.labels.clone(),
        },
    ]);
    let pretrain_stream = DataStream::new(
        Arc::clone(&pretrain_datasets),
        vec![0.5, 0.5],
        vec![MNIST_LABEL_OFFSET, FASHION_LABEL_OFFSET],
    );
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(pop, pretrain_stream, "joint".to_string(), niche_rng);

    let mut step = 0u64;
    while step < PRETRAIN_STEPS {
        let lr = lr_at(PRETRAIN_LR_START, PRETRAIN_LR_END, step, PRETRAIN_STEPS);
        niche.train_batch(lr, PRETRAIN_BATCH as usize);
        step += PRETRAIN_BATCH;
        if step % PRETRAIN_EVOLVE_INTERVAL == 0 && step < PRETRAIN_STEPS {
            niche.evolve(&mut tracker, &evolution);
        }
        if step % 50_000 == 0 {
            println!(
                "  pretrain step {:>7} best_fit={:.4} avg_fit={:.4}",
                step,
                niche.best_fitness(),
                niche.avg_fitness()
            );
        }
    }
    println!(
        "  pretrain done: best_fit={:.4} avg_conn={:.0}",
        niche.best_fitness(),
        niche.avg_connections()
    );

    // ---- Online phase: 3-phase stream with failure-buffer replay ----
    println!("\n=== ONLINE PHASE (single niche, failure-buffer replay) ===");

    let mut stream_rng = StdRng::seed_from_u64(SEED + 1000);
    let mut train_rng = StdRng::seed_from_u64(SEED + 2000);

    let online_datasets = vec![
        Dataset {
            images: mnist_train.images.clone(),
            labels: mnist_train.labels.clone(),
        },
        Dataset {
            images: fashion_train.images.clone(),
            labels: fashion_train.labels.clone(),
        },
        Dataset {
            images: kmnist_train.images.clone(),
            labels: kmnist_train.labels.clone(),
        },
    ];
    let offsets = vec![
        MNIST_LABEL_OFFSET,
        FASHION_LABEL_OFFSET,
        KMNIST_LABEL_OFFSET,
    ];

    let phases: [(&str, u64, Vec<f32>); 3] = [
        ("A: MF steady", PHASE_A_STEPS, vec![0.5, 0.5, 0.0]),
        (
            "B: introduce KMNIST",
            PHASE_B_STEPS,
            vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ),
        ("C: KMNIST-heavy", PHASE_C_STEPS, vec![0.2, 0.2, 0.6]),
    ];

    let mut total_step: u64 = 0;
    let mut rolling: VecDeque<bool> = VecDeque::with_capacity(500);
    let mut rolling_per_task: [VecDeque<bool>; 3] =
        [VecDeque::new(), VecDeque::new(), VecDeque::new()];
    let mut failure_buffer: VecDeque<(Vec<f32>, usize)> =
        VecDeque::with_capacity(FAILURE_BUFFER_SIZE);

    let mut history_steps: Vec<u64> = Vec::new();
    let mut history_acc: Vec<f32> = Vec::new();
    let mut history_per_task: Vec<[f32; 3]> = Vec::new();

    for (phase_name, phase_steps, ratios) in phases {
        println!(
            "\n>>> Phase {}: {} steps, ratios {:?}",
            phase_name, phase_steps, ratios
        );
        let stream = PhaseStream {
            datasets: online_datasets
                .iter()
                .map(|d| Dataset {
                    images: d.images.clone(),
                    labels: d.labels.clone(),
                })
                .collect(),
            offsets: offsets.clone(),
            ratios,
        };
        let phase_start = total_step;

        while total_step < phase_start + phase_steps {
            let (x, y_true, source_task) = stream.sample(&mut stream_rng);

            // The system's prediction: argmax of best individual's softmax
            let (pred, _probs) = best_individual_predict(&mut niche.population, &x);
            let correct = pred == y_true;

            rolling.push_back(correct);
            if rolling.len() > 500 {
                rolling.pop_front();
            }
            rolling_per_task[source_task].push_back(correct);
            if rolling_per_task[source_task].len() > 200 {
                rolling_per_task[source_task].pop_front();
            }
            if !correct {
                failure_buffer.push_back((x.clone(), y_true));
                if failure_buffer.len() > FAILURE_BUFFER_SIZE {
                    failure_buffer.pop_front();
                }
            }

            // Online training on this example
            let online_examples: Vec<(&[f32], usize, usize)> = vec![(x.as_slice(), y_true, 0)];
            niche.population.train_batch(&online_examples, ONLINE_LR);

            // Periodic replay batch from failure buffer
            if !failure_buffer.is_empty() {
                let bs = REPLAY_BATCH_SIZE.min(failure_buffer.len());
                let buf_vec: Vec<&(Vec<f32>, usize)> = failure_buffer.iter().collect();
                let sampled: Vec<&(Vec<f32>, usize)> = buf_vec
                    .choose_multiple(&mut train_rng, bs)
                    .cloned()
                    .collect();
                let replay_examples: Vec<(&[f32], usize, usize)> = sampled
                    .iter()
                    .map(|(xx, yy)| (xx.as_slice(), *yy, 0))
                    .collect();
                niche.population.train_batch(&replay_examples, ONLINE_LR);
            }

            // Periodic evolution
            if total_step % ONLINE_EVOLVE_INTERVAL == 0 && total_step > 0 {
                niche.evolve(&mut tracker, &evolution);
            }

            total_step += 1;

            if total_step % REPORT_INTERVAL == 0 {
                let r_acc = if rolling.is_empty() {
                    0.0
                } else {
                    rolling.iter().filter(|c| **c).count() as f32 / rolling.len() as f32
                };
                let per_task_acc: [f32; 3] = [0, 1, 2].map(|t| {
                    if rolling_per_task[t].is_empty() {
                        0.0
                    } else {
                        rolling_per_task[t].iter().filter(|c| **c).count() as f32
                            / rolling_per_task[t].len() as f32
                    }
                });
                history_steps.push(total_step);
                history_acc.push(r_acc);
                history_per_task.push(per_task_acc);
                println!(
                    "  step {:>7} rolling={:.3} per_task=[M={:.2} F={:.2} K={:.2}] fb={} avg_conn={:.0}",
                    total_step,
                    r_acc,
                    per_task_acc[0],
                    per_task_acc[1],
                    per_task_acc[2],
                    failure_buffer.len(),
                    niche.avg_connections()
                );
            }
        }

        println!(
            "\n  end of phase {}, total_step={}, avg_conn={:.0}",
            phase_name,
            total_step,
            niche.avg_connections()
        );
    }

    println!("\n=== FINAL HISTORY ===");
    println!(
        "{:<10}{:<14}{:<10}{:<10}{:<10}",
        "step", "rolling_acc", "M_acc", "F_acc", "K_acc"
    );
    for i in 0..history_steps.len() {
        println!(
            "{:<10}{:<14.4}{:<10.3}{:<10.3}{:<10.3}",
            history_steps[i],
            history_acc[i],
            history_per_task[i][0],
            history_per_task[i][1],
            history_per_task[i][2]
        );
    }
}
